# Phase 4b - Label smoothing: experiment plan and preparation report

Status: PREPARATION ONLY. Nothing has been uploaded to Kaggle, no training run of Phase 4b exists. All results quoted from earlier
phases are validation results on the pinned grouped split (3800 / 950, strict subset 896); none is an independent test result.

## 1. Question and design

Does label smoothing add anything to the two currently selected configurations?

| Architecture | Reference (existing, 10 seeds, not retrained) | New arm, epsilon = 0.05 | New arm, epsilon = 0.10 |
|---|---|---|---|
| EfficientNet-B0 | **A2**: CutMix (alpha 1.0, p 0.5), mean val macro-F1 98.38 | **L1**: CutMix + label smoothing | **L2**: CutMix + label smoothing |
| ConvNeXt-Tiny | **C0**: unbalanced baseline, 98.22 | **L3**: label smoothing | **L4**: label smoothing |

Seeds 0-9 for every configuration: 20 verified reference runs are reused, 40 new runs are trained (two notebooks of 20 runs).
The study measures the **incremental benefit of label smoothing on each selected configuration**. The two architectures start from
different configurations (with / without CutMix), so their responses are not an isolated comparison of architectural sensitivity to
label smoothing; the comparison against the reference is paired by seed within an architecture only.

Everything else is inherited unchanged: pinned split v2d and strict subset, pretrained weights, architecture-specific learning rates
(0.001 / 0.0001), AdamW with weight decay 1e-4, cosine schedule, 30 epochs, early stopping on validation macro-F1 (patience 7),
checkpoint selection, image size 224, batch 32, the existing augmentation, seed definitions, deterministic settings, AMP. No other
regulariser is introduced (no Dropout, no weight-decay change, no class balancing, no Phase 5).

## 2. Target distribution and implementation

q = (1 - epsilon) * t + epsilon / K with K = 12, where t is the one-hot label (unmixed batch) or the CutMix target
t = lambda * onehot(y) + (1 - lambda) * onehot(y[pi]) (mixed batch). The mass of the true class of a hard-label row is
0.9542 (epsilon 0.05) or 0.9083 (epsilon 0.10); every other class receives 0.0042 or 0.0083.

* Smoothing is applied **once, to the final target**. Because q is linear in t, smoothing the mixed target equals mixing the smoothed
  targets: q = lambda * q(y) + (1 - lambda) * q(y[pi]). For an unmixed batch the unchanged training criterion
  `nn.CrossEntropyLoss(label_smoothing=epsilon)` on hard labels computes the same q; for a mixed batch the existing float32 soft-target
  cross-entropy receives smooth_targets(t). Both paths are tested to agree with each other, with a naive pure-python float64 loss, with
  PyTorch's own probability-target implementation of label smoothing and with the decomposition H(q', p) = (1 - eps) H(q, p) + eps H(u, p).
* epsilon = 0 performs no arithmetic at all (identity), so reference-equivalent runs are bit-identical to the archived code.
* The validation criterion stays the unsmoothed `nn.CrossEntropyLoss()` on hard labels, so `val_loss` remains comparable with every earlier
  phase; early stopping, checkpoint selection and all reported metrics are unchanged. The training loss/accuracy columns are not
  comparable across smoothing levels (as already for mixing) and are not used for any decision.
* New optional output `val_logits.npy` (float32 logits of the best checkpoint, row order of `val_predictions.csv`) via
  `output.save_val_logits`; it does not influence training (tested: identical history and weights with and without the flag).
* Invalid epsilon (negative, >= 1, NaN, inf, non-numeric, boolean, None) is rejected in configuration validation, criterion and mixer.
* Since MixUp/CutMix is now allowed together with label smoothing, the earlier guard that refused the combination was relaxed; class
  balancing is still refused with mixing. Earlier Phase-4 configs keep `label_smoothing: 0` and their gates assert it.

## 3. Literature and the interaction of label smoothing with CutMix

*Provenance note.* The arXiv PDFs could not be read as text in this environment; facts below were extracted from HTML renderings
through a summarising fetch tool, and the numbers taken from Tables 3 / 5 are therefore "as reported by that extraction"; they are
used only for justification, not in any computation, and should be spot-checked against the PDFs before being quoted in a paper.

* **Szegedy et al. (2016), Rethinking the Inception Architecture, Sec. 7.** q'(k|x) = (1 - eps) delta(k, y) + eps u(k) with the uniform
  prior u(k) = 1/K; ImageNet (K = 1000) with eps = 0.1; reported gain about 0.2 points top-1 and top-5. This is exactly our target.
* **Mueller, Kornblith, Hinton (2019), When Does Label Smoothing Help?** (smoothing parameter called alpha there). Smoothing tightens the
  clusters of the penultimate-layer representations of one class and erases information about similarity between classes; it improves
  calibration in their experiments (Table 3: ECE 0.150 -> 0.024 on CIFAR-100 with alpha 0.05, 0.071 -> 0.035 on ImageNet with 0.1)
  but can make a teacher worse for distillation. The paper analyses no combination with MixUp/CutMix.
* **Yun et al. (2019), CutMix.** Target t = lambda y_A + (1 - lambda) y_B with lambda from Beta(alpha, alpha), lambda recomputed from the
  actually pasted area. Label smoothing (eps 0.1) appears only as a baseline add-on to Cutout and DropBlock in a CIFAR-100 table; **no
  experiment combines CutMix with label smoothing**, so the paper provides neither evidence for nor against the combination.
* **Combined use in practice.** The ConvNeXt, DeiT and torchvision training recipes all use label smoothing 0.1 together with MixUp and
  CutMix (ConvNeXt/DeiT papers, torchvision blog), with MixUp alpha 0.2-0.8 and CutMix alpha 1.0; the torchvision blog reports a cumulative
  gain of about +0.3 points from smoothing and states that values of 0.05-0.15 give similar results while the optimal values of
  regularisers shift when they are combined. The recipes do not document how smoothing is applied to mixed targets; PyTorch's
  `CrossEntropyLoss(label_smoothing=...)` defines it for probability targets as (1 - eps) * target + eps / C, i.e. exactly our rule
  (verified by a test).
* **Calibration and mixing.** Thulasidasan et al. (2019) report that MixUp improves calibration whereas label smoothing eps 0.1 worsened
  ECE on a well-calibrated CIFAR-10 ResNet-18 (0.023 -> 0.089) and that strong mixing can lead to under-confidence. Zhang et al. (2018)
  parameterise smoothing differently (eps/10 on each wrong class) and find only a small effect of smoothing next to MixUp.
  Guo et al. (2017) define ECE with 15 equal-width bins, which is the binning fixed here.

**Assessment of CutMix + label smoothing.** The two operations act on different parts of the target: CutMix moves probability mass to
the class that is actually present in the pasted patch (proportional to its pixel share), label smoothing spreads a small uniform mass
over all classes, including ones absent from the image. They are therefore not redundant, and the combination is standard practice in
modern recipes. There is no mathematical ambiguity (linear target; smoothing once). Risks that are real but not blocking:
(1) additive regularisation can cause under-confidence or no accuracy gain when the reference is already well regularised and near its
ceiling (A2 is at 98.4 % macro-F1, i.e. a gain of +0.25 points corresponds to only about two validation images);
(2) smoothing spreads mass uniformly, so it does not encode that Black-grass and Loose Silky-bent are similar (it removes such similarity
information from the logits, cf. Mueller et al.), which is why Black-grass F1 and the confusion pair are tracked;
(3) calibration may get worse for a model that CutMix already made well calibrated (Thulasidasan et al.) - hence the secondary calibration
analysis; (4) the literature does not contain a CutMix + label smoothing ablation, so this experiment is exploratory.
**Conclusion: no significant methodological problem; the requested matrix is kept unchanged.** No alternative matrix is proposed.
(The reference arm for EfficientNet-B0 is A2, not B0, so L1/L2 differ from their reference only in epsilon.)

## 4. Why epsilon = 0.05 and 0.10

0.1 is the value of Szegedy et al. and of the ConvNeXt/DeiT/torchvision recipes; Mueller et al. use 0.05-0.1; Thulasidasan et al. found 0.05-0.1
best; the torchvision blog reports similar results for 0.05-0.15. With K = 12 (instead of 1000) the uniform floor eps/K is much larger
per class than in ImageNet (0.0083 at eps 0.1), so a weaker value (0.05) is the natural second point. No larger value and no sweep: two
values per architecture are fixed before any run.

## 5. Predefined evaluation (configs/phase4_ls/selection_criteria.yaml, SHA-256 locked)

The ten-seed rule of Phases 3 (extension) and 4 without any change: mean macro-F1 gain >= +0.25 points; gain > 0 in >= 7 of the 10 paired seeds; mean
accuracy drop <= 0.5 points; mean strict-subset macro-F1 not lower. Reference = A2 (EfficientNet-B0) / C0 (ConvNeXt-Tiny), paired by seed.
Between two qualifying epsilons of one architecture: if the means differ by less than 0.25 points the higher Black-grass F1 wins, then
the smaller epsilon; otherwise the higher mean. Always reported next to the rule: median, leave-one-seed-out range of the mean
difference, and the "fragile" flag (qualifying but below +0.25 when any one seed is left out).

**Multiple comparisons and validation-based selection.** Two epsilons per architecture (four comparisons in total) are compared with their
reference on the same validation split that also drives early stopping and checkpoint choice. The 95 % t-intervals (n - 1 = 9) are not
adjusted and carry no significance claim; the rule is a practical decision rule. The selected epsilon is optimistically biased and its
benefit has to be confirmed on data not used here; nothing in this phase is a test performance.

## 6. Secondary analysis: calibration (never overrides the primary rule)

From the unmodified float32 validation logits of the best checkpoint and the original hard labels (no temperature scaling, no smoothing):
ECE (15 equal-width bins on (0, 1], Guo et al.), negative log-likelihood, multiclass Brier score (sum over classes, mean over images), mean
confidence, mean confidence of correct and of wrong predictions, reliability diagrams; paired differences against the reference per seed
with 95 % t-intervals, descriptive only. The reference runs stored only `prob_max`, not logits (sufficient for ECE but not for NLL/Brier),
so the logits of the 20 reference checkpoints are recovered by deterministic inference with the saved checkpoints on Kaggle (where the
images are; the 1.8 GB image data are not downloaded locally) inside the same notebooks, using the same prediction code as the original
final evaluation and checked against the saved predictions (at most 2 label flips, top probability within 0.01) - no reference is
retrained. The 40 new runs write their logits themselves.

## 7. Implementation summary

| Part | File |
|---|---|
| target smoothing, validated epsilon, mixer with smoothing | `src/plant_seedlings/training/mixing.py` (`get_label_smoothing`, `smooth_targets`, `BatchMixer(label_smoothing=)`) |
| optional float32 logits output, trainer wiring, records (`metrics.json`, `mixing.json` carry epsilon when > 0) | `training/engine.py`, `training/trainer.py` |
| calibration metrics | `src/plant_seedlings/calibration.py` |
| plan, gates, run checks, analysis against the reference arm | `src/plant_seedlings/phase4ls.py`, `phase4ls_reference.py` |
| gates / reference-logit recovery / run / verify stages; real-data pre-flight | `scripts/phase4ls_run.py`, `scripts/phase4ls_preflight.py` |
| notebooks | `scripts/build_phase4ls_notebook.py` -> `notebooks/phase4_ls/*.ipynb`, launch folders `results/phase4_ls/launch/<model>/` |
| backup, manifest, analysis, independent verification, assets | `scripts/backup_phase4ls_kaggle.sh`, `build_phase4ls_backup_manifest.py`, `phase4ls_analysis.py`, `verify_phase4ls_results.py`, `build_phase4ls_assets.py` |
| configs | `configs/phase4_ls/` (four arms, `selection_criteria.yaml` + `.sha256`) |

Training is done by the unchanged `scripts/train.py`; orchestration, completion markers, resume and failure isolation are those of
Phases 3 (extension) and 4. A run of an L-arm resolves to the original baseline config (B0 / C0 seed 0) plus exactly: seed, name,
`train.label_smoothing`, the logits flag and (EfficientNet-B0) the A2 CutMix section; this is a gate. The reference arm A2 differs from
L1/L2 only in epsilon and the logits flag.

## 8. Test and verification results (preparation, all local, synthetic data on CPU)

* **Complete local test suite: 503 passed** (`results/phase4_ls/preparation/full_test_suite_log.txt`; the suite had 368 tests before Phase 4b).
  New: `test_label_smoothing.py` 43, `test_calibration.py` 6, `test_phase4ls.py` 46, `test_phase4ls_notebooks.py` 13,
  `test_phase4ls_analysis.py` 23. Covered: formula against an independent implementation and PyTorch's own, target mass, epsilon = 0
  identity, invalid epsilon, hard / soft / mixed paths, no double smoothing, float16 and extreme logits, gradient p - q, reproducibility,
  checkpoint interchangeability and reload, calibration metrics against naive implementations and hand-computed cases, gates, run checks,
  notebook structure and resume logic. One earlier test (Phase-4 notebooks carry the repository code) was adapted: the executed Phase-4
  notebooks intentionally contain the code from before Phase 4b, which is archived in
  `results/phase4_ls/preparation/code_before_phase4b/` and byte-identical to the pre-Phase-4 snapshot.
* **Mutation testing: 32 / 32 mutants detected** (smoothing twice, eps/(K-1), epsilon ignored in the mixer, smoothed validation criterion,
  logits not saved or scaled, wrong ECE binning, NLL with smoothed labels, ...); mutants were applied to a throw-away copy, the repository was
  unchanged (`mutation_test.json`). A first run left 5 survivors; tests were added for them and the run repeated.
* **Baseline compatibility: PASS.** With epsilon = 0 (setting absent, 0, and 0 plus the logits flag) the new code reproduces history,
  predictions and every weight of the archived pre-change code bit for bit, for B0, the existing A2 CutMix configuration and C0
  (seeds 0 and 3, 18 cases); negative controls (other seed, epsilon 0.1) differ (`baseline_compatibility.json`).
* **Synthetic smoke training of L1-L4: PASS** through the unchanged `scripts/train.py`; all run checks pass, `val_logits.npy` is float32 and
  finite, `val_loss` equals the unsmoothed hard-label NLL of the logits (`smoke_runs.json`).
* **Notebook probes: PASS for both** (stand-in reference runs, CPU): pass 1 with one injected failure and one SIGKILL of the orchestrator,
  pass 2 resumed (16 runs new, 4 resumed), recovered reference logits byte-identical across passes, preflight 51/51 (EfficientNet-B0) and
  35/35 (ConvNeXt-Tiny) in the rehearsal (`rehearsal_*.json`).
* **Analysis chain dry run** (analysis -> independent verifier -> assets) on a stand-in tree: verifier 1835/1835, 6 deliberate corruptions all
  caught, earlier assets and results unchanged (3294 files compared) (`analysis_dry_run.json`). The numbers in it are meaningless.
* **Earlier artifacts:** all 3161 files of the Phase-4 pre-run snapshot are unchanged except the four code files that Phase 4b changed on
  purpose (`training/{mixing,engine,trainer}.py`, `tests/test_mixing.py`; their pre-change versions are archived and match the snapshot) and
  the adapted notebook test. No earlier result, backup, report or paper asset was touched. A Phase-4b snapshot of the whole project is taken
  at the end of the preparation (`results/phase4_ls/preparation/files_before_the_runs_sha256.json`).

## 9. Numerical-precision policy (lesson of the Phase-4 ConvNeXt v1 pre-flight)

Strict float32 reference checks use 1e-5 (hard-label criterion, soft path, independent reference). The float16-autocast training step is
compared at the Phase-3 AMP tolerance 2e-3, because the baseline criterion itself runs on float16-derived logits there. The two are
separate checks; no unrelated check was weakened. Soft-target cross-entropy always runs in float32 (`logits.float()`).

## 10. Kaggle preparation (nothing uploaded)

* Notebooks: `notebooks/phase4_ls/kaggle_phase4ls_efficientnet_b0_cutmix_ls.ipynb` (SHA-256 5949880a...) and
  `kaggle_phase4ls_convnext_tiny_ls.ipynb` (7dd1e2a2...), copies with `kernel-metadata.json` in `results/phase4_ls/launch/<model>/`
  (private, T4, slugs `psc-p4ls-efficientnet-b0-cutmix-ls`, `psc-p4ls-convnext-tiny-ls`). Each notebook: unit tests -> gates and real-data
  pre-flight -> recovery of the 10 reference logits (EfficientNet-B0: A2; ConvNeXt-Tiny: C0) -> 20 training runs (seeds interleaved so that an
  interruption leaves paired seeds) -> verification -> final line `RUN STATUS: ALL 20 RUNS COMPLETE AND VERIFIED`.
* Inputs: dataset `plant-seedlings-code`, competition data, `notebook428cc7fd3f` (Phase-2 baselines), plus
  `psc-p4-efficientnet-b0-mixup-cutmix` (A2 checkpoints; must resolve to version 3, the only one with output) or
  `psc-p3ext-convnext-tiny-seeds-3-9` (C0 seeds 3-9). All three source notebooks are `COMPLETE` now.
* GPU quota (CLI, today): **0.00 h of 30 h used**, resets 2026-12-26 00:00 UTC; TPU irrelevant. Session limit 12 h, output limit 20 GB
  (each notebook writes about 0.4 GB for EfficientNet-B0 and 2.3 GB for ConvNeXt-Tiny, as in Phase 4), at most 2 concurrent batch GPU sessions.
* Runtime (from the 20 / 27 real reference runs, `runtime_estimate.json`): per notebook **expected 5.2 h (EfficientNet-B0) and 5.3 h
  (ConvNeXt-Tiny), conservative 6.0 h and 6.9 h** including pre-flight and reference-logit recovery; total GPU use about 10.4 h expected,
  12.9 h conservative of 30 h. Wall clock if both sessions are granted in parallel: about 5.8 h; with the Phase-4 queue experience (up to
  about 4.5 h before a session starts, once the queue hung for 3-4 h and the sessions had to be re-pushed): about 11 h conservative in parallel
  and up to about 22 h sequential. Phase 4 used 9.7 h.

## 11. Remaining risks and limitations

1. **Queue and session risk (Kaggle side):** unpredictable waits; if a session ends early the resume path (attach the previous output) is
   tested only on stand-in data.
2. **Not verifiable locally:** the real-GPU pre-flight, the recovery of the reference logits with the real checkpoints and images, the
   resolution of `kernel_sources` versions, the real input mounting. All are gates inside the notebooks that stop before training; a failure
   costs minutes of quota, as in Phase 4.
3. **Statistics:** validation split only; 950 validation images, so +0.25 points of macro-F1 is a difference of about two images; two epsilons
   per architecture, no multiple-comparison correction, the selected epsilon is optimistically biased; no test performance can be inferred.
4. **Different starting points:** A2 and C0 differ in CutMix, so the two architectures are not an isolated comparison.
5. **Literature facts** come from an extraction of HTML renderings and are used only for justification (see Sec. 3).
6. **Calibration** is secondary, uses 15 bins on 950 images (some bins sparse) and does not enter any decision.
7. The reference logits are recovered by deterministic inference on the same GPU type; the check allows at most 2 label flips and a top
   probability within 0.01 (as in all earlier re-evaluations); tiny numerical differences to the original run are possible and are reported.

## 12. GO / NO-GO

**GO** for launching the two notebooks after approval: design, implementation, tests (503 / 503), mutation testing (32 / 32), baseline
compatibility, smoke runs, notebook probes with interruption and resume, analysis dry run and quota (30 h free, about 10-13 h needed) are in
order, and no methodological problem was found. Not started: Kaggle upload or run, Dropout, weight decay, Phase 5.
Launch command (after approval only): `kaggle kernels push -p results/phase4_ls/launch/<model> --accelerator NvidiaTeslaT4`
(browser route in `results/phase4_ls/launch/README.md`). Recommended: push EfficientNet-B0 first and ConvNeXt-Tiny when the first one is
running, or both at once, accepting the queue risk.
