# Phase 3 – Class balancing: design, controls and status

First version 2026-11-28; **extended to the final matrix on 2026-11-28, before any full Phase-3 training result
existed** (at that time only one-epoch smoke values of B1/B2 existed, which are not results). The extension was approved
to apply *regardless of the EfficientNet-B0 results*. (The README roadmap lists balancing as row 4; this document and
the code call it Phase 3.)

## 1. Question and final experiment matrix

How do class-balancing strategies affect overall classification performance and minority-class recognition, and does the
effect depend on the architecture?

| Architecture | Arm | Training loss | Training sampling | LR | Seeds | New runs | Config / source |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | **B0** (baseline) | cross-entropy | shuffle | 1e-3 | 0, 1, 2 | 0 | existing Phase-2 runs (`notebook428cc7fd3f` v1) |
| EfficientNet-B0 | **B1** | weighted cross-entropy | as B0 | 1e-3 | 0, 1, 2 | 3 | `configs/phase3/b1_efficientnet_b0_weighted_loss.yaml` |
| EfficientNet-B0 | **B2** | cross-entropy | `WeightedRandomSampler` | 1e-3 | 0, 1, 2 | 3 | `configs/phase3/b2_efficientnet_b0_weighted_sampler.yaml` |
| ConvNeXt-Tiny | **C0** (baseline) | cross-entropy | shuffle | 1e-4 | 0, 1, 2 | 0 | existing Phase-2 runs (`notebook428cc7fd3f` v1) |
| ConvNeXt-Tiny | **B3** | weighted cross-entropy | as C0 | 1e-4 | 0, 1, 2 | 3 | `configs/phase3/b3_convnext_tiny_weighted_loss.yaml` |
| ConvNeXt-Tiny | **B4** | cross-entropy | `WeightedRandomSampler` | 1e-4 | 0, 1, 2 | 3 | `configs/phase3/b4_convnext_tiny_weighted_sampler.yaml` |

**12 new training runs, 6 existing baseline runs.** Weighted loss and weighted sampling are never combined (one config
key, `balancing.strategy`). "C0" is the label used here for the existing ConvNeXt-Tiny baseline. The earlier plan
("B3 = best strategy on ConvNeXt-Tiny, only if justified") is **superseded**.

### Why both architectures

- They are the two strongest Phase-2 baselines (validation macro-F1 EfficientNet-B0 97.92 %, ConvNeXt-Tiny 98.37 %) and
  the realistic candidates for the final model.
- They differ in design (BatchNorm with depthwise inverted bottlenecks vs. LayerNorm ConvNeXt blocks), size (4.0 M vs.
  27.8 M parameters) and selected learning rate, so one can see whether a balancing effect carries over or depends on
  the architecture.
- Evaluating both strategies on both, fixed in advance, avoids choosing what to run on ConvNeXt-Tiny after seeing
  EfficientNet-B0 results, and negative results are reported for both.

### Why Simple CNN and ResNet18 are not included

- Both are clearly below the two included models (macro-F1 92.14 % and 97.11 %) and are not candidates for the final
  model; they served as reference points in the architecture comparison.
- Including them would add 12 runs (about 3 h of GPU time at the Phase-2 run times) and four further comparisons
  without informing the model choice.
- The Simple CNN never early-stopped and was still improving at epoch 30, so a balancing effect would be confounded
  with convergence speed; ResNet18's selected learning rate was a near-tie at the edge of the grid.
- Consequence: conclusions about balancing hold **only for these two pretrained architectures**.

### Experimental controls

Verified on 2026-11-28: the Phase-2 config files resolve to exactly the `config.yaml` of all six baseline runs; the two
architectures differ only in model name / pretrained tag and learning rate (EfficientNet-B0 1e-3, ConvNeXt-Tiny 1e-4,
both from `selected_lr.json`). Held fixed: pinned split v2d (`d98495d8…5fd1`, 3,800 / 950, strict 896), 224 px,
ImageNet normalisation, RandomResizedCrop 0.6–1.0, rotation 180°, flips, colour jitter 0.1, AdamW (weight decay 1e-4),
cosine schedule (T_max 30), batch 32, AMP, 30 epochs, early stopping and checkpoint selection on validation macro-F1
(patience 7), no label smoothing, dropout 0.0, `num_workers` 4, seeds 0, 1, 2. Each balanced run may differ from the
baseline run of the same seed only in `balancing.strategy` (and the experiment name); this is checked before training
(pre-flight) and after training (condition checks). **No hyperparameter is tuned on intermediate results**; the
balancing implementation is unchanged since the smoke test.

## 2. Definitions

n_c = number of **training** images of class c, N = Σ n_c = 3,800, C = 12.

- **Weighted loss (B1, B3):** w_c = N / (C · n_c); loss of a batch = Σ_i w_{y_i} ℓ_i / Σ_i w_{y_i} (torch `CrossEntropyLoss(weight=w)`, mean
  reduction). Because the batch is normalised by its summed weights, a common factor of all w_c cancels, so no hidden
  learning-rate change is introduced by the scaling; N / (C · n_c) makes the sample-weighted mean weight equal 1.
- **Weighted sampling (B2, B4):** image i is drawn with p_i = 1 / (C · n_{y_i}), with replacement, N draws per epoch (119 steps, as B0). Each
  class is expected N / C = 316.7 times. The sampler has its own generator seeded with `seed + 100003`.
  Expected share of class c seen in one epoch: 1 − (1 − p_i)^N.
- Inverse frequency (not square root or "effective number") was chosen because it is the specified, parameter-free
  strategy and makes both strategies target the same class prior, so they differ only in *how* that prior is imposed.
- Validation data, order, transform, loss (unweighted) and metrics are identical in all arms.
- Weighted loss keeps the baseline's shuffling generator, so B1 sees the same batches as B0 and B3 as C0 for the same
  seed (paired comparison apart from cuDNN non-determinism). Weighted sampling necessarily draws different batches.
- The weights and draws depend only on the training partition, so they are identical for both architectures.

## 3. Class distribution and weights (training partition)

| Class | Train n_c | Val | Train share | Weight w_c (B1, B3) | Draw probability per image p_i (B2, B4) | Expected draws per image | Expected share of images seen per epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Black-grass | 210 | 53 | 5.5 % | 1.5079 | 0.000397 | 1.51 | 77.9 % |
| Charlock | 312 | 78 | 8.2 % | 1.0150 | 0.000267 | 1.01 | 63.8 % |
| Cleavers | 229 | 58 | 6.0 % | 1.3828 | 0.000364 | 1.38 | 74.9 % |
| Common Chickweed | 489 | 122 | 12.9 % | 0.6476 | 0.000170 | 0.65 | 47.7 % |
| Common wheat | 177 | 44 | 4.7 % | 1.7891 | 0.000471 | 1.79 | 83.3 % |
| Fat Hen | 380 | 95 | 10.0 % | 0.8333 | 0.000219 | 0.83 | 56.5 % |
| Loose Silky-bent | 523 | 131 | 13.8 % | 0.6055 | 0.000159 | 0.61 | 45.4 % |
| Maize | 177 | 44 | 4.7 % | 1.7891 | 0.000471 | 1.79 | 83.3 % |
| Scentless Mayweed | 413 | 103 | 10.9 % | 0.7667 | 0.000202 | 0.77 | 53.6 % |
| Shepherds Purse | 185 | 46 | 4.9 % | 1.7117 | 0.000450 | 1.71 | 82.0 % |
| Small-flowered Cranesbill | 397 | 99 | 10.4 % | 0.7976 | 0.000210 | 0.80 | 55.0 % |
| Sugar beet | 308 | 77 | 8.1 % | 1.0281 | 0.000271 | 1.03 | 64.2 % |
| Total / mean | 3800 | 950 | 100 % | weighted mean 1.0000 | | 1.00 | 60.6 % |

Imbalance is moderate (largest/smallest 523 / 177 = 2.95). Black-grass is **not** the rarest class (210).

## 4. Selection criteria (approved 2026-11-28, before any full run)

File `configs/phase3/selection_criteria.yaml` (unchanged), applied mechanically by
`plant_seedlings.phase3.apply_selection`, **separately for each architecture against its own baseline**
(`criteria_for` replaces only the arm names: B0 with B1/B2, C0 with B3/B4). The comment in the file about proposing B3
refers to the superseded plan and has no effect. These are **practical selection criteria, not statistical significance
tests**.

- Primary metric: mean validation macro-F1 over seeds 0–2 (best checkpoint).
- A strategy **qualifies** only if all hold:
  1. mean macro-F1 improvement over the architecture's baseline of at least 0.25 percentage points;
  2. improvement (paired difference > 0) in at least **two of the three** seeds;
  3. mean accuracy not worse than the baseline by more than 0.5 percentage points;
  4. no degradation of the mean macro-F1 on the strict validation subset.
- Two qualifiers closer than 0.25 points: higher Black-grass F1, then weighted loss before weighted sampling.
- No qualifier: report "no improvement" and keep that architecture's baseline. Negative results are documented.
- No criterion compares the two architectures with each other; such comparisons are descriptive only.
- Always analysed, but not decisive: mean recall of the 7 minority classes (n_c < N / C) and Black-grass precision,
  recall and F1 (paired differences per seed); further accuracy, balanced accuracy, per-class metrics, confusion
  matrices, Black-grass ↔ Loose Silky-bent counts and training time.

Change on approval: criterion 2 was "all three seeds" in the first proposal.

## 5. Baselines (existing runs, recomputed with the Phase-3 tooling; validation, mean ± SD over seeds 0–2)

| Metric | B0 EfficientNet-B0 | C0 ConvNeXt-Tiny |
|---|---|---|
| Macro-F1 (%) | 97.92 ± 0.17 | 98.37 ± 0.05 |
| Accuracy (%) | 98.18 ± 0.16 | 98.46 ± 0.06 |
| Balanced accuracy (%) | 97.82 ± 0.13 | 98.30 ± 0.02 |
| Strict macro-F1 (%) | 97.77 ± 0.19 | 98.25 ± 0.05 |
| Minority-class recall, 7 classes (%) | 96.90 ± 0.32 | 97.88 ± 0.16 |
| Black-grass recall (%) | 88.05 ± 2.88 | 89.94 ± 1.09 |
| Black-grass precision (%) | 91.67 ± 3.81 | 95.38 ± 2.19 |
| Black-grass F1 (%) | 89.75 ± 1.31 | 92.56 ± 0.44 |
| Black-grass → Loose Silky-bent / reverse (images per run) | 5.3 / 4.3 | 4.3 / 2.3 |
| Training time per run (s) | 877 | 891 |

## 6. Limitations (to be reported with the results)

- The same 950 validation images select the checkpoint, selected the learning rate in Phase 2, and compare the arms:
  optimistic, no independent test performance. Three seeds: no claim of statistical significance.
- Four balanced arms are now compared with two baselines; without any multiplicity correction, the chance that at least
  one passes the criteria by seed noise is larger than with a single comparison.
- The learning rates were selected on the unbalanced loss and are not re-tuned; both lie at the edge of the grid.
- Both baselines are close to the ceiling (ConvNeXt-Tiny: 0.25 points are more than a fifth of its remaining
  macro-F1 error); differences of a few images are within seed noise (one Black-grass image = 1.9 points recall).
- Weighted sampling shows on average only about 61 % of the distinct training images per epoch (about 45 % of Loose
  Silky-bent) and repeats rare-class images; the 30-epoch budget is unchanged.
- The validation set keeps the natural class distribution, so shifting the training prior can trade precision for recall.
- The baselines were trained earlier; the notebooks stop before training if the library versions differ from theirs.
- cuDNN is not deterministic; B1 and B3 see the same batches as their baseline, B2 and B4 necessarily do not.
- Conclusions are limited to EfficientNet-B0 and ConvNeXt-Tiny.

## 7. Workflow and files

| Step | Command / file |
|---|---|
| Pre-flight on real data | `scripts/phase3_preflight.py --model <arch> --baseline-runs <dir>` |
| Training | `scripts/train.py --config configs/phase3/<arm>.yaml --set seed=<s>` |
| Run checks | `scripts/verify_phase2.py` per arm (reused; writes `strict_metrics.json`) |
| Comparison and selection | `scripts/phase3_report.py --model <arch> --baseline <dir> --runs <dir> --out <dir>` |
| Notebooks (generated by `scripts/build_phase3_notebook.py`) | `notebooks/phase3/kaggle_phase3_convnext_tiny_smoke.ipynb`, `…_efficientnet_b0_full.ipynb`, `…_convnext_tiny_full.ipynb` |
| Earlier notebooks, kept unchanged | `kaggle_phase3_smoke.ipynb`, `kaggle_phase3_smoke_r2.ipynb` (executed), `kaggle_phase3_full.ipynb` (superseded, never run) |
| Tests | `tests/test_phase3.py` |

Artifacts of every balanced run: `config.yaml`, `environment.json`, `split_manifest.json`, `history.csv` (epoch
runtimes), `best.pt`, `metrics.json` (training and inference time), `per_class_report.csv`, `confusion_matrix.{csv,png}`,
`val_predictions.csv`, `curves.png`, `balancing.json`, `train_class_counts.csv`, `strict_metrics.json`; per
architecture: `runs.csv` (per seed), `summary_by_arm.csv`, paired differences, summed confusion matrices,
`selection.json`, `run_status.json`. In the full notebooks a failed run is recorded and the others continue; the final
status line reports whether all checks passed.

## 8. Status (history)

- Local: 165 / 165 tests pass; smoke-notebook cells rehearsed on synthetic data (CPU, without mixed precision).
- Kaggle `leonhirschpeck/notebookfb0a8015fb` (private; smoke file `kaggle_phase3_smoke.ipynb`):
  - Version 1: queued for about 32 min, never executed, cancelled with approval (0 B output).
  - Version 2: ran, **failed after 214 s** in the pre-flight cell. No training run was started.

| Verified in Version 2 | Result |
|---|---|
| GPU | 2 × Tesla T4 |
| Split | fingerprint `d98495d8…5fd1`, 3,800 / 950, strict 896 |
| Libraries vs. B0 | identical (Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0, timm 1.0.30, numpy 2.1.3, sklearn 1.6.1, CUDA 13.0) |
| B0 runs (attached output) | 47 / 47 checks; seed macro-F1 0.979342 / 0.977464 / 0.980868 |
| Unit tests `tests/test_phase3.py` | 23 / 23 |
| Pre-flight | **28 / 29**: split, validation isolation, weights, sampler (max. draw deviation 1.42 %), B1 forward/backward and loss, B2 forward/backward pass |
| Failed check | "B2: loss = unweighted mean nll": 4.475586 (mixed precision) vs. 4.475446 (float32 reference), tolerance 1e-4 |

Full-log excerpt: `results/phase3_kaggle/smoke_version2_log_excerpt.md` (the complete log stays in the Kaggle version
history).

### 8.1 Root cause and correction (smoke revision 2, approved 2026-11-28)

- **Root cause.** The pre-flight compared the loss computed inside the mixed-precision step with a float32
  re-computation at a tolerance of 1e-4. Under autocast the per-sample log-probabilities are float16 (the reported
  4.475586 is a mean of 32 float16 values, k / 2^13), so a correct loss can deviate by more than that; an offline
  simulation exceeded 1e-4 in about two thirds of batches. B1 had passed by chance (4e-5). Defect of the check only:
  the training code is unaffected and B0 used the same loss path. The local rehearsal ran without mixed precision.
- **Correction** (`scripts/phase3_preflight.py`, function `check_loss`, identical for B1 and B2), three separate checks:
  1. the criterion carries exactly the specified weights (B1: N / (C · n_c), recomputed from the pinned training
     counts; B2: none);
  2. formula: the training criterion on float32 logits equals an independent reference
     Σ w (logsumexp(z) − z_y) / Σ w, tolerance 1e-5;
  3. the loss reported by the mixed-precision step lies within 0.002 of that reference. Justification: float16
     rounding moves a value below 8 by at most 2^-9 = 0.00195. For larger single losses the strict bound is 2^-8, but
     the errors cancel in the batch mean; the largest per-sample loss is printed with the check.
- **Not a mere relaxation.** Missing, misplaced, wrong or rescaled weights, label smoothing, sum reduction, the other
  arm's loss, NaN and offsets of ±0.0021 still fail (tests). Disabling any one of the three checks, or restoring 1e-4,
  makes tests fail.
- **Verification.** 177 / 177 tests (142 earlier + 35 Phase 3); `src/`, `configs/`, `splits/` and `scripts/train.py`
  byte-identical to the state before the correction.
- **Notebooks.** Executed file `kaggle_phase3_smoke.ipynb` kept unchanged (read-only). New:
  `kaggle_phase3_smoke_r2.ipynb`; regenerated: `kaggle_phase3_full.ipynb` (never executed). Overlay of r2 differs from
  the executed one in `phase3_preflight.py`, `test_phase3.py` and, from the earlier approval of the criteria,
  `selection_criteria.yaml` and the report section in `phase3.py`; r2 and the full notebook carry identical overlays.

### 8.2 Smoke revision 2 on Kaggle (Version 3, 2026-11-28): passed

Run time 354 s on Tesla T4, no training beyond one epoch per arm. Excerpt:
`results/phase3_kaggle/smoke_version3_log_excerpt.md`.

| Check | Result |
|---|---|
| Dataset, split | pinned fingerprint, 3,800 / 950, strict 896 |
| Libraries vs. B0 | identical |
| B0 runs | 47 / 47 |
| Unit tests (Phase 3) | 35 / 35 |
| Pre-flight | 33 / 33; mixed-precision deviation 1.5e-4 (B1), 1.6e-4 (B2), both above the former 1e-4 and far below 0.002; largest per-sample loss 9.8 / 8.0 |
| B1, B2 one-epoch runs | finite losses and metrics; 19 / 19 run checks each |
| Sampling in the run | B1 draws exactly the training counts; B2 289–336 per class (expected 316.7), 3,800 in total |
| Comparison conditions vs. B0 | 16 / 16 |
| Checkpoint reload | identical predictions, both arms |
| Estimate | 6 runs: 1.56 h expected, 3.15 h upper bound; B3 0.83 h |

The one-epoch metrics are not results and were not used to change anything; the selection rule was not applied.

**Recommendation: GO** for the full B1 / B2 runs with `kaggle_phase3_full.ipynb` (same set-up cells and code overlay
as the tested revision 2; its training cell has not run on Kaggle). **Full training awaits approval.**

### 8.3 Extension to the final matrix: local verification (2026-11-28)

- 186 / 186 tests pass (142 earlier + 44 Phase 3).
- Byte-identical to the state before the extension (27 files): balancing implementation, data loaders, training code,
  models, `base.yaml`, Phase-2 configs, B1/B2 configs, selection criteria, strict subset, split files, `train.py`,
  `verify_phase2.py`, `phase2.py`. Changed: `phase3.py` (per-architecture evaluation), `phase3_preflight.py`
  (`--model`, config check against the baseline runs), `phase3_report.py`, notebook builder, tests.
- All three new notebooks carry the identical code overlay and were rehearsed cell by cell on synthetic data (CPU);
  only the two statistical sampler checks fail there (too few images). The rehearsal exposed a report bug (the
  selection line named a metric instead of the model), fixed and covered by a test.
- The full notebooks stop before training if library versions differ from the baseline runs; a failed run no longer
  stops the others.

### 8.4 ConvNeXt-Tiny smoke on Kaggle (Version 4, 2026-11-28): one check failed

Excerpt: `results/phase3_kaggle/smoke_version4_convnext_log_excerpt.md`. Passed: GPU, pinned split, library versions
identical to C0, C0 runs (47 / 47), tests (44 / 44), pre-flight (41 / 41, incl. the six config comparisons with the C0
runs), B3 and B4 one-epoch runs, run verification (19 / 19 each), all artifacts present, condition checks (18 / 18),
checkpoint reload of B3 (950 / 950 identical).

**Failed:** reload of B4, 1 of 950 predictions differs from `val_predictions.csv`.

- Established: 949 / 950 (and 950 / 950 for B3) agree, so the stored weights are loaded; the saved predictions come
  from the same in-process final evaluation as the metrics (verification passed). The reload runs in the notebook
  process **without** `set_seed`, i.e. with `cudnn.benchmark = False`, while training and its final evaluation use
  `benchmark = True`, under mixed precision.
- **Not established:** which image differs and by how much (the cell does not print it). A near-tie flipped by
  numerical differences is the likely explanation but is not proven.
- Relevance: the full-training notebooks contain no reload cell; reported metrics come from the in-process evaluation,
  as for the Phase-2 baselines. Re-evaluating a checkpoint in another process may differ by about one image
  (about 0.1 points), to be kept in mind next to the 0.25-point criterion.
- Kaggle keeps the outputs of a failed version.
- Estimate from the log (the estimate cell did not run): 6 ConvNeXt-Tiny runs 1.7 h expected, 2.6 h upper bound.

**Status: NO-GO** until the discrepancy is resolved; no verification code was changed.

### 8.5 Checkpoint verification: investigation and correction (approved 2026-11-28)

**Findings on the old check (Version 4).** It compared only predicted labels and printed neither the image nor any
probability or logit, and it did not reproduce the evaluation conditions: the notebook process never called
`set_seed`, so it reloaded with `cudnn.benchmark = False` while training and its final evaluation ran with `True`
(precision, batch size, transform and sample order were the same). It also never compared the model's tensors. That
the flag caused the single differing prediction is **not proven**; the image cannot be identified from the V4 log.
Bound on its effect: one of 950 images, i.e. 0.105 points of accuracy.

**New check** (`src/plant_seedlings/reload_check.py`; smoke tests only, the training implementation is unchanged):

| # | Requirement for a pass | Tolerance |
|---|---|---|
| 1 | every parameter and buffer identical: memory at save time = `best.pt` = model after the reload inside `fit()` = model loaded in a fresh process; file SHA-256 unchanged | bitwise |
| 2 | recorded original logits reproduce `val_predictions.csv` and the accuracy in `metrics.json` | exact (probabilities 1e-5) |
| 3 | identical evaluation conditions: cuDNN flags, TF32, AMP / float16, batch size, workers, transform, sample order, evaluation mode, GPU, library | equal |
| 4 | all original and reloaded logits agree | 0.05 |
| 5 | every differing prediction is a near-tie: logit gap ≤ 0.1 and top-two probability margin < 0.01 in both evaluations | – |
| 6 | safeguard: at most 2 differing predictions | – |

- 0.05 is about six float16 steps for logits between 8 and 16. It is fixed before the GPU run; the observed largest
  difference is reported. Checks 5 and 6 are additional: they cannot make a run pass if 1–4 fail.
- Recorded per arm: original and reloaded logits and probabilities (`logits_and_probabilities.npz`), per-image table
  (`evaluations.csv`), every differing image with true label, both predictions, margins and logit gaps, and the change in
  accuracy, macro-F1, balanced accuracy, strict accuracy and strict macro-F1 (`reload_check.json`). Reported only: a
  repeated evaluation in the same process and one with `cudnn.benchmark = False`.
- Recording: `scripts/phase3_smoke_train.py` calls the same `fit()` as `train.py` and observes the save, reload and
  final evaluation (a read-only forward hook). A test confirms identical history, predictions and weights with and
  without it.
- Tests (`tests/test_reload_check.py`, 21): a one-ulp change in a weight or buffer, another run's checkpoint, a changed
  file, changed records or conditions, logit differences above 0.05 with or without a flip, flips with a larger margin,
  three near-ties and NaN all fail. Removing any single rule, or raising the tolerance, makes tests fail (11 / 11
  mutations detected).

**Local verification:** 207 / 207 tests; 86 files byte-identical to the state before this correction (training code,
`phase3.py`, pre-flight and report scripts, configs, split, earlier tests). New notebook
`kaggle_phase3_convnext_tiny_smoke_r2.ipynb` (rehearsed on synthetic data), which also runs the extended pre-flight for
EfficientNet-B0. The full notebooks were regenerated; they differ from the previous ones only in the code overlay and
the list of test files. The executed ConvNeXt smoke file is kept read-only.

### 8.6 Revised smoke on Kaggle (Version 6, 2026-11-28): passed

Version 5 was queued for more than an hour without executing and was cancelled with approval; Version 6 (same file)
ran in 443 s. Excerpt: `results/phase3_kaggle/smoke_version6_convnext_log_excerpt.md`.

| Check | Result |
|---|---|
| Split, libraries vs. baseline | pinned fingerprint; identical |
| Tests (Phase 3 + reload check) | 65 / 65 |
| Pre-flight ConvNeXt-Tiny / EfficientNet-B0 | 41 / 41 and 41 / 41, each incl. six config comparisons with the baseline runs |
| B3, B4 one-epoch runs | run checks 19 / 19 each, all artifacts, condition checks 18 / 18 |
| Reload check B3 / B4 | 13 / 13 each: 182 tensors bitwise identical at all four points, identical conditions |
| Largest logit difference | B3 0; B4 0.000977 (tolerance 0.05), mean 4.8e-6 |
| Differing predictions; metric change | 0 / 950 in both arms; accuracy, macro-F1, strict metrics unchanged |

**Reading of the Version 4 flip.** In Version 6 the evaluation of B4 differed between processes by at most one float16
step (2^-10) although all recorded conditions were identical, and switching `cudnn.benchmark` off changed neither that
bound nor any prediction. So small process-to-process differences exist independently of that flag, and **the earlier
assumption that the flag caused the Version 4 flip is not supported**. A flip needs two classes within about 0.002
logits of each other; this is consistent with Version 4 but cannot be proven, because that run (a separate training) did
not record the image or logits.

**Consequence for the full runs.** Reported metrics are those of the in-process final evaluation, as for the Phase-2
baselines. Re-evaluating a checkpoint can differ in the last float16 digit and, for a near-exact tie, by an image.

**Status: GO** (technical) for the full training; the training and reporting cells of the full notebooks have run only
locally. **Full training awaits approval.**

Prepared for the EfficientNet-B0 full run: private Kaggle draft `leonhirschpeck/notebookd88e9f6b27` (three inputs,
GPU T4 x2, Internet on; 22 min of the 30 h weekly quota used so far). Import of
`kaggle_phase3_efficientnet_b0_full.ipynb` and the start are pending approval. A new draft may receive a newer
container image; the notebook then stops before any training.

## 9. Results – EfficientNet-B0 (validation; 2026-11-28)

Kaggle `notebookd88e9f6b27` v1, 102.8 min, 6 / 6 runs finished, run verification 47 / 47 per arm, condition checks
54 / 54, libraries identical to B0. Pinned split v2d; mean ± SD over seeds 0–2. Recomputed locally from the per-run
values (`results/phase3_kaggle/efficientnet_b0_full_runs.csv`): same summary and selection; the B0 rows equal the local
backup. The validation set also selected the checkpoints: **no test-set result, no significance claim**.

| Metric (%) | B0 (none) | B1 (weighted loss) | B2 (weighted sampler) | B1 − B0 (seeds up) | B2 − B0 (seeds up) |
|---|---|---|---|---|---|
| Macro-F1 (primary) | 97.92 ± 0.17 | 98.05 ± 0.17 | 97.83 ± 0.41 | +0.13 (2/3) | −0.09 (1/3) |
| Accuracy | 98.18 ± 0.16 | 98.21 ± 0.18 | 98.04 ± 0.32 | +0.04 (2/3) | −0.14 (1/3) |
| Balanced accuracy | 97.82 ± 0.13 | 98.10 ± 0.17 | 97.61 ± 0.54 | +0.27 (2/3) | −0.21 (1/3) |
| Strict macro-F1 | 97.77 ± 0.19 | 97.91 ± 0.19 | 97.68 ± 0.44 | +0.14 (2/3) | −0.09 (1/3) |
| Strict accuracy | 98.07 ± 0.17 | 98.10 ± 0.19 | 97.92 ± 0.34 | +0.04 (2/3) | −0.15 (1/3) |
| Minority-class recall | 96.90 ± 0.32 | 97.71 ± 0.25 | 96.67 ± 0.94 | +0.81 (3/3) | −0.23 (1/3) |
| Black-grass recall | 88.05 ± 2.88 | 91.82 ± 1.09 | 89.31 ± 5.45 | +3.77 (2/3) | +1.26 (2/3) |
| Black-grass precision | 91.67 ± 3.81 | 89.67 ± 3.30 | 91.57 ± 1.53 | −2.00 (1/3) | −0.11 (1/3) |
| Black-grass F1 | 89.75 ± 1.31 | 90.70 ± 1.40 | 90.39 ± 3.57 | +0.95 (2/3) | +0.64 (2/3) |
| Black-grass → Loose Silky-bent / reverse (images per run) | 5.3 / 4.3 | 3.7 / 5.7 | 5.3 / 3.3 | | |
| Best epoch | 29.7 | 27.3 | 20.3 | | |
| Training time per run (s) | 877 | 1016 | 933 | | |

**Selection (pre-defined rule):** neither strategy qualifies; **keep B0** for EfficientNet-B0. B1 fails the mean-gain
criterion (+0.13 < 0.25 points); B2 fails mean gain, seed count and the strict-subset guard.

**Interpretation (descriptive).** Weighted loss raised minority-class recall in all three seeds and shifted the
Black-grass / Loose Silky-bent errors towards Black-grass (higher recall, lower precision); overall scores changed by
about one image per run (correct images B0 933 / 931 / 934, B1 934 / 934 / 931). Weighted sampling gave no gain and a
larger spread; its seed 1 stopped early (18 epochs, best 11). Differences of this size are within seed-to-seed
variation. Training times are not strictly comparable: B0 ran in an earlier Kaggle session.

Runs and checkpoints are preserved in the notebook version on Kaggle (no local copy yet).

The ConvNeXt-Tiny full run followed after approval (section 10).

## 10. Results – ConvNeXt-Tiny (validation; run 2026-11-28/29)

Kaggle `notebook65ee84282e` v1, 85.3 min, 6 / 6 runs finished, run verification 47 / 47 per arm, condition checks
54 / 54, libraries identical to C0, no failed run, no missing artifact. Pinned split v2d; mean ± SD over seeds 0–2.
Recomputed locally from `results/phase3_kaggle/convnext_tiny_full_runs.csv`: same selection; the recomputed per-seed
differences equal those printed on Kaggle; the C0 rows equal the local backup. **Validation only: no test-set result,
no significance claim.**

| Metric (%) | C0 (none) | B3 (weighted loss) | B4 (weighted sampler) | B3 − C0 (seeds up) | B4 − C0 (seeds up) |
|---|---|---|---|---|---|
| Macro-F1 (primary) | 98.37 ± 0.05 | 98.09 ± 0.18 | 98.23 ± 0.33 | −0.28 (0/3) | −0.13 (1/3) |
| Accuracy | 98.46 ± 0.06 | 98.28 ± 0.22 | 98.32 ± 0.28 | −0.18 (1/3) | −0.14 (1/3) |
| Balanced accuracy | 98.30 ± 0.02 | 98.09 ± 0.14 | 98.16 ± 0.25 | −0.20 (0/3) | −0.14 (1/3) |
| Strict macro-F1 | 98.25 ± 0.05 | 97.95 ± 0.20 | 98.10 ± 0.37 | −0.30 (0/3) | −0.15 (1/3) |
| Strict accuracy | 98.36 ± 0.06 | 98.18 ± 0.23 | 98.21 ± 0.30 | −0.19 (1/3) | −0.15 (1/3) |
| Minority-class recall | 97.88 ± 0.16 | 97.58 ± 0.17 | 97.69 ± 0.46 | −0.30 (0/3) | −0.19 (1/3) |
| Black-grass recall | 89.94 ± 1.09 | 89.31 ± 1.09 | 89.31 ± 3.93 | −0.63 (0/3) | −0.63 (2/3) |
| Black-grass precision | 95.38 ± 2.19 | 92.85 ± 2.87 | 93.55 ± 4.56 | −2.54 (1/3) | −1.84 (1/3) |
| Black-grass F1 | 92.56 ± 0.44 | 91.04 ± 1.92 | 91.32 ± 3.32 | −1.52 (1/3) | −1.24 (1/3) |
| Black-grass → Loose Silky-bent / reverse (images per run) | 4.3 / 2.3 | 4.3 / 3.7 | 5.3 / 3.3 | | |
| Best epoch | 24.3 | 22.0 | 13.7 | | |
| Training time per run (s) | 891 | 903 | 711 | | |

Correct images of 950 (seeds 0 / 1 / 2): C0 935 / 936 / 935, B3 936 / 932 / 933, B4 933 / 932 / 937.

**Selection (pre-defined rule):** neither strategy qualifies; **keep C0** for ConvNeXt-Tiny. Both fail mean gain, seed
count and the strict-subset guard; both pass the accuracy guard.

## 11. Phase 3 outcome (both architectures)

| Arm | Architecture | Strategy | Macro-F1 (%) | Δ to own baseline (points) | Seeds up | Minority recall Δ | Black-grass F1 Δ | Qualifies |
|---|---|---|---|---|---|---|---|---|
| B1 | EfficientNet-B0 | weighted loss | 98.05 ± 0.17 | +0.13 | 2/3 | +0.81 | +0.95 | no |
| B2 | EfficientNet-B0 | weighted sampler | 97.83 ± 0.41 | −0.09 | 1/3 | −0.23 | +0.64 | no |
| B3 | ConvNeXt-Tiny | weighted loss | 98.09 ± 0.18 | −0.28 | 0/3 | −0.30 | −1.52 | no |
| B4 | ConvNeXt-Tiny | weighted sampler | 98.23 ± 0.33 | −0.13 | 1/3 | −0.19 | −1.24 | no |

Baselines: B0 97.92 ± 0.17, C0 98.37 ± 0.05.

**Answer to the research question (descriptive, this setup only).** Neither inverse-frequency weighted cross-entropy nor
inverse-frequency weighted sampling met the pre-defined criteria on either architecture, so both unbalanced baselines
are kept. Only B1 raised mean minority-class recall (all three seeds, +0.81 points), but its macro-F1 gain stayed below
the threshold. On ConvNeXt-Tiny both strategies lowered the mean of every score in section 10. On both architectures
weighted sampling gave a larger macro-F1 spread and an earlier best epoch than weighted loss. C0 has the highest mean
macro-F1 of the six arms; the comparison across architectures is descriptive and not part of the selection rule.

**Possible reasons (hypotheses, not tested).** The imbalance is moderate (training counts 177 to 523); the smallest
classes (Common wheat, Maize, Shepherds Purse) already reach at least 97.7 % recall in both baselines; the main error,
Black-grass versus Loose Silky-bent, may stem from visual similarity more than from class frequency.

**Scope.** One strength of each strategy (inverse frequency), no combination of both, three seeds, one reused
validation set (also used for checkpoint selection), Black-grass has 53 validation images (1 image = 1.9 points of
recall). Training times come from different Kaggle sessions for baselines and new arms. Runs and checkpoints are
preserved in the two Kaggle notebook versions (no local copy yet).

