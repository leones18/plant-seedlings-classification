# Phase 4, part 1: MixUp and CutMix (experiment plan)

**Status: prepared and tested locally; no Kaggle run has been started. Waiting for the project owner's approval.**

Phase 4 studies augmentation and regularisation. This first part covers **only MixUp and CutMix**. Label smoothing,
dropout, weight-decay changes and Phase 5 are not started. Validation results only; no test-set result, no leaderboard
submission.

## 1. Question and design principles

*Does batch-level MixUp or CutMix improve validation macro-F1 of the unbalanced baselines of EfficientNet-B0 and
ConvNeXt-Tiny, and what does it do to the minority classes and to the Black-grass / Loose Silky-bent confusion?*

One change at a time: every new run equals the baseline run of the same architecture and seed in every setting except
the `mixing` section. MixUp and CutMix are never combined with each other, with class balancing, with label smoothing, or
with changes of dropout or weight decay. Hyper-parameters, the selection rule and the statistical analysis are fixed in
this document and in `configs/phase4/` **before any run exists**; nothing is tuned on results.

## 2. Experiment matrix (60 runs in the comparison, 40 of them new)

| Arm | Architecture | Treatment | Learning rate | Seeds | Runs | Source |
|---|---|---|---|---|---:|---|
| B0 | EfficientNet-B0 | none (baseline) | 1e-3 | 0-9 | 10 | existing, verified (Phase 2 and Phase-3 extension) |
| A1 | EfficientNet-B0 | MixUp | 1e-3 | 0-9 | 10 | **new** |
| A2 | EfficientNet-B0 | CutMix | 1e-3 | 0-9 | 10 | **new** |
| C0 | ConvNeXt-Tiny | none (baseline) | 1e-4 | 0-9 | 10 | existing, verified |
| A3 | ConvNeXt-Tiny | MixUp | 1e-4 | 0-9 | 10 | **new** |
| A4 | ConvNeXt-Tiny | CutMix | 1e-4 | 0-9 | 10 | **new** |

The 20 baseline runs are **not retrained** (their checkpoints, predictions and hashes are in `results/kaggle_backup*/`,
verified in the Phase-3 extension, 1681 of 1681 checks). Preserved unchanged: pinned grouped split v2d (fingerprint
`d98495d8...fbc5fd1`; 3800 / 950 images, strict subset 896), pretrained weights (recorded commits and SHA-256), learning
rates, AdamW with weight decay 1e-4, cosine schedule over 30 epochs, batch size 32, 224 x 224 input, automatic mixed
precision, the baseline augmentation (random resized crop 0.6-1.0, flips, rotation up to 180 degrees, colour jitter 0.1),
early stopping on validation macro-F1 with patience 7, and evaluation of the best checkpoint on the unmixed validation set.

## 3. Method

For a mini-batch of images `x` with labels `y` and a random partner order `pi` (a random permutation of the batch, as in
both papers' reference implementations; **one decision, one lambda and one partner order per batch**):

- **MixUp** (Zhang et al., 2018): `lambda ~ Beta(a, a)`, `x~ = lambda x + (1 - lambda) x[pi]`: a convex combination of the pixel values of two images (no pixel is replaced); `lambda` is the mixing coefficient.
- **CutMix** (Yun et al., 2019): `lambda ~ Beta(a, a)`; a box with side `sqrt(1 - lambda)` times the image side and a
  uniformly drawn centre, clipped to the image, is replaced by the same box of `x[pi]`; `lambda` is then **set to the exact
  fraction of the pixels that stayed** (`1 - box area / image area`), because clipping makes the box smaller than drawn. For CutMix
  `lambda` is therefore the mixing coefficient of the target and, at the same time, the fraction of pixels of the original image that
  is kept; the fraction of pixels replaced is `1 - lambda`.
- **Loss:** soft-target cross-entropy with `t = lambda onehot(y) + (1 - lambda) onehot(y[pi])`, i.e.
  `-sum_k t_k log softmax(z)_k`, computed in float32 also under automatic mixed precision. It equals
  `lambda CE(z, y) + (1 - lambda) CE(z, y[pi])` (tested to 1e-6 and against torch's own soft-target loss).
- **Application probability** `p`: with probability `1 - p` a batch is not mixed and trained with the unchanged baseline
  criterion on hard labels.
- **Randomness:** all mixing decisions come from one numpy generator seeded `seed + 200017`, independent of the global
  generators, the data loader, the augmentation and the weight initialisation. A mixing run therefore sees the same images,
  augmentations and initial weights as the baseline run of the same seed (this is why the paired comparison is tight), and a
  mixer that never mixes (`p = 0`) reproduces the baseline step bit for bit (tested).
- **Training metrics:** the training loss of a mixed batch is the soft-target loss and its training accuracy is
  `lambda [pred = y] + (1 - lambda) [pred = y[pi]]`. Both are **not comparable** with the baseline's training curves.
  Early stopping, checkpoint selection and every reported metric use the unmixed validation set exactly as before; validation
  loss stays the unweighted cross-entropy. Nothing about validation or inference changes.
- **Records:** every mixing run additionally writes `mixing.json` and `train_mixing.csv` (per epoch: batches, mixed batches,
  mean mixing coefficient lambda, mean of min(lambda, 1 - lambda)). `history.csv` keeps the baseline format.

## 4. Hyper-parameters (fixed before any run)

| Arm | Method | alpha | Probability `p` | Strength of the mixing (different quantities, not comparable) |
|---|---|---:|---:|---|
| A1, A3 | MixUp | 0.2 | 1.0 | smaller interpolation weight min(lambda, 1 - lambda): mean 0.10, below 0.1 in 67 % of the batches |
| A2, A4 | CutMix | 1.0 | 0.5 | fraction of the pixels that a mixed batch replaces by a patch: mean 0.32 (0.16 averaged over all batches) |

**Evidence from the original papers** (read in the extracted PDF texts of arXiv 1710.09412 and 1905.04899):

- MixUp, ImageNet: alpha in [0.1, 0.4] improves over ERM, large alpha causes underfitting, higher-capacity models and longer
  training benefit most (Section 3.1; Table 1 uses alpha 0.2 and 0.4); the training pseudo-code applies MixUp to every batch,
  after a random shuffle of the same mini-batch (Section 2). CIFAR experiments use alpha 1 (Section 3.2).
- CutMix: alpha = 1 in all experiments, so lambda is uniform on (0, 1) (Section 3.1); in the ablation on CIFAR-100 alpha = 1.0
  was best of {0.1, ..., 4.0} (Section 4.1.3); lambda is corrected to the exact area ratio after clipping (Algorithm A1); the
  paper notes that Cutout, MixUp and CutMix need more training epochs until convergence (Section 4.1.2).
- *Not verified here:* the CutMix paper's pseudo-code applies CutMix in every iteration; the authors' released code has an
  application probability that I recall as 0.5 for ImageNet. The extracted text does not state it, so p = 0.5 is presented as
  a **design choice**, not as a citation.

**Choices.** MixUp alpha = 0.2 with p = 1 is the ImageNet setting of the paper: a mild interpolation (MixUp replaces no pixel: every pixel of a
mixed image is the interpolation `lambda x + (1 - lambda) x[pi]`; the weight of the less weighted image averages 0.10 and is below
0.1 in 67 % of the batches), the safest end of the recommended range for a model
fine-tuned from ImageNet weights on only 3,800 images. CutMix alpha = 1 follows the paper. p = 0.5 is used because the epoch
budget is fixed at 30 (the papers report that these methods need longer training and warn about underfitting), because it keeps
half of the batches identical to the baseline, and because it keeps the overall intensity of the two methods in a similar
range (CutMix replaces on average 0.16 of the pixels over all batches; MixUp changes every pixel by a weight of 0.10 on average, a different
quantity that is not directly comparable). **No sweep** is run. Stronger settings (MixUp alpha 0.4, CutMix p = 1)
are possible follow-ups if, and only if, this study is inconclusive for a documented reason; they are not part of this plan.
Simulation of the effective strength: `results/phase4/preparation/mixing_strength_simulation.json`.

## 5. Selection rule and analysis (fixed before any run)

`configs/phase4/selection_criteria.yaml` (SHA-256 recorded in `selection_criteria.sha256`, checked by a start gate of every
notebook) is the Phase-3 ten-seed rule **without any change of a threshold**, applied to each architecture separately:
the paired mean gain in validation macro-F1 against the unbalanced baseline of the same seed must be at least **+0.25 points**,
positive in at least **7 of 10 seeds**, the mean accuracy may not fall by more than **0.5 points**, and the mean strict-subset
macro-F1 may not fall. If both methods of an architecture qualify and their means differ by less than 0.25 points, the higher
Black-grass F1 decides, then MixUp. Reasons for keeping the thresholds: comparability with the balancing study, and ten paired
seeds per comparison exist from the start (the three-seed rule is not used).

*Additions, fixed now, not part of the rule* (the Phase-3 extension showed that one weak baseline run decided the sign of two
small mean differences): the **median** paired difference and the **leave-one-seed-out range** of the mean are always reported;
a method that qualifies is labelled **fragile** if its mean gain falls below 0.25 points when any one seed is left out.

*Always computed* (descriptive): per run accuracy, macro-F1, balanced accuracy, strict-subset accuracy / macro-F1 / balanced
accuracy, minority-class recall, Black-grass precision / recall / F1 and the two confusion counts, per-class precision / recall /
F1, best epoch, epochs, training time; mean, sample SD, median, minimum, maximum; paired differences per seed in percentage
points; t-based 95 % intervals (n - 1 = 9) with numbers of seeds higher / equal / lower; image-level analysis (images fixed and
broken per method and seed, persistent errors); the mixing statistics of every run. The analysis code is
`plant_seedlings.phase4.analyse` (tested on synthetic cases and against the verified Phase-3 numbers).

*Evaluation limitations* (stated again in every report): all numbers are validation results on one fixed split of 950 images,
which already selected the learning rates (Phase 2), the checkpoints (early stopping) and, in Phase 3, the balancing decision;
absolute values are therefore optimistic and the 95 % intervals describe **training variability on this validation split only**,
not new images. They are not adjusted for the four method-baseline comparisons and no hypothesis test or significance claim is
made; the decision is that of the practical rule. The baselines come from earlier Kaggle sessions (seeds 0-2: Phase 2; seeds
3-9: the Phase-3 extension) than the new runs, with identical library versions (a start gate checks them and re-evaluates three
original baseline checkpoints); GPU non-determinism remains.

## 6. Implementation summary (smallest possible change; verified Phase-3 components reused)

| Change | Files |
|---|---|
| New: batch mixer, soft-target loss, configuration validation | `src/plant_seedlings/training/mixing.py` |
| Optional hook (`mixer=None` keeps the baseline step) | `training/engine.py` (`train_one_epoch`), `training/trainer.py` (`fit`: builds the mixer, writes `mixing.json`, `train_mixing.csv`) |
| Plan, gates, run checks, analysis (reuses `extension.py` and `phase3.py`) | `src/plant_seedlings/phase4.py`; two optional hooks `plan=` and `problems_fn=` in `extension.execute` |
| Configurations (inherit the Phase-2 baseline configs) | `configs/phase4/a1..a4_*.yaml`, `selection_criteria.yaml` + `.sha256` |
| Notebook runner and pre-flight on the real data | `scripts/phase4_run.py`, `scripts/phase4_preflight.py`, `scripts/build_phase4_notebook.py` |
| Notebooks | `notebooks/phase4/kaggle_phase4_efficientnet_b0_mixup_cutmix.ipynb`, `..._convnext_tiny_...` |
| Tests | `tests/test_mixing.py`, `tests/test_phase4.py`, `tests/test_phase4_notebooks.py`; one assertion of `tests/test_phase3_ext_notebooks.py` now accepts the archived pre-change code |

Training is still done by the **unchanged** `scripts/train.py`, one subprocess per run, with the overrides of all earlier
notebooks. The code as it was before this change is archived in `results/phase4/preparation/code_before_phase4/`. Because
three files embedded in the executed Phase-3 notebooks (`engine.py`, `trainer.py`, `extension.py`) now differ from the
repository, the *old* check "embedded code = repository files" of `scripts/verify_phase3_ext_results.py` would flag exactly
these three files if it were run again; it passed when it was run and its result is stored. The new equivalence test (section 8)
shows that the baseline behaviour is bit-identical.

## 7. Kaggle execution plan (not started)

Two **private** notebooks, one per architecture, 20 runs each (MixUp and CutMix, seeds 0-9, interleaved by seed so that an
interrupted session leaves complete pairs); generated by `scripts/build_phase4_notebook.py`:

- `notebooks/phase4/kaggle_phase4_efficientnet_b0_mixup_cutmix.ipynb` (A1, A2)
- `notebooks/phase4/kaggle_phase4_convnext_tiny_mixup_cutmix.ipynb` (A3, A4)

Same mechanism as the Phase-3 extension: code overlay on dataset `plant-seedlings-code` v4 with SHA-256 checks; inputs
competition `plant-seedlings-classification`, the code dataset, and the output of notebook `notebook428cc7fd3f` (original
baselines, only read); GPU T4 x2 (one GPU per run), internet on, the pinned Docker image of the earlier Phase-3 sessions;
then (1) unit tests, (2) **start gates**: criteria hash, T4, library versions equal to the baselines, configuration of every
run equal to the baseline reference except seed, name and the mixing section, pretrained-weight commit and SHA-256,
re-evaluation of the three original baseline checkpoints, followed by the new **pre-flight** on the real data (data pipeline and
validation identical to the baseline, MixUp / CutMix against an independent re-implementation on real batches, the soft-target
loss against a float32 reference under float16 autocast, finite gradients), (3) the 20 runs with immediate SHA-256 markers,
failure isolation, resume from attached earlier output and a time budget of 11 h, (4) verification of every run including the
mixing records, (5) archive and final line `RUN STATUS: ALL 20 RUNS COMPLETE AND VERIFIED`.

**Order:** the two sessions are started **one after the other**, not at the same time, because the earlier two GPU sessions
(Phase-3 extension) did not run concurrently either (the second stayed queued until the first had finished).

**Limits** (checked in the browser on 2026-12-06 and with the CLI): 12 h execution time per notebook session, 20 GB of saved
output; weekly GPU quota 30 h, **30.00 h free** (nothing used since the reset; next reset 2026-12-12 00:00 UTC). Output per
notebook: about 0.4 GB (EfficientNet-B0) and 2.4 GB (ConvNeXt-Tiny), about 360 files each (the earlier sessions saved
355 files; a practical limit of about 500 files is rumoured, not documented).

| | Expected | Conservative (every run uses all 30 epochs at the slowest measured speed) |
|---|---:|---:|
| EfficientNet-B0, 20 runs | 15.3 min per run, **5.3 h** per session | 16.3 min per run, **5.7 h** |
| ConvNeXt-Tiny, 20 runs | 16.0 min per run, **5.6 h** per session | 20.3 min per run, **7.0 h** |
| Both sessions, one after the other | **10.9 h** | **12.7 h** |
| GPU quota remaining afterwards (of 30 h) | about 19 h | about 17 h |

Basis (`results/phase4/preparation/runtime_estimate.json`): the 42 runs of the Phase-3 extension on the same hardware (mean
seconds per epoch 30.0 / 36.9, wall time per run 14.3 / 14.9 min, sessions of 5.09 h and 5.30 h), plus 3 % per step for the
mixing (measured on the CPU, none expected on the GPU), one more epoch on average because regularisation may delay early
stopping, and 0.25 h for tests, gates and verification. Each session stays far below 12 h; the time budget of 11 h stops new
runs before the platform limit.

## 8. Verification before any Kaggle run (all local, CPU, synthetic data; results in `results/phase4/preparation/`)

| Check | Result |
|---|---|
| Complete local test suite | **368 passed** (253 earlier + 115 new: soft targets and loss against torch and the two-term form, gradient, float16 / bfloat16 logits, CutMix box geometry and exact pixel share, MixUp / CutMix against re-derived formulas, probability and Beta distribution, seed reproducibility and independence from the global generators, edge cases of batch size 1-5 and non-square images, bit-identical step for a mixer that never mixes, loss and accuracy of an epoch against a replica of the mixer stream, configuration validation, plan, gates, run checks, resumable execution, decision rule including ties, thresholds, guards, fragility and missing seeds, notebooks, pre-flight script for both architectures) |
| Mutation tests | **28 of 28 mutants detected** (wrong Beta parameters, swapped / unnormalised weights, missing area correction, box without square root / clipping / with swapped sides, wrong paste source, inverted decision, unpermuted partner labels, lambda used twice, loss not in float32, accuracy ignoring lambda, in-place modification, global generator, mixing with balancing, probability 0, no epoch reset, engine ignoring the mixed loss, trainer without mixer or method record, changed alpha, ignored run checks, ignored plan / problems hooks, a lowered threshold). The first run left one mutant alive (an engine that ignores the mixed loss); a test was added and all 28 are detected. `mutation_test.json` |
| **Baseline compatibility** | Code archived before the change versus today's code, EfficientNet-B0 and ConvNeXt-Tiny, seeds 0 and 3, with the `mixing` section absent **and** with `mixing.method=none`: history, predictions and **all weights bit-identical in 8 of 8 cases** (360 and 182 tensors), same output files; negative controls: another seed and MixUp switched on both change the weights (4 of 4). `train.py` is byte-identical. `baseline_equivalence.json` |
| Synthetic training smoke tests | Four runs, A1-A4, with the unchanged `scripts/train.py` (4 epochs, 4 workers): all run checks PASS, `history.csv` has the baseline columns, finite losses, MixUp mixed 28 of 28 batches, CutMix 16 of 28 (probability 0.5). `smoke_runs.json` |
| Notebook rehearsal | Both final notebooks executed cell by cell locally in two passes (pass 1: 5 runs complete, 1 injected failure; pass 2 resumes the 5 and trains the other 15): 20 of 20 runs complete and verified, output of pass 1 untouched, 343 output files. `rehearsal_*.json`. Expected failures of the report-only gates in the rehearsal: GPU is not a T4, the rehearsal trains without pretrained weights, and its data overrides differ from the reference configuration; the real configuration gate passes without overrides (tested). |
| Earlier results | All 3,088 files that existed before Phase 4 (results, backups, reports, figures) are unchanged by SHA-256, except the four code files that had to change: `training/engine.py`, `training/trainer.py`, `extension.py` and one assertion in `tests/test_phase3_ext_notebooks.py`. The three backup manifests (621, 936 and 723 files) were re-hashed: 0 differences. `artifact_check_before_phase4.json` |
| Not yet verified | the GPU run itself: float16 autocast, the pre-flight on the real images, the pretrained-weight gates and the baseline re-evaluation on Kaggle. Their failure stops the notebook before the first run. |

## 9. Risks and limitations

1. **Underfitting in a fixed 30-epoch budget.** Both papers report that MixUp / CutMix need longer training and that strong
   mixing underfits. The budget is part of the design ("preserve the epoch budget"); the mild parameters are the mitigation.
   A negative result may therefore reflect the budget, not the methods in general.
2. **Mixed training signals.** Training loss and accuracy of mixed batches are not comparable with the baseline; early stopping
   uses only the unmixed validation macro-F1 (unchanged). Batch-normalisation statistics (EfficientNet-B0) are computed on mixed
   images during training and on clean images at evaluation, a known property of both methods.
3. **Possible mismatch with the task.** Plant seedlings are small objects on soil; a CutMix box may contain only background
   or cut a seedling in two, and MixUp blends two plants of similar colour. The hardest classes (Black-grass, Loose Silky-bent)
   differ in fine detail that mixing may blur. This is a hypothesis, not tested.
4. **Strong baseline augmentation** (rotation up to 180 degrees, flips, random resized crop) already regularises; the room for an
   additional gain may be small compared with the baseline's seed spread (SD of macro-F1: 0.49 points for B0, 0.14 for C0).
5. **Validation reuse and one split** (section 5): optimistic absolute values, intervals for training variability only.
6. **Baselines from other sessions** than the new runs (Phase 2 container image for seeds 0-2); the library and re-evaluation
   gates support but do not prove environment equivalence; GPU non-determinism remains. One weak baseline run (B0 seed 9) is
   known; the pre-declared median / leave-one-out sensitivity addresses its influence.
7. **Orchestration changes:** two optional hooks in `extension.execute` and the optional mixer hook; verified by the complete
   suite, the bit-identical baseline test and two notebook rehearsals, not by a Kaggle run.
8. **Quota and queueing:** 30 h are free; the expected use is 10.9 h (12.7 h conservative). The first Phase-3 extension notebook
   stayed queued for about 75 minutes before the second could start; a similar delay is possible and costs no quota.
9. **No test-set result** will exist after Phase 4 either.

## 10. GO / NO-GO

**GO**, conditional on the owner's approval. The implementation is complete and tested, the baseline behaviour is provably
unchanged, the hyper-parameters, the selection rule and the analysis are fixed, the notebooks pass their local rehearsal, and the
GPU quota (30 h free) is ample for the expected 10.9 h. Residual risk: first execution of the GPU path (autocast, real data,
weight gates); every such failure stops a notebook before the first training run and costs about five minutes of quota.

## 11. After approval (not started)

1. Upload / push the EfficientNet-B0 notebook, confirm the start gates passed, monitor; then the ConvNeXt-Tiny notebook after it
   (never concurrently). Notebook paths and launch folders: section 7 and `results/phase4/launch/`.
2. When both show `RUN STATUS: ALL 20 RUNS COMPLETE AND VERIFIED`: download into new folders `results/kaggle_backup_phase4/` with
   SHA-256 manifest (nothing existing is overwritten), verify independently, run `plant_seedlings.phase4.analyse` with the fixed
   criteria, then figures, tables and a report in the style of the Phase-3 extension.
3. Phase 4 parts on label smoothing, dropout and weight decay and Phase 5 stay untouched until separately approved.
