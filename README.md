# Plant Seedlings Classification

[![CI](https://github.com/leones18/plant-seedlings-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/leones18/plant-seedlings-classification/actions/workflows/ci.yml)

A reproducible deep learning study on plant seedling classification, investigating model architectures, class balancing,
data augmentation, regularization, and predictive calibration.

The study uses the [Kaggle *Plant Seedlings Classification*](https://www.kaggle.com/competitions/plant-seedlings-classification)
data (12 weed and crop species, 4,750 labelled training images) and asks which design choices actually help when a pretrained
image classifier is fine-tuned on a small, imbalanced, near-duplicate-prone dataset. Every comparison follows a rule that was fixed
**before** the runs, uses ten seeds for the decisive experiments, and reports paired differences with 95 % intervals instead of
single best runs.

> **Validation only.** All numbers in this repository are results on a pinned, duplicate-aware **validation split** (950 images).
> The same split was used for checkpoint selection and for all decisions. **No independent test performance exists**: the 794
> unlabelled Kaggle test images were never scored and no competition submission was made. Do not read the numbers as test accuracy.

## Contents

- [Project status](#project-status)
- [Research questions](#research-questions)
- [Dataset](#dataset)
- [Architectures](#architectures)
- [Methodology](#methodology)
- [Results](#results)
- [Selected figures](#selected-figures)
- [Installation and usage](#installation-and-usage)
- [Reproducibility](#reproducibility)
- [Repository structure](#repository-structure)
- [Limitations and future work](#limitations-and-future-work)
- [Licenses, data attribution and citation](#licenses-data-attribution-and-citation)

## Project status

**234 completed experimental training runs** on Kaggle GPUs (one NVIDIA Tesla T4 per run), four architectures, and ten seeds per
configuration in the extended experiments.

| Stage | Topic | Status | Training runs |
|---|---|---|---:|
| Phase 1 | Dataset analysis, near-duplicate investigation, duplicate-aware split v2d | completed | – |
| Phase 2 | Architecture comparison (Simple CNN, ResNet18, EfficientNet-B0, ConvNeXt-Tiny), learning-rate sweep | completed | 20 |
| Phase 3 | Class balancing (weighted loss, weighted sampler), three seeds | completed | 12 |
| Phase 3 extension | Class balancing and both baselines, ten seeds | completed | 42 |
| Phase 4 | MixUp and CutMix, ten seeds | completed | 40 |
| Phase 4b | Label Smoothing, ten seeds, calibration analysis | completed | 40 |
| Phase 4c | Classifier Dropout, ten seeds, calibration and fitting analysis | completed | 40 |
| Phase 4d | Weight Decay, ten seeds, calibration, fitting and weight-norm analysis | completed | 40 |
| Phase 5 | Robustness, calibration and a final evaluation that does not reuse the validation split | **planned** | – |

The count covers training runs that were executed and verified; smoke tests, failed or cancelled sessions, and re-evaluations
of existing checkpoints are not counted. Runs of a reference configuration that were reused in a later phase are counted once.

**Selected configurations** (mean validation macro-F1 over ten seeds):

| Architecture | Selected configuration | Mean validation macro-F1 |
|---|---|---:|
| EfficientNet-B0 | + CutMix (arm A2) | **98.38 %** |
| ConvNeXt-Tiny | baseline, no further regularisation (arm C0) | **98.22 %** |

## Research questions

1. How much does a pretrained architecture help compared with a small CNN trained from scratch, and do modern architectures add to it?
2. Does class balancing (weighted loss, weighted sampling) help on this imbalanced dataset?
3. Do MixUp or CutMix improve the two strongest models?
4. Do label smoothing, classifier dropout or an effective weight decay improve accuracy, minority-class recognition or calibration on top of the selected configurations?

## Dataset

- **Source.** Kaggle competition [Plant Seedlings Classification](https://www.kaggle.com/competitions/plant-seedlings-classification),
  which uses the *V1* release of the Aarhus University Plant Seedlings Dataset (Giselsson et al., 2017,
  [arXiv:1711.05458](https://arxiv.org/abs/1711.05458); [dataset page](https://vision.eng.au.dk/plant-seedlings-dataset/)).
- **Content.** 4,750 labelled RGB training images in 12 classes (221 to 654 images per class), 794 unlabelled test images.
  The seven classes with fewer training images than the class average (Black-grass, Charlock, Cleavers, Common wheat, Maize, Shepherd's Purse, Sugar beet) are treated as minority classes in the analysis.
- **Not included.** The images are **not** part of this repository. Download them from Kaggle (see
  [Installation and usage](#installation-and-usage)); the competition rules apply to the download.
- **Split.** A grouped, stratified 80/20 split (**v2d**: 3,800 training, 950 validation images) derived from a plain stratified split.
  Exact duplicates and near-duplicate recordings of the same plant (53 groups, 112 images, found with perceptual hashing, DINOv2
  embedding neighbours and manual review of 44 pairs) are kept on the same side, so no group crosses the split. No label was changed.
  The split is pinned by a SHA-256 fingerprint (`d98495d8…fbc5fd1`) that every run checks. A **strict validation subset** of 896 images
  without a near-duplicate training neighbour (cosine ≥ 0.95) is reported alongside every result.
- **Files.** `splits/v2_grouped/` lists image file names and labels; see [Licenses](#licenses-data-attribution-and-citation).
  The analysis of the dataset is in [`docs/phase1_report.md`](docs/phase1_report.md).

## Architectures

All pretrained models are fine-tuned end to end from timm ImageNet-1k weights.

| ID | Architecture | Parameters | Weights |
|---|---|---:|---|
| E1 | Simple CNN (4 convolutional blocks), from scratch | 1.18 M | none |
| E2 | ResNet18 | 11.18 M | `resnet18.a1_in1k` |
| E3 | EfficientNet-B0 | 4.02 M | `efficientnet_b0.ra_in1k` |
| E4 | ConvNeXt-Tiny | 27.83 M | `convnext_tiny.fb_in1k` |

The model factory is [`src/plant_seedlings/models/factory.py`](src/plant_seedlings/models/factory.py). EfficientNet-B0 and ConvNeXt-Tiny
are the two architectures carried through Phases 3 to 4d.

## Methodology

- **Training protocol (identical for all arms).** 224 × 224 inputs with ImageNet normalisation; RandomResizedCrop (scale 0.6–1.0),
  rotation up to 180°, horizontal and vertical flips, colour jitter 0.1; AdamW (weight decay 1e-4 on all trainable parameters, varied only in Phase 4d), batch size 32, cosine schedule,
  at most 30 epochs, mixed precision; cross-entropy loss; early stopping on validation macro-F1 (patience 7); the best-epoch
  checkpoint is evaluated. Learning rates were chosen in Phase 2 from {1e-4, 3e-4, 1e-3} (EfficientNet-B0 1e-3, ConvNeXt-Tiny 1e-4).
- **Metrics.** Accuracy, macro-F1 (primary), balanced accuracy, mean recall of the minority classes, per-class precision/recall/F1, the
  Black-grass / Loose Silky-bent confusion, and all of them on the strict subset. Calibration (Phases 4b to 4d): expected calibration
  error with 15 equal-width bins, negative log-likelihood and multiclass Brier score, computed from unmodified logits.
- **Seeds and statistics.** Ten seeds per configuration (0–9) in the extended experiments. Each treatment is compared with the
  reference of the same architecture by **paired per-seed differences** with a 95 % t-interval; intervals are not adjusted for
  multiple comparisons and are not significance tests.
- **Pre-defined selection rule** (locked in `configs/phase*/selection_criteria.yaml`, SHA-256 recorded before the runs):
  a treatment replaces the reference only if the mean macro-F1 gain is at least **+0.25 points**, it is higher in at least
  **7 of 10 paired seeds**, accuracy does not fall by more than 0.5 points, and the mean macro-F1 on the strict subset is not lower.
  Fragility (leave-one-seed-out) is reported. The Phase 3 three-seed rule required 2 of 3 seeds.
- **Verification.** Each phase was checked by an independent re-computation of all metrics from the saved predictions, logits and
  checkpoints (1,530 to 2,052 checks per 60-run phase), and the published tables were cross-checked against the original Kaggle outputs.
  The verification summaries are in [`results/*/verification/`](results) and [`docs/*Verification_Report.md`](docs).

## Results

All values are validation results (percent) on split v2d.

### Architecture comparison (Phase 2, three seeds at the selected learning rate)

| Model | Parameters | Accuracy | Macro-F1 | Strict macro-F1 |
|---|---:|---:|---:|---:|
| Simple CNN (scratch) | 1.18 M | 93.26 ± 0.28 | 92.14 ± 0.38 | 91.62 ± 0.45 |
| ResNet18 | 11.18 M | 97.37 ± 0.21 | 97.11 ± 0.24 | 96.92 ± 0.22 |
| EfficientNet-B0 | 4.02 M | 98.18 ± 0.16 | 97.92 ± 0.17 | 97.77 ± 0.19 |
| ConvNeXt-Tiny | 27.83 M | 98.46 ± 0.06 | 98.37 ± 0.05 | 98.25 ± 0.05 |

Pretraining is by far the largest effect (+4.97 points macro-F1 from the Simple CNN to ResNet18). With ten seeds, the two reference
configurations later settled at 97.71 ± 0.49 % (EfficientNet-B0, B0) and 98.22 ± 0.14 % (ConvNeXt-Tiny, C0); the three-seed values above
are optimistic for both.

### Treatments on top of the references (ten seeds)

Macro-F1 of the arm (mean ± SD) and paired difference to the reference of the same architecture (points, 95 % interval, seeds higher).

| Phase | Architecture | Treatment | Macro-F1 | Difference to reference | Decision |
|---|---|---|---:|---|---|
| 3 ext. | EfficientNet-B0 | reference B0 | 97.71 ± 0.49 | – | – |
| | | weighted loss (B1) | 97.75 ± 0.46 | +0.04 [−0.45, +0.52], 5/10 | not selected |
| | | weighted sampler (B2) | 97.81 ± 0.29 | +0.10 [−0.21, +0.42], 5/10 | not selected |
| 3 ext. | ConvNeXt-Tiny | reference C0 | 98.22 ± 0.14 | – | – |
| | | weighted loss (B3) | 97.96 ± 0.27 | −0.26 [−0.42, −0.09], 1/10 | not selected |
| | | weighted sampler (B4) | 97.98 ± 0.39 | −0.24 [−0.53, +0.05], 3/10 | not selected |
| 4 | EfficientNet-B0 | MixUp (A1) | 97.97 ± 0.20 | +0.26 [−0.11, +0.63], 8/10 vs. B0 | qualified but fragile; A2 preferred |
| | | **CutMix (A2)** | **98.38 ± 0.37** | **+0.66 [+0.28, +1.05], 9/10 vs. B0** | **selected** |
| 4 | ConvNeXt-Tiny | MixUp (A3) | 98.42 ± 0.14 | +0.21 [+0.06, +0.35], 9/10 | not selected |
| | | CutMix (A4) | 98.39 ± 0.14 | +0.17 [+0.04, +0.30], 8/10 | not selected |
| 4b | EfficientNet-B0 + CutMix | label smoothing ε = 0.05 (L1) | 98.35 ± 0.39 | −0.03 [−0.36, +0.30] vs. A2 | not selected |
| | | label smoothing ε = 0.10 (L2) | 98.38 ± 0.31 | 0.00 [−0.29, +0.28] vs. A2 | not selected |
| 4b | ConvNeXt-Tiny | label smoothing ε = 0.05 (L3) | 98.26 ± 0.18 | +0.05 [−0.14, +0.23] vs. C0 | not selected |
| | | label smoothing ε = 0.10 (L4) | 98.22 ± 0.24 | 0.00 [−0.22, +0.23] vs. C0 | not selected |
| 4c | EfficientNet-B0 + CutMix | classifier dropout p = 0.2 (D1) | 98.46 ± 0.23 | +0.08 [−0.29, +0.45], 5/10 vs. A2 | not selected |
| | | classifier dropout p = 0.4 (D2) | 98.12 ± 0.41 | −0.26 [−0.61, +0.09], 1/10 vs. A2 | not selected |
| 4c | ConvNeXt-Tiny | classifier dropout p = 0.2 (D3) | 98.27 ± 0.21 | +0.05 [−0.07, +0.17], 7/10 vs. C0 | not selected |
| | | classifier dropout p = 0.4 (D4) | 98.21 ± 0.20 | 0.00 [−0.16, +0.16], 5/10 vs. C0 | not selected |
| 4d | EfficientNet-B0 + CutMix | weight decay 0.05 (W1) | 98.15 ± 0.79 | −0.23 [−0.79, +0.33], 5/10 vs. A2 | not selected |
| | | weight decay 0.5 (W2) | 97.33 ± 1.14 | −1.05 [−1.85, −0.25], 0/10 vs. A2 | not selected |
| 4d | ConvNeXt-Tiny | weight decay 0.5 (W3) | 98.15 ± 0.22 | −0.07 [−0.19, +0.06], 2/10 vs. C0 | not selected |
| | | weight decay 5.0 (W4) | 95.60 ± 0.48 | −2.62 [−3.00, −2.24], 0/10 vs. C0 | not selected |

Rows without "vs." compare with the reference of the same phase (B0 for EfficientNet-B0, C0 for ConvNeXt-Tiny). In Phase 4 the
EfficientNet-B0 arms are compared with B0; the Phase 4b to 4d arms are compared with the selected A2 or C0. The reference
A2 and C0 runs are reused, not retrained, in Phases 4b to 4d. Dropout was **disabled** (p = 0) in both references, and their weight
decay (1e-4) is practically inactive at the learning rates used. The Phase 4d levels are matched between the architectures by
learning rate × weight decay (5e-5 and 5e-4 per step), so the nominal values of the two architectures are not comparable.

### Key findings

1. **Pretraining dominates; modern architectures add a smaller gain.** Fine-tuning ImageNet weights gives +4.97 points macro-F1 over
   a CNN trained from scratch; EfficientNet-B0 and ConvNeXt-Tiny add roughly another 0.8 and 1.3 points over ResNet18.
2. **CutMix gave EfficientNet-B0 a robust improvement.** +0.66 points macro-F1 over the ten-seed baseline (higher in 9 of 10 seeds,
   interval excluding zero), meeting every selection criterion and not fragile in the leave-one-seed-out check. MixUp (+0.26) passed the criteria only narrowly,
   was flagged fragile, and A2 was preferred.
3. **ConvNeXt-Tiny gained little from mixing.** MixUp and CutMix improved the mean by 0.17–0.21 points, below the 0.25-point threshold,
   so the plain baseline C0 was kept.
4. **Class balancing did not help.** Neither a weighted loss nor a weighted sampler met the criteria for either architecture;
   for ConvNeXt-Tiny both lowered the mean macro-F1.
5. **Label smoothing did not meet the criteria and made calibration worse.** Accuracy and macro-F1 were unchanged within noise, but the
   expected calibration error rose against the references in every arm (EfficientNet-B0 +0.068 at ε = 0.05 and +0.115 at ε = 0.10;
   ConvNeXt-Tiny +0.038 and +0.084), with all intervals excluding zero. The models became underconfident (mean confidence fell by 0.05–0.12).
6. **Classifier dropout did not meet the criteria.** No arm reached the +0.25-point gain; p = 0.4 was never better than p = 0.2.
   Calibration was unchanged within the intervals; by the pre-declared rule on the validation-loss curves, dropout neither reduced
   overfitting nor showed signs of underfitting.
   The EfficientNet-B0 reference had dropout disabled, although the usual EfficientNet-B0 recipe uses p = 0.2; the study therefore
   measures the incremental effect of adding it. No claim about an interaction between CutMix and dropout is made, because no full
   factorial design was run.
7. **Weight decay did not help, and strong decay hurt.** The moderate level changed the mean macro-F1 by −0.23 and −0.07 points (both
   intervals include zero). The strong level lowered it by 1.05 points for EfficientNet-B0 and 2.62 points for ConvNeXt-Tiny, was worse in
   every one of the ten seeds, and hit the minority classes hardest (Black-grass F1 −5.7 and −14.3 points). Strong decay also worsened the calibration
   of ConvNeXt-Tiny (expected calibration error +0.033). The decay acted on all trainable parameters, toward zero; decay on
   weight matrices only, or toward the pretrained weights, was not tested.
8. **The hard class pair is Black-grass versus Loose Silky-bent.** In the Phase 4c runs the confusion between the two accounts for about
   half of all validation errors (78 of 147 errors of A2 over ten seeds), and the Black-grass F1 (about 90–92 %) is far below the macro-F1.

Summing up the decisions: two configurations are selected, **EfficientNet-B0 + CutMix (98.38 %)** and **ConvNeXt-Tiny (98.22 %)**.
Differences between the best configurations are small (a few validation images out of 950) and should not be over-interpreted.

## Selected figures

Complete figure sets (PNG, SVG, PDF and the plotted data as CSV) are in [`paper_assets/figures/`](paper_assets/figures); captions and
data sources are in [`paper_assets/captions*.md`](paper_assets).

**Architecture comparison (Phase 2)**

![Accuracy and macro-F1 of the four architectures](paper_assets/figures/fig1_main_accuracy_macro_f1.png)

**CutMix and MixUp: paired differences to the baseline (Phase 4)**

![Paired differences for MixUp and CutMix](paper_assets/figures/fig31_p4_paired_intervals.png)

**Label smoothing worsens calibration (Phase 4b): reliability diagrams**

![Reliability diagrams of the label-smoothing arms](paper_assets/figures/fig47_p4ls_reliability_diagrams.png)

**Classifier dropout: paired differences to the references (Phase 4c)**

![Paired differences for classifier dropout](paper_assets/figures/fig54_p4do_paired_intervals.png)

**Weight decay: paired differences to the references (Phase 4d)**

![Paired differences for weight decay](paper_assets/figures/fig65_p4wd_paired_intervals.png)

## Installation and usage

Python 3.12 is the tested version (CI and local runs); `pyproject.toml` declares ≥ 3.10 and the package source parses with 3.10, but
the three asset builders `scripts/build_phase4{ls,do,wd}_assets.py` need 3.12. A GPU is optional for the tests and for single runs, but all reported runs used a Kaggle T4.

```bash
git clone https://github.com/leones18/plant-seedlings-classification.git
cd plant-seedlings-classification
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"        # installs torch, torchvision, timm, scikit-learn, pandas, ... and pytest
```

Run the unit tests (they use a synthetic mini dataset; no Kaggle data and no GPU are needed, the complete suite takes 4 to 10 minutes on a laptop CPU; 10 tests that need private artifacts skip themselves):

```bash
pytest -q                        # whole suite
pytest -q -m "not slow"          # skip the short end-to-end training tests
python tools/check_repository.py # links, notebooks, file sizes, secret and path scan (also run in CI)
```

Get the data (requires a Kaggle account and acceptance of the competition rules) and train one configuration:

```bash
pip install kaggle               # then place your own Kaggle API token in ~/.kaggle/kaggle.json (never commit it)
kaggle competitions download -c plant-seedlings-classification -p data/
unzip -q data/plant-seedlings-classification.zip -d data/       # extracts data/train and data/test
export PLANT_SEEDLINGS_DATA=$PWD/data/train                      # folder with the 12 class sub-folders

python scripts/check_environment.py                               # libraries, device, class distribution
python scripts/check_pinned_split.py                              # verifies split v2d against its fingerprint
python scripts/train.py --config configs/phase2/e3_efficientnet_b0.yaml --set seed=0
python scripts/train.py --config configs/phase4/a2_efficientnet_b0_cutmix.yaml --set seed=0
```

Configurations inherit from `configs/base.yaml` and override single keys; any key can be changed with `--set a.b=c`.

## Reproducibility

- **Determinism.** Seeds fix initialisation, data order and augmentation; GPU non-determinism (cuDNN, mixed precision) is not removed,
  so re-runs agree statistically but not bit for bit. This is why every decision uses ten seeds and paired differences.
- **Environment.** Kaggle, one NVIDIA Tesla T4, PyTorch 2.11, timm 1.0.30, mixed precision; see `requirements.txt` and `pyproject.toml`.
  The split fingerprint, the selection criteria (with SHA-256) and the full resolved configuration of every run are checked or recorded.
- **Kaggle notebooks.** The notebooks in [`notebooks/`](notebooks) are the exact drivers of the reported runs. They expect a Kaggle
  dataset with the code (build it with `python scripts/package_for_kaggle.py`, upload the result as a *private* dataset named
  `plant-seedlings-code`), the competition data, and, from Phase 3 on, the output of the Phase 2 notebook (read by the baseline and
  re-evaluation gates). Edit the `YOUR_KAGGLE_USERNAME` placeholders in `notebooks/phase1/kernel-metadata.json` and in your own
  `kernel-metadata.json` files. The helper scripts that launched and backed up the sessions are in [`scripts/`](scripts)
  (`backup_*.sh`, `phase4wd_run.py`, …); the scripts of Phases 3 to 4d contain the Kaggle user name that was used for the original sessions.
- **What is *not* in this repository.** The raw per-run outputs (checkpoints, per-epoch logs, predictions, logits; about 15 GB in total),
  the complete Kaggle backups, the DOCX/PDF reports and the SHA-256 snapshots of the private workspace are not published. The compact,
  verified results that all tables and figures are built from are in [`results/`](results) and [`paper_assets/tables/`](paper_assets/tables).
  The scripts `scripts/phase*_analysis.py`, `scripts/build_*_assets.py` and `scripts/verify_*_results.py` need those raw outputs
  and therefore cannot be re-run from this repository alone; they document exactly how the published numbers were computed and checked.
- **Continuous integration.** GitHub Actions runs the linter (defect rules only, `ruff.toml`), `tools/check_repository.py`, the complete test
  suite on a CPU runner and a wheel build. It needs no dataset, GPU or credentials; the tests that need private backups skip themselves.
- **Provenance.** `docs/export_file_list.txt` lists every file taken from the research workspace; absolute workspace paths in nine
  verification files were replaced by `<workspace>` (`docs/export_path_normalised.txt`) and one status message of a shell script was reworded;
  all other exported files are byte-identical to the research workspace. The README files, `LICENSE`, `DATA_LICENSE.md`, `ruff.toml`,
  `.github/`, `tools/check_repository.py` and the per-folder index documents were written for this repository.
  See [`docs/PUBLICATION_NOTES.md`](docs/PUBLICATION_NOTES.md) for the release checks.

## Repository structure

```text
.
├── src/plant_seedlings/          # package: data handling, models, training, calibration, phase logic
│   ├── data/                     #   discovery, grouped split, duplicate and leakage analysis, balancing, transforms
│   ├── models/                   #   model factory (timm models, simple CNN, classifier dropout)
│   ├── training/                 #   trainer, metrics, callbacks, CutMix/MixUp, strict-subset evaluation
│   └── phase2.py … phase4wd.py   #   phase plans, gates and analysis helpers (phase4ls = 4b, phase4do = 4c, phase4wd = 4d)
├── scripts/                      # command line tools: training, splits, duplicate review, phase runners, analyses, verification (index: scripts/README.md)
├── configs/                      # base config, phase configs (phase2 … phase4_wd), selection criteria with SHA-256
├── splits/v2_grouped/            # pinned duplicate-aware split v2d (file names and labels, no images)
├── notebooks/                    # Kaggle notebooks (phase1 … phase4_wd) that executed the reported runs (index: notebooks/README.md)
├── tests/                        # unit and integration tests on synthetic data, grouped by module and phase (index: tests/README.md)
├── results/                      # compact, verified results per phase: analysis, verification, evidence (index: results/README.md)
├── paper_assets/                 # publication tables (CSV) and figures (PNG, SVG, PDF) with captions
├── docs/                         # phase plans, Markdown reports, verification reports, literature claim checks (index: docs/README.md)
├── tools/                        # export_from_workspace.py (builds this release) and check_repository.py (quality gate)
├── .github/workflows/ci.yml      # lint, repository checks, tests and wheel build (CPU only)
├── pyproject.toml, requirements.txt, ruff.toml
└── LICENSE, DATA_LICENSE.md
```

Phases, arms and the short names in file names (`ls` = label smoothing, `do` = dropout, `wd` = weight decay) are listed in [`docs/README.md`](docs/README.md).

## Limitations and future work

- **Validation only.** No independent test result exists. The validation split also selected checkpoints and decisions, so the reported
  numbers are optimistically biased and the differences between the best configurations are within seed noise.
- **Selection bias and multiplicity.** Many arms and metrics were compared; the 95 % intervals are unadjusted and describe seed-to-seed
  variability on one fixed split, not variability over datasets.
- **Single dataset, single split, single hardware setup.** Results may not transfer to other plant datasets or to images taken in the field.
- **Limited search.** One learning rate per architecture, two probabilities for dropout, two factors for label smoothing and two strengths of weight decay (not tuned
  jointly with the learning rate); no tuning
  of the training budget (30 epochs) for the regularised arms, although dropout is reported to need longer training.
- **Calibration** was analysed without post-hoc recalibration; temperature scaling was not studied.
- **Planned.** Phase 5 (robustness under realistic image perturbations, calibration, and a final comparison of the two selected
  configurations on images that were never used for a selection) is not started. Until then no number here estimates test performance.

## Licenses, data attribution and citation

- **Code** (source, scripts, tests, notebooks, configurations): MIT, see [`LICENSE`](LICENSE).
- **Dataset-derived files** (split lists and every table that names individual images, see [`DATA_LICENSE.md`](DATA_LICENSE.md)):
  CC BY-SA 4.0, attribution to the dataset authors. The Plant Seedlings images and annotations are distributed under CC BY-SA by their
  authors, who require citation for all use and derived work, including trained models. No images are redistributed here.
- **Dataset citation:** T. M. Giselsson, R. N. Jørgensen, P. K. Jensen, M. Dyrmann, H. S. Midtiby, *A Public Image Database for
  Benchmark of Plant Seedling Classification Algorithms*, arXiv:1711.05458, 2017.
- **Third-party software:** PyTorch, torchvision, timm (pretrained weights are downloaded by timm and not redistributed), scikit-learn,
  pandas, NumPy, Matplotlib, each under its own license.
