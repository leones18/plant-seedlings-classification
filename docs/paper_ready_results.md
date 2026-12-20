# Paper-ready results – Phase 1 and Phase 2

Condensed material for the 8-page paper. All numbers are **validation** results on the pinned grouped split v2d;
they were also used for checkpoint and learning-rate selection. **No test-set or Kaggle-leaderboard result exists**
(no submission was made). Every value below is taken from `paper_assets/tables/` and was cross-checked against the
original Kaggle outputs (`paper_assets/crosscheck_report.md`, 294/294 PASS). Full report:
`docs/Phase_1_2_Experimental_Results.docx` / `.pdf`.

## 1. Experimental setup (compact)

- **Data.** Kaggle *Plant Seedlings Classification* training set, 4,750 RGB images, 12 classes (654 to 221 images
  per class). The unlabelled Kaggle test set was not used.
- **Split.** Grouped stratified 80/20 split v2d, 3,800 training / 950 validation images. Confirmed duplicates and
  repeat recordings of the same plant (53 groups, 112 images, from perceptual hashing plus manual review of 44 pairs)
  are kept on one side; 0 groups cross the split; no label was changed. Pinned by SHA-256 fingerprint
  `d98495d8…fbc5fd1`, checked by every run.
- **Strict subset.** 896 validation images without a training neighbour at DINOv2 ViT-S/14 cosine ≥ 0.95
  (54 excluded).
- **Models.** E1 Simple CNN from scratch (4 conv blocks, 1.18 M parameters); E2 ResNet18 (11.18 M), E3
  EfficientNet-B0 (4.02 M), E4 ConvNeXt-Tiny (27.83 M), all fine-tuned end to end from timm ImageNet-1k weights
  (`resnet18.a1_in1k`, `efficientnet_b0.ra_in1k`, `convnext_tiny.fb_in1k`).
- **Training (identical for all).** 224 × 224 px, ImageNet normalisation; RandomResizedCrop (0.6–1.0), rotation
  ±180°, horizontal/vertical flips, colour jitter 0.1; AdamW (wd 1e-4), batch 32, cosine schedule, 30 epochs, AMP;
  cross-entropy; early stopping on validation macro-F1 (patience 7); best-epoch checkpoint.
- **Selection.** Learning rate from {1e-4, 3e-4, 1e-3} by validation macro-F1 with seed 0; selected rate repeated
  with seeds 1 and 2; mean ± SD (n − 1) over seeds 0–2.
- **Hardware.** Kaggle, one NVIDIA Tesla T4 per run; PyTorch 2.11.0, timm 1.0.30.

## 2. Main results table

Table 1 – Validation results on split v2d (mean ± SD over three seeds at the selected learning rate). Strict = 896
validation images without near-duplicate training neighbour. Validation only; no test-set evaluation.

| Model | Params (M) | LR | Accuracy (%) | Macro-F1 (%) | Strict acc. (%) | Strict macro-F1 (%) | Time / run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple CNN (scratch) | 1.18 | 3e-4 | 93.26 ± 0.28 | 92.14 ± 0.38 | 92.93 ± 0.28 | 91.62 ± 0.45 | 869 |
| ResNet18 | 11.18 | 1e-3 | 97.37 ± 0.21 | 97.11 ± 0.24 | 97.25 ± 0.17 | 96.92 ± 0.22 | 833 |
| EfficientNet-B0 | 4.02 | 1e-3 | 98.18 ± 0.16 | 97.92 ± 0.17 | 98.07 ± 0.17 | 97.77 ± 0.19 | 877 |
| **ConvNeXt-Tiny** | 27.83 | 1e-4 | **98.46 ± 0.06** | **98.37 ± 0.05** | **98.36 ± 0.06** | **98.25 ± 0.05** | 891 |

Source: `paper_assets/tables/table2_main_results.csv`.

## 3. Key findings

1. **Pretraining dominates.** ImageNet-1k fine-tuning raises macro-F1 from 92.14 % (Simple CNN) to 97.11 %
   (ResNet18), +4.97 pp – the largest single effect in the study.
2. **Modern architectures add a further, smaller gain.** EfficientNet-B0 +0.81 pp over ResNet18 with 36 % of its
   parameters; ConvNeXt-Tiny another +0.45 pp macro-F1 (+0.28 pp accuracy) over EfficientNet-B0.
3. **ConvNeXt-Tiny is the strongest and most stable baseline** (SD 0.05 pp macro-F1). Its per-seed macro-F1
   values do not overlap with those of EfficientNet-B0, but 0.28 pp accuracy equals fewer than three of 950 images
   per run; with three seeds the ordering of the two best models is indicative, not established.
4. **Near-duplicates inflate the scores only marginally.** The strict subset lowers accuracy by 0.09–0.33 pp and
   macro-F1 by 0.12–0.53 pp; the ranking is unchanged; the gap shrinks as models get stronger.
5. **Learning-rate optima at the grid edge.** Three of four selected rates are boundary values (ResNet18 and
   EfficientNet-B0 at 1e-3, ConvNeXt-Tiny at 1e-4); for ResNet18 the margin (0.05 pp) is below the seed SD.
   ConvNeXt-Tiny is unstable at 1e-3 (96.45 % macro-F1, early stop after 19 epochs).
6. **Cost is nearly flat.** Training takes 833–891 s per run for all models despite a 24-fold range in parameters;
   epoch time (≈ 28–31 s) appears to be bound by data loading rather than by the GPU (probe: 13.7 s / 20.8 s pure GPU
   time per epoch for EfficientNet-B0 / ConvNeXt-Tiny).

## 4. Difficult classes

- **Black-grass ↔ Loose Silky-bent** is the dominant error for every model. Black-grass recall: 65.4 % (Simple CNN),
  81.8 % (ResNet18), 88.1 % (EfficientNet-B0), 89.9 % (ConvNeXt-Tiny); precision 86.0 / 84.4 / 91.7 / 95.4 %
  (not monotonic); F1 74.2 → 92.6 %.
  Black-grass images predicted as Loose Silky-bent per run: 17.3 / 8.3 / 5.3 / 4.3. Both are grasses whose seedlings
  consist of thin, narrow leaves. The two directions of this confusion make up 32 %, 63 %, 56 % and 45 % of all
  validation errors of E1–E4 (62/192, 47/75, 29/52, 20/44 errors over three seeds).
- **Shepherds Purse** is hard only without pretraining: Simple CNN recall 65.9 % (errors to Scentless Mayweed,
  7.3 per run, and Common Chickweed, 7.0); all pretrained models ≥ 97.8 %.
- **Solved classes.** Charlock and Small-flowered Cranesbill are classified without error by all pretrained models
  in all seeds.
- Black-grass has only 53 validation images (1 image = 1.9 pp recall); per-class differences between strong models
  are coarse.

## 5. Limitations (for the paper)

- Single validation set used for checkpoint selection, learning-rate selection and reporting → optimistic
  estimates; no independent test result.
- Three seeds only (one seed for non-selected learning rates); no significance tests.
- Three-point learning-rate grid with boundary optima; all other hyper-parameters fixed across models (comparability
  over per-model optimum); the Simple CNN is likely under-trained at 30 epochs.
- Repeat recordings of the same plant below the cosine-0.95 threshold cannot be excluded.
- cuDNN non-deterministic; peak GPU memory measured only for E3/E4.

## 6. Suggested figures and tables for an 8-page paper

| Priority | Item | File | Purpose |
|---|---|---|---|
| must | Table 1 above (main results) | `paper_assets/tables/table2_main_results.csv` | central comparison incl. strict subset |
| must | Fig. 1 accuracy / macro-F1 with seeds | `paper_assets/figures/fig1_main_accuracy_macro_f1.pdf` | ranking and seed variance at a glance |
| must | Fig. 8 Black-grass | `paper_assets/figures/fig8_black_grass.pdf` | the key error mode |
| should | Fig. 4 confusion matrices (or only ConvNeXt-Tiny + Simple CNN) | `paper_assets/figures/fig4_confusion_matrices.pdf` | error structure |
| should | Fig. 2 learning-rate sweep | `paper_assets/figures/fig2_lr_sweep.pdf` | justifies selection, shows boundary optima |
| should | Dataset/split table (compact) | `paper_assets/tables/table1_dataset_split.csv` | class imbalance, split sizes |
| optional | Fig. 7 strict vs. full | `paper_assets/figures/fig7_strict_vs_full_validation.pdf` | leakage control (can be text + table column) |
| optional | Fig. 6 efficiency | `paper_assets/figures/fig6_efficiency.pdf` | accuracy vs. size and time |
| appendix | Fig. 3 per-class P/R, Fig. 5 learning curves, Table 4 per-class | `paper_assets/…` | detail |

Captions with data sources: `paper_assets/captions.md`.
