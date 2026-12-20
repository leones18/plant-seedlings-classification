# Phase 3 extension – ten seeds (supplementary analysis, validation only)

Decided after the three-seed results were known; not preregistered, not confirmatory. No test-set result.

## EfficientNet-B0

| Arm | Metric | n | Mean | SD | Median | Min | Max |
|---|---|---|---|---|---|---|---|
| B0 | val_macro_f1 | 10 | 97.71 | 0.49 | 97.83 | 96.39 | 98.09 |
| B0 | val_accuracy | 10 | 97.92 | 0.48 | 98.00 | 96.63 | 98.32 |
| B0 | strict_macro_f1 | 10 | 97.57 | 0.47 | 97.67 | 96.33 | 97.95 |
| B0 | minority_recall | 10 | 96.93 | 0.46 | 97.04 | 96.11 | 97.65 |
| B0 | black_grass_f1 | 10 | 89.20 | 2.39 | 89.21 | 83.19 | 92.16 |
| B1 | val_macro_f1 | 10 | 97.75 | 0.46 | 97.79 | 96.98 | 98.33 |
| B1 | val_accuracy | 10 | 97.96 | 0.40 | 98.00 | 97.16 | 98.42 |
| B1 | strict_macro_f1 | 10 | 97.59 | 0.48 | 97.62 | 96.85 | 98.20 |
| B1 | minority_recall | 10 | 97.42 | 0.60 | 97.49 | 96.16 | 98.24 |
| B1 | black_grass_f1 | 10 | 88.49 | 2.44 | 88.48 | 83.93 | 91.59 |
| B2 | val_macro_f1 | 10 | 97.81 | 0.29 | 97.83 | 97.38 | 98.22 |
| B2 | val_accuracy | 10 | 98.02 | 0.25 | 98.00 | 97.68 | 98.42 |
| B2 | strict_macro_f1 | 10 | 97.71 | 0.32 | 97.75 | 97.19 | 98.10 |
| B2 | minority_recall | 10 | 96.85 | 0.49 | 96.94 | 95.61 | 97.42 |
| B2 | black_grass_f1 | 10 | 89.94 | 2.71 | 89.42 | 86.27 | 94.12 |

| Arm | Metric | Seed set | Mean difference (points) | 95 % interval | Seeds up |
|---|---|---|---|---|---|
| B1 − B0 | val_accuracy | original_0-2 | +0.04 | [-0.76, +0.83] | 2/3 |
| B1 − B0 | val_macro_f1 | original_0-2 | +0.13 | [-0.61, +0.87] | 2/3 |
| B1 − B0 | strict_macro_f1 | original_0-2 | +0.14 | [-0.68, +0.96] | 2/3 |
| B1 − B0 | minority_recall | original_0-2 | +0.81 | [-0.60, +2.23] | 3/3 |
| B1 − B0 | black_grass_f1 | original_0-2 | +0.95 | [-5.76, +7.66] | 2/3 |
| B2 − B0 | val_accuracy | original_0-2 | -0.14 | [-0.68, +0.40] | 1/3 |
| B2 − B0 | val_macro_f1 | original_0-2 | -0.09 | [-0.88, +0.70] | 1/3 |
| B2 − B0 | strict_macro_f1 | original_0-2 | -0.09 | [-0.95, +0.77] | 1/3 |
| B2 − B0 | minority_recall | original_0-2 | -0.23 | [-3.19, +2.73] | 1/3 |
| B2 − B0 | black_grass_f1 | original_0-2 | +0.64 | [-6.85, +8.13] | 2/3 |
| B1 − B0 | val_accuracy | new_3-9 | +0.05 | [-0.60, +0.69] | 3/7 |
| B1 − B0 | val_macro_f1 | new_3-9 | -0.00 | [-0.75, +0.74] | 3/7 |
| B1 − B0 | strict_macro_f1 | new_3-9 | -0.02 | [-0.75, +0.71] | 3/7 |
| B1 − B0 | minority_recall | new_3-9 | +0.34 | [-0.52, +1.20] | 3/7 |
| B1 − B0 | black_grass_f1 | new_3-9 | -1.42 | [-4.86, +2.03] | 2/7 |
| B2 − B0 | val_accuracy | new_3-9 | +0.21 | [-0.23, +0.65] | 4/7 |
| B2 − B0 | val_macro_f1 | new_3-9 | +0.18 | [-0.26, +0.63] | 4/7 |
| B2 − B0 | strict_macro_f1 | new_3-9 | +0.24 | [-0.21, +0.70] | 5/7 |
| B2 − B0 | minority_recall | new_3-9 | -0.03 | [-0.36, +0.31] | 3/7 |
| B2 − B0 | black_grass_f1 | new_3-9 | +0.78 | [-2.21, +3.77] | 4/7 |
| B1 − B0 | val_accuracy | all_0-9 | +0.04 | [-0.38, +0.46] | 5/10 |
| B1 − B0 | val_macro_f1 | all_0-9 | +0.04 | [-0.45, +0.52] | 5/10 |
| B1 − B0 | strict_macro_f1 | all_0-9 | +0.03 | [-0.45, +0.50] | 5/10 |
| B1 − B0 | minority_recall | all_0-9 | +0.48 | [-0.12, +1.08] | 6/10 |
| B1 − B0 | black_grass_f1 | all_0-9 | -0.71 | [-3.20, +1.79] | 4/10 |
| B2 − B0 | val_accuracy | all_0-9 | +0.11 | [-0.21, +0.42] | 5/10 |
| B2 − B0 | val_macro_f1 | all_0-9 | +0.10 | [-0.21, +0.42] | 5/10 |
| B2 − B0 | strict_macro_f1 | all_0-9 | +0.14 | [-0.19, +0.47] | 6/10 |
| B2 − B0 | minority_recall | all_0-9 | -0.09 | [-0.55, +0.37] | 4/10 |
| B2 − B0 | black_grass_f1 | all_0-9 | +0.74 | [-1.41, +2.88] | 6/10 |

## ConvNeXt-Tiny

| Arm | Metric | n | Mean | SD | Median | Min | Max |
|---|---|---|---|---|---|---|---|
| C0 | val_macro_f1 | 10 | 98.22 | 0.14 | 98.19 | 97.96 | 98.42 |
| C0 | val_accuracy | 10 | 98.39 | 0.11 | 98.42 | 98.21 | 98.53 |
| C0 | strict_macro_f1 | 10 | 98.09 | 0.15 | 98.07 | 97.81 | 98.30 |
| C0 | minority_recall | 10 | 97.68 | 0.46 | 97.70 | 96.49 | 98.19 |
| C0 | black_grass_f1 | 10 | 92.04 | 0.63 | 92.31 | 91.09 | 93.07 |
| B3 | val_macro_f1 | 10 | 97.96 | 0.27 | 97.99 | 97.51 | 98.28 |
| B3 | val_accuracy | 10 | 98.19 | 0.28 | 98.16 | 97.79 | 98.53 |
| B3 | strict_macro_f1 | 10 | 97.82 | 0.30 | 97.85 | 97.35 | 98.18 |
| B3 | minority_recall | 10 | 97.52 | 0.39 | 97.52 | 96.90 | 98.19 |
| B3 | black_grass_f1 | 10 | 90.65 | 1.92 | 90.24 | 87.13 | 93.33 |
| B4 | val_macro_f1 | 10 | 97.98 | 0.39 | 97.96 | 97.20 | 98.62 |
| B4 | val_accuracy | 10 | 98.15 | 0.33 | 98.16 | 97.58 | 98.63 |
| B4 | strict_macro_f1 | 10 | 97.85 | 0.39 | 97.82 | 97.14 | 98.53 |
| B4 | minority_recall | 10 | 97.44 | 0.67 | 97.41 | 95.89 | 98.24 |
| B4 | black_grass_f1 | 10 | 90.34 | 2.31 | 90.05 | 86.87 | 95.15 |

| Arm | Metric | Seed set | Mean difference (points) | 95 % interval | Seeds up |
|---|---|---|---|---|---|
| B3 − C0 | val_accuracy | original_0-2 | -0.18 | [-0.83, +0.48] | 1/3 |
| B3 − C0 | val_macro_f1 | original_0-2 | -0.28 | [-0.76, +0.20] | 0/3 |
| B3 − C0 | strict_macro_f1 | original_0-2 | -0.30 | [-0.84, +0.25] | 0/3 |
| B3 − C0 | minority_recall | original_0-2 | -0.30 | [-1.02, +0.42] | 0/3 |
| B3 − C0 | black_grass_f1 | original_0-2 | -1.52 | [-7.11, +4.06] | 1/3 |
| B4 − C0 | val_accuracy | original_0-2 | -0.14 | [-0.94, +0.66] | 1/3 |
| B4 − C0 | val_macro_f1 | original_0-2 | -0.13 | [-0.85, +0.58] | 1/3 |
| B4 − C0 | strict_macro_f1 | original_0-2 | -0.15 | [-0.96, +0.66] | 1/3 |
| B4 − C0 | minority_recall | original_0-2 | -0.19 | [-1.57, +1.19] | 1/3 |
| B4 − C0 | black_grass_f1 | original_0-2 | -1.24 | [-10.01, +7.53] | 1/3 |
| B3 − C0 | val_accuracy | new_3-9 | -0.21 | [-0.44, +0.02] | 1/7 |
| B3 − C0 | val_macro_f1 | new_3-9 | -0.25 | [-0.49, -0.01] | 1/7 |
| B3 − C0 | strict_macro_f1 | new_3-9 | -0.26 | [-0.53, -0.00] | 1/7 |
| B3 − C0 | minority_recall | new_3-9 | -0.11 | [-0.66, +0.44] | 2/7 |
| B3 − C0 | black_grass_f1 | new_3-9 | -1.34 | [-3.48, +0.80] | 1/7 |
| B4 − C0 | val_accuracy | new_3-9 | -0.29 | [-0.69, +0.12] | 2/7 |
| B4 − C0 | val_macro_f1 | new_3-9 | -0.28 | [-0.70, +0.14] | 2/7 |
| B4 − C0 | strict_macro_f1 | new_3-9 | -0.29 | [-0.70, +0.13] | 2/7 |
| B4 − C0 | minority_recall | new_3-9 | -0.26 | [-1.00, +0.47] | 3/7 |
| B4 − C0 | black_grass_f1 | new_3-9 | -1.90 | [-3.34, -0.46] | 1/7 |
| B3 − C0 | val_accuracy | all_0-9 | -0.20 | [-0.37, -0.03] | 2/10 |
| B3 − C0 | val_macro_f1 | all_0-9 | -0.26 | [-0.42, -0.09] | 1/10 |
| B3 − C0 | strict_macro_f1 | all_0-9 | -0.27 | [-0.46, -0.09] | 1/10 |
| B3 − C0 | minority_recall | all_0-9 | -0.17 | [-0.53, +0.20] | 2/10 |
| B3 − C0 | black_grass_f1 | all_0-9 | -1.39 | [-2.94, +0.16] | 2/10 |
| B4 − C0 | val_accuracy | all_0-9 | -0.24 | [-0.53, +0.04] | 3/10 |
| B4 − C0 | val_macro_f1 | all_0-9 | -0.24 | [-0.53, +0.05] | 3/10 |
| B4 − C0 | strict_macro_f1 | all_0-9 | -0.25 | [-0.53, +0.04] | 3/10 |
| B4 − C0 | minority_recall | all_0-9 | -0.24 | [-0.74, +0.26] | 4/10 |
| B4 − C0 | black_grass_f1 | all_0-9 | -1.70 | [-3.22, -0.18] | 2/10 |

## Decisions

- EfficientNet-B0, original_0-2: **none (keep B0)** — B1: mean_gain fail, positive_seeds pass, accuracy_guard pass, strict_guard pass; B2: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail
- EfficientNet-B0, all_0-9: **none (keep B0)** — B1: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard pass; B2: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard pass
- ConvNeXt-Tiny, original_0-2: **none (keep C0)** — B3: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail; B4: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail
- ConvNeXt-Tiny, all_0-9: **none (keep C0)** — B3: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail; B4: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail

## Assumptions and limitations of the intervals

95 % interval of the mean paired difference: mean +/- t(0.975, n-1) * s / sqrt(n). It assumes that the per-seed differences are independent and approximately normally distributed (not testable with so few values). A seed only varies head initialisation, data order or sampling, augmentation and GPU non-determinism; the split and the 950 validation images are fixed, so the interval says nothing about new images. It is not adjusted for the many metrics and arms compared. The extension was decided after seeds 0-2 had been observed (supplementary, not preregistered; the interval for the new seeds 3-9 alone is shown as a sensitivity analysis). Checkpoints were selected on the same validation set. For seeds 0-2 the baselines come from an earlier Kaggle session than the balanced runs; for seeds 3-9 they share one session. Pairing is tighter for weighted loss (same sample order as the baseline of the seed) than for weighted sampling.
