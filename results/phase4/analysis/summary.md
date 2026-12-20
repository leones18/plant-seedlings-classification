# Phase 4 – MixUp / CutMix, ten seeds (validation only)

- B0: macro-F1 97.71 ± 0.49 (median 97.83, min 96.39, max 98.09), n = 10
- A1: macro-F1 97.97 ± 0.20 (median 98.00, min 97.64, max 98.25), n = 10
- A2: macro-F1 98.38 ± 0.37 (median 98.41, min 97.50, max 98.90), n = 10
- C0: macro-F1 98.22 ± 0.14 (median 98.19, min 97.96, max 98.42), n = 10
- A3: macro-F1 98.42 ± 0.14 (median 98.40, min 98.25, max 98.65), n = 10
- A4: macro-F1 98.39 ± 0.14 (median 98.36, min 98.14, max 98.59), n = 10

- A1 − B0: +0.26 [-0.11, +0.63] points, higher in 8/10
- A2 − B0: +0.66 [+0.28, +1.05] points, higher in 9/10
- A3 − C0: +0.21 [+0.06, +0.35] points, higher in 9/10
- A4 − C0: +0.17 [+0.04, +0.30] points, higher in 8/10

- EfficientNet-B0: **A2** — A1: mean_gain pass, positive_seeds pass, accuracy_guard pass, strict_guard pass [fragile]; A2: mean_gain pass, positive_seeds pass, accuracy_guard pass, strict_guard pass
- ConvNeXt-Tiny: **none (keep C0)** — A3: mean_gain fail, positive_seeds pass, accuracy_guard pass, strict_guard pass; A4: mean_gain fail, positive_seeds pass, accuracy_guard pass, strict_guard pass

Validation results only; supplementary to the pre-defined rule; 95 % intervals describe training variability on the fixed validation split.
