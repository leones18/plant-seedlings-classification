# Phase 4c – classifier dropout, ten seeds (validation only)

- A2: macro-F1 98.38 ± 0.37 (median 98.41, min 97.50, max 98.90), n = 10
- D1: macro-F1 98.46 ± 0.23 (median 98.38, min 98.17, max 98.81), n = 10
- D2: macro-F1 98.12 ± 0.41 (median 98.21, min 97.15, max 98.57), n = 10
- C0: macro-F1 98.22 ± 0.14 (median 98.19, min 97.96, max 98.42), n = 10
- D3: macro-F1 98.27 ± 0.21 (median 98.25, min 97.88, max 98.58), n = 10
- D4: macro-F1 98.21 ± 0.20 (median 98.28, min 97.83, max 98.40), n = 10

- D1 − A2: +0.08 [-0.29, +0.45] points, higher in 5/10
- D2 − A2: -0.26 [-0.61, +0.09] points, higher in 1/10
- D3 − C0: +0.05 [-0.07, +0.17] points, higher in 7/10
- D4 − C0: -0.00 [-0.16, +0.16] points, higher in 5/10

- EfficientNet-B0: **none (keep A2)** — D1: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard pass; D2: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail
- ConvNeXt-Tiny: **none (keep C0)** — D3: mean_gain fail, positive_seeds pass, accuracy_guard pass, strict_guard pass; D4: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail

Fitting (descriptive, pre-declared rules):
- D1 − A2: overfitting not distinguishable; underfitting signs: no
- D2 − A2: overfitting not distinguishable; underfitting signs: no
- D3 − C0: overfitting not distinguishable; underfitting signs: no
- D4 − C0: overfitting not distinguishable; underfitting signs: no

Secondary (calibration, descriptive, never part of the decision), paired difference to the reference [95 % interval]:
- D1 − A2, ece: -0.0010 [-0.0088, +0.0067], lower in 6/10
- D1 − A2, nll: -0.0027 [-0.0090, +0.0037], lower in 6/10
- D1 − A2, brier: -0.0008 [-0.0056, +0.0041], lower in 4/10
- D2 − A2, ece: +0.0086 [-0.0042, +0.0213], lower in 3/10
- D2 − A2, nll: +0.0102 [-0.0051, +0.0255], lower in 3/10
- D2 − A2, brier: +0.0041 [-0.0024, +0.0106], lower in 3/10
- D3 − C0, ece: -0.0009 [-0.0033, +0.0016], lower in 7/10
- D3 − C0, nll: -0.0031 [-0.0076, +0.0014], lower in 7/10
- D3 − C0, brier: -0.0010 [-0.0034, +0.0015], lower in 5/10
- D4 − C0, ece: +0.0001 [-0.0043, +0.0046], lower in 8/10
- D4 − C0, nll: -0.0017 [-0.0089, +0.0055], lower in 7/10
- D4 − C0, brier: +0.0002 [-0.0037, +0.0041], lower in 7/10

Reference logits reused from Phase 4b: PASS.
Validation results only; supplementary to the pre-defined rule; 95 % intervals describe training variability on the fixed validation split.
