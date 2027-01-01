# Phase 4d – weight decay, ten seeds (validation only)

- A2: macro-F1 98.38 ± 0.37 (median 98.41, min 97.50, max 98.90), n = 10
- W1: macro-F1 98.15 ± 0.79 (median 98.33, min 96.05, max 98.79), n = 10
- W2: macro-F1 97.33 ± 1.14 (median 97.78, min 95.18, max 98.17), n = 10
- C0: macro-F1 98.22 ± 0.14 (median 98.19, min 97.96, max 98.42), n = 10
- W3: macro-F1 98.15 ± 0.22 (median 98.18, min 97.78, max 98.43), n = 10
- W4: macro-F1 95.60 ± 0.48 (median 95.41, min 95.05, max 96.46), n = 10

- W1 − A2: -0.23 [-0.79, +0.33] points, higher in 5/10
- W2 − A2: -1.05 [-1.85, -0.25] points, higher in 0/10
- W3 − C0: -0.07 [-0.19, +0.06] points, higher in 2/10
- W4 − C0: -2.62 [-3.00, -2.24] points, higher in 0/10

- EfficientNet-B0: **none (keep A2)** — W1: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail; W2: mean_gain fail, positive_seeds fail, accuracy_guard fail, strict_guard fail
- ConvNeXt-Tiny: **none (keep C0)** — W3: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail; W4: mean_gain fail, positive_seeds fail, accuracy_guard fail, strict_guard fail

Fitting (descriptive, pre-declared rules):
- W1 − A2: overfitting not distinguishable; underfitting signs: no
- W2 − A2: overfitting not distinguishable; underfitting signs: no
- W3 − C0: overfitting not distinguishable; underfitting signs: no
- W4 − C0: overfitting more; underfitting signs: yes

Treatment check (descriptive): shrinkage by the decay alone up to the best epoch, and norm of the backbone weights of the best checkpoint:
- A2: wd 0.0001, shrinkage 0.0169 % (total 0.0181 %), norm 156.01
- W1: wd 0.05, shrinkage 7.75 % (total 8.46 %), norm 144.15
- W2: wd 0.5, shrinkage 52.7 % (total 57.8 %), norm 76.37
- C0: wd 0.0001, shrinkage 0.00167 % (total 0.00181 %), norm 526.74
- W3: wd 0.5, shrinkage 7.65 % (total 8.51 %), norm 486.56
- W4: wd 5, shrinkage 29.1 % (total 48.9 %), norm 374.04

Secondary (calibration, descriptive, never part of the decision), paired difference to the reference [95 % interval]:
- W1 − A2, ece: +0.0033 [-0.0107, +0.0172], lower in 6/10
- W1 − A2, nll: +0.0087 [-0.0139, +0.0314], lower in 6/10
- W1 − A2, brier: +0.0036 [-0.0066, +0.0137], lower in 4/10
- W2 − A2, ece: +0.0109 [-0.0057, +0.0275], lower in 5/10
- W2 − A2, nll: +0.0295 [-0.0042, +0.0633], lower in 4/10
- W2 − A2, brier: +0.0151 [+0.0004, +0.0297], lower in 1/10
- W3 − C0, ece: -0.0009 [-0.0024, +0.0005], lower in 6/10
- W3 − C0, nll: -0.0017 [-0.0047, +0.0012], lower in 7/10
- W3 − C0, brier: +0.0003 [-0.0020, +0.0027], lower in 5/10
- W4 − C0, ece: +0.0332 [+0.0275, +0.0388], lower in 0/10
- W4 − C0, nll: +0.0730 [+0.0645, +0.0816], lower in 0/10
- W4 − C0, brier: +0.0351 [+0.0306, +0.0397], lower in 0/10

Reference logits reused from Phase 4b: PASS.
Validation results only; supplementary to the pre-defined rule; 95 % intervals describe training variability on the fixed validation split.
