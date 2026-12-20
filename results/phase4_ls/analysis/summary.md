# Phase 4b – label smoothing, ten seeds (validation only)

- A2: macro-F1 98.38 ± 0.37 (median 98.41, min 97.50, max 98.90), n = 10
- L1: macro-F1 98.35 ± 0.39 (median 98.45, min 97.55, max 98.73), n = 10
- L2: macro-F1 98.38 ± 0.31 (median 98.40, min 97.79, max 98.83), n = 10
- C0: macro-F1 98.22 ± 0.14 (median 98.19, min 97.96, max 98.42), n = 10
- L3: macro-F1 98.26 ± 0.18 (median 98.26, min 97.96, max 98.52), n = 10
- L4: macro-F1 98.22 ± 0.24 (median 98.27, min 97.85, max 98.54), n = 10

- L1 − A2: -0.03 [-0.36, +0.30] points, higher in 7/10
- L2 − A2: -0.00 [-0.29, +0.28] points, higher in 5/10
- L3 − C0: +0.05 [-0.14, +0.23] points, higher in 6/10
- L4 − C0: +0.00 [-0.22, +0.23] points, higher in 6/10

- EfficientNet-B0: **none (keep A2)** — L1: mean_gain fail, positive_seeds pass, accuracy_guard pass, strict_guard fail; L2: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail
- ConvNeXt-Tiny: **none (keep C0)** — L3: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard pass; L4: mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard pass

Secondary (calibration, descriptive, never part of the decision), paired difference to the reference [95 % interval]:
- L1 − A2, ece: +0.0680 [+0.0566, +0.0794], lower in 0/10
- L1 − A2, nll: +0.0657 [+0.0491, +0.0824], lower in 0/10
- L1 − A2, brier: +0.0098 [+0.0025, +0.0170], lower in 1/10
- L2 − A2, ece: +0.1152 [+0.1093, +0.1212], lower in 0/10
- L2 − A2, nll: +0.1167 [+0.1101, +0.1232], lower in 0/10
- L2 − A2, brier: +0.0208 [+0.0176, +0.0240], lower in 0/10
- L3 − C0, ece: +0.0376 [+0.0332, +0.0420], lower in 0/10
- L3 − C0, nll: +0.0347 [+0.0294, +0.0400], lower in 0/10
- L3 − C0, brier: +0.0021 [-0.0012, +0.0055], lower in 4/10
- L4 − C0, ece: +0.0841 [+0.0794, +0.0887], lower in 0/10
- L4 − C0, nll: +0.0806 [+0.0733, +0.0879], lower in 0/10
- L4 − C0, brier: +0.0098 [+0.0054, +0.0142], lower in 0/10

Validation results only; supplementary to the pre-defined rule; 95 % intervals describe training variability on the fixed validation split.
