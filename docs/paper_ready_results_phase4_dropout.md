# Paper-ready results: Phase 4c classifier dropout (validation only)

Numbers are mean ± SD over ten seeds on the validation split (percent unless stated); differences are paired against the reference of the same architecture. Calibration and fitting are secondary.

## Result

For EfficientNet-B0 no classifier-dropout arm satisfies the pre-defined rule; the reference A2 is kept. For ConvNeXt-Tiny no classifier-dropout arm satisfies the pre-defined rule; the reference C0 is kept. For D1 the rise of the validation loss after its minimum is not distinguishable from A2; it shows no signs of underfitting by the pre-declared rule. For D2 the rise of the validation loss after its minimum is not distinguishable from A2; it shows no signs of underfitting by the pre-declared rule. For D3 the rise of the validation loss after its minimum is not distinguishable from C0; it shows no signs of underfitting by the pre-declared rule. For D4 the rise of the validation loss after its minimum is not distinguishable from C0; it shows no signs of underfitting by the pre-declared rule.

## Table A – six configurations, ten seeds

| Configuration | Accuracy | Macro-F1 | Minority recall | Black-grass F1 | ECE | NLL |
|---|---|---|---|---|---|---|
| A2 CutMix reference (EfficientNet-B0) | 98.45 ± 0.33 | 98.38 ± 0.37 | 97.76 ± 0.55 | 91.95 ± 2.36 | 0.0195 ± 0.0070 | 0.0853 ± 0.0081 |
| D1 A2 + dropout 0.2 (EfficientNet-B0) | 98.54 ± 0.21 | 98.46 ± 0.23 | 97.87 ± 0.41 | 92.66 ± 1.54 | 0.0185 ± 0.0083 | 0.0826 ± 0.0074 |
| D2 A2 + dropout 0.4 (EfficientNet-B0) | 98.24 ± 0.40 | 98.12 ± 0.41 | 97.30 ± 0.55 | 90.27 ± 1.77 | 0.0280 ± 0.0154 | 0.0955 ± 0.0214 |
| C0 baseline reference (ConvNeXt-Tiny) | 98.39 ± 0.11 | 98.22 ± 0.14 | 97.68 ± 0.46 | 92.04 ± 0.63 | 0.0114 ± 0.0019 | 0.0812 ± 0.0055 |
| D3 C0 + dropout 0.2 (ConvNeXt-Tiny) | 98.42 ± 0.19 | 98.27 ± 0.21 | 97.78 ± 0.26 | 92.15 ± 1.43 | 0.0106 ± 0.0023 | 0.0781 ± 0.0058 |
| D4 C0 + dropout 0.4 (ConvNeXt-Tiny) | 98.40 ± 0.18 | 98.21 ± 0.20 | 97.75 ± 0.61 | 91.59 ± 1.08 | 0.0116 ± 0.0064 | 0.0795 ± 0.0092 |

## Table B – paired differences to the reference (points; calibration and loss unscaled)

| Comparison | Macro-F1 difference | 95 % interval | Higher (of 10) | ECE difference | Rise of the validation loss | Decision |
|---|---|---|---|---|---|---|
| D1−A2 | +0.08 | [−0.29, +0.45] | 5 | −0.0010 [−0.0088, +0.0067] | −0.0050 [−0.0106, +0.0006] | not selected |
| D2−A2 | −0.26 | [−0.61, +0.09] | 1 | +0.0086 [−0.0042, +0.0213] | −0.0031 [−0.0087, +0.0026] | not selected |
| D3−C0 | +0.05 | [−0.07, +0.17] | 7 | −0.0009 [−0.0033, +0.0016] | −0.0001 [−0.0057, +0.0056] | not selected |
| D4−C0 | 0.00 | [−0.16, +0.16] | 5 | +0.0001 [−0.0043, +0.0046] | +0.0021 [−0.0095, +0.0136] | not selected |

## Wording

- Write “on the validation split”, never “test performance” or “generalises”.
- Write “did not meet the pre-defined selection rule”, not “has no effect”.
- Do not write “significant”; give the difference, the interval and the number of seeds.
- Say “classifier dropout with p = 0.2 / 0.4 before the final linear layer”, never “dropout helps / hurts” in general; stochastic depth was not studied.
- p is the drop probability; Srivastava et al. use the retention probability (one minus p).
- Fitting statements are descriptive and rest on the validation curves; do not read training-mode metrics as a measure of fit.

## Figure recommendations for the eight-page paper

1. **Main figure:** `fig54_p4do_paired_intervals` (paired differences, six metrics).
2. **Fitting figure, if space allows:** `fig63_p4do_fitting`.
3. **Supplement only:** `fig53`, `fig55`–`fig62`.

## References

- Srivastava et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15.
- Tan and Le (2019). EfficientNet. ICML. arXiv:1905.11946.
- Liu et al. (2022). A ConvNet for the 2020s. CVPR. arXiv:2201.03545.
- Huang et al. (2016). Deep Networks with Stochastic Depth. ECCV. arXiv:1603.09382.
- Yun et al. (2019). CutMix. ICCV. arXiv:1905.04899.
- Guo et al. (2017). On Calibration of Modern Neural Networks. ICML. arXiv:1706.04599.
