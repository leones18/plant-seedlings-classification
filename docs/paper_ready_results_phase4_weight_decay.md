# Paper-ready results: Phase 4d weight decay (validation only)

Numbers are mean ± SD over ten seeds on the validation split (percent unless stated); differences are paired against the reference of the same architecture. Calibration and fitting are secondary.

## Result

For EfficientNet-B0 no weight-decay arm satisfies the pre-defined rule; the reference A2 is kept. For ConvNeXt-Tiny no weight-decay arm satisfies the pre-defined rule; the reference C0 is kept. For W1 the rise of the validation loss after its minimum is not distinguishable from A2; it shows no signs of underfitting by the pre-declared rule. For W2 the rise of the validation loss after its minimum is not distinguishable from A2; it shows no signs of underfitting by the pre-declared rule. For W3 the rise of the validation loss after its minimum is not distinguishable from C0; it shows no signs of underfitting by the pre-declared rule. For W4 the validation loss rises more after its minimum than in C0 (more overfitting by the pre-declared rule); it shows signs of underfitting (higher minimum validation loss and lower best macro-F1 than the reference, both intervals excluding zero). Both labels together mean that W4 loses fit: its training loss is higher than that of C0 as well, so the rise of the validation loss is not memorisation (report, Section 7.3).

## Table A – six configurations, ten seeds

| Configuration | Accuracy | Macro-F1 | Minority recall | Black-grass F1 | ECE | NLL |
|---|---|---|---|---|---|---|
| A2 CutMix reference (EfficientNet-B0) | 98.45 ± 0.33 | 98.38 ± 0.37 | 97.76 ± 0.55 | 91.95 ± 2.36 | 0.0195 ± 0.0070 | 0.0853 ± 0.0081 |
| W1 A2 + wd 0.05 (EfficientNet-B0) | 98.22 ± 0.75 | 98.15 ± 0.79 | 97.41 ± 0.84 | 91.13 ± 4.40 | 0.0227 ± 0.0163 | 0.0940 ± 0.0294 |
| W2 A2 + wd 0.5 (EfficientNet-B0) | 97.52 ± 1.07 | 97.33 ± 1.14 | 96.08 ± 1.43 | 86.26 ± 4.43 | 0.0304 ± 0.0195 | 0.1148 ± 0.0458 |
| C0 baseline reference (ConvNeXt-Tiny) | 98.39 ± 0.11 | 98.22 ± 0.14 | 97.68 ± 0.46 | 92.04 ± 0.63 | 0.0114 ± 0.0019 | 0.0812 ± 0.0055 |
| W3 C0 + wd 0.5 (ConvNeXt-Tiny) | 98.33 ± 0.20 | 98.15 ± 0.22 | 97.45 ± 0.52 | 91.28 ± 1.62 | 0.0105 ± 0.0012 | 0.0795 ± 0.0051 |
| W4 C0 + wd 5.0 (ConvNeXt-Tiny) | 96.13 ± 0.42 | 95.60 ± 0.48 | 93.72 ± 0.78 | 77.75 ± 3.01 | 0.0446 ± 0.0076 | 0.1542 ± 0.0106 |

## Table B – paired differences to the reference (points; calibration and loss unscaled)

| Comparison | Macro-F1 difference | 95 % interval | Higher (of 10) | ECE difference | Rise of the validation loss | Decision |
|---|---|---|---|---|---|---|
| W1−A2 | −0.23 | [−0.79, +0.33] | 5 | +0.0033 [−0.0107, +0.0172] | +0.0009 [−0.0107, +0.0126] | not selected |
| W2−A2 | −1.05 | [−1.85, −0.25] | 0 | +0.0109 [−0.0057, +0.0275] | +0.0058 [−0.0235, +0.0351] | not selected |
| W3−C0 | −0.07 | [−0.19, +0.06] | 2 | −0.0009 [−0.0024, +0.0005] | +0.0005 [−0.0061, +0.0071] | not selected |
| W4−C0 | −2.62 | [−3.00, −2.24] | 0 | +0.0332 [+0.0275, +0.0388] | +0.0726 [+0.0402, +0.1050] | not selected |

## Wording

- Write “on the validation split”, never “test performance” or “generalises”.
- Write “did not meet the pre-defined selection rule”, not “has no effect”.
- Do not write “significant”; give the difference, the interval and the number of seeds.
- Say “AdamW weight decay on all trainable parameters”, and give lr × weight decay next to the nominal value, because the nominal values of the two architectures are not comparable.
- Say that the references are practically undecayed; do not call them “regularised with weight decay 0.0001”.
- Fitting statements are descriptive and rest on the validation curves; do not read training-mode metrics as a measure of fit.

## Figure recommendations for the eight-page paper

1. **Main figure:** `fig65_p4wd_paired_intervals` (paired differences, six metrics).
2. **Treatment figure, if space allows:** `fig75_p4wd_treatment`.
3. **Supplement only:** `fig64`, `fig66`–`fig74`, `fig76`.

## References

- Loshchilov and Hutter (2019). Decoupled Weight Decay Regularization. ICLR. arXiv:1711.05101.
- Li et al. (2018). Explicit Inductive Bias for Transfer Learning with Convolutional Networks. ICML. arXiv:1802.01483.
- D'Angelo et al. (2024). Why Do We Need Weight Decay in Modern Deep Learning? NeurIPS. arXiv:2310.04415.
- Tan and Le (2019). EfficientNet. ICML. arXiv:1905.11946.
- Liu et al. (2022). A ConvNet for the 2020s. CVPR. arXiv:2201.03545.
- Yun et al. (2019). CutMix. ICCV. arXiv:1905.04899.
- Guo et al. (2017). On Calibration of Modern Neural Networks. ICML. arXiv:1706.04599.
