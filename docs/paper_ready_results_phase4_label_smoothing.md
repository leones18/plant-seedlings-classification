# Paper-ready results: Phase 4b label smoothing (validation only)

Numbers are mean ± SD over ten seeds on the validation split (percent unless stated); differences are paired against the reference of the same architecture. Calibration is secondary.

## Result

For EfficientNet-B0 no label-smoothing arm satisfies the pre-defined rule; the reference A2 is kept. For ConvNeXt-Tiny no label-smoothing arm satisfies the pre-defined rule; the reference C0 is kept. L1 shows signs of excessive target smoothing: it is underconfident on average and its ECE is higher than that of A2; its NLL is higher (the 95 % interval excludes zero). L2 shows signs of excessive target smoothing: it is underconfident on average and its ECE is higher than that of A2; its NLL is higher (the 95 % interval excludes zero).

## Table A – six configurations, ten seeds

| Configuration | Accuracy | Macro-F1 | Minority recall | Black-grass F1 | ECE | NLL |
|---|---|---|---|---|---|---|
| A2 CutMix reference (EfficientNet-B0) | 98.45 ± 0.33 | 98.38 ± 0.37 | 97.76 ± 0.55 | 91.95 ± 2.36 | 0.0195 ± 0.0070 | 0.0853 ± 0.0081 |
| L1 A2 + LS 0.05 (EfficientNet-B0) | 98.42 ± 0.37 | 98.35 ± 0.39 | 97.71 ± 0.55 | 91.72 ± 2.34 | 0.0874 ± 0.0121 | 0.1510 ± 0.0187 |
| L2 A2 + LS 0.10 (EfficientNet-B0) | 98.43 ± 0.32 | 98.38 ± 0.31 | 97.87 ± 0.41 | 91.94 ± 1.82 | 0.1347 ± 0.0063 | 0.2019 ± 0.0063 |
| C0 baseline reference (ConvNeXt-Tiny) | 98.39 ± 0.11 | 98.22 ± 0.14 | 97.68 ± 0.46 | 92.04 ± 0.63 | 0.0114 ± 0.0019 | 0.0812 ± 0.0055 |
| L3 C0 + LS 0.05 (ConvNeXt-Tiny) | 98.43 ± 0.18 | 98.26 ± 0.18 | 97.58 ± 0.47 | 91.53 ± 1.48 | 0.0490 ± 0.0047 | 0.1159 ± 0.0052 |
| L4 C0 + LS 0.10 (ConvNeXt-Tiny) | 98.39 ± 0.22 | 98.22 ± 0.24 | 97.61 ± 0.65 | 92.20 ± 2.14 | 0.0955 ± 0.0055 | 0.1618 ± 0.0075 |

## Table B – paired differences to the reference (points; calibration unscaled)

| Comparison | Macro-F1 difference | 95 % interval | Higher (of 10) | ECE difference | Decision |
|---|---|---|---|---|---|
| L1−A2 | −0.03 | [−0.36, +0.30] | 7 | +0.0680 [+0.0566, +0.0794] | not selected |
| L2−A2 | 0.00 | [−0.29, +0.28] | 5 | +0.1152 [+0.1093, +0.1212] | not selected |
| L3−C0 | +0.05 | [−0.14, +0.23] | 6 | +0.0376 [+0.0332, +0.0420] | not selected |
| L4−C0 | 0.00 | [−0.22, +0.23] | 6 | +0.0841 [+0.0794, +0.0887] | not selected |

## Wording

- Write “on the validation split”, never “test performance” or “generalises”.
- Write “did not meet the pre-defined selection rule”, not “has no effect”.
- Do not write “significant”; give the difference, the interval and the number of seeds.
- Calibration statements are descriptive: say “ECE was lower / higher”, and only when the interval excludes zero.
- Say “label smoothing with ε = 0.05 / 0.10 on two fixed configurations”, never “label smoothing helps / hurts” in general.

## Figure recommendations for the eight-page paper

1. **Main figure:** `fig44_p4ls_paired_intervals` (paired differences, six metrics).
2. **Calibration figure, if space allows:** `fig47_p4ls_reliability_diagrams`.
3. **Supplement only:** `fig43`, `fig45`, `fig46`, `fig48`–`fig52`.

## References

- Szegedy et al. (2016). Rethinking the Inception Architecture for Computer Vision. CVPR. arXiv:1512.00567.
- Müller et al. (2019). When Does Label Smoothing Help? NeurIPS. arXiv:1906.02629.
- Yun et al. (2019). CutMix. ICCV. arXiv:1905.04899.
- Zhang et al. (2018). mixup. ICLR. arXiv:1710.09412.
- Guo et al. (2017). On Calibration of Modern Neural Networks. ICML. arXiv:1706.04599.
- Thulasidasan et al. (2019). On Mixup Training. NeurIPS. arXiv:1905.11001.
- Liu et al. (2022). A ConvNet for the 2020s. CVPR. arXiv:2201.03545.
- Touvron et al. (2021). Training data-efficient image transformers & distillation through attention. ICML. arXiv:2012.12877.
