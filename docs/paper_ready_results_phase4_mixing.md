# Paper-ready results – MixUp and CutMix (Phase 4)

**Status:** validation results only (pinned grouped split, 950 images). Two specific fixed configurations are compared with the unmixed baselines; no tuning, no test result, no claim of general superiority and no statistical significance. All numbers are checked against the original run files (paper_assets/report_verification_phase4.md).

## Method paragraph

We compared MixUp (Zhang et al., 2018; interpolation of pixel values with mixing coefficient λ ~ Beta(α, α), α = 0.2, applied to every batch) and CutMix (Yun et al., 2019; replacement of a rectangular patch, the fraction of replaced pixels is 1 − λ, λ ~ Beta(1, 1), applied to half of the batches) with the unmixed baselines for EfficientNet-B0 and ConvNeXt-Tiny (ImageNet pretrained, fine-tuned for 30 epochs with AdamW, cosine schedule, early stopping on validation macro-F1, patience 7), using ten seeds per configuration (60 runs) on a fixed grouped split (3,800 training and 950 validation images). Each method run shares images, augmentation and initialisation with the baseline run of the same seed; mixing uses an independent random generator. Methods are compared with the baseline by paired differences per seed with t-based 95 % intervals. A method is selected if it improves mean macro-F1 by at least 0.25 points, in at least 7 of 10 seeds, without losing more than 0.5 points of accuracy or any macro-F1 on the strict subset; this rule was fixed before the runs.

## Results paragraphs

On EfficientNet-B0, CutMix reached a macro-F1 of 98.38 ± 0.37 % against 97.71 ± 0.49 % for the baseline (paired difference +0.66 points, 95 % interval [+0.28, +1.05], higher in 9 of 10 seeds) and raised the mean recall of the seven minority classes from 96.93 % to 97.76 %. The gain stayed above +0.52 points when any seed was left out, and CutMix was selected. MixUp improved by +0.26 points [−0.11, +0.63]; it met the rule narrowly but depends on one seed (+0.10 points without it) and is flagged fragile.

On ConvNeXt-Tiny both methods stayed within a few tenths of a point of the baseline (MixUp +0.21 points [+0.06, +0.35], CutMix +0.17 points [+0.04, +0.30]; higher in 9 and 8 of 10 seeds). The gains were below the pre-defined threshold of 0.25 points, so the baseline was kept. The best epoch lay in the last three epochs in 6 of 10 B0 runs but in at most 2 of 10 runs of any mixing configuration, and early stopping did not end the mixing runs more often than the baselines on ConvNeXt-Tiny (3 and 7 against 7 of 10): the data show no need for a longer training budget. Black-grass and Loose Silky-bent remained the dominant confusion (78 of 147 errors of A2 over ten seeds), and 4 validation images were misclassified by all 60 runs.

## Table A – six configurations, ten seeds (mean ± SD, %)

| Configuration | Accuracy | Macro-F1 | Minority recall | Black-grass F1 |
|---|---|---|---|---|
| B0 baseline (EfficientNet-B0) | 97.92 ± 0.48 | 97.71 ± 0.49 | 96.93 ± 0.46 | 89.20 ± 2.39 |
| A1 MixUp (EfficientNet-B0) | 98.16 ± 0.17 | 97.97 ± 0.20 | 97.21 ± 0.42 | 91.17 ± 1.67 |
| A2 CutMix (EfficientNet-B0) | 98.45 ± 0.33 | 98.38 ± 0.37 | 97.76 ± 0.55 | 91.95 ± 2.36 |
| C0 baseline (ConvNeXt-Tiny) | 98.39 ± 0.11 | 98.22 ± 0.14 | 97.68 ± 0.46 | 92.04 ± 0.63 |
| A3 MixUp (ConvNeXt-Tiny) | 98.56 ± 0.11 | 98.42 ± 0.14 | 97.63 ± 0.21 | 92.29 ± 1.30 |
| A4 CutMix (ConvNeXt-Tiny) | 98.54 ± 0.12 | 98.39 ± 0.14 | 97.84 ± 0.34 | 91.80 ± 0.86 |

## Table B – paired macro-F1 difference to the baseline (percentage points)

| Comparison | Mean difference | 95 % interval | Higher (of 10) | Mean without most influential seed | Selected |
|---|---|---|---|---|---|
| A1−B0 | +0.26 | [−0.11, +0.63] | 8 | +0.10 | no |
| A2−B0 | +0.66 | [+0.28, +1.05] | 9 | +0.52 | yes (CutMix on EfficientNet-B0) |
| A3−C0 | +0.21 | [+0.06, +0.35] | 9 | +0.16 | no |
| A4−C0 | +0.17 | [+0.04, +0.30] | 8 | +0.12 | no |

## Discussion and limitations (short)

Mixing acts as a regulariser; on the weaker EfficientNet-B0 baseline CutMix helped consistently, on the stronger ConvNeXt-Tiny baseline the effect was too small to pass the pre-defined rule. Limitations: validation data only, also used for checkpoint selection; one split; one fixed parameter setting per method (the CutMix probability of 0.5 is a design choice); baselines from earlier sessions; no multiplicity adjustment; no test result.

## Figure recommendations for the eight-page paper

1. **Main figure:** `fig31_p4_paired_intervals` (paired differences, six metrics), full width, or `fig32_p4_seed_sets` if only macro-F1 is shown.
2. **Second figure, if space allows:** `fig29_p4_main_results` (all seeds, mean ± SD); otherwise rely on Table A.
3. **Training length, optional:** `fig40_p4_training_dynamics` (one column).
4. **Supplement only:** `fig30`, `fig33`–`fig39`, `fig41`, `fig42`.

Suggested caption for the main figure: “Paired difference to the unmixed baseline of the same architecture, with 95 % intervals over training seeds (validation split). MixUp interpolates pixel values; CutMix replaces a patch.”

## Wording

- Write “on the validation split”, never “test performance” or “generalises”.
- Write “did not meet the pre-defined selection rule”, not “has no effect”.
- Do not write “significant”; give the difference, the interval and the number of seeds.
- Say “MixUp interpolates pixel values (mixing coefficient λ)” and “CutMix replaces a patch (1 − λ is the fraction replaced)”; do not describe CutMix as blending.
- Say “two fixed configurations”, never “MixUp is better than CutMix” or the reverse in general.

## References

- Zhang et al. (2018). mixup: Beyond Empirical Risk Minimization. ICLR. arXiv:1710.09412.
- Yun et al. (2019). CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features. ICCV. arXiv:1905.04899.
