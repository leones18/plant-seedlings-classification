# Paper-ready results – class balancing with ten seeds (Phase 3, extended)

**Status:** validation results only (pinned grouped split, 950 images). Supplementary analysis decided after the three-seed results were known: not preregistered, not confirmatory. No independent test result and no statistical significance may be claimed. All numbers are checked against the original run files (paper_assets/report_verification_phase3_extended.md).

## Method paragraph

We compared inverse-frequency weighted cross-entropy and inverse-frequency weighted random sampling with an unbalanced baseline for EfficientNet-B0 and ConvNeXt-Tiny (ImageNet pretrained), using ten seeds per configuration (60 runs) on a fixed grouped split (3,800 training, 950 validation images, 12 classes; 177 to 523 training images per class). All other settings were identical within an architecture. We report the mean ± standard deviation over seeds and paired per-seed differences to the baseline with t-based 95 % intervals, which describe training variability on this validation set only. A configuration was to be selected if its mean macro-F1 gain was at least 0.25 points, positive in at least 7 of 10 seeds, without a mean accuracy loss above 0.5 points or a loss of macro-F1 on a stricter subset. The study was extended from three to ten seeds after the three-seed results had been observed.

## Results paragraphs

Neither balancing method met the selection rule on either architecture (Table A). The unbalanced ConvNeXt-Tiny reached the highest mean accuracy (98.39 %) and macro-F1 (98.22 ± 0.14 %). On ConvNeXt-Tiny, weighted loss and weighted sampling changed macro-F1 by −0.26 (95 % interval [−0.42, −0.09]) and −0.24 points ([−0.53, +0.05]) and exceeded the baseline in 1 and 3 of 10 seeds. On EfficientNet-B0 the changes were +0.04 ([−0.45, +0.52]) and +0.10 points ([−0.21, +0.42]); leaving out a single early-stopped baseline run turns both means slightly negative (−0.10 and −0.02; post-hoc check).

The seed-to-seed standard deviation of macro-F1 estimated from ten seeds was larger than from three seeds for five of the six configurations, e.g. 0.49 versus 0.17 points for the EfficientNet-B0 baseline. Black-grass and Loose Silky-bent remained the dominant confusion. Weighted loss on EfficientNet-B0 reduced Black-grass images predicted as Loose Silky-bent (−1.00 per run) but increased the reverse error on average (+1.60), and Black-grass F1 changed by −0.71 points. 4 validation images were misclassified by all 60 runs.

## Table A – six configurations, ten seeds (mean ± SD, %)

| Configuration | Accuracy | Macro-F1 | Minority recall | Black-grass F1 |
|---|---|---|---|---|
| B0 EfficientNet-B0, baseline | 97.92 ± 0.48 | 97.71 ± 0.49 | 96.93 ± 0.46 | 89.20 ± 2.39 |
| B1 EfficientNet-B0, weighted loss | 97.96 ± 0.40 | 97.75 ± 0.46 | 97.42 ± 0.60 | 88.49 ± 2.44 |
| B2 EfficientNet-B0, weighted sampler | 98.02 ± 0.25 | 97.81 ± 0.29 | 96.85 ± 0.49 | 89.94 ± 2.71 |
| C0 ConvNeXt-Tiny, baseline | 98.39 ± 0.11 | 98.22 ± 0.14 | 97.68 ± 0.46 | 92.04 ± 0.63 |
| B3 ConvNeXt-Tiny, weighted loss | 98.19 ± 0.28 | 97.96 ± 0.27 | 97.52 ± 0.39 | 90.65 ± 1.92 |
| B4 ConvNeXt-Tiny, weighted sampler | 98.15 ± 0.33 | 97.98 ± 0.39 | 97.44 ± 0.67 | 90.34 ± 2.31 |

## Table B – paired macro-F1 difference to the baseline (percentage points)

| Comparison | Seeds 0–2 | Higher (of 3) | Seeds 0–9 | 95 % interval (0–9) | Higher (of 10) | Selected |
|---|---|---|---|---|---|---|
| B1−B0 | +0.13 | 2 | +0.04 | [−0.45, +0.52] | 5 | no |
| B2−B0 | −0.09 | 1 | +0.10 | [−0.21, +0.42] | 5 | no |
| B3−C0 | −0.28 | 0 | −0.26 | [−0.42, −0.09] | 1 | no |
| B4−C0 | −0.13 | 1 | −0.24 | [−0.53, +0.05] | 3 | no |

## Discussion and limitations (short)

The class imbalance is moderate and the main error is a confusion between two similar grasses, which frequency-based reweighting does not target directly; this explanation was not tested. Limitations: validation data only, also used for checkpoint selection; one split; exploratory extension; no multiplicity adjustment; one weighting rule per method.

## Figure recommendations for the eight-page paper

1. **Main figure:** `fig19_p3x_three_vs_ten` (paired differences, three versus ten seeds), full width. It carries the central result.
2. **Second figure, if space allows:** `fig16_p3x_main_results` (all seeds, mean ± SD), full width; otherwise rely on Table A.
3. **Error analysis, optional:** `fig26_p3x_bg_lsb_errors` (small, one column).
4. **Supplement only:** `fig18`, `fig21`, `fig22`, `fig25`, `fig27`, `fig28`.

Suggested caption for the main figure: “Mean paired difference to the unbalanced baseline of the same architecture, with 95 % intervals over training seeds (validation split). Seeds 3–9 were added after the results of seeds 0–2 had been observed.”

## Wording

- Write “on the validation split”, never “test performance” or “generalises”.
- Write “did not meet the pre-defined selection rule”, not “has no effect”.
- Do not write “significant”; give the difference, the interval and the number of seeds.
- Call the ten-seed analysis “supplementary”; mention that it was decided after the first results.
