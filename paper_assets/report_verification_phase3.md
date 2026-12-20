# Phase 3 report verification: PASS

50/50 checks PASS for `docs/Phase_3_Experimental_Results.docx` (SHA-256 868509a8473309b0) and `.pdf` (cfac64416f0bf807).

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | data values | 1307 data values recomputed from the original files equal the text inserted into the report | [] |
| PASS | data values | the 1871 text runs of the DOCX are exactly the recorded runs, in order | 1871 vs 1871; first difference at None |
| PASS | data values | all 1307 placed values stand at their recorded positions; each verified value appears in the document | [] |
| PASS | literal numbers | no digit outside data values and listed identifiers / constants | [] |
| PASS | constants | image size, augmentation, optimiser, schedule, patience, learning rates, weights = all 18 run configs |  |
| PASS | constants | software versions in the text = environment.json of all 18 runs |  |
| PASS | constants | criteria +0.25 points, 2 of 3 seeds, 0.5 points, strict >= 0 = selection_criteria.yaml |  |
| PASS | constants | tolerances 1e-5 and 0.002 = scripts/phase3_preflight.py |  |
| PASS | constants | strict subset = validation images with nearest-training cosine < 0.95 |  |
| PASS | statements | “None of the four balanced arms met the pre-defined criteria” |  |
| PASS | statements | “all four arms already fail the mean-gain criterion” |  |
| PASS | statements | “two baselines level: none qualifies also under the three-of-three draft” |  |
| PASS | statements | “C0 has the highest mean macro-F1 of the six arms” |  |
| PASS | statements | “Only B1 raised mean minority-class recall” |  |
| PASS | statements | “Both balanced arms were lower than C0 on average in all ten scores” |  |
| PASS | statements | “lower on average in macro-F1” |  |
| PASS | statements | “highest single-run macro-F1 of the study” |  |
| PASS | statements | “its other two seeds were below C0” |  |
| PASS | statements | “far more stable across seeds” |  |
| PASS | statements | “larger macro-F1 spread than the weighted loss” |  |
| PASS | statements | “reached its best epoch earlier on average” |  |
| PASS | statements | “lower total training time of B4 follows from fewer epochs” |  |
| PASS | statements | “flattens at a similar level within each architecture” |  |
| PASS | statements | “Charlock and Small-flowered Cranesbill show no change in mean recall” |  |
| PASS | statements | “largest change of mean recall is that of Common wheat under B2” |  |
| PASS | statements | “is the largest group of errors in every arm” |  |
| PASS | statements | “two largest pairs are the two directions” |  |
| PASS | statements | “B1 moved errors from one direction to the other” |  |
| PASS | statements | “Black-grass F1 fell in both arms” |  |
| PASS | statements | “so none of those has a training neighbour” |  |
| PASS | statements | “that almost every run misses, with or without balancing” |  |
| PASS | statements | “mainly through Black-grass recall” |  |
| PASS | statements | “On ConvNeXt-Tiny both strategies were lower on average in every reported score” |  |
| PASS | statements | “it is rare but not the rarest class” |  |
| PASS | statements | “class frequency alone does not predict difficulty” |  |
| PASS | statements | “recognised almost completely by the baselines” |  |
| PASS | statements | “more than half of the Loose Silky-bent images are not seen” |  |
| PASS | statements | “observed means per class lie close to it” |  |
| PASS | statements | “raised minority-class recall in every seed” |  |
| PASS | statements | “about a seventh of the parameters” |  |
| PASS | statements | “without a failed run or a missing artefact” |  |
| PASS | statements | “Both full notebooks embed identical code” |  |
| PASS | statements | no claim of statistical significance or test performance (only explicit negations) |  |
| PASS | files | DOCX: zip integrity |  |
| PASS | files | DOCX: 20 XML parts well-formed, required parts present | [] |
| PASS | files | DOCX: the 7 embedded images are byte-identical to the 7 Phase-3 figure PNGs |  |
| PASS | files | DOCX: 22 tables, every row has the column count of its header | 22 |
| PASS | files | DOCX: opens in an independent reader (macOS textutil) |  |
| PASS | files | PDF: readable, 20-30 pages, no empty page | 23 pages |
| PASS | files | PDF: every one of the 1475 DOCX text runs containing a number is present in the PDF text (1 matched word by word because the extraction reorders its lines) | [] |

Phrases allowed to contain literal digits:

- identifier: file or folder path
- identifier: file name
- identifier: Kaggle notebook / backup folder
- identifier: asset prefix
- identifier: split fingerprint
- identifier: cross-reference
- identifier: arm, smoke version, split, phase
- identifier: model, metric, hardware, hash names
- seeds of the design
- number of seeds / criterion counts
- statistics notation
- equation notation
- equation label
- heading number
- date
- constant: image size
- constant: augmentation
- constant: optimisation
- constant: software versions
- constant: strict-subset threshold
- constant: selection criteria
- constant: check tolerances
- choice: persistence threshold
- proposal: resolution range
