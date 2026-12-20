# Phase 4c – independent verification of 60 runs: PASS

1949/1949 checks PASS (`scripts/verify_phase4do_results.py`; per-run tolerance 1e-12, aggregates and calibration 1e-9).

| Group | Passed | Total |
|---|---:|---:|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 7 | 7 |
| experimental conditions | 240 | 240 |
| integrity and identity | 220 | 220 |
| dropout records | 100 | 100 |
| validation logits | 260 | 260 |
| reused reference logits (Phase 4b) | 82 | 82 |
| checkpoints | 60 | 60 |
| Kaggle gates, logs and sources | 108 | 108 |
| criteria | 3 | 3 |
| cross-check of the analysis files | 9 | 9 |
| calibration analysis (secondary) | 8 | 8 |
| fitting analysis (descriptive) | 4 | 4 |
| earlier artifacts | 3 | 3 |

## Not verifiable locally

- Inference on the validation images was not repeated locally: the image data are not stored locally. The logits of the new runs are those written by the training runs; the logits of the 20 reference runs are the ones recovered inside the Phase-4b Kaggle sessions from the saved checkpoints and reused (manifest, SHA-256, label flips and order are checked here, the inference itself is not repeated).
- That dropout was actually active during training rests on the resolved config.yaml of each run (and metrics.json where recorded) and on the tested model construction; dropout has no weights, so the checkpoint cannot show it.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches are not stored; the CutMix decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- Training loss and accuracy are measured in train mode (dropout active; for EfficientNet-B0 half of the batches CutMix-mixed); they are reported but not compared with validation or across dropout rates.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- References come from earlier sessions (A2: Phase 4; C0 seeds 0-2: Phase 2, seeds 3-9: Phase-3 extension), the new runs from the Phase-4c sessions.
- Calibration and fitting analyses are secondary and descriptive; the 95 % intervals are not adjusted for multiple comparisons and no decision rests on them.

## All checks

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | reference | val_strict_subset.csv: repository copy = Phase-1 backup (SHA-256) |  |
| PASS | reference | train.csv: repository copy = Phase-1 backup (SHA-256) |  |
| PASS | reference | val.csv: repository copy = Phase-1 backup (SHA-256) |  |
| PASS | reference | split sizes 3800 / 950 / 896, disjoint, strict within validation |  |
| PASS | reference | 7 minority classes (training count < N / C = 316.67) | ['Black-grass', 'Charlock', 'Cleavers', 'Common wheat', 'Maize', 'Shepherds Purse', 'Sugar beet'] |
| PASS | per-run artifacts | A2 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 0: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | A2 seed 0: macro-F1 = metrics.json | 0.98614671531357745 vs 0.98614671531357756 |
| PASS | per-run artifacts | A2 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 0: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | A2 seed 0: strict macro-F1 = strict_metrics.json | 0.98500320491277871 vs 0.98500320491277871 |
| PASS | per-run artifacts | A2 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | A2 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.986147, final 0.986316/0.986147 |
| PASS | per-run artifacts | A2 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 1: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | A2 seed 1: macro-F1 = metrics.json | 0.98571383758169062 vs 0.98571383758169073 |
| PASS | per-run artifacts | A2 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 1: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | A2 seed 1: strict macro-F1 = strict_metrics.json | 0.98461435490248317 vs 0.98461435490248339 |
| PASS | per-run artifacts | A2 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 17, epochs 24, early_stopped True |
| PASS | per-run artifacts | A2 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985714, final 0.986316/0.985714 |
| PASS | per-run artifacts | A2 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 2: accuracy = metrics.json | 0.98947368421052628 vs 0.98947368421052628 |
| PASS | per-run artifacts | A2 seed 2: macro-F1 = metrics.json | 0.98899335964256574 vs 0.98899335964256563 |
| PASS | per-run artifacts | A2 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 2: strict accuracy = strict_metrics.json | 0.9888392857142857 vs 0.9888392857142857 |
| PASS | per-run artifacts | A2 seed 2: strict macro-F1 = strict_metrics.json | 0.98835102887321813 vs 0.98835102887321813 |
| PASS | per-run artifacts | A2 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | A2 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.989474/0.988993, final 0.989474/0.988993 |
| PASS | per-run artifacts | A2 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 3: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | A2 seed 3: macro-F1 = metrics.json | 0.9833926392115856 vs 0.9833926392115856 |
| PASS | per-run artifacts | A2 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 3: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | A2 seed 3: strict macro-F1 = strict_metrics.json | 0.98207305411676904 vs 0.98207305411676904 |
| PASS | per-run artifacts | A2 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | A2 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983393, final 0.984211/0.983393 |
| PASS | per-run artifacts | A2 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 4: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A2 seed 4: macro-F1 = metrics.json | 0.98527962395540614 vs 0.98527962395540614 |
| PASS | per-run artifacts | A2 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 4: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A2 seed 4: strict macro-F1 = strict_metrics.json | 0.98427174547878715 vs 0.98427174547878715 |
| PASS | per-run artifacts | A2 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 14, epochs 21, early_stopped True |
| PASS | per-run artifacts | A2 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.985280, final 0.985263/0.985280 |
| PASS | per-run artifacts | A2 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 5: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | A2 seed 5: macro-F1 = metrics.json | 0.98468755252292584 vs 0.98468755252292584 |
| PASS | per-run artifacts | A2 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 5: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | A2 seed 5: strict macro-F1 = strict_metrics.json | 0.98346990616771457 vs 0.98346990616771457 |
| PASS | per-run artifacts | A2 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | A2 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.984688, final 0.986316/0.984688 |
| PASS | per-run artifacts | A2 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 6: accuracy = metrics.json | 0.97684210526315784 vs 0.97684210526315784 |
| PASS | per-run artifacts | A2 seed 6: macro-F1 = metrics.json | 0.97499048257591603 vs 0.97499048257591603 |
| PASS | per-run artifacts | A2 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 6: strict accuracy = strict_metrics.json | 0.9754464285714286 vs 0.9754464285714286 |
| PASS | per-run artifacts | A2 seed 6: strict macro-F1 = strict_metrics.json | 0.97313165334002039 vs 0.97313165334002039 |
| PASS | per-run artifacts | A2 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 11, epochs 18, early_stopped True |
| PASS | per-run artifacts | A2 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.976842/0.974990, final 0.976842/0.974990 |
| PASS | per-run artifacts | A2 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 7: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | A2 seed 7: macro-F1 = metrics.json | 0.98359392206360463 vs 0.98359392206360463 |
| PASS | per-run artifacts | A2 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 7: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | A2 seed 7: strict macro-F1 = strict_metrics.json | 0.98229008915205773 vs 0.98229008915205795 |
| PASS | per-run artifacts | A2 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | A2 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983594, final 0.984211/0.983594 |
| PASS | per-run artifacts | A2 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 8: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | A2 seed 8: macro-F1 = metrics.json | 0.9815624460113842 vs 0.9815624460113842 |
| PASS | per-run artifacts | A2 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 8: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | A2 seed 8: strict macro-F1 = strict_metrics.json | 0.98256279319421969 vs 0.98256279319421969 |
| PASS | per-run artifacts | A2 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 20, epochs 27, early_stopped True |
| PASS | per-run artifacts | A2 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.981562, final 0.982105/0.981562 |
| PASS | per-run artifacts | A2 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A2 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A2 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A2 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A2 seed 9: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | A2 seed 9: macro-F1 = metrics.json | 0.9834078578966835 vs 0.9834078578966835 |
| PASS | per-run artifacts | A2 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A2 seed 9: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A2 seed 9: strict macro-F1 = strict_metrics.json | 0.9834139098601532 vs 0.9834139098601532 |
| PASS | per-run artifacts | A2 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A2 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A2 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | A2 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A2 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983408, final 0.984211/0.983408 |
| PASS | per-run artifacts | D1 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 0: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | D1 seed 0: macro-F1 = metrics.json | 0.98168751013167466 vs 0.98168751013167455 |
| PASS | per-run artifacts | D1 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 0: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | D1 seed 0: strict macro-F1 = strict_metrics.json | 0.98026524617283251 vs 0.98026524617283251 |
| PASS | per-run artifacts | D1 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 19, epochs 26, early_stopped True |
| PASS | per-run artifacts | D1 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.981688, final 0.982105/0.981688 |
| PASS | per-run artifacts | D1 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 1: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D1 seed 1: macro-F1 = metrics.json | 0.98385686292822727 vs 0.98385686292822727 |
| PASS | per-run artifacts | D1 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 1: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D1 seed 1: strict macro-F1 = strict_metrics.json | 0.98254792377030442 vs 0.98254792377030442 |
| PASS | per-run artifacts | D1 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | D1 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983857, final 0.985263/0.983857 |
| PASS | per-run artifacts | D1 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 2: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D1 seed 2: macro-F1 = metrics.json | 0.98357790630126563 vs 0.98357790630126563 |
| PASS | per-run artifacts | D1 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 2: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D1 seed 2: strict macro-F1 = strict_metrics.json | 0.98241313717874379 vs 0.98241313717874401 |
| PASS | per-run artifacts | D1 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | D1 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983578, final 0.985263/0.983578 |
| PASS | per-run artifacts | D1 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 3: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D1 seed 3: macro-F1 = metrics.json | 0.98304067837659159 vs 0.98304067837659159 |
| PASS | per-run artifacts | D1 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 3: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D1 seed 3: strict macro-F1 = strict_metrics.json | 0.98175860004967641 vs 0.98175860004967641 |
| PASS | per-run artifacts | D1 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | D1 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983041, final 0.984211/0.983041 |
| PASS | per-run artifacts | D1 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 4: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | D1 seed 4: macro-F1 = metrics.json | 0.98544521334933977 vs 0.98544521334933977 |
| PASS | per-run artifacts | D1 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 4: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | D1 seed 4: strict macro-F1 = strict_metrics.json | 0.98445209317277926 vs 0.98445209317277926 |
| PASS | per-run artifacts | D1 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 21, epochs 28, early_stopped True |
| PASS | per-run artifacts | D1 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985445, final 0.986316/0.985445 |
| PASS | per-run artifacts | D1 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 5: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D1 seed 5: macro-F1 = metrics.json | 0.98377176554608736 vs 0.98377176554608725 |
| PASS | per-run artifacts | D1 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 5: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D1 seed 5: strict macro-F1 = strict_metrics.json | 0.98251696918285036 vs 0.98251696918285036 |
| PASS | per-run artifacts | D1 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | D1 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983772, final 0.984211/0.983772 |
| PASS | per-run artifacts | D1 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 6: accuracy = metrics.json | 0.98842105263157898 vs 0.98842105263157898 |
| PASS | per-run artifacts | D1 seed 6: macro-F1 = metrics.json | 0.98767039474283325 vs 0.98767039474283325 |
| PASS | per-run artifacts | D1 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 6: strict accuracy = strict_metrics.json | 0.9877232142857143 vs 0.9877232142857143 |
| PASS | per-run artifacts | D1 seed 6: strict macro-F1 = strict_metrics.json | 0.98668139999954063 vs 0.98668139999954063 |
| PASS | per-run artifacts | D1 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | D1 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.988421/0.987670, final 0.988421/0.987670 |
| PASS | per-run artifacts | D1 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 7: accuracy = metrics.json | 0.98842105263157898 vs 0.98842105263157898 |
| PASS | per-run artifacts | D1 seed 7: macro-F1 = metrics.json | 0.98811444990329245 vs 0.98811444990329245 |
| PASS | per-run artifacts | D1 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 7: strict accuracy = strict_metrics.json | 0.9877232142857143 vs 0.9877232142857143 |
| PASS | per-run artifacts | D1 seed 7: strict macro-F1 = strict_metrics.json | 0.98729724150983167 vs 0.98729724150983156 |
| PASS | per-run artifacts | D1 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | D1 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.988421/0.988114, final 0.988421/0.988114 |
| PASS | per-run artifacts | D1 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 8: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | D1 seed 8: macro-F1 = metrics.json | 0.98211390813663202 vs 0.98211390813663202 |
| PASS | per-run artifacts | D1 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 8: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D1 seed 8: strict macro-F1 = strict_metrics.json | 0.9820868631625953 vs 0.9820868631625953 |
| PASS | per-run artifacts | D1 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | D1 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982114, final 0.983158/0.982114 |
| PASS | per-run artifacts | D1 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D1 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D1 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D1 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D1 seed 9: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | D1 seed 9: macro-F1 = metrics.json | 0.98666705540204624 vs 0.98666705540204624 |
| PASS | per-run artifacts | D1 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D1 seed 9: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | D1 seed 9: strict macro-F1 = strict_metrics.json | 0.98570788762269945 vs 0.98570788762269945 |
| PASS | per-run artifacts | D1 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D1 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D1 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | D1 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D1 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.986667, final 0.986316/0.986667 |
| PASS | per-run artifacts | D2 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 0: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D2 seed 0: macro-F1 = metrics.json | 0.98304679145682561 vs 0.98304679145682539 |
| PASS | per-run artifacts | D2 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 0: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D2 seed 0: strict macro-F1 = strict_metrics.json | 0.98280152899301776 vs 0.98280152899301776 |
| PASS | per-run artifacts | D2 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | D2 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983047, final 0.984211/0.983047 |
| PASS | per-run artifacts | D2 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 1: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | D2 seed 1: macro-F1 = metrics.json | 0.97930605337998167 vs 0.97930605337998167 |
| PASS | per-run artifacts | D2 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 1: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | D2 seed 1: strict macro-F1 = strict_metrics.json | 0.97778374611355012 vs 0.97778374611355012 |
| PASS | per-run artifacts | D2 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 12, epochs 19, early_stopped True |
| PASS | per-run artifacts | D2 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.979306, final 0.981053/0.979306 |
| PASS | per-run artifacts | D2 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 2: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | D2 seed 2: macro-F1 = metrics.json | 0.98571383758169062 vs 0.98571383758169073 |
| PASS | per-run artifacts | D2 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 2: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | D2 seed 2: strict macro-F1 = strict_metrics.json | 0.98461435490248317 vs 0.98461435490248339 |
| PASS | per-run artifacts | D2 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | D2 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985714, final 0.986316/0.985714 |
| PASS | per-run artifacts | D2 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 3: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | D2 seed 3: macro-F1 = metrics.json | 0.9781889621768034 vs 0.9781889621768034 |
| PASS | per-run artifacts | D2 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 3: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | D2 seed 3: strict macro-F1 = strict_metrics.json | 0.97640488898068656 vs 0.97640488898068645 |
| PASS | per-run artifacts | D2 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 13, epochs 20, early_stopped True |
| PASS | per-run artifacts | D2 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.978189, final 0.980000/0.978189 |
| PASS | per-run artifacts | D2 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 4: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D2 seed 4: macro-F1 = metrics.json | 0.98453631248745899 vs 0.98453631248745921 |
| PASS | per-run artifacts | D2 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 4: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D2 seed 4: strict macro-F1 = strict_metrics.json | 0.98331126360593835 vs 0.98331126360593835 |
| PASS | per-run artifacts | D2 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | D2 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.984536, final 0.985263/0.984536 |
| PASS | per-run artifacts | D2 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 5: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | D2 seed 5: macro-F1 = metrics.json | 0.98146296935964339 vs 0.98146296935964339 |
| PASS | per-run artifacts | D2 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 5: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | D2 seed 5: strict macro-F1 = strict_metrics.json | 0.98002418746613085 vs 0.98002418746613085 |
| PASS | per-run artifacts | D2 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | D2 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.981463, final 0.982105/0.981463 |
| PASS | per-run artifacts | D2 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 6: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D2 seed 6: macro-F1 = metrics.json | 0.98394526191154996 vs 0.98394526191154996 |
| PASS | per-run artifacts | D2 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 6: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D2 seed 6: strict macro-F1 = strict_metrics.json | 0.98254854518868084 vs 0.98254854518868073 |
| PASS | per-run artifacts | D2 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | D2 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983945, final 0.985263/0.983945 |
| PASS | per-run artifacts | D2 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 7: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D2 seed 7: macro-F1 = metrics.json | 0.98281850623536116 vs 0.98281850623536116 |
| PASS | per-run artifacts | D2 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 7: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D2 seed 7: strict macro-F1 = strict_metrics.json | 0.98139912369819815 vs 0.98139912369819815 |
| PASS | per-run artifacts | D2 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | D2 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982819, final 0.984211/0.982819 |
| PASS | per-run artifacts | D2 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 8: accuracy = metrics.json | 0.9726315789473684 vs 0.9726315789473684 |
| PASS | per-run artifacts | D2 seed 8: macro-F1 = metrics.json | 0.97146143876881252 vs 0.97146143876881252 |
| PASS | per-run artifacts | D2 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 8: strict accuracy = strict_metrics.json | 0.9720982142857143 vs 0.9720982142857143 |
| PASS | per-run artifacts | D2 seed 8: strict macro-F1 = strict_metrics.json | 0.9704001786526627 vs 0.97040017865266259 |
| PASS | per-run artifacts | D2 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 8, epochs 15, early_stopped True |
| PASS | per-run artifacts | D2 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.972632/0.971461, final 0.972632/0.971461 |
| PASS | per-run artifacts | D2 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D2 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D2 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D2 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D2 seed 9: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | D2 seed 9: macro-F1 = metrics.json | 0.98137009720877788 vs 0.98137009720877799 |
| PASS | per-run artifacts | D2 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D2 seed 9: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | D2 seed 9: strict macro-F1 = strict_metrics.json | 0.97997737161178666 vs 0.97997737161178666 |
| PASS | per-run artifacts | D2 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D2 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D2 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | D2 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D2 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981370, final 0.983158/0.981370 |
| PASS | per-run artifacts | C0 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 0: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | C0 seed 0: macro-F1 = metrics.json | 0.98339440288134228 vs 0.98339440288134228 |
| PASS | per-run artifacts | C0 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 0: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | C0 seed 0: strict macro-F1 = strict_metrics.json | 0.98216085236915507 vs 0.98216085236915507 |
| PASS | per-run artifacts | C0 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | C0 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983394, final 0.984211/0.983394 |
| PASS | per-run artifacts | C0 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 1: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | C0 seed 1: macro-F1 = metrics.json | 0.98344910306411026 vs 0.98344910306411026 |
| PASS | per-run artifacts | C0 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 1: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | C0 seed 1: strict macro-F1 = strict_metrics.json | 0.98232257148683155 vs 0.98232257148683155 |
| PASS | per-run artifacts | C0 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | C0 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983449, final 0.985263/0.983449 |
| PASS | per-run artifacts | C0 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 2: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | C0 seed 2: macro-F1 = metrics.json | 0.98423658320577923 vs 0.98423658320577934 |
| PASS | per-run artifacts | C0 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 2: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | C0 seed 2: strict macro-F1 = strict_metrics.json | 0.9830231070358505 vs 0.9830231070358505 |
| PASS | per-run artifacts | C0 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | C0 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.984237, final 0.984211/0.984237 |
| PASS | per-run artifacts | C0 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 3: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | C0 seed 3: macro-F1 = metrics.json | 0.98154423668515367 vs 0.98154423668515367 |
| PASS | per-run artifacts | C0 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 3: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | C0 seed 3: strict macro-F1 = strict_metrics.json | 0.98041617087956723 vs 0.98041617087956701 |
| PASS | per-run artifacts | C0 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | C0 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.981544, final 0.984211/0.981544 |
| PASS | per-run artifacts | C0 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 4: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | C0 seed 4: macro-F1 = metrics.json | 0.98087633875842573 vs 0.98087633875842561 |
| PASS | per-run artifacts | C0 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 4: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | C0 seed 4: strict macro-F1 = strict_metrics.json | 0.97961250533939281 vs 0.97961250533939259 |
| PASS | per-run artifacts | C0 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | C0 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980876, final 0.982105/0.980876 |
| PASS | per-run artifacts | C0 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 5: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | C0 seed 5: macro-F1 = metrics.json | 0.98219936529494667 vs 0.98219936529494667 |
| PASS | per-run artifacts | C0 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 5: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | C0 seed 5: strict macro-F1 = strict_metrics.json | 0.98092971250674799 vs 0.98092971250674799 |
| PASS | per-run artifacts | C0 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | C0 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982199, final 0.984211/0.982199 |
| PASS | per-run artifacts | C0 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 6: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | C0 seed 6: macro-F1 = metrics.json | 0.9815410141607338 vs 0.9815410141607338 |
| PASS | per-run artifacts | C0 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 6: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | C0 seed 6: strict macro-F1 = strict_metrics.json | 0.9803317058583505 vs 0.98033170585835039 |
| PASS | per-run artifacts | C0 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | C0 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981541, final 0.983158/0.981541 |
| PASS | per-run artifacts | C0 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 7: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | C0 seed 7: macro-F1 = metrics.json | 0.98134959269757527 vs 0.98134959269757538 |
| PASS | per-run artifacts | C0 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 7: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | C0 seed 7: strict macro-F1 = strict_metrics.json | 0.98021740502542587 vs 0.98021740502542576 |
| PASS | per-run artifacts | C0 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | C0 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.981350, final 0.984211/0.981350 |
| PASS | per-run artifacts | C0 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 8: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | C0 seed 8: macro-F1 = metrics.json | 0.98333421954407141 vs 0.98333421954407119 |
| PASS | per-run artifacts | C0 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 8: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | C0 seed 8: strict macro-F1 = strict_metrics.json | 0.98209009341965947 vs 0.98209009341965947 |
| PASS | per-run artifacts | C0 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | C0 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983334, final 0.985263/0.983334 |
| PASS | per-run artifacts | C0 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | C0 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | C0 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | C0 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | C0 seed 9: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | C0 seed 9: macro-F1 = metrics.json | 0.97962146783573922 vs 0.97962146783573922 |
| PASS | per-run artifacts | C0 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | C0 seed 9: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | C0 seed 9: strict macro-F1 = strict_metrics.json | 0.97808942456082215 vs 0.97808942456082193 |
| PASS | per-run artifacts | C0 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | C0 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | C0 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 10, epochs 17, early_stopped True |
| PASS | per-run artifacts | C0 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | C0 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.979621, final 0.982105/0.979621 |
| PASS | per-run artifacts | D3 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 0: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | D3 seed 0: macro-F1 = metrics.json | 0.98544154680075968 vs 0.98544154680075968 |
| PASS | per-run artifacts | D3 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 0: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | D3 seed 0: strict macro-F1 = strict_metrics.json | 0.98438703691522134 vs 0.98438703691522134 |
| PASS | per-run artifacts | D3 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | D3 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985442, final 0.986316/0.985442 |
| PASS | per-run artifacts | D3 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 1: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D3 seed 1: macro-F1 = metrics.json | 0.98395992767820395 vs 0.98395992767820395 |
| PASS | per-run artifacts | D3 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 1: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D3 seed 1: strict macro-F1 = strict_metrics.json | 0.9828646366639 vs 0.98286463666389989 |
| PASS | per-run artifacts | D3 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | D3 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983960, final 0.985263/0.983960 |
| PASS | per-run artifacts | D3 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 2: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | D3 seed 2: macro-F1 = metrics.json | 0.98221108351023023 vs 0.98221108351023012 |
| PASS | per-run artifacts | D3 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 2: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D3 seed 2: strict macro-F1 = strict_metrics.json | 0.98221939008576564 vs 0.98221939008576564 |
| PASS | per-run artifacts | D3 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 11, epochs 18, early_stopped True |
| PASS | per-run artifacts | D3 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982211, final 0.983158/0.982211 |
| PASS | per-run artifacts | D3 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 3: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | D3 seed 3: macro-F1 = metrics.json | 0.97882313323361514 vs 0.97882313323361514 |
| PASS | per-run artifacts | D3 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 3: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | D3 seed 3: strict macro-F1 = strict_metrics.json | 0.97735084982036247 vs 0.97735084982036247 |
| PASS | per-run artifacts | D3 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | D3 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.978823, final 0.980000/0.978823 |
| PASS | per-run artifacts | D3 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 4: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | D3 seed 4: macro-F1 = metrics.json | 0.9808567953079973 vs 0.9808567953079973 |
| PASS | per-run artifacts | D3 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 4: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | D3 seed 4: strict macro-F1 = strict_metrics.json | 0.97958714251979873 vs 0.97958714251979873 |
| PASS | per-run artifacts | D3 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | D3 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.980857, final 0.983158/0.980857 |
| PASS | per-run artifacts | D3 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 5: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D3 seed 5: macro-F1 = metrics.json | 0.98288257661690659 vs 0.98288257661690659 |
| PASS | per-run artifacts | D3 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 5: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D3 seed 5: strict macro-F1 = strict_metrics.json | 0.98180588821318338 vs 0.98180588821318338 |
| PASS | per-run artifacts | D3 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | D3 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.982883, final 0.985263/0.982883 |
| PASS | per-run artifacts | D3 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 6: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D3 seed 6: macro-F1 = metrics.json | 0.98358829149922855 vs 0.98358829149922855 |
| PASS | per-run artifacts | D3 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 6: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D3 seed 6: strict macro-F1 = strict_metrics.json | 0.98251413313898561 vs 0.98251413313898561 |
| PASS | per-run artifacts | D3 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 19, epochs 26, early_stopped True |
| PASS | per-run artifacts | D3 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983588, final 0.985263/0.983588 |
| PASS | per-run artifacts | D3 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 7: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D3 seed 7: macro-F1 = metrics.json | 0.98201987992253637 vs 0.98201987992253637 |
| PASS | per-run artifacts | D3 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 7: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D3 seed 7: strict macro-F1 = strict_metrics.json | 0.980873640109032 vs 0.980873640109032 |
| PASS | per-run artifacts | D3 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | D3 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982020, final 0.984211/0.982020 |
| PASS | per-run artifacts | D3 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 8: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | D3 seed 8: macro-F1 = metrics.json | 0.98581458112424436 vs 0.98581458112424458 |
| PASS | per-run artifacts | D3 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 8: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | D3 seed 8: strict macro-F1 = strict_metrics.json | 0.98468753146355326 vs 0.98468753146355315 |
| PASS | per-run artifacts | D3 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | D3 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985815, final 0.986316/0.985815 |
| PASS | per-run artifacts | D3 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D3 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D3 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D3 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D3 seed 9: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | D3 seed 9: macro-F1 = metrics.json | 0.98103186119622665 vs 0.98103186119622665 |
| PASS | per-run artifacts | D3 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D3 seed 9: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | D3 seed 9: strict macro-F1 = strict_metrics.json | 0.97957829396138552 vs 0.9795782939613854 |
| PASS | per-run artifacts | D3 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D3 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D3 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | D3 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D3 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981032, final 0.983158/0.981032 |
| PASS | per-run artifacts | D4 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 0: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D4 seed 0: macro-F1 = metrics.json | 0.98354969289053251 vs 0.98354969289053251 |
| PASS | per-run artifacts | D4 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 0: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D4 seed 0: strict macro-F1 = strict_metrics.json | 0.98236722129031617 vs 0.98236722129031595 |
| PASS | per-run artifacts | D4 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 15, epochs 22, early_stopped True |
| PASS | per-run artifacts | D4 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983550, final 0.985263/0.983550 |
| PASS | per-run artifacts | D4 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 1: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D4 seed 1: macro-F1 = metrics.json | 0.9818495200176186 vs 0.9818495200176186 |
| PASS | per-run artifacts | D4 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 1: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D4 seed 1: strict macro-F1 = strict_metrics.json | 0.98043066349052099 vs 0.98043066349052088 |
| PASS | per-run artifacts | D4 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 21, epochs 28, early_stopped True |
| PASS | per-run artifacts | D4 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.981850, final 0.984211/0.981850 |
| PASS | per-run artifacts | D4 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 2: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | D4 seed 2: macro-F1 = metrics.json | 0.98264352566007018 vs 0.9826435256600704 |
| PASS | per-run artifacts | D4 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 2: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | D4 seed 2: strict macro-F1 = strict_metrics.json | 0.98133781588661628 vs 0.98133781588661628 |
| PASS | per-run artifacts | D4 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | D4 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982644, final 0.983158/0.982644 |
| PASS | per-run artifacts | D4 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 3: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | D4 seed 3: macro-F1 = metrics.json | 0.97875882615252519 vs 0.97875882615252519 |
| PASS | per-run artifacts | D4 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 3: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | D4 seed 3: strict macro-F1 = strict_metrics.json | 0.97736564157133199 vs 0.97736564157133199 |
| PASS | per-run artifacts | D4 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 15, epochs 22, early_stopped True |
| PASS | per-run artifacts | D4 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.978759, final 0.981053/0.978759 |
| PASS | per-run artifacts | D4 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 4: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D4 seed 4: macro-F1 = metrics.json | 0.9827926786801976 vs 0.9827926786801976 |
| PASS | per-run artifacts | D4 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 4: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D4 seed 4: strict macro-F1 = strict_metrics.json | 0.98158209508669036 vs 0.98158209508669036 |
| PASS | per-run artifacts | D4 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | D4 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982793, final 0.984211/0.982793 |
| PASS | per-run artifacts | D4 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 5: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | D4 seed 5: macro-F1 = metrics.json | 0.98403323947280363 vs 0.98403323947280363 |
| PASS | per-run artifacts | D4 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 5: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | D4 seed 5: strict macro-F1 = strict_metrics.json | 0.98295889355426802 vs 0.98295889355426802 |
| PASS | per-run artifacts | D4 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | D4 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.984033, final 0.986316/0.984033 |
| PASS | per-run artifacts | D4 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 6: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D4 seed 6: macro-F1 = metrics.json | 0.98370680840210867 vs 0.98370680840210867 |
| PASS | per-run artifacts | D4 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 6: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D4 seed 6: strict macro-F1 = strict_metrics.json | 0.98268197204854457 vs 0.98268197204854457 |
| PASS | per-run artifacts | D4 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | D4 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983707, final 0.985263/0.983707 |
| PASS | per-run artifacts | D4 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 7: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | D4 seed 7: macro-F1 = metrics.json | 0.97828537764855283 vs 0.97828537764855283 |
| PASS | per-run artifacts | D4 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 7: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | D4 seed 7: strict macro-F1 = strict_metrics.json | 0.97679634439650653 vs 0.97679634439650653 |
| PASS | per-run artifacts | D4 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 5, epochs 12, early_stopped True |
| PASS | per-run artifacts | D4 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.978285, final 0.981053/0.978285 |
| PASS | per-run artifacts | D4 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 8: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | D4 seed 8: macro-F1 = metrics.json | 0.98286777381482004 vs 0.98286777381482004 |
| PASS | per-run artifacts | D4 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 8: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | D4 seed 8: strict macro-F1 = strict_metrics.json | 0.98166920614436715 vs 0.98166920614436703 |
| PASS | per-run artifacts | D4 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | D4 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.982868, final 0.985263/0.982868 |
| PASS | per-run artifacts | D4 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | D4 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | D4 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | D4 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | D4 seed 9: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | D4 seed 9: macro-F1 = metrics.json | 0.98295694121944399 vs 0.98295694121944399 |
| PASS | per-run artifacts | D4 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | D4 seed 9: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | D4 seed 9: strict macro-F1 = strict_metrics.json | 0.98162039103510468 vs 0.98162039103510468 |
| PASS | per-run artifacts | D4 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | D4 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | D4 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 21, epochs 28, early_stopped True |
| PASS | per-run artifacts | D4 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | D4 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982957, final 0.984211/0.982957 |
| PASS | run matrix | exactly 60 runs: 6 configurations x seeds 0-9, each once; 40 of them new |  |
| PASS | run matrix | efficientnet_b0: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | convnext_tiny: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | 60 different best.pt files (no run copied or repeated) |  |
| PASS | run matrix | 60 different val_predictions.csv files (no run copied or repeated) |  |
| PASS | run matrix | 60 different history.csv files (no run copied or repeated) |  |
| PASS | run matrix | 40 different val_logits.npy files among the new runs |  |
| PASS | experimental conditions | A2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 0: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 1: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 2: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 3: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 4: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 5: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 6: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 7: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 8: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 9: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 0: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 0: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 0: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 0: no balancing record |  |
| PASS | experimental conditions | D1 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 1: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 1: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 1: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 1: no balancing record |  |
| PASS | experimental conditions | D1 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 2: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 2: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 2: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 2: no balancing record |  |
| PASS | experimental conditions | D1 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 3: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 3: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 3: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 3: no balancing record |  |
| PASS | experimental conditions | D1 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 4: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 4: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 4: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 4: no balancing record |  |
| PASS | experimental conditions | D1 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 5: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 5: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 5: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 5: no balancing record |  |
| PASS | experimental conditions | D1 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 6: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 6: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 6: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 6: no balancing record |  |
| PASS | experimental conditions | D1 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 7: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 7: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 7: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 7: no balancing record |  |
| PASS | experimental conditions | D1 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 8: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 8: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 8: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 8: no balancing record |  |
| PASS | experimental conditions | D1 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D1 seed 9: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d1_efficientnet_b0_cutmix_do020', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D1 seed 9: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D1 seed 9: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D1 seed 9: no balancing record |  |
| PASS | experimental conditions | D2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 0: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 0: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 0: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 0: no balancing record |  |
| PASS | experimental conditions | D2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 1: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 1: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 1: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 1: no balancing record |  |
| PASS | experimental conditions | D2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 2: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 2: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 2: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 2: no balancing record |  |
| PASS | experimental conditions | D2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 3: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 3: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 3: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 3: no balancing record |  |
| PASS | experimental conditions | D2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 4: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 4: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 4: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 4: no balancing record |  |
| PASS | experimental conditions | D2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 5: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 5: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 5: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 5: no balancing record |  |
| PASS | experimental conditions | D2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 6: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 6: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 6: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 6: no balancing record |  |
| PASS | experimental conditions | D2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 7: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 7: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 7: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 7: no balancing record |  |
| PASS | experimental conditions | D2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 8: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 8: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 8: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 8: no balancing record |  |
| PASS | experimental conditions | D2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D2 seed 9: resolved config differs from A2 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d2_efficientnet_b0_cutmix_do040', 'a2_efficientnet_b0_cutmix'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D2 seed 9: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | D2 seed 9: validation files, order and labels = A2 |  |
| PASS | experimental conditions | D2 seed 9: no balancing record |  |
| PASS | experimental conditions | C0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 0: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 1: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 2: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 3: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 4: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 5: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 6: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 7: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 8: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 9: reference has classifier dropout 0, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 0: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 0: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 0: no balancing record |  |
| PASS | experimental conditions | D3 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 1: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 1: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 1: no balancing record |  |
| PASS | experimental conditions | D3 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 2: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 2: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 2: no balancing record |  |
| PASS | experimental conditions | D3 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 3: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 3: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 3: no balancing record |  |
| PASS | experimental conditions | D3 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 4: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 4: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 4: no balancing record |  |
| PASS | experimental conditions | D3 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 5: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 5: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 5: no balancing record |  |
| PASS | experimental conditions | D3 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 6: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 6: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 6: no balancing record |  |
| PASS | experimental conditions | D3 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 7: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 7: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 7: no balancing record |  |
| PASS | experimental conditions | D3 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 8: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 8: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 8: no balancing record |  |
| PASS | experimental conditions | D3 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D3 seed 9: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d3_convnext_tiny_do020', 'e4_convnext_tiny'), 'model.dropout': (0.2, 0.0)} |
| PASS | experimental conditions | D3 seed 9: classifier dropout = 0.2 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D3 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D3 seed 9: no balancing record |  |
| PASS | experimental conditions | D4 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 0: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 0: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 0: no balancing record |  |
| PASS | experimental conditions | D4 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 1: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 1: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 1: no balancing record |  |
| PASS | experimental conditions | D4 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 2: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 2: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 2: no balancing record |  |
| PASS | experimental conditions | D4 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 3: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 3: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 3: no balancing record |  |
| PASS | experimental conditions | D4 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 4: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 4: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 4: no balancing record |  |
| PASS | experimental conditions | D4 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 5: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 5: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 5: no balancing record |  |
| PASS | experimental conditions | D4 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 6: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 6: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 6: no balancing record |  |
| PASS | experimental conditions | D4 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 7: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 7: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 7: no balancing record |  |
| PASS | experimental conditions | D4 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 8: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 8: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 8: no balancing record |  |
| PASS | experimental conditions | D4 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | D4 seed 9: resolved config differs from C0 only by name, classifier dropout and the logits flag | {'output.save_val_logits': (True, None), 'experiment_name': ('d4_convnext_tiny_do040', 'e4_convnext_tiny'), 'model.dropout': (0.4, 0.0)} |
| PASS | experimental conditions | D4 seed 9: classifier dropout = 0.4 (written down independently), no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | D4 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | D4 seed 9: no balancing record |  |
| PASS | integrity and identity | A2 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | A2 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 0: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 1: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 2: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 3: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 4: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 5: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 6: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 7: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 8: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D1 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D1 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D1 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D1 seed 9: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 0: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 1: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 2: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 3: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 4: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 5: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 6: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 7: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 8: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D2 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D2 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D2 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D2 seed 9: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | C0 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 0: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 1: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 2: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 3: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 4: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 5: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 6: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 7: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 8: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D3 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D3 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D3 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D3 seed 9: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 0: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 1: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 2: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 3: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 4: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 5: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 6: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 7: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 8: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | D4 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | D4 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | D4 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | D4 seed 9: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | dropout records | D1 seed 0: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 0: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 0: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 26 epochs |
| PASS | dropout records | D1 seed 1: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 1: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 1: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D1 seed 2: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 2: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 2: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D1 seed 3: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 3: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 3: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D1 seed 4: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 4: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 4: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 28 epochs |
| PASS | dropout records | D1 seed 5: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 5: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 5: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D1 seed 6: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 6: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 6: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 29 epochs |
| PASS | dropout records | D1 seed 7: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 7: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 7: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D1 seed 8: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 8: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 8: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D1 seed 9: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D1 seed 9: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D1 seed 9: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D2 seed 0: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 0: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 0: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D2 seed 1: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 1: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 1: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 19 epochs |
| PASS | dropout records | D2 seed 2: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 2: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 2: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D2 seed 3: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 3: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 3: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 20 epochs |
| PASS | dropout records | D2 seed 4: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 4: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 4: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D2 seed 5: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 5: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 5: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D2 seed 6: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 6: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 6: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D2 seed 7: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 7: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 7: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 25 epochs |
| PASS | dropout records | D2 seed 8: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 8: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 8: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 15 epochs |
| PASS | dropout records | D2 seed 9: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D2 seed 9: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | dropout records | D2 seed 9: train_mixing.csv = independent numpy replay of the CutMix stream (dropout draws from torch, not from this stream) in every epoch | 30 epochs |
| PASS | dropout records | D3 seed 0: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 0: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 1: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 1: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 2: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 2: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 3: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 3: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 4: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 4: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 5: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 5: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 6: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 6: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 7: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 7: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 8: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 8: no mixing record in a run without mixing |  |
| PASS | dropout records | D3 seed 9: metrics.json records classifier dropout 0.2 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D3 seed 9: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 0: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 0: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 1: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 1: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 2: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 2: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 3: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 3: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 4: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 4: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 5: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 5: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 6: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 6: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 7: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 7: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 8: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 8: no mixing record in a run without mixing |  |
| PASS | dropout records | D4 seed 9: metrics.json records classifier dropout 0.4 (if recorded) and no label smoothing | not recorded |
| PASS | dropout records | D4 seed 9: no mixing record in a run without mixing |  |
| PASS | validation logits | A2 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 0: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.88e-03; limit 0.01) |  |
| PASS | validation logits | A2 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 1: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.38e-03; limit 0.01) |  |
| PASS | validation logits | A2 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 2: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.04e-03; limit 0.01) |  |
| PASS | validation logits | A2 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 3: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.30e-03; limit 0.01) |  |
| PASS | validation logits | A2 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 4: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 9.66e-04; limit 0.01) |  |
| PASS | validation logits | A2 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 5: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.04e-03; limit 0.01) |  |
| PASS | validation logits | A2 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 6: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 9.67e-04; limit 0.01) |  |
| PASS | validation logits | A2 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 7: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.25e-03; limit 0.01) |  |
| PASS | validation logits | A2 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 8: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.01e-03; limit 0.01) |  |
| PASS | validation logits | A2 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | A2 seed 9: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | A2 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.93e-03; limit 0.01) |  |
| PASS | validation logits | D1 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.29e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.090919 vs 0.090919 |
| PASS | validation logits | D1 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.28e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.076195 vs 0.076195 |
| PASS | validation logits | D1 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.88e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.078644 vs 0.078644 |
| PASS | validation logits | D1 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.11e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.084490 vs 0.084490 |
| PASS | validation logits | D1 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.11e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.091683 vs 0.091683 |
| PASS | validation logits | D1 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.97e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.082496 vs 0.082496 |
| PASS | validation logits | D1 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.87e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.090011 vs 0.090011 |
| PASS | validation logits | D1 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.02e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.071700 vs 0.071700 |
| PASS | validation logits | D1 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.99e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.086719 vs 0.086719 |
| PASS | validation logits | D1 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D1 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D1 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D1 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.23e-07; limit 0.0001) |  |
| PASS | validation logits | D1 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.073288 vs 0.073288 |
| PASS | validation logits | D1 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.25e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.073422 vs 0.073422 |
| PASS | validation logits | D2 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.13e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.104539 vs 0.104539 |
| PASS | validation logits | D2 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.02e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.076362 vs 0.076362 |
| PASS | validation logits | D2 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.92e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.128975 vs 0.128975 |
| PASS | validation logits | D2 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.28e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.078525 vs 0.078525 |
| PASS | validation logits | D2 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.01e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.087147 vs 0.087147 |
| PASS | validation logits | D2 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.05e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.100626 vs 0.100626 |
| PASS | validation logits | D2 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.89e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.086412 vs 0.086412 |
| PASS | validation logits | D2 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.06e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.133857 vs 0.133857 |
| PASS | validation logits | D2 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D2 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D2 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D2 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.11e-07; limit 0.0001) |  |
| PASS | validation logits | D2 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.084987 vs 0.084987 |
| PASS | validation logits | D2 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | C0 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 0: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.21e-07; limit 0.01) |  |
| PASS | validation logits | C0 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 1: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.95e-07; limit 0.01) |  |
| PASS | validation logits | C0 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 2: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.33e-07; limit 0.01) |  |
| PASS | validation logits | C0 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 3: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 9.75e-04; limit 0.01) |  |
| PASS | validation logits | C0 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 4: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.20e-07; limit 0.01) |  |
| PASS | validation logits | C0 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 5: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.16e-07; limit 0.01) |  |
| PASS | validation logits | C0 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 6: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 9.60e-04; limit 0.01) |  |
| PASS | validation logits | C0 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 7: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 9.75e-04; limit 0.01) |  |
| PASS | validation logits | C0 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 8: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.50e-07; limit 0.01) |  |
| PASS | validation logits | C0 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | C0 seed 9: argmax of the logits = saved predictions (0 different labels; at most 2) |  |
| PASS | validation logits | C0 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 9.76e-04; limit 0.01) |  |
| PASS | validation logits | D3 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.11e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.081647 vs 0.081647 |
| PASS | validation logits | D3 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.14e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.083112 vs 0.083112 |
| PASS | validation logits | D3 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.99e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.081476 vs 0.081476 |
| PASS | validation logits | D3 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.27e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.080879 vs 0.080879 |
| PASS | validation logits | D3 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.20e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.078647 vs 0.078647 |
| PASS | validation logits | D3 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.94e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.068474 vs 0.068474 |
| PASS | validation logits | D3 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.28e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.068695 vs 0.068695 |
| PASS | validation logits | D3 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.18e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.082379 vs 0.082379 |
| PASS | validation logits | D3 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.34e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.072836 vs 0.072836 |
| PASS | validation logits | D3 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D3 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D3 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D3 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.08e-07; limit 0.0001) |  |
| PASS | validation logits | D3 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.082620 vs 0.082620 |
| PASS | validation logits | D3 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.14e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.071691 vs 0.071691 |
| PASS | validation logits | D4 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.12e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.081758 vs 0.081758 |
| PASS | validation logits | D4 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.25e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.082903 vs 0.082903 |
| PASS | validation logits | D4 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.16e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.085734 vs 0.085734 |
| PASS | validation logits | D4 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.10e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.076374 vs 0.076374 |
| PASS | validation logits | D4 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.24e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.066141 vs 0.066141 |
| PASS | validation logits | D4 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.18e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.076403 vs 0.076403 |
| PASS | validation logits | D4 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.21e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.099962 vs 0.099962 |
| PASS | validation logits | D4 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.06e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.073578 vs 0.073578 |
| PASS | validation logits | D4 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | D4 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | D4 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | D4 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.42e-07; limit 0.0001) |  |
| PASS | validation logits | D4 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode, no dropout) | 0.080276 vs 0.080276 |
| PASS | validation logits | D4 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | reused reference logits (Phase 4b) | efficientnet_b0: manifest declares reference A2, all runs consistent, 10 seeds |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 0: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 0: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 0: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 0: recomputed label flips (0) <= 2, probability difference (1.88e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 1: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 1: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 1: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 1: recomputed label flips (0) <= 2, probability difference (1.38e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 2: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 2: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 2: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 2: recomputed label flips (0) <= 2, probability difference (1.04e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 3: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 3: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 3: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 3: recomputed label flips (0) <= 2, probability difference (1.30e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 4: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 4: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 4: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 4: recomputed label flips (0) <= 2, probability difference (9.66e-04) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 5: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 5: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 5: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 5: recomputed label flips (0) <= 2, probability difference (2.04e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 6: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 6: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 6: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 6: recomputed label flips (0) <= 2, probability difference (9.67e-04) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 7: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 7: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 7: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 7: recomputed label flips (0) <= 2, probability difference (1.25e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 8: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 8: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 8: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 8: recomputed label flips (0) <= 2, probability difference (1.01e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 9: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 9: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 9: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | A2 seed 9: recomputed label flips (0) <= 2, probability difference (1.93e-03) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | convnext_tiny: manifest declares reference C0, all runs consistent, 10 seeds |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 0: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 0: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 0: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 0: recomputed label flips (0) <= 2, probability difference (2.21e-07) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 1: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 1: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 1: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 1: recomputed label flips (0) <= 2, probability difference (1.95e-07) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 2: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 2: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 2: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 2: recomputed label flips (0) <= 2, probability difference (2.33e-07) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 3: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 3: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 3: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 3: recomputed label flips (0) <= 2, probability difference (9.75e-04) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 4: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 4: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 4: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 4: recomputed label flips (0) <= 2, probability difference (2.20e-07) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 5: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 5: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 5: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 5: recomputed label flips (0) <= 2, probability difference (2.16e-07) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 6: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 6: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 6: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 6: recomputed label flips (0) <= 2, probability difference (9.60e-04) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 7: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 7: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 7: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 7: recomputed label flips (0) <= 2, probability difference (9.75e-04) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 8: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 8: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 8: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 8: recomputed label flips (0) <= 2, probability difference (2.50e-07) <= 0.01 and equal to the manifest |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 9: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 9: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 9: manifest SHA-256 of the logits = file in the backup |  |
| PASS | reused reference logits (Phase 4b) | C0 seed 9: recomputed label flips (0) <= 2, probability difference (9.76e-04) <= 0.01 and equal to the manifest |  |
| PASS | checkpoints | A2 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
| PASS | checkpoints | A2 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 17, 4022920 parameters |
| PASS | checkpoints | A2 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 23, 4022920 parameters |
| PASS | checkpoints | A2 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | A2 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 14, 4022920 parameters |
| PASS | checkpoints | A2 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 24, 4022920 parameters |
| PASS | checkpoints | A2 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 11, 4022920 parameters |
| PASS | checkpoints | A2 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | A2 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 20, 4022920 parameters |
| PASS | checkpoints | A2 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 24, 4022920 parameters |
| PASS | checkpoints | D1 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 19, 4022920 parameters |
| PASS | checkpoints | D1 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | D1 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | D1 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | D1 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 21, 4022920 parameters |
| PASS | checkpoints | D1 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | D1 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 22, 4022920 parameters |
| PASS | checkpoints | D1 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | D1 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | D1 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 24, 4022920 parameters |
| PASS | checkpoints | D2 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | D2 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 12, 4022920 parameters |
| PASS | checkpoints | D2 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | D2 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 13, 4022920 parameters |
| PASS | checkpoints | D2 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | D2 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | D2 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 24, 4022920 parameters |
| PASS | checkpoints | D2 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 18, 4022920 parameters |
| PASS | checkpoints | D2 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 8, 4022920 parameters |
| PASS | checkpoints | D2 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | C0 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 26, 27829356 parameters |
| PASS | checkpoints | C0 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 29, 27829356 parameters |
| PASS | checkpoints | C0 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 18, 27829356 parameters |
| PASS | checkpoints | C0 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 22, 27829356 parameters |
| PASS | checkpoints | C0 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | C0 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 22, 27829356 parameters |
| PASS | checkpoints | C0 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | C0 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | C0 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 22, 27829356 parameters |
| PASS | checkpoints | C0 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 10, 27829356 parameters |
| PASS | checkpoints | D3 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 27, 27829356 parameters |
| PASS | checkpoints | D3 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 24, 27829356 parameters |
| PASS | checkpoints | D3 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 11, 27829356 parameters |
| PASS | checkpoints | D3 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 18, 27829356 parameters |
| PASS | checkpoints | D3 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | D3 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | D3 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 19, 27829356 parameters |
| PASS | checkpoints | D3 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 29, 27829356 parameters |
| PASS | checkpoints | D3 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 26, 27829356 parameters |
| PASS | checkpoints | D3 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 22, 27829356 parameters |
| PASS | checkpoints | D4 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 15, 27829356 parameters |
| PASS | checkpoints | D4 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 21, 27829356 parameters |
| PASS | checkpoints | D4 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | D4 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 15, 27829356 parameters |
| PASS | checkpoints | D4 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | D4 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | D4 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | D4 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 5, 27829356 parameters |
| PASS | checkpoints | D4 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | D4 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 21, 27829356 parameters |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: start gates all PASS | 13/13 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: real-GPU pre-flight all PASS | 48/48, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the locked Phase-4c criteria hash |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | D1 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 26 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 19 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 20 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 28 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 25 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 15 epochs |
| PASS | Kaggle gates, logs and sources | D1 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D2 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | D1 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D1 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D2 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: notebook private, pinned Docker image, T4, code dataset and competition inputs | leonhirschpeck/psc-p4do-efficientnet-b0-cutmix-dropout |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: attached notebook sources are only the earlier verified reference notebooks (['leonhirschpeck/notebook428cc7fd3f']) |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: executed notebook source = prepared local notebook (all cells) | <workspace>/notebooks/phase4_do/kaggle_phase4do_efficientnet_b0_cutmix_dropout.ipynb |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: all 74 code/config files embedded in the executed notebook = repository files | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: start gates all PASS | 13/13 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: real-GPU pre-flight all PASS | 46/46, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the locked Phase-4c criteria hash |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | D3 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 22 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 28 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 18 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 25 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 22 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 26 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 12 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | D3 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | D4 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 28 epochs |
| PASS | Kaggle gates, logs and sources | convnext_tiny: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | D3 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D3 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | D4 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: notebook private, pinned Docker image, T4, code dataset and competition inputs | leonhirschpeck/psc-p4do-convnext-tiny-dropout |
| PASS | Kaggle gates, logs and sources | convnext_tiny: attached notebook sources are only the earlier verified reference notebooks (['leonhirschpeck/notebook428cc7fd3f']) |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: executed notebook source = prepared local notebook (all cells) | <workspace>/notebooks/phase4_do/kaggle_phase4do_convnext_tiny_dropout.ipynb |
| PASS | Kaggle gates, logs and sources | convnext_tiny: all 74 code/config files embedded in the executed notebook = repository files | [] |
| PASS | criteria | Phase-4c criteria file unchanged since fixed (SHA-256 as recorded before the runs) |  |
| PASS | criteria | thresholds identical to Phases 3-4b (+0.25 points, 7 of 10 seeds, accuracy -0.5 points, strict subset not lower) | {'min_mean_gain': (0.0025, 0.0025), 'min_positive_seeds': (7, 7), 'max_accuracy_drop': (0.005, 0.005), 'min_strict_gain': (0.0, 0.0)} |
| PASS | criteria | calibration settings of the criteria file: 15 equal-width bins, source = unmodified logits, secondary only |  |
| PASS | cross-check of the analysis files | per_run.csv: 60 rows x 15 metrics | [] |
| PASS | cross-check of the analysis files | descriptive.csv: mean, SD, median, minimum, maximum of every configuration and metric | [] |
| PASS | cross-check of the analysis files | intervals.csv: mean paired difference, 95 % interval, seeds higher / lower | [] |
| PASS | cross-check of the analysis files | sensitivity.csv: median and leave-one-seed-out range | [] |
| PASS | cross-check of the analysis files | paired_differences.csv: every per-seed difference |  |
| PASS | cross-check of the analysis files | analysis reports no missing run and marks calibration as secondary |  |
| PASS | cross-check of the analysis files | decision efficientnet_b0 = own application of the pre-defined rule (incl. the fragility flag) | None |
| PASS | cross-check of the analysis files | decision convnext_tiny = own application of the pre-defined rule (incl. the fragility flag) | None |
| PASS | cross-check of the analysis files | 2 decisions (one per architecture) |  |
| PASS | calibration analysis (secondary) | calibration_per_run.csv: ECE (15 bins), NLL, Brier, confidences of every run = own naive implementation | [] |
| PASS | calibration analysis (secondary) | calibration_descriptive.csv: mean, SD, median, min, max per arm | [] |
| PASS | calibration analysis (secondary) | calibration_intervals.csv: paired difference to the reference with 95 % t-interval | [] |
| PASS | calibration analysis (secondary) | calibration_paired_differences.csv: every per-seed difference |  |
| PASS | calibration analysis (secondary) | calibration_reliability.csv: 15 bins x 6 arms |  |
| PASS | calibration analysis (secondary) | calibration analysis never enters the decision (decisions.json is built from the primary metrics only) |  |
| PASS | calibration analysis (secondary) | calibration_reliability.csv: pooled counts, accuracy and mean confidence of every bin of every arm = own recomputation from the logits | [] |
| PASS | calibration analysis (secondary) | calibration_confidence_hist.csv: counts of correct and wrong predictions per confidence bin | [] |
| PASS | fitting analysis (descriptive) | fitting_per_run.csv: validation-loss minimum / rise, best epoch, training metrics of all 60 runs = own recomputation | [] |
| PASS | fitting analysis (descriptive) | fitting_intervals.csv: paired differences to the reference with 95 % t-intervals | [] |
| PASS | fitting analysis (descriptive) | fitting_verdicts.csv = own application of the pre-declared fitting rules | [] |
| PASS | fitting analysis (descriptive) | fitting rules are recorded in decisions.json and never enter the selection |  |
| PASS | earlier artifacts | all 4937 files recorded before the Phase-4c runs (results, backups, reports, code, assets) are unchanged | [] |
| PASS | earlier artifacts | Phase-4 backup (the 20 A2 and 10 C0 reference runs of Phase 4 among them) unchanged: 708/708 files equal their manifest SHA-256 | [] |
| PASS | earlier artifacts | Phase-4b backup (the reused reference logits among them) unchanged: 730/730 files equal their manifest SHA-256 | [] |
