# Phase 4d – independent verification of 60 runs: PASS

2052/2052 checks PASS (`scripts/verify_phase4wd_results.py`; per-run tolerance 1e-12, aggregates and calibration 1e-9).

| Group | Passed | Total |
|---|---:|---:|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 7 | 7 |
| experimental conditions | 240 | 240 |
| integrity and identity | 220 | 220 |
| weight-decay records | 160 | 160 |
| validation logits | 260 | 260 |
| reused reference logits (Phase 4b) | 82 | 82 |
| checkpoints | 60 | 60 |
| Kaggle gates, logs and sources | 108 | 108 |
| criteria | 3 | 3 |
| cross-check of the analysis files | 9 | 9 |
| calibration analysis (secondary) | 8 | 8 |
| fitting analysis (descriptive) | 4 | 4 |
| treatment check (weight norms, decay strength) | 42 | 42 |
| earlier artifacts | 4 | 4 |

## Not verifiable locally

- Inference on the validation images was not repeated locally: the image data are not stored locally. The logits of the new runs are those written by the training runs; the logits of the 20 reference runs are the ones recovered inside the Phase-4b Kaggle sessions from the saved checkpoints and reused (manifest, SHA-256, label flips and order are checked here, the inference itself is not repeated).
- The optimiser state is not stored. That the configured decay was applied rests on the resolved config.yaml of each run, on the tested optimiser construction (unit tests and GPU pre-flight) and on the weight norms of the saved checkpoints, which are compared with the reference of the same seed here.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches are not stored; the CutMix decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- Training loss and accuracy are measured in train mode (for EfficientNet-B0 half of the batches CutMix-mixed); they are reported and compared with validation for ConvNeXt-Tiny only.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- References come from earlier sessions (A2: Phase 4; C0 seeds 0-2: Phase 2, seeds 3-9: Phase-3 extension), the new runs from the Phase-4d sessions.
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
| PASS | per-run artifacts | W1 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 0: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | W1 seed 0: macro-F1 = metrics.json | 0.98637121957132268 vs 0.9863712195713229 |
| PASS | per-run artifacts | W1 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 0: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | W1 seed 0: strict macro-F1 = strict_metrics.json | 0.98530142529543374 vs 0.98530142529543374 |
| PASS | per-run artifacts | W1 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | W1 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.986371, final 0.986316/0.986371 |
| PASS | per-run artifacts | W1 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 1: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | W1 seed 1: macro-F1 = metrics.json | 0.97938789020604078 vs 0.97938789020604078 |
| PASS | per-run artifacts | W1 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 1: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | W1 seed 1: strict macro-F1 = strict_metrics.json | 0.97902019021879827 vs 0.97902019021879827 |
| PASS | per-run artifacts | W1 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 12, epochs 19, early_stopped True |
| PASS | per-run artifacts | W1 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.979388, final 0.980000/0.979388 |
| PASS | per-run artifacts | W1 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 2: accuracy = metrics.json | 0.98842105263157898 vs 0.98842105263157898 |
| PASS | per-run artifacts | W1 seed 2: macro-F1 = metrics.json | 0.98785919658899701 vs 0.98785919658899723 |
| PASS | per-run artifacts | W1 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 2: strict accuracy = strict_metrics.json | 0.9877232142857143 vs 0.9877232142857143 |
| PASS | per-run artifacts | W1 seed 2: strict macro-F1 = strict_metrics.json | 0.98699371005425374 vs 0.98699371005425374 |
| PASS | per-run artifacts | W1 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | W1 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.988421/0.987859, final 0.988421/0.987859 |
| PASS | per-run artifacts | W1 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 3: accuracy = metrics.json | 0.96210526315789469 vs 0.96210526315789469 |
| PASS | per-run artifacts | W1 seed 3: macro-F1 = metrics.json | 0.96045883367893115 vs 0.96045883367893126 |
| PASS | per-run artifacts | W1 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 3: strict accuracy = strict_metrics.json | 0.9598214285714286 vs 0.9598214285714286 |
| PASS | per-run artifacts | W1 seed 3: strict macro-F1 = strict_metrics.json | 0.95749700521955372 vs 0.95749700521955361 |
| PASS | per-run artifacts | W1 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 5, epochs 12, early_stopped True |
| PASS | per-run artifacts | W1 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.962105/0.960459, final 0.962105/0.960459 |
| PASS | per-run artifacts | W1 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 4: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | W1 seed 4: macro-F1 = metrics.json | 0.98636030344608938 vs 0.98636030344608938 |
| PASS | per-run artifacts | W1 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 4: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | W1 seed 4: strict macro-F1 = strict_metrics.json | 0.98535171973546054 vs 0.98535171973546065 |
| PASS | per-run artifacts | W1 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | W1 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.986360, final 0.986316/0.986360 |
| PASS | per-run artifacts | W1 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 5: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | W1 seed 5: macro-F1 = metrics.json | 0.98187326785088469 vs 0.98187326785088469 |
| PASS | per-run artifacts | W1 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 5: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | W1 seed 5: strict macro-F1 = strict_metrics.json | 0.98056704399239969 vs 0.9805670439923998 |
| PASS | per-run artifacts | W1 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | W1 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981873, final 0.983158/0.981873 |
| PASS | per-run artifacts | W1 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 6: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | W1 seed 6: macro-F1 = metrics.json | 0.98049562612042385 vs 0.98049562612042385 |
| PASS | per-run artifacts | W1 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 6: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | W1 seed 6: strict macro-F1 = strict_metrics.json | 0.97915113927118858 vs 0.97915113927118858 |
| PASS | per-run artifacts | W1 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 21, epochs 28, early_stopped True |
| PASS | per-run artifacts | W1 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980496, final 0.982105/0.980496 |
| PASS | per-run artifacts | W1 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 7: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | W1 seed 7: macro-F1 = metrics.json | 0.98541325573767313 vs 0.98541325573767302 |
| PASS | per-run artifacts | W1 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 7: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | W1 seed 7: strict macro-F1 = strict_metrics.json | 0.98426963502750209 vs 0.98426963502750209 |
| PASS | per-run artifacts | W1 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | W1 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985413, final 0.986316/0.985413 |
| PASS | per-run artifacts | W1 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 8: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | W1 seed 8: macro-F1 = metrics.json | 0.98345613611899019 vs 0.9834561361189903 |
| PASS | per-run artifacts | W1 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 8: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | W1 seed 8: strict macro-F1 = strict_metrics.json | 0.98216021761383809 vs 0.98216021761383809 |
| PASS | per-run artifacts | W1 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | W1 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983456, final 0.984211/0.983456 |
| PASS | per-run artifacts | W1 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W1 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W1 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W1 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W1 seed 9: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | W1 seed 9: macro-F1 = metrics.json | 0.98310496784391888 vs 0.98310496784391888 |
| PASS | per-run artifacts | W1 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W1 seed 9: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | W1 seed 9: strict macro-F1 = strict_metrics.json | 0.98169756709923262 vs 0.98169756709923262 |
| PASS | per-run artifacts | W1 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W1 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W1 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | W1 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W1 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.983105, final 0.983158/0.983105 |
| PASS | per-run artifacts | W2 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 0: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | W2 seed 0: macro-F1 = metrics.json | 0.98045465899589901 vs 0.98045465899589879 |
| PASS | per-run artifacts | W2 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 0: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | W2 seed 0: strict macro-F1 = strict_metrics.json | 0.97876027065606286 vs 0.97876027065606286 |
| PASS | per-run artifacts | W2 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | W2 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.980455, final 0.981053/0.980455 |
| PASS | per-run artifacts | W2 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 1: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | W2 seed 1: macro-F1 = metrics.json | 0.98171594879974367 vs 0.98171594879974355 |
| PASS | per-run artifacts | W2 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 1: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | W2 seed 1: strict macro-F1 = strict_metrics.json | 0.98019132320731195 vs 0.98019132320731195 |
| PASS | per-run artifacts | W2 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | W2 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981716, final 0.983158/0.981716 |
| PASS | per-run artifacts | W2 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 2: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | W2 seed 2: macro-F1 = metrics.json | 0.98029861380298955 vs 0.98029861380298955 |
| PASS | per-run artifacts | W2 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 2: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | W2 seed 2: strict macro-F1 = strict_metrics.json | 0.97858673103099791 vs 0.9785867310309978 |
| PASS | per-run artifacts | W2 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | W2 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.980299, final 0.981053/0.980299 |
| PASS | per-run artifacts | W2 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 3: accuracy = metrics.json | 0.9536842105263158 vs 0.9536842105263158 |
| PASS | per-run artifacts | W2 seed 3: macro-F1 = metrics.json | 0.95263778109763309 vs 0.95263778109763331 |
| PASS | per-run artifacts | W2 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 3: strict accuracy = strict_metrics.json | 0.9520089285714286 vs 0.9520089285714286 |
| PASS | per-run artifacts | W2 seed 3: strict macro-F1 = strict_metrics.json | 0.95018553156155017 vs 0.95018553156155017 |
| PASS | per-run artifacts | W2 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 5, epochs 12, early_stopped True |
| PASS | per-run artifacts | W2 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.953684/0.952638, final 0.953684/0.952638 |
| PASS | per-run artifacts | W2 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 4: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | W2 seed 4: macro-F1 = metrics.json | 0.97640404435509487 vs 0.97640404435509476 |
| PASS | per-run artifacts | W2 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 4: strict accuracy = strict_metrics.json | 0.9765625 vs 0.9765625 |
| PASS | per-run artifacts | W2 seed 4: strict macro-F1 = strict_metrics.json | 0.97440124097325154 vs 0.97440124097325154 |
| PASS | per-run artifacts | W2 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | W2 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.976404, final 0.977895/0.976404 |
| PASS | per-run artifacts | W2 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 5: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | W2 seed 5: macro-F1 = metrics.json | 0.98124391670932809 vs 0.98124391670932809 |
| PASS | per-run artifacts | W2 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 5: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | W2 seed 5: strict macro-F1 = strict_metrics.json | 0.97961245245053907 vs 0.97961245245053907 |
| PASS | per-run artifacts | W2 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | W2 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.981244, final 0.982105/0.981244 |
| PASS | per-run artifacts | W2 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 6: accuracy = metrics.json | 0.97578947368421054 vs 0.97578947368421054 |
| PASS | per-run artifacts | W2 seed 6: macro-F1 = metrics.json | 0.97241453966339098 vs 0.97241453966339098 |
| PASS | per-run artifacts | W2 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 6: strict accuracy = strict_metrics.json | 0.9743303571428571 vs 0.9743303571428571 |
| PASS | per-run artifacts | W2 seed 6: strict macro-F1 = strict_metrics.json | 0.97055568973380357 vs 0.97055568973380346 |
| PASS | per-run artifacts | W2 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 13, epochs 20, early_stopped True |
| PASS | per-run artifacts | W2 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.975789/0.972415, final 0.975789/0.972415 |
| PASS | per-run artifacts | W2 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 7: accuracy = metrics.json | 0.95684210526315794 vs 0.95684210526315794 |
| PASS | per-run artifacts | W2 seed 7: macro-F1 = metrics.json | 0.95179533986644005 vs 0.95179533986644005 |
| PASS | per-run artifacts | W2 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 7: strict accuracy = strict_metrics.json | 0.9542410714285714 vs 0.9542410714285714 |
| PASS | per-run artifacts | W2 seed 7: strict macro-F1 = strict_metrics.json | 0.94832314803821216 vs 0.94832314803821216 |
| PASS | per-run artifacts | W2 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 7, epochs 14, early_stopped True |
| PASS | per-run artifacts | W2 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.956842/0.951795, final 0.956842/0.951795 |
| PASS | per-run artifacts | W2 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 8: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | W2 seed 8: macro-F1 = metrics.json | 0.97727213595822737 vs 0.97727213595822737 |
| PASS | per-run artifacts | W2 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 8: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | W2 seed 8: strict macro-F1 = strict_metrics.json | 0.97673864177935688 vs 0.97673864177935688 |
| PASS | per-run artifacts | W2 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | W2 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.977272, final 0.978947/0.977272 |
| PASS | per-run artifacts | W2 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W2 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W2 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W2 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W2 seed 9: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | W2 seed 9: macro-F1 = metrics.json | 0.97842686605561635 vs 0.97842686605561624 |
| PASS | per-run artifacts | W2 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W2 seed 9: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | W2 seed 9: strict macro-F1 = strict_metrics.json | 0.97674047012653176 vs 0.97674047012653176 |
| PASS | per-run artifacts | W2 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W2 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W2 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | W2 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W2 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.978427, final 0.981053/0.978427 |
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
| PASS | per-run artifacts | W3 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 0: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | W3 seed 0: macro-F1 = metrics.json | 0.98426171104135751 vs 0.98426171104135751 |
| PASS | per-run artifacts | W3 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 0: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | W3 seed 0: strict macro-F1 = strict_metrics.json | 0.98308086453453447 vs 0.98308086453453436 |
| PASS | per-run artifacts | W3 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | W3 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.984262, final 0.985263/0.984262 |
| PASS | per-run artifacts | W3 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 1: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | W3 seed 1: macro-F1 = metrics.json | 0.98247651528411761 vs 0.98247651528411761 |
| PASS | per-run artifacts | W3 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 1: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | W3 seed 1: strict macro-F1 = strict_metrics.json | 0.98119349761695684 vs 0.98119349761695684 |
| PASS | per-run artifacts | W3 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | W3 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982477, final 0.984211/0.982477 |
| PASS | per-run artifacts | W3 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 2: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | W3 seed 2: macro-F1 = metrics.json | 0.98416986845506582 vs 0.98416986845506582 |
| PASS | per-run artifacts | W3 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 2: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | W3 seed 2: strict macro-F1 = strict_metrics.json | 0.98297897269505918 vs 0.98297897269505896 |
| PASS | per-run artifacts | W3 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 14, epochs 21, early_stopped True |
| PASS | per-run artifacts | W3 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.984170, final 0.984211/0.984170 |
| PASS | per-run artifacts | W3 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 3: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | W3 seed 3: macro-F1 = metrics.json | 0.97865080579965136 vs 0.97865080579965136 |
| PASS | per-run artifacts | W3 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 3: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | W3 seed 3: strict macro-F1 = strict_metrics.json | 0.97718715821521218 vs 0.97718715821521229 |
| PASS | per-run artifacts | W3 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 13, epochs 20, early_stopped True |
| PASS | per-run artifacts | W3 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.978651, final 0.981053/0.978651 |
| PASS | per-run artifacts | W3 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 4: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | W3 seed 4: macro-F1 = metrics.json | 0.98035817327418362 vs 0.98035817327418362 |
| PASS | per-run artifacts | W3 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 4: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | W3 seed 4: strict macro-F1 = strict_metrics.json | 0.97902433448396087 vs 0.97902433448396087 |
| PASS | per-run artifacts | W3 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 13, epochs 20, early_stopped True |
| PASS | per-run artifacts | W3 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980358, final 0.982105/0.980358 |
| PASS | per-run artifacts | W3 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 5: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | W3 seed 5: macro-F1 = metrics.json | 0.98111703247294724 vs 0.98111703247294713 |
| PASS | per-run artifacts | W3 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 5: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | W3 seed 5: strict macro-F1 = strict_metrics.json | 0.97998303312687096 vs 0.97998303312687096 |
| PASS | per-run artifacts | W3 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | W3 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.981117, final 0.984211/0.981117 |
| PASS | per-run artifacts | W3 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 6: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | W3 seed 6: macro-F1 = metrics.json | 0.98096183275891047 vs 0.98096183275891047 |
| PASS | per-run artifacts | W3 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 6: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | W3 seed 6: strict macro-F1 = strict_metrics.json | 0.97979491459276058 vs 0.97979491459276058 |
| PASS | per-run artifacts | W3 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 17, epochs 24, early_stopped True |
| PASS | per-run artifacts | W3 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.980962, final 0.983158/0.980962 |
| PASS | per-run artifacts | W3 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 7: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | W3 seed 7: macro-F1 = metrics.json | 0.97776933784940401 vs 0.9777693378494039 |
| PASS | per-run artifacts | W3 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 7: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | W3 seed 7: strict macro-F1 = strict_metrics.json | 0.97585579112626331 vs 0.97585579112626331 |
| PASS | per-run artifacts | W3 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 9, epochs 16, early_stopped True |
| PASS | per-run artifacts | W3 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.977769, final 0.978947/0.977769 |
| PASS | per-run artifacts | W3 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 8: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | W3 seed 8: macro-F1 = metrics.json | 0.98276371297565213 vs 0.98276371297565224 |
| PASS | per-run artifacts | W3 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 8: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | W3 seed 8: strict macro-F1 = strict_metrics.json | 0.98164083401289393 vs 0.98164083401289381 |
| PASS | per-run artifacts | W3 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | W3 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.982764, final 0.985263/0.982764 |
| PASS | per-run artifacts | W3 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W3 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W3 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W3 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W3 seed 9: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | W3 seed 9: macro-F1 = metrics.json | 0.98246518417584838 vs 0.98246518417584838 |
| PASS | per-run artifacts | W3 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W3 seed 9: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | W3 seed 9: strict macro-F1 = strict_metrics.json | 0.98117854611242006 vs 0.98117854611242006 |
| PASS | per-run artifacts | W3 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W3 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W3 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | W3 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W3 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982465, final 0.984211/0.982465 |
| PASS | per-run artifacts | W4 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 0: accuracy = metrics.json | 0.96631578947368424 vs 0.96631578947368424 |
| PASS | per-run artifacts | W4 seed 0: macro-F1 = metrics.json | 0.96041634214557181 vs 0.96041634214557181 |
| PASS | per-run artifacts | W4 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 0: strict accuracy = strict_metrics.json | 0.9642857142857143 vs 0.9642857142857143 |
| PASS | per-run artifacts | W4 seed 0: strict macro-F1 = strict_metrics.json | 0.9574782445286254 vs 0.95747824452862529 |
| PASS | per-run artifacts | W4 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 8, epochs 15, early_stopped True |
| PASS | per-run artifacts | W4 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.966316/0.960416, final 0.966316/0.960416 |
| PASS | per-run artifacts | W4 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 1: accuracy = metrics.json | 0.95789473684210524 vs 0.95789473684210524 |
| PASS | per-run artifacts | W4 seed 1: macro-F1 = metrics.json | 0.95385839263630512 vs 0.95385839263630512 |
| PASS | per-run artifacts | W4 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 1: strict accuracy = strict_metrics.json | 0.9553571428571429 vs 0.9553571428571429 |
| PASS | per-run artifacts | W4 seed 1: strict macro-F1 = strict_metrics.json | 0.95066727210343105 vs 0.95066727210343094 |
| PASS | per-run artifacts | W4 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 4, epochs 11, early_stopped True |
| PASS | per-run artifacts | W4 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.957895/0.953858, final 0.957895/0.953858 |
| PASS | per-run artifacts | W4 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 2: accuracy = metrics.json | 0.95894736842105266 vs 0.95894736842105266 |
| PASS | per-run artifacts | W4 seed 2: macro-F1 = metrics.json | 0.95053647725456925 vs 0.95053647725456936 |
| PASS | per-run artifacts | W4 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 2: strict accuracy = strict_metrics.json | 0.9564732142857143 vs 0.9564732142857143 |
| PASS | per-run artifacts | W4 seed 2: strict macro-F1 = strict_metrics.json | 0.94709598233842962 vs 0.94709598233842962 |
| PASS | per-run artifacts | W4 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 7, epochs 14, early_stopped True |
| PASS | per-run artifacts | W4 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.958947/0.950536, final 0.958947/0.950536 |
| PASS | per-run artifacts | W4 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 3: accuracy = metrics.json | 0.96210526315789469 vs 0.96210526315789469 |
| PASS | per-run artifacts | W4 seed 3: macro-F1 = metrics.json | 0.95549309165871732 vs 0.95549309165871732 |
| PASS | per-run artifacts | W4 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 3: strict accuracy = strict_metrics.json | 0.9598214285714286 vs 0.9598214285714286 |
| PASS | per-run artifacts | W4 seed 3: strict macro-F1 = strict_metrics.json | 0.95222156067919139 vs 0.95222156067919139 |
| PASS | per-run artifacts | W4 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 6, epochs 13, early_stopped True |
| PASS | per-run artifacts | W4 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.962105/0.955493, final 0.962105/0.955493 |
| PASS | per-run artifacts | W4 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 4: accuracy = metrics.json | 0.96736842105263154 vs 0.96736842105263154 |
| PASS | per-run artifacts | W4 seed 4: macro-F1 = metrics.json | 0.96455793799432132 vs 0.9645579379943211 |
| PASS | per-run artifacts | W4 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 4: strict accuracy = strict_metrics.json | 0.9654017857142857 vs 0.9654017857142857 |
| PASS | per-run artifacts | W4 seed 4: strict macro-F1 = strict_metrics.json | 0.96188769237420058 vs 0.96188769237420046 |
| PASS | per-run artifacts | W4 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 5, epochs 12, early_stopped True |
| PASS | per-run artifacts | W4 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.967368/0.964558, final 0.967368/0.964558 |
| PASS | per-run artifacts | W4 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 5: accuracy = metrics.json | 0.95789473684210524 vs 0.95789473684210524 |
| PASS | per-run artifacts | W4 seed 5: macro-F1 = metrics.json | 0.95426270312274131 vs 0.95426270312274131 |
| PASS | per-run artifacts | W4 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 5: strict accuracy = strict_metrics.json | 0.9564732142857143 vs 0.9564732142857143 |
| PASS | per-run artifacts | W4 seed 5: strict macro-F1 = strict_metrics.json | 0.9522021711532499 vs 0.95220217115324968 |
| PASS | per-run artifacts | W4 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 5, epochs 12, early_stopped True |
| PASS | per-run artifacts | W4 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.957895/0.954263, final 0.957895/0.954263 |
| PASS | per-run artifacts | W4 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 6: accuracy = metrics.json | 0.95789473684210524 vs 0.95789473684210524 |
| PASS | per-run artifacts | W4 seed 6: macro-F1 = metrics.json | 0.95287660333266544 vs 0.95287660333266544 |
| PASS | per-run artifacts | W4 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 6: strict accuracy = strict_metrics.json | 0.9564732142857143 vs 0.9564732142857143 |
| PASS | per-run artifacts | W4 seed 6: strict macro-F1 = strict_metrics.json | 0.95079861240666286 vs 0.95079861240666286 |
| PASS | per-run artifacts | W4 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 4, epochs 11, early_stopped True |
| PASS | per-run artifacts | W4 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.957895/0.952877, final 0.957895/0.952877 |
| PASS | per-run artifacts | W4 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 7: accuracy = metrics.json | 0.96736842105263154 vs 0.96736842105263154 |
| PASS | per-run artifacts | W4 seed 7: macro-F1 = metrics.json | 0.96238999671523173 vs 0.96238999671523173 |
| PASS | per-run artifacts | W4 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 7: strict accuracy = strict_metrics.json | 0.9654017857142857 vs 0.9654017857142857 |
| PASS | per-run artifacts | W4 seed 7: strict macro-F1 = strict_metrics.json | 0.95958644358575418 vs 0.95958644358575429 |
| PASS | per-run artifacts | W4 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 8, epochs 15, early_stopped True |
| PASS | per-run artifacts | W4 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.967368/0.962390, final 0.967368/0.962390 |
| PASS | per-run artifacts | W4 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 8: accuracy = metrics.json | 0.95999999999999996 vs 0.95999999999999996 |
| PASS | per-run artifacts | W4 seed 8: macro-F1 = metrics.json | 0.95370480119556866 vs 0.95370480119556866 |
| PASS | per-run artifacts | W4 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 8: strict accuracy = strict_metrics.json | 0.9587053571428571 vs 0.9587053571428571 |
| PASS | per-run artifacts | W4 seed 8: strict macro-F1 = strict_metrics.json | 0.9518305826920036 vs 0.95183058269200338 |
| PASS | per-run artifacts | W4 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 7, epochs 14, early_stopped True |
| PASS | per-run artifacts | W4 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.960000/0.953705, final 0.960000/0.953705 |
| PASS | per-run artifacts | W4 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | W4 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | W4 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | W4 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | W4 seed 9: accuracy = metrics.json | 0.95684210526315794 vs 0.95684210526315794 |
| PASS | per-run artifacts | W4 seed 9: macro-F1 = metrics.json | 0.95157895165974582 vs 0.95157895165974582 |
| PASS | per-run artifacts | W4 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | W4 seed 9: strict accuracy = strict_metrics.json | 0.9575892857142857 vs 0.9575892857142857 |
| PASS | per-run artifacts | W4 seed 9: strict macro-F1 = strict_metrics.json | 0.95234409583794388 vs 0.95234409583794377 |
| PASS | per-run artifacts | W4 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | W4 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | W4 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 6, epochs 13, early_stopped True |
| PASS | per-run artifacts | W4 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | W4 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.956842/0.951579, final 0.956842/0.951579 |
| PASS | run matrix | exactly 60 runs: 6 configurations x seeds 0-9, each once; 40 of them new |  |
| PASS | run matrix | efficientnet_b0: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | convnext_tiny: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | 60 different best.pt files (no run copied or repeated) |  |
| PASS | run matrix | 60 different val_predictions.csv files (no run copied or repeated) |  |
| PASS | run matrix | 60 different history.csv files (no run copied or repeated) |  |
| PASS | run matrix | 40 different val_logits.npy files among the new runs |  |
| PASS | experimental conditions | A2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 0: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 1: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 2: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 3: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 4: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 5: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 6: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 7: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 8: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 9: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 0: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 0: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 0: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 0: no balancing record |  |
| PASS | experimental conditions | W1 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 1: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 1: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 1: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 1: no balancing record |  |
| PASS | experimental conditions | W1 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 2: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 2: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 2: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 2: no balancing record |  |
| PASS | experimental conditions | W1 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 3: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 3: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 3: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 3: no balancing record |  |
| PASS | experimental conditions | W1 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 4: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 4: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 4: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 4: no balancing record |  |
| PASS | experimental conditions | W1 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 5: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 5: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 5: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 5: no balancing record |  |
| PASS | experimental conditions | W1 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 6: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 6: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 6: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 6: no balancing record |  |
| PASS | experimental conditions | W1 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 7: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 7: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 7: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 7: no balancing record |  |
| PASS | experimental conditions | W1 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 8: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 8: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 8: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 8: no balancing record |  |
| PASS | experimental conditions | W1 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W1 seed 9: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.05, 0.0001), 'experiment_name': ('w1_efficientnet_b0_cutmix_wd005', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W1 seed 9: AdamW weight decay = 0.05 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W1 seed 9: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W1 seed 9: no balancing record |  |
| PASS | experimental conditions | W2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 0: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 0: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 0: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 0: no balancing record |  |
| PASS | experimental conditions | W2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 1: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 1: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 1: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 1: no balancing record |  |
| PASS | experimental conditions | W2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 2: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 2: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 2: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 2: no balancing record |  |
| PASS | experimental conditions | W2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 3: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 3: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 3: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 3: no balancing record |  |
| PASS | experimental conditions | W2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 4: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 4: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 4: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 4: no balancing record |  |
| PASS | experimental conditions | W2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 5: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 5: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 5: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 5: no balancing record |  |
| PASS | experimental conditions | W2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 6: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 6: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 6: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 6: no balancing record |  |
| PASS | experimental conditions | W2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 7: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 7: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 7: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 7: no balancing record |  |
| PASS | experimental conditions | W2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 8: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 8: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 8: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 8: no balancing record |  |
| PASS | experimental conditions | W2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W2 seed 9: resolved config differs from A2 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w2_efficientnet_b0_cutmix_wd050', 'a2_efficientnet_b0_cutmix')} |
| PASS | experimental conditions | W2 seed 9: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | W2 seed 9: validation files, order and labels = A2 |  |
| PASS | experimental conditions | W2 seed 9: no balancing record |  |
| PASS | experimental conditions | C0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 0: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 1: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 2: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 3: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 4: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 5: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 6: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 7: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 8: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 9: reference has AdamW weight decay 0.0001, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 0: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 0: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 0: no balancing record |  |
| PASS | experimental conditions | W3 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 1: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 1: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 1: no balancing record |  |
| PASS | experimental conditions | W3 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 2: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 2: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 2: no balancing record |  |
| PASS | experimental conditions | W3 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 3: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 3: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 3: no balancing record |  |
| PASS | experimental conditions | W3 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 4: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 4: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 4: no balancing record |  |
| PASS | experimental conditions | W3 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 5: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 5: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 5: no balancing record |  |
| PASS | experimental conditions | W3 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 6: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 6: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 6: no balancing record |  |
| PASS | experimental conditions | W3 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 7: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 7: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 7: no balancing record |  |
| PASS | experimental conditions | W3 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 8: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 8: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 8: no balancing record |  |
| PASS | experimental conditions | W3 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W3 seed 9: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (0.5, 0.0001), 'experiment_name': ('w3_convnext_tiny_wd050', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W3 seed 9: AdamW weight decay = 0.5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W3 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W3 seed 9: no balancing record |  |
| PASS | experimental conditions | W4 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 0: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 0: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 0: no balancing record |  |
| PASS | experimental conditions | W4 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 1: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 1: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 1: no balancing record |  |
| PASS | experimental conditions | W4 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 2: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 2: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 2: no balancing record |  |
| PASS | experimental conditions | W4 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 3: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 3: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 3: no balancing record |  |
| PASS | experimental conditions | W4 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 4: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 4: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 4: no balancing record |  |
| PASS | experimental conditions | W4 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 5: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 5: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 5: no balancing record |  |
| PASS | experimental conditions | W4 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 6: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 6: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 6: no balancing record |  |
| PASS | experimental conditions | W4 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 7: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 7: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 7: no balancing record |  |
| PASS | experimental conditions | W4 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 8: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 8: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 8: no balancing record |  |
| PASS | experimental conditions | W4 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | W4 seed 9: resolved config differs from C0 only by name, weight decay and the logits flag | {'output.save_val_logits': (True, None), 'train.weight_decay': (5.0, 0.0001), 'experiment_name': ('w4_convnext_tiny_wd500', 'e4_convnext_tiny')} |
| PASS | experimental conditions | W4 seed 9: AdamW weight decay = 5 (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | W4 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | W4 seed 9: no balancing record |  |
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
| PASS | integrity and identity | W1 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 0: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 1: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 2: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 3: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 4: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 5: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 6: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 7: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 8: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W1 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W1 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W1 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W1 seed 9: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 0: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 1: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 2: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 3: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 4: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 5: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 6: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 7: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 8: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W2 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W2 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W2 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W2 seed 9: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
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
| PASS | integrity and identity | W3 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 0: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 1: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 2: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 3: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 4: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 5: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 6: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 7: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 8: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W3 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W3 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W3 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W3 seed 9: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 0: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 1: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 2: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 3: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 4: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 5: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 6: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 7: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 8: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | W4 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | W4 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | W4 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | W4 seed 9: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | weight-decay records | A2 seed 0: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | A2 seed 1: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 24 epochs |
| PASS | weight-decay records | A2 seed 2: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | A2 seed 3: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | A2 seed 4: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 21 epochs |
| PASS | weight-decay records | A2 seed 5: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | A2 seed 6: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 18 epochs |
| PASS | weight-decay records | A2 seed 7: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | A2 seed 8: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 27 epochs |
| PASS | weight-decay records | A2 seed 9: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W1 seed 0: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W1 seed 0: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 0: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 0: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W1 seed 1: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 19 epochs |
| PASS | weight-decay records | W1 seed 1: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 1: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 1: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 19 epochs |
| PASS | weight-decay records | W1 seed 2: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W1 seed 2: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 2: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 2: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W1 seed 3: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 12 epochs |
| PASS | weight-decay records | W1 seed 3: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 3: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 3: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 12 epochs |
| PASS | weight-decay records | W1 seed 4: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W1 seed 4: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 4: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 4: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W1 seed 5: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 23 epochs |
| PASS | weight-decay records | W1 seed 5: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 5: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 5: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 23 epochs |
| PASS | weight-decay records | W1 seed 6: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 28 epochs |
| PASS | weight-decay records | W1 seed 6: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 6: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 6: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 28 epochs |
| PASS | weight-decay records | W1 seed 7: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W1 seed 7: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 7: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 7: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W1 seed 8: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W1 seed 8: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 8: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 8: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W1 seed 9: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W1 seed 9: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W1 seed 9: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W1 seed 9: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W2 seed 0: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W2 seed 0: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 0: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 0: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W2 seed 1: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W2 seed 1: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 1: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 1: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W2 seed 2: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W2 seed 2: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 2: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 2: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W2 seed 3: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 12 epochs |
| PASS | weight-decay records | W2 seed 3: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 3: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 3: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 12 epochs |
| PASS | weight-decay records | W2 seed 4: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W2 seed 4: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 4: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 4: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W2 seed 5: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W2 seed 5: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 5: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 5: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W2 seed 6: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 20 epochs |
| PASS | weight-decay records | W2 seed 6: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 6: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 6: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 20 epochs |
| PASS | weight-decay records | W2 seed 7: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 14 epochs |
| PASS | weight-decay records | W2 seed 7: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 7: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 7: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 14 epochs |
| PASS | weight-decay records | W2 seed 8: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W2 seed 8: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 8: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 8: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | W2 seed 9: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W2 seed 9: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W2 seed 9: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing |  |
| PASS | weight-decay records | W2 seed 9: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch | 30 epochs |
| PASS | weight-decay records | C0 seed 0: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | C0 seed 1: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | C0 seed 2: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 25 epochs |
| PASS | weight-decay records | C0 seed 3: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 29 epochs |
| PASS | weight-decay records | C0 seed 4: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 23 epochs |
| PASS | weight-decay records | C0 seed 5: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 29 epochs |
| PASS | weight-decay records | C0 seed 6: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 23 epochs |
| PASS | weight-decay records | C0 seed 7: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | C0 seed 8: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 29 epochs |
| PASS | weight-decay records | C0 seed 9: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 17 epochs |
| PASS | weight-decay records | W3 seed 0: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W3 seed 0: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 0: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 1: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W3 seed 1: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 1: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 2: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 21 epochs |
| PASS | weight-decay records | W3 seed 2: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 2: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 3: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 20 epochs |
| PASS | weight-decay records | W3 seed 3: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 3: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 4: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 20 epochs |
| PASS | weight-decay records | W3 seed 4: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 4: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 5: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W3 seed 5: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 5: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 6: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 24 epochs |
| PASS | weight-decay records | W3 seed 6: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 6: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 7: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 16 epochs |
| PASS | weight-decay records | W3 seed 7: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 7: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 8: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W3 seed 8: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 8: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W3 seed 9: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 30 epochs |
| PASS | weight-decay records | W3 seed 9: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W3 seed 9: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 0: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 15 epochs |
| PASS | weight-decay records | W4 seed 0: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 0: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 1: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 11 epochs |
| PASS | weight-decay records | W4 seed 1: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 1: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 2: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 14 epochs |
| PASS | weight-decay records | W4 seed 2: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 2: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 3: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 13 epochs |
| PASS | weight-decay records | W4 seed 3: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 3: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 4: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 12 epochs |
| PASS | weight-decay records | W4 seed 4: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 4: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 5: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 12 epochs |
| PASS | weight-decay records | W4 seed 5: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 5: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 6: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 11 epochs |
| PASS | weight-decay records | W4 seed 6: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 6: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 7: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 15 epochs |
| PASS | weight-decay records | W4 seed 7: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 7: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 8: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 14 epochs |
| PASS | weight-decay records | W4 seed 8: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 8: no mixing record in a run without mixing |  |
| PASS | weight-decay records | W4 seed 9: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs | 13 epochs |
| PASS | weight-decay records | W4 seed 9: metrics.json records the learning rate of the configuration and no label smoothing |  |
| PASS | weight-decay records | W4 seed 9: no mixing record in a run without mixing |  |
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
| PASS | validation logits | W1 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.05e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.071569 vs 0.071569 |
| PASS | validation logits | W1 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.12e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.095309 vs 0.095309 |
| PASS | validation logits | W1 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.00e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.081937 vs 0.081937 |
| PASS | validation logits | W1 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.97e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.173963 vs 0.173963 |
| PASS | validation logits | W1 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.01e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.086474 vs 0.086474 |
| PASS | validation logits | W1 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.25e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.100552 vs 0.100552 |
| PASS | validation logits | W1 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.20e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.089399 vs 0.089399 |
| PASS | validation logits | W1 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.31e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.076413 vs 0.076413 |
| PASS | validation logits | W1 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.07e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.086662 vs 0.086662 |
| PASS | validation logits | W1 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W1 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W1 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W1 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.57e-07; limit 0.0001) |  |
| PASS | validation logits | W1 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.077776 vs 0.077776 |
| PASS | validation logits | W1 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.07e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.078170 vs 0.078170 |
| PASS | validation logits | W2 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.10e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.084440 vs 0.084440 |
| PASS | validation logits | W2 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.05e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.082078 vs 0.082078 |
| PASS | validation logits | W2 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.87e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.193080 vs 0.193080 |
| PASS | validation logits | W2 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.05e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.092656 vs 0.092656 |
| PASS | validation logits | W2 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.91e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.095552 vs 0.095552 |
| PASS | validation logits | W2 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.93e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.139960 vs 0.139960 |
| PASS | validation logits | W2 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.98e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.197513 vs 0.197513 |
| PASS | validation logits | W2 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.24e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.087638 vs 0.087638 |
| PASS | validation logits | W2 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W2 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W2 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W2 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.81e-07; limit 0.0001) |  |
| PASS | validation logits | W2 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.097012 vs 0.097012 |
| PASS | validation logits | W2 seed 9: accuracy of the logits = accuracy of metrics.json |  |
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
| PASS | validation logits | W3 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.05e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.075618 vs 0.075618 |
| PASS | validation logits | W3 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.91e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.075731 vs 0.075731 |
| PASS | validation logits | W3 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.25e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.082184 vs 0.082184 |
| PASS | validation logits | W3 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.22e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.082229 vs 0.082229 |
| PASS | validation logits | W3 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.97e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.085847 vs 0.085847 |
| PASS | validation logits | W3 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.11e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.070690 vs 0.070690 |
| PASS | validation logits | W3 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.50e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.079944 vs 0.079944 |
| PASS | validation logits | W3 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.96e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.082900 vs 0.082900 |
| PASS | validation logits | W3 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.41e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.074134 vs 0.074134 |
| PASS | validation logits | W3 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W3 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W3 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W3 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.09e-07; limit 0.0001) |  |
| PASS | validation logits | W3 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.085255 vs 0.085255 |
| PASS | validation logits | W3 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.11e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 0: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.136761 vs 0.136761 |
| PASS | validation logits | W4 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.86e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 1: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.169427 vs 0.169427 |
| PASS | validation logits | W4 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.22e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 2: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.164443 vs 0.164443 |
| PASS | validation logits | W4 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.98e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 3: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.147177 vs 0.147177 |
| PASS | validation logits | W4 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.03e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 4: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.147714 vs 0.147714 |
| PASS | validation logits | W4 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.90e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 5: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.159341 vs 0.159341 |
| PASS | validation logits | W4 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.85e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 6: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.154635 vs 0.154635 |
| PASS | validation logits | W4 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.72e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 7: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.142884 vs 0.142884 |
| PASS | validation logits | W4 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.98e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 8: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.154184 vs 0.154184 |
| PASS | validation logits | W4 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | W4 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | W4 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | W4 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.80e-07; limit 0.0001) |  |
| PASS | validation logits | W4 seed 9: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode) | 0.165725 vs 0.165725 |
| PASS | validation logits | W4 seed 9: accuracy of the logits = accuracy of metrics.json |  |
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
| PASS | checkpoints | W1 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | W1 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 12, 4022920 parameters |
| PASS | checkpoints | W1 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 23, 4022920 parameters |
| PASS | checkpoints | W1 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 5, 4022920 parameters |
| PASS | checkpoints | W1 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | W1 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 16, 4022920 parameters |
| PASS | checkpoints | W1 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 21, 4022920 parameters |
| PASS | checkpoints | W1 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
| PASS | checkpoints | W1 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | W1 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | W2 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | W2 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | W2 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | W2 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 5, 4022920 parameters |
| PASS | checkpoints | W2 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 24, 4022920 parameters |
| PASS | checkpoints | W2 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 23, 4022920 parameters |
| PASS | checkpoints | W2 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 13, 4022920 parameters |
| PASS | checkpoints | W2 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 7, 4022920 parameters |
| PASS | checkpoints | W2 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | W2 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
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
| PASS | checkpoints | W3 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 27, 27829356 parameters |
| PASS | checkpoints | W3 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 27, 27829356 parameters |
| PASS | checkpoints | W3 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 14, 27829356 parameters |
| PASS | checkpoints | W3 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 13, 27829356 parameters |
| PASS | checkpoints | W3 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 13, 27829356 parameters |
| PASS | checkpoints | W3 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 29, 27829356 parameters |
| PASS | checkpoints | W3 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 17, 27829356 parameters |
| PASS | checkpoints | W3 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 9, 27829356 parameters |
| PASS | checkpoints | W3 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | W3 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 28, 27829356 parameters |
| PASS | checkpoints | W4 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 8, 27829356 parameters |
| PASS | checkpoints | W4 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 4, 27829356 parameters |
| PASS | checkpoints | W4 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 7, 27829356 parameters |
| PASS | checkpoints | W4 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 6, 27829356 parameters |
| PASS | checkpoints | W4 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 5, 27829356 parameters |
| PASS | checkpoints | W4 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 5, 27829356 parameters |
| PASS | checkpoints | W4 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 4, 27829356 parameters |
| PASS | checkpoints | W4 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 8, 27829356 parameters |
| PASS | checkpoints | W4 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 7, 27829356 parameters |
| PASS | checkpoints | W4 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 6, 27829356 parameters |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: start gates all PASS | 13/13 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: real-GPU pre-flight all PASS | 51/51, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the locked Phase-4d criteria hash |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | W1 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 19 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 12 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 12 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 28 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 20 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 14 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W1 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W2 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | W1 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W1 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W2 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: notebook private, pinned Docker image, T4, code dataset and competition inputs | leonhirschpeck/psc-p4wd-efficientnet-b0-cutmix-wd |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: attached notebook sources are only the earlier verified reference notebooks (['leonhirschpeck/notebook428cc7fd3f']) |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: executed notebook source = prepared local notebook (all cells) | <workspace>/notebooks/phase4_wd/kaggle_phase4wd_efficientnet_b0_cutmix_wd.ipynb |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: all 81 code/config files embedded in the executed notebook = repository files | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: start gates all PASS | 13/13 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: real-GPU pre-flight all PASS | 49/49, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the locked Phase-4d criteria hash |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | W3 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 15 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 11 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 21 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 14 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 20 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 13 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 20 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 12 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 12 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 24 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 11 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 16 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 15 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 14 epochs |
| PASS | Kaggle gates, logs and sources | W3 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | W4 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 13 epochs |
| PASS | Kaggle gates, logs and sources | convnext_tiny: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | W3 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W3 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | W4 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: notebook private, pinned Docker image, T4, code dataset and competition inputs | leonhirschpeck/psc-p4wd-convnext-tiny-wd |
| PASS | Kaggle gates, logs and sources | convnext_tiny: attached notebook sources are only the earlier verified reference notebooks (['leonhirschpeck/notebook428cc7fd3f']) |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: executed notebook source = prepared local notebook (all cells) | <workspace>/notebooks/phase4_wd/kaggle_phase4wd_convnext_tiny_wd.ipynb |
| PASS | Kaggle gates, logs and sources | convnext_tiny: all 81 code/config files embedded in the executed notebook = repository files | [] |
| PASS | criteria | Phase-4d criteria file unchanged since fixed (SHA-256 as recorded before the runs) |  |
| PASS | criteria | thresholds identical to Phases 3-4c (+0.25 points, 7 of 10 seeds, accuracy -0.5 points, strict subset not lower) | {'min_mean_gain': (0.0025, 0.0025), 'min_positive_seeds': (7, 7), 'max_accuracy_drop': (0.005, 0.005), 'min_strict_gain': (0.0, 0.0)} |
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
| PASS | treatment check (weight norms, decay strength) | treatment_per_run.csv: decay strength and weight norms by parameter kind of all 60 runs = own recomputation from history.csv and best.pt | [] |
| PASS | treatment check (weight norms, decay strength) | treatment_intervals.csv: paired relative change of the weight norms with 95 % t-intervals | [] |
| PASS | treatment check (weight norms, decay strength) | W1 seed 0: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 142.98 vs 156.24 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 1: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 146.05 vs 155.93 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 2: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 143.04 vs 156.06 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 3: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 149.73 vs 156.24 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 4: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 142.94 vs 155.62 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 5: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 144.69 vs 156.31 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 6: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 143.29 vs 155.12 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 7: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 142.81 vs 156.14 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 8: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 142.97 vs 156.20 |
| PASS | treatment check (weight norms, decay strength) | W1 seed 9: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 142.96 vs 156.29 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 0: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 65.74 vs 156.24 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 1: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 66.28 vs 155.93 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 2: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 65.55 vs 156.06 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 3: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 115.55 vs 156.24 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 4: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 66.47 vs 155.62 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 5: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 67.04 vs 156.31 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 6: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 81.33 vs 155.12 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 7: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 104.19 vs 156.14 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 8: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 65.71 vs 156.20 |
| PASS | treatment check (weight norms, decay strength) | W2 seed 9: norm of the backbone weights smaller than in A2 (the decay reached the checkpoint) | 65.88 vs 156.29 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 0: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 480.57 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 1: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 480.58 vs 526.74 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 2: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 490.61 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 3: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 492.38 vs 526.73 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 4: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 492.38 vs 526.73 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 5: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 480.47 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 6: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 486.30 vs 526.74 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 7: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 500.87 vs 526.74 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 8: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 480.89 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W3 seed 9: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 480.51 vs 526.71 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 0: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 335.12 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 1: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 416.35 vs 526.74 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 2: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 353.03 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 3: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 372.23 vs 526.73 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 4: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 393.57 vs 526.73 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 5: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 393.39 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 6: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 416.35 vs 526.74 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 7: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 335.10 vs 526.74 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 8: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 352.83 vs 526.75 |
| PASS | treatment check (weight norms, decay strength) | W4 seed 9: norm of the backbone weights smaller than in C0 (the decay reached the checkpoint) | 372.40 vs 526.71 |
| PASS | earlier artifacts | all 5819 files recorded before the Phase-4d runs (results, backups, reports, code, assets) are unchanged | [] |
| PASS | earlier artifacts | Phase-4 backup (the 20 A2 and 10 C0 reference runs of Phase 4 among them) unchanged: 708/708 files equal their manifest SHA-256 | [] |
| PASS | earlier artifacts | Phase-4b backup (the reused reference logits among them) unchanged: 730/730 files equal their manifest SHA-256 | [] |
| PASS | earlier artifacts | Phase-4c backup unchanged: 708/708 files equal their manifest SHA-256 | [] |
