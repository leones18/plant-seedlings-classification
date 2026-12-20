# Phase 4b – independent verification of 60 runs: PASS

1945/1945 checks PASS (`scripts/verify_phase4ls_results.py`; per-run tolerance 1e-12, aggregates and calibration 1e-9).

| Group | Passed | Total |
|---|---:|---:|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 7 | 7 |
| experimental conditions | 240 | 240 |
| integrity and identity | 220 | 220 |
| label smoothing records | 100 | 100 |
| validation logits | 260 | 260 |
| recovered reference logits | 82 | 82 |
| checkpoints | 60 | 60 |
| Kaggle gates, logs and sources | 110 | 110 |
| criteria | 2 | 2 |
| cross-check of the analysis files | 9 | 9 |
| calibration analysis (secondary) | 8 | 8 |
| earlier artifacts | 2 | 2 |

## Not verifiable locally

- Inference on the validation images was not repeated locally: the image data are not stored locally. The logits of the new runs are those written by the training runs; the logits of the 20 reference runs were recovered inside Kaggle sessions from the saved checkpoints (manifest, SHA-256 and consistency with the saved predictions are checked here, the inference itself is not repeated).
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches (which images were mixed with which) are not stored; the CutMix decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- The training loss of the label-smoothing runs is the loss of the smoothed target and cannot be compared with the references; only the unsmoothed validation loss is comparable (it is verified to equal the hard-label NLL of the stored logits).
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- References come from earlier sessions (A2: Phase 4; C0 seeds 0-2: Phase 2, seeds 3-9: Phase-3 extension), the new runs from the Phase-4b sessions.
- Calibration is secondary and descriptive; the 95 % intervals are not adjusted for multiple comparisons and no decision rests on them.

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
| PASS | per-run artifacts | L1 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 0: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | L1 seed 0: macro-F1 = metrics.json | 0.97862920384345975 vs 0.97862920384345975 |
| PASS | per-run artifacts | L1 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 0: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | L1 seed 0: strict macro-F1 = strict_metrics.json | 0.97688750803828184 vs 0.97688750803828184 |
| PASS | per-run artifacts | L1 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | L1 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.978629, final 0.978947/0.978629 |
| PASS | per-run artifacts | L1 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 1: accuracy = metrics.json | 0.98736842105263156 vs 0.98736842105263156 |
| PASS | per-run artifacts | L1 seed 1: macro-F1 = metrics.json | 0.98646052939715145 vs 0.98646052939715145 |
| PASS | per-run artifacts | L1 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 1: strict accuracy = strict_metrics.json | 0.9866071428571429 vs 0.9866071428571429 |
| PASS | per-run artifacts | L1 seed 1: strict macro-F1 = strict_metrics.json | 0.98536884339045161 vs 0.98536884339045161 |
| PASS | per-run artifacts | L1 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | L1 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.987368/0.986461, final 0.987368/0.986461 |
| PASS | per-run artifacts | L1 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 2: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L1 seed 2: macro-F1 = metrics.json | 0.98584836972486301 vs 0.98584836972486301 |
| PASS | per-run artifacts | L1 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 2: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L1 seed 2: strict macro-F1 = strict_metrics.json | 0.98483696401470777 vs 0.98483696401470777 |
| PASS | per-run artifacts | L1 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | L1 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985848, final 0.986316/0.985848 |
| PASS | per-run artifacts | L1 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 3: accuracy = metrics.json | 0.98736842105263156 vs 0.98736842105263156 |
| PASS | per-run artifacts | L1 seed 3: macro-F1 = metrics.json | 0.98698402814837127 vs 0.98698402814837127 |
| PASS | per-run artifacts | L1 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 3: strict accuracy = strict_metrics.json | 0.9866071428571429 vs 0.9866071428571429 |
| PASS | per-run artifacts | L1 seed 3: strict macro-F1 = strict_metrics.json | 0.98595988874454965 vs 0.98595988874454965 |
| PASS | per-run artifacts | L1 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | L1 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.987368/0.986984, final 0.987368/0.986984 |
| PASS | per-run artifacts | L1 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 4: accuracy = metrics.json | 0.98736842105263156 vs 0.98736842105263156 |
| PASS | per-run artifacts | L1 seed 4: macro-F1 = metrics.json | 0.98731215083408363 vs 0.98731215083408363 |
| PASS | per-run artifacts | L1 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 4: strict accuracy = strict_metrics.json | 0.9866071428571429 vs 0.9866071428571429 |
| PASS | per-run artifacts | L1 seed 4: strict macro-F1 = strict_metrics.json | 0.98637491730931981 vs 0.98637491730931981 |
| PASS | per-run artifacts | L1 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | L1 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.987368/0.987312, final 0.987368/0.987312 |
| PASS | per-run artifacts | L1 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 5: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L1 seed 5: macro-F1 = metrics.json | 0.98478771665967546 vs 0.98478771665967546 |
| PASS | per-run artifacts | L1 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 5: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L1 seed 5: strict macro-F1 = strict_metrics.json | 0.98363159730564587 vs 0.98363159730564587 |
| PASS | per-run artifacts | L1 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | L1 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.984788, final 0.986316/0.984788 |
| PASS | per-run artifacts | L1 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 6: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | L1 seed 6: macro-F1 = metrics.json | 0.98132031834640721 vs 0.98132031834640721 |
| PASS | per-run artifacts | L1 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 6: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | L1 seed 6: strict macro-F1 = strict_metrics.json | 0.97993093100938078 vs 0.97993093100938078 |
| PASS | per-run artifacts | L1 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | L1 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.981320, final 0.982105/0.981320 |
| PASS | per-run artifacts | L1 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 7: accuracy = metrics.json | 0.97684210526315784 vs 0.97684210526315784 |
| PASS | per-run artifacts | L1 seed 7: macro-F1 = metrics.json | 0.9754962750863978 vs 0.9754962750863978 |
| PASS | per-run artifacts | L1 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 7: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | L1 seed 7: strict macro-F1 = strict_metrics.json | 0.9769156038428638 vs 0.9769156038428638 |
| PASS | per-run artifacts | L1 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 12, epochs 19, early_stopped True |
| PASS | per-run artifacts | L1 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.976842/0.975496, final 0.976842/0.975496 |
| PASS | per-run artifacts | L1 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 8: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | L1 seed 8: macro-F1 = metrics.json | 0.98345613611899019 vs 0.9834561361189903 |
| PASS | per-run artifacts | L1 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 8: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | L1 seed 8: strict macro-F1 = strict_metrics.json | 0.98216021761383809 vs 0.98216021761383809 |
| PASS | per-run artifacts | L1 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | L1 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983456, final 0.984211/0.983456 |
| PASS | per-run artifacts | L1 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L1 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L1 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L1 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L1 seed 9: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | L1 seed 9: macro-F1 = metrics.json | 0.9843022793497328 vs 0.9843022793497328 |
| PASS | per-run artifacts | L1 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L1 seed 9: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | L1 seed 9: strict macro-F1 = strict_metrics.json | 0.98311383106557448 vs 0.98311383106557448 |
| PASS | per-run artifacts | L1 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L1 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L1 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | L1 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L1 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.984302, final 0.985263/0.984302 |
| PASS | per-run artifacts | L2 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 0: accuracy = metrics.json | 0.98842105263157898 vs 0.98842105263157898 |
| PASS | per-run artifacts | L2 seed 0: macro-F1 = metrics.json | 0.98826756668107418 vs 0.98826756668107418 |
| PASS | per-run artifacts | L2 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 0: strict accuracy = strict_metrics.json | 0.9877232142857143 vs 0.9877232142857143 |
| PASS | per-run artifacts | L2 seed 0: strict macro-F1 = strict_metrics.json | 0.98739026675946162 vs 0.98739026675946162 |
| PASS | per-run artifacts | L2 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.988421/0.988268, final 0.988421/0.988268 |
| PASS | per-run artifacts | L2 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 1: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | L2 seed 1: macro-F1 = metrics.json | 0.9845139718141156 vs 0.9845139718141156 |
| PASS | per-run artifacts | L2 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 1: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | L2 seed 1: strict macro-F1 = strict_metrics.json | 0.98332741294404691 vs 0.98332741294404691 |
| PASS | per-run artifacts | L2 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.984514, final 0.985263/0.984514 |
| PASS | per-run artifacts | L2 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 2: accuracy = metrics.json | 0.98842105263157898 vs 0.98842105263157898 |
| PASS | per-run artifacts | L2 seed 2: macro-F1 = metrics.json | 0.98799398928417226 vs 0.98799398928417226 |
| PASS | per-run artifacts | L2 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 2: strict accuracy = strict_metrics.json | 0.9877232142857143 vs 0.9877232142857143 |
| PASS | per-run artifacts | L2 seed 2: strict macro-F1 = strict_metrics.json | 0.98702706822073594 vs 0.98702706822073571 |
| PASS | per-run artifacts | L2 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.988421/0.987994, final 0.988421/0.987994 |
| PASS | per-run artifacts | L2 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 3: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | L2 seed 3: macro-F1 = metrics.json | 0.98286490095513857 vs 0.98286490095513857 |
| PASS | per-run artifacts | L2 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 3: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | L2 seed 3: strict macro-F1 = strict_metrics.json | 0.98150042174973651 vs 0.9815004217497364 |
| PASS | per-run artifacts | L2 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982865, final 0.984211/0.982865 |
| PASS | per-run artifacts | L2 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 4: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | L2 seed 4: macro-F1 = metrics.json | 0.97790976160009679 vs 0.97790976160009668 |
| PASS | per-run artifacts | L2 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 4: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | L2 seed 4: strict macro-F1 = strict_metrics.json | 0.97751074166287244 vs 0.97751074166287244 |
| PASS | per-run artifacts | L2 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 14, epochs 21, early_stopped True |
| PASS | per-run artifacts | L2 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.977910, final 0.977895/0.977910 |
| PASS | per-run artifacts | L2 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 5: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | L2 seed 5: macro-F1 = metrics.json | 0.98076866536460605 vs 0.98076866536460627 |
| PASS | per-run artifacts | L2 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 5: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | L2 seed 5: strict macro-F1 = strict_metrics.json | 0.98044873934029297 vs 0.98044873934029286 |
| PASS | per-run artifacts | L2 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | L2 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.980769, final 0.981053/0.980769 |
| PASS | per-run artifacts | L2 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 6: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | L2 seed 6: macro-F1 = metrics.json | 0.98253622906630389 vs 0.98253622906630389 |
| PASS | per-run artifacts | L2 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 6: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | L2 seed 6: strict macro-F1 = strict_metrics.json | 0.98111129591737367 vs 0.98111129591737367 |
| PASS | per-run artifacts | L2 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982536, final 0.983158/0.982536 |
| PASS | per-run artifacts | L2 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 7: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | L2 seed 7: macro-F1 = metrics.json | 0.98382846806968727 vs 0.98382846806968727 |
| PASS | per-run artifacts | L2 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 7: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | L2 seed 7: strict macro-F1 = strict_metrics.json | 0.9825688762966287 vs 0.9825688762966287 |
| PASS | per-run artifacts | L2 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983828, final 0.984211/0.983828 |
| PASS | per-run artifacts | L2 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 8: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | L2 seed 8: macro-F1 = metrics.json | 0.98422838607463492 vs 0.98422838607463492 |
| PASS | per-run artifacts | L2 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 8: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | L2 seed 8: strict macro-F1 = strict_metrics.json | 0.98296612138182959 vs 0.98296612138182959 |
| PASS | per-run artifacts | L2 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.984228, final 0.984211/0.984228 |
| PASS | per-run artifacts | L2 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L2 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L2 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L2 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L2 seed 9: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L2 seed 9: macro-F1 = metrics.json | 0.98466021469222609 vs 0.9846602146922262 |
| PASS | per-run artifacts | L2 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L2 seed 9: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L2 seed 9: strict macro-F1 = strict_metrics.json | 0.98366957310727587 vs 0.98366957310727587 |
| PASS | per-run artifacts | L2 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L2 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L2 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | L2 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L2 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.984660, final 0.986316/0.984660 |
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
| PASS | per-run artifacts | L3 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 0: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | L3 seed 0: macro-F1 = metrics.json | 0.98030752184490255 vs 0.98030752184490255 |
| PASS | per-run artifacts | L3 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 0: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | L3 seed 0: strict macro-F1 = strict_metrics.json | 0.97886071428026611 vs 0.97886071428026611 |
| PASS | per-run artifacts | L3 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 8, epochs 15, early_stopped True |
| PASS | per-run artifacts | L3 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980308, final 0.982105/0.980308 |
| PASS | per-run artifacts | L3 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 1: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | L3 seed 1: macro-F1 = metrics.json | 0.98134426596117896 vs 0.98134426596117919 |
| PASS | per-run artifacts | L3 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 1: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | L3 seed 1: strict macro-F1 = strict_metrics.json | 0.97997500036893603 vs 0.97997500036893603 |
| PASS | per-run artifacts | L3 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 20, epochs 27, early_stopped True |
| PASS | per-run artifacts | L3 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981344, final 0.983158/0.981344 |
| PASS | per-run artifacts | L3 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 2: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | L3 seed 2: macro-F1 = metrics.json | 0.98264959256333839 vs 0.98264959256333839 |
| PASS | per-run artifacts | L3 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 2: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | L3 seed 2: strict macro-F1 = strict_metrics.json | 0.98134025449947382 vs 0.98134025449947382 |
| PASS | per-run artifacts | L3 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 14, epochs 21, early_stopped True |
| PASS | per-run artifacts | L3 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982650, final 0.983158/0.982650 |
| PASS | per-run artifacts | L3 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 3: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L3 seed 3: macro-F1 = metrics.json | 0.98365592330128615 vs 0.98365592330128615 |
| PASS | per-run artifacts | L3 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 3: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L3 seed 3: strict macro-F1 = strict_metrics.json | 0.98274478942215104 vs 0.98274478942215104 |
| PASS | per-run artifacts | L3 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | L3 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.983656, final 0.986316/0.983656 |
| PASS | per-run artifacts | L3 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 4: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | L3 seed 4: macro-F1 = metrics.json | 0.98207032248291881 vs 0.98207032248291892 |
| PASS | per-run artifacts | L3 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 4: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | L3 seed 4: strict macro-F1 = strict_metrics.json | 0.98069475426091424 vs 0.98069475426091435 |
| PASS | per-run artifacts | L3 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 12, epochs 19, early_stopped True |
| PASS | per-run artifacts | L3 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982070, final 0.983158/0.982070 |
| PASS | per-run artifacts | L3 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 5: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | L3 seed 5: macro-F1 = metrics.json | 0.97957248011001863 vs 0.97957248011001863 |
| PASS | per-run artifacts | L3 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 5: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | L3 seed 5: strict macro-F1 = strict_metrics.json | 0.97818491101513272 vs 0.97818491101513272 |
| PASS | per-run artifacts | L3 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 12, epochs 19, early_stopped True |
| PASS | per-run artifacts | L3 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.979572, final 0.983158/0.979572 |
| PASS | per-run artifacts | L3 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 6: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | L3 seed 6: macro-F1 = metrics.json | 0.98263925167014587 vs 0.98263925167014599 |
| PASS | per-run artifacts | L3 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 6: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | L3 seed 6: strict macro-F1 = strict_metrics.json | 0.98130252438378596 vs 0.98130252438378596 |
| PASS | per-run artifacts | L3 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 15, epochs 22, early_stopped True |
| PASS | per-run artifacts | L3 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982639, final 0.983158/0.982639 |
| PASS | per-run artifacts | L3 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 7: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L3 seed 7: macro-F1 = metrics.json | 0.98431872737911041 vs 0.98431872737911064 |
| PASS | per-run artifacts | L3 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 7: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L3 seed 7: strict macro-F1 = strict_metrics.json | 0.98326353905437447 vs 0.98326353905437447 |
| PASS | per-run artifacts | L3 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | L3 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.984319, final 0.986316/0.984319 |
| PASS | per-run artifacts | L3 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 8: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L3 seed 8: macro-F1 = metrics.json | 0.98522271029303177 vs 0.98522271029303188 |
| PASS | per-run artifacts | L3 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 8: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L3 seed 8: strict macro-F1 = strict_metrics.json | 0.98409231826195098 vs 0.98409231826195098 |
| PASS | per-run artifacts | L3 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | L3 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985223, final 0.986316/0.985223 |
| PASS | per-run artifacts | L3 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L3 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L3 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L3 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L3 seed 9: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L3 seed 9: macro-F1 = metrics.json | 0.98428958976201386 vs 0.98428958976201375 |
| PASS | per-run artifacts | L3 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L3 seed 9: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L3 seed 9: strict macro-F1 = strict_metrics.json | 0.98313717753310514 vs 0.98313717753310514 |
| PASS | per-run artifacts | L3 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L3 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L3 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | L3 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L3 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.984290, final 0.986316/0.984290 |
| PASS | per-run artifacts | L4 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 0: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | L4 seed 0: macro-F1 = metrics.json | 0.979917711868738 vs 0.979917711868738 |
| PASS | per-run artifacts | L4 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 0: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | L4 seed 0: strict macro-F1 = strict_metrics.json | 0.97825747606687374 vs 0.97825747606687374 |
| PASS | per-run artifacts | L4 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 8, epochs 15, early_stopped True |
| PASS | per-run artifacts | L4 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.979918, final 0.981053/0.979918 |
| PASS | per-run artifacts | L4 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 1: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | L4 seed 1: macro-F1 = metrics.json | 0.9836736286136526 vs 0.9836736286136526 |
| PASS | per-run artifacts | L4 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 1: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | L4 seed 1: strict macro-F1 = strict_metrics.json | 0.98252013984074849 vs 0.98252013984074849 |
| PASS | per-run artifacts | L4 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | L4 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983674, final 0.985263/0.983674 |
| PASS | per-run artifacts | L4 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 2: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | L4 seed 2: macro-F1 = metrics.json | 0.98089562759742044 vs 0.98089562759742044 |
| PASS | per-run artifacts | L4 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 2: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | L4 seed 2: strict macro-F1 = strict_metrics.json | 0.97969629739056552 vs 0.97969629739056552 |
| PASS | per-run artifacts | L4 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 14, epochs 21, early_stopped True |
| PASS | per-run artifacts | L4 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.980896, final 0.983158/0.980896 |
| PASS | per-run artifacts | L4 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 3: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | L4 seed 3: macro-F1 = metrics.json | 0.98185074265357064 vs 0.98185074265357064 |
| PASS | per-run artifacts | L4 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 3: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | L4 seed 3: strict macro-F1 = strict_metrics.json | 0.98080712701889194 vs 0.98080712701889194 |
| PASS | per-run artifacts | L4 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | L4 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.981851, final 0.984211/0.981851 |
| PASS | per-run artifacts | L4 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 4: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | L4 seed 4: macro-F1 = metrics.json | 0.98370680840210867 vs 0.98370680840210867 |
| PASS | per-run artifacts | L4 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 4: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | L4 seed 4: strict macro-F1 = strict_metrics.json | 0.98268197204854457 vs 0.98268197204854457 |
| PASS | per-run artifacts | L4 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 21, epochs 28, early_stopped True |
| PASS | per-run artifacts | L4 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983707, final 0.985263/0.983707 |
| PASS | per-run artifacts | L4 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 5: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | L4 seed 5: macro-F1 = metrics.json | 0.97851833825331502 vs 0.97851833825331502 |
| PASS | per-run artifacts | L4 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 5: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | L4 seed 5: strict macro-F1 = strict_metrics.json | 0.97699966396793325 vs 0.97699966396793325 |
| PASS | per-run artifacts | L4 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 15, epochs 22, early_stopped True |
| PASS | per-run artifacts | L4 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.978518, final 0.981053/0.978518 |
| PASS | per-run artifacts | L4 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 6: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | L4 seed 6: macro-F1 = metrics.json | 0.98361764621870373 vs 0.98361764621870373 |
| PASS | per-run artifacts | L4 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 6: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | L4 seed 6: strict macro-F1 = strict_metrics.json | 0.98258023571294484 vs 0.98258023571294506 |
| PASS | per-run artifacts | L4 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | L4 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983618, final 0.985263/0.983618 |
| PASS | per-run artifacts | L4 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 7: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | L4 seed 7: macro-F1 = metrics.json | 0.97914429396958103 vs 0.97914429396958103 |
| PASS | per-run artifacts | L4 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 7: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | L4 seed 7: strict macro-F1 = strict_metrics.json | 0.97752108548002592 vs 0.97752108548002592 |
| PASS | per-run artifacts | L4 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 9, epochs 16, early_stopped True |
| PASS | per-run artifacts | L4 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.979144, final 0.981053/0.979144 |
| PASS | per-run artifacts | L4 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 8: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L4 seed 8: macro-F1 = metrics.json | 0.98493323991214587 vs 0.98493323991214587 |
| PASS | per-run artifacts | L4 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 8: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L4 seed 8: strict macro-F1 = strict_metrics.json | 0.98391547788109168 vs 0.98391547788109168 |
| PASS | per-run artifacts | L4 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | L4 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.984933, final 0.986316/0.984933 |
| PASS | per-run artifacts | L4 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | L4 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | L4 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | L4 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | L4 seed 9: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | L4 seed 9: macro-F1 = metrics.json | 0.98535236808164584 vs 0.98535236808164572 |
| PASS | per-run artifacts | L4 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | L4 seed 9: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | L4 seed 9: strict macro-F1 = strict_metrics.json | 0.98428004399495483 vs 0.98428004399495483 |
| PASS | per-run artifacts | L4 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | L4 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | L4 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 22, epochs 29, early_stopped True |
| PASS | per-run artifacts | L4 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | L4 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985352, final 0.986316/0.985352 |
| PASS | run matrix | exactly 60 runs: 6 configurations x seeds 0-9, each once; 40 of them new |  |
| PASS | run matrix | efficientnet_b0: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | convnext_tiny: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | 60 different best.pt files (no run copied or repeated) |  |
| PASS | run matrix | 60 different val_predictions.csv files (no run copied or repeated) |  |
| PASS | run matrix | 60 different history.csv files (no run copied or repeated) |  |
| PASS | run matrix | 40 different val_logits.npy files among the new runs |  |
| PASS | experimental conditions | A2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 0: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 1: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 2: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 3: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 4: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 5: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 6: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 7: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 8: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | A2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 9: reference has no label smoothing, no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 0: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 0: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 0: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 0: no balancing record |  |
| PASS | experimental conditions | L1 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 1: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 1: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 1: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 1: no balancing record |  |
| PASS | experimental conditions | L1 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 2: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 2: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 2: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 2: no balancing record |  |
| PASS | experimental conditions | L1 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 3: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 3: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 3: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 3: no balancing record |  |
| PASS | experimental conditions | L1 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 4: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 4: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 4: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 4: no balancing record |  |
| PASS | experimental conditions | L1 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 5: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 5: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 5: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 5: no balancing record |  |
| PASS | experimental conditions | L1 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 6: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 6: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 6: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 6: no balancing record |  |
| PASS | experimental conditions | L1 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 7: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 7: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 7: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 7: no balancing record |  |
| PASS | experimental conditions | L1 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 8: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 8: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 8: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 8: no balancing record |  |
| PASS | experimental conditions | L1 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L1 seed 9: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l1_efficientnet_b0_cutmix_ls005', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L1 seed 9: label smoothing = 0.05 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L1 seed 9: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L1 seed 9: no balancing record |  |
| PASS | experimental conditions | L2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 0: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 0: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 0: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 0: no balancing record |  |
| PASS | experimental conditions | L2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 1: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 1: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 1: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 1: no balancing record |  |
| PASS | experimental conditions | L2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 2: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 2: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 2: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 2: no balancing record |  |
| PASS | experimental conditions | L2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 3: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 3: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 3: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 3: no balancing record |  |
| PASS | experimental conditions | L2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 4: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 4: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 4: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 4: no balancing record |  |
| PASS | experimental conditions | L2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 5: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 5: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 5: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 5: no balancing record |  |
| PASS | experimental conditions | L2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 6: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 6: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 6: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 6: no balancing record |  |
| PASS | experimental conditions | L2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 7: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 7: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 7: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 7: no balancing record |  |
| PASS | experimental conditions | L2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 8: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 8: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 8: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 8: no balancing record |  |
| PASS | experimental conditions | L2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L2 seed 9: resolved config differs from A2 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l2_efficientnet_b0_cutmix_ls010', 'a2_efficientnet_b0_cutmix'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L2 seed 9: label smoothing = 0.1 (written down independently), no balancing, mixing = {'method': 'cutmix', 'alpha': 1.0, 'prob': 0.5} |  |
| PASS | experimental conditions | L2 seed 9: validation files, order and labels = A2 |  |
| PASS | experimental conditions | L2 seed 9: no balancing record |  |
| PASS | experimental conditions | C0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 0: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 1: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 2: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 3: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 4: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 5: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 6: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 7: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 8: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | C0 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 9: reference has no label smoothing, no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 0: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 0: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 0: no balancing record |  |
| PASS | experimental conditions | L3 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 1: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 1: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 1: no balancing record |  |
| PASS | experimental conditions | L3 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 2: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 2: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 2: no balancing record |  |
| PASS | experimental conditions | L3 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 3: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 3: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 3: no balancing record |  |
| PASS | experimental conditions | L3 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 4: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 4: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 4: no balancing record |  |
| PASS | experimental conditions | L3 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 5: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 5: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 5: no balancing record |  |
| PASS | experimental conditions | L3 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 6: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 6: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 6: no balancing record |  |
| PASS | experimental conditions | L3 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 7: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 7: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 7: no balancing record |  |
| PASS | experimental conditions | L3 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 8: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 8: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 8: no balancing record |  |
| PASS | experimental conditions | L3 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L3 seed 9: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.05, 0.0), 'experiment_name': ('l3_convnext_tiny_ls005', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L3 seed 9: label smoothing = 0.05 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L3 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L3 seed 9: no balancing record |  |
| PASS | experimental conditions | L4 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 0: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 0: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 0: no balancing record |  |
| PASS | experimental conditions | L4 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 1: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 1: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 1: no balancing record |  |
| PASS | experimental conditions | L4 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 2: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 2: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 2: no balancing record |  |
| PASS | experimental conditions | L4 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 3: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 3: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 3: no balancing record |  |
| PASS | experimental conditions | L4 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 4: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 4: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 4: no balancing record |  |
| PASS | experimental conditions | L4 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 5: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 5: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 5: no balancing record |  |
| PASS | experimental conditions | L4 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 6: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 6: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 6: no balancing record |  |
| PASS | experimental conditions | L4 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 7: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 7: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 7: no balancing record |  |
| PASS | experimental conditions | L4 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 8: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 8: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 8: no balancing record |  |
| PASS | experimental conditions | L4 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | L4 seed 9: resolved config differs from C0 only by name, label smoothing and the logits flag | {'train.label_smoothing': (0.1, 0.0), 'experiment_name': ('l4_convnext_tiny_ls010', 'e4_convnext_tiny'), 'output.save_val_logits': (True, None)} |
| PASS | experimental conditions | L4 seed 9: label smoothing = 0.1 (written down independently), no balancing, mixing = None |  |
| PASS | experimental conditions | L4 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | L4 seed 9: no balancing record |  |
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
| PASS | integrity and identity | L1 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 0: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 1: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 2: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 3: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 4: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 5: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 6: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 7: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 8: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L1 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L1 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L1 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L1 seed 9: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 0: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 1: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 2: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 3: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 4: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 5: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 6: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 7: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 8: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L2 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L2 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L2 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L2 seed 9: all 16 files equal the SHA-256 recorded on Kaggle at completion | [] |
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
| PASS | integrity and identity | L3 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 0: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 1: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 2: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 3: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 4: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 5: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 6: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 7: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 8: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L3 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L3 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L3 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L3 seed 9: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 0: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 0: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 1: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 1: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 2: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 2: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 3: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 3: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 4: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 4: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 5: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 5: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 6: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 6: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 7: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 7: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 8: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 8: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | L4 seed 9: class mapping, fingerprint and file list identical to A2 seed 0 |  |
| PASS | integrity and identity | L4 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | L4 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | L4 seed 9: all 14 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | label smoothing records | L1 seed 0: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 0: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 0: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 23 epochs |
| PASS | label smoothing records | L1 seed 1: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 1: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 1: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L1 seed 2: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 2: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 2: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L1 seed 3: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 3: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 3: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L1 seed 4: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 4: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 4: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L1 seed 5: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 5: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 5: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L1 seed 6: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 6: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 6: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L1 seed 7: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 7: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 7: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 19 epochs |
| PASS | label smoothing records | L1 seed 8: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 8: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 8: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L1 seed 9: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L1 seed 9: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.05 |  |
| PASS | label smoothing records | L1 seed 9: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 0: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 0: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 0: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 1: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 1: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 1: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 2: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 2: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 2: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 3: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 3: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 3: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 4: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 4: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 4: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 21 epochs |
| PASS | label smoothing records | L2 seed 5: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 5: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 5: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 23 epochs |
| PASS | label smoothing records | L2 seed 6: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 6: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 6: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 7: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 7: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 7: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 8: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 8: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 8: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L2 seed 9: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L2 seed 9: mixing.json = CutMix alpha 1, probability 0.5 and label smoothing 0.1 |  |
| PASS | label smoothing records | L2 seed 9: train_mixing.csv = independent numpy replay of the CutMix stream (unchanged by label smoothing) in every epoch | 30 epochs |
| PASS | label smoothing records | L3 seed 0: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 0: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 1: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 1: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 2: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 2: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 3: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 3: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 4: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 4: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 5: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 5: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 6: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 6: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 7: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 7: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 8: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 8: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L3 seed 9: metrics.json records label_smoothing = 0.05 |  |
| PASS | label smoothing records | L3 seed 9: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 0: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 0: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 1: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 1: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 2: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 2: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 3: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 3: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 4: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 4: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 5: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 5: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 6: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 6: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 7: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 7: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 8: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 8: no mixing record in a run without mixing |  |
| PASS | label smoothing records | L4 seed 9: metrics.json records label_smoothing = 0.1 |  |
| PASS | label smoothing records | L4 seed 9: no mixing record in a run without mixing |  |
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
| PASS | validation logits | L1 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.12e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 0: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.173538 vs 0.173538 |
| PASS | validation logits | L1 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.89e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 1: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.131357 vs 0.131357 |
| PASS | validation logits | L1 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.72e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 2: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.153830 vs 0.153830 |
| PASS | validation logits | L1 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.81e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 3: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.148579 vs 0.148579 |
| PASS | validation logits | L1 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.82e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 4: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.159554 vs 0.159554 |
| PASS | validation logits | L1 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.97e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 5: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.135338 vs 0.135338 |
| PASS | validation logits | L1 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.88e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 6: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.133450 vs 0.133450 |
| PASS | validation logits | L1 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.68e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 7: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.187687 vs 0.187687 |
| PASS | validation logits | L1 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.82e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 8: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.134739 vs 0.134739 |
| PASS | validation logits | L1 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L1 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L1 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L1 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.84e-07; limit 0.0001) |  |
| PASS | validation logits | L1 seed 9: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.151981 vs 0.151981 |
| PASS | validation logits | L1 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.88e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 0: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.202947 vs 0.202947 |
| PASS | validation logits | L2 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.71e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 1: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.196625 vs 0.196625 |
| PASS | validation logits | L2 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.82e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 2: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.201221 vs 0.201221 |
| PASS | validation logits | L2 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.64e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 3: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.204353 vs 0.204353 |
| PASS | validation logits | L2 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.09e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 4: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.206324 vs 0.206324 |
| PASS | validation logits | L2 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.69e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 5: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.210409 vs 0.210409 |
| PASS | validation logits | L2 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.73e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 6: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.210743 vs 0.210743 |
| PASS | validation logits | L2 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.63e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 7: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.191030 vs 0.191030 |
| PASS | validation logits | L2 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.77e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 8: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.198204 vs 0.198204 |
| PASS | validation logits | L2 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L2 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L2 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L2 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.81e-07; limit 0.0001) |  |
| PASS | validation logits | L2 seed 9: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.197510 vs 0.197510 |
| PASS | validation logits | L2 seed 9: accuracy of the logits = accuracy of metrics.json |  |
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
| PASS | validation logits | L3 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.98e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 0: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.122088 vs 0.122088 |
| PASS | validation logits | L3 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.14e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 1: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.121098 vs 0.121098 |
| PASS | validation logits | L3 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.81e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 2: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.116318 vs 0.116318 |
| PASS | validation logits | L3 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.01e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 3: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.113677 vs 0.113677 |
| PASS | validation logits | L3 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.90e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 4: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.120399 vs 0.120399 |
| PASS | validation logits | L3 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.94e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 5: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.121478 vs 0.121478 |
| PASS | validation logits | L3 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.87e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 6: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.113147 vs 0.113147 |
| PASS | validation logits | L3 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.04e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 7: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.108567 vs 0.108567 |
| PASS | validation logits | L3 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.93e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 8: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.108832 vs 0.108832 |
| PASS | validation logits | L3 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L3 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L3 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L3 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.79e-07; limit 0.0001) |  |
| PASS | validation logits | L3 seed 9: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.113356 vs 0.113356 |
| PASS | validation logits | L3 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 0: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 0: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 0: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.75e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 0: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.174050 vs 0.174050 |
| PASS | validation logits | L4 seed 0: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 1: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 1: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 1: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.88e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 1: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.156466 vs 0.156466 |
| PASS | validation logits | L4 seed 1: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 2: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 2: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 2: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.84e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 2: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.171174 vs 0.171174 |
| PASS | validation logits | L4 seed 2: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 3: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 3: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 3: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.91e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 3: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.163781 vs 0.163781 |
| PASS | validation logits | L4 seed 3: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 4: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 4: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 4: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.78e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 4: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.158571 vs 0.158571 |
| PASS | validation logits | L4 seed 4: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 5: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 5: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 5: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.73e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 5: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.160089 vs 0.160089 |
| PASS | validation logits | L4 seed 5: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 6: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 6: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 6: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.74e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 6: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.157602 vs 0.157602 |
| PASS | validation logits | L4 seed 6: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 7: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 7: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 7: top probability of the logits = prob_max of val_predictions.csv (largest difference 2.05e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 7: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.169330 vs 0.169330 |
| PASS | validation logits | L4 seed 7: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 8: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 8: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 8: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.81e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 8: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.151408 vs 0.151408 |
| PASS | validation logits | L4 seed 8: accuracy of the logits = accuracy of metrics.json |  |
| PASS | validation logits | L4 seed 9: logits are float32 [950, 12] and finite | float32 (950, 12) |
| PASS | validation logits | L4 seed 9: argmax of the logits = saved predictions (0 different labels; at most 0) |  |
| PASS | validation logits | L4 seed 9: top probability of the logits = prob_max of val_predictions.csv (largest difference 1.83e-07; limit 0.0001) |  |
| PASS | validation logits | L4 seed 9: hard-label NLL of the logits = unsmoothed validation loss of metrics.json and of the best history row | 0.155309 vs 0.155309 |
| PASS | validation logits | L4 seed 9: accuracy of the logits = accuracy of metrics.json |  |
| PASS | recovered reference logits | efficientnet_b0: manifest declares reference A2, all runs consistent, 10 seeds |  |
| PASS | recovered reference logits | A2 seed 0: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 0: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 0: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 0: recomputed label flips (0) <= 2, probability difference (1.88e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 1: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 1: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 1: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 1: recomputed label flips (0) <= 2, probability difference (1.38e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 2: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 2: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 2: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 2: recomputed label flips (0) <= 2, probability difference (1.04e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 3: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 3: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 3: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 3: recomputed label flips (0) <= 2, probability difference (1.30e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 4: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 4: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 4: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 4: recomputed label flips (0) <= 2, probability difference (9.66e-04) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 5: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 5: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 5: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 5: recomputed label flips (0) <= 2, probability difference (2.04e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 6: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 6: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 6: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 6: recomputed label flips (0) <= 2, probability difference (9.67e-04) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 7: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 7: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 7: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 7: recomputed label flips (0) <= 2, probability difference (1.25e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 8: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 8: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 8: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 8: recomputed label flips (0) <= 2, probability difference (1.01e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | A2 seed 9: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | A2 seed 9: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | A2 seed 9: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | A2 seed 9: recomputed label flips (0) <= 2, probability difference (1.93e-03) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | convnext_tiny: manifest declares reference C0, all runs consistent, 10 seeds |  |
| PASS | recovered reference logits | C0 seed 0: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 0: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 0: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 0: recomputed label flips (0) <= 2, probability difference (2.21e-07) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 1: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 1: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 1: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 1: recomputed label flips (0) <= 2, probability difference (1.95e-07) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 2: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 2: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 2: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 2: recomputed label flips (0) <= 2, probability difference (2.33e-07) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 3: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 3: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 3: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 3: recomputed label flips (0) <= 2, probability difference (9.75e-04) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 4: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 4: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 4: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 4: recomputed label flips (0) <= 2, probability difference (2.20e-07) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 5: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 5: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 5: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 5: recomputed label flips (0) <= 2, probability difference (2.16e-07) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 6: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 6: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 6: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 6: recomputed label flips (0) <= 2, probability difference (9.60e-04) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 7: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 7: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 7: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 7: recomputed label flips (0) <= 2, probability difference (9.75e-04) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 8: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 8: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 8: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 8: recomputed label flips (0) <= 2, probability difference (2.50e-07) <= 0.01 and equal to the manifest |  |
| PASS | recovered reference logits | C0 seed 9: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup |  |
| PASS | recovered reference logits | C0 seed 9: manifest SHA-256 of the saved predictions = local val_predictions.csv |  |
| PASS | recovered reference logits | C0 seed 9: manifest SHA-256 of the logits = file in the backup |  |
| PASS | recovered reference logits | C0 seed 9: recomputed label flips (0) <= 2, probability difference (9.76e-04) <= 0.01 and equal to the manifest |  |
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
| PASS | checkpoints | L1 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 16, 4022920 parameters |
| PASS | checkpoints | L1 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | L1 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 23, 4022920 parameters |
| PASS | checkpoints | L1 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | L1 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | L1 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 23, 4022920 parameters |
| PASS | checkpoints | L1 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | L1 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 12, 4022920 parameters |
| PASS | checkpoints | L1 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | L1 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | L2 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | L2 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
| PASS | checkpoints | L2 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | L2 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | L2 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 14, 4022920 parameters |
| PASS | checkpoints | L2 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 16, 4022920 parameters |
| PASS | checkpoints | L2 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | L2 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | L2 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | L2 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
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
| PASS | checkpoints | L3 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 8, 27829356 parameters |
| PASS | checkpoints | L3 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 20, 27829356 parameters |
| PASS | checkpoints | L3 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 14, 27829356 parameters |
| PASS | checkpoints | L3 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 18, 27829356 parameters |
| PASS | checkpoints | L3 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 12, 27829356 parameters |
| PASS | checkpoints | L3 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 12, 27829356 parameters |
| PASS | checkpoints | L3 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 15, 27829356 parameters |
| PASS | checkpoints | L3 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | L3 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 22, 27829356 parameters |
| PASS | checkpoints | L3 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 27, 27829356 parameters |
| PASS | checkpoints | L4 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 8, 27829356 parameters |
| PASS | checkpoints | L4 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 22, 27829356 parameters |
| PASS | checkpoints | L4 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 14, 27829356 parameters |
| PASS | checkpoints | L4 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 18, 27829356 parameters |
| PASS | checkpoints | L4 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 21, 27829356 parameters |
| PASS | checkpoints | L4 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 15, 27829356 parameters |
| PASS | checkpoints | L4 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 24, 27829356 parameters |
| PASS | checkpoints | L4 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 9, 27829356 parameters |
| PASS | checkpoints | L4 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | L4 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 22, 27829356 parameters |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: start gates all PASS | 24/24 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: real-GPU pre-flight all PASS | 51/51, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the locked Phase-4b criteria hash |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: log reports the reference logits as recovered and consistent with the saved predictions |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | L1 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 21 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 19 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L1 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L2 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | L1 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L1 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L2 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: notebook private, pinned Docker image, T4, code dataset and competition inputs | leonhirschpeck/psc-p4ls-efficientnet-b0-cutmix-ls |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: reference-run sources attached (['leonhirschpeck/notebook428cc7fd3f', 'leonhirschpeck/psc-p4-efficientnet-b0-mixup-cutmix']) |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: executed notebook source = prepared local notebook (all cells) | <workspace>/notebooks/phase4_ls/kaggle_phase4ls_efficientnet_b0_cutmix_ls.ipynb |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: all 67 code/config files embedded in the executed notebook = repository files | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: start gates all PASS | 24/24 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: real-GPU pre-flight all PASS | 35/35, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the locked Phase-4b criteria hash |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: log reports the reference logits as recovered and consistent with the saved predictions |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | L3 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 15 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 15 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 27 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 21 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 21 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 25 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 25 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 19 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 28 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 19 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 22 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 22 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 16 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L3 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | L4 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | convnext_tiny: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | L3 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L3 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | L4 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: notebook private, pinned Docker image, T4, code dataset and competition inputs | leonhirschpeck/psc-p4ls-convnext-tiny-ls |
| PASS | Kaggle gates, logs and sources | convnext_tiny: reference-run sources attached (['leonhirschpeck/notebook428cc7fd3f', 'leonhirschpeck/psc-p3ext-convnext-tiny-seeds-3-9']) |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: executed notebook source = prepared local notebook (all cells) | <workspace>/notebooks/phase4_ls/kaggle_phase4ls_convnext_tiny_ls.ipynb |
| PASS | Kaggle gates, logs and sources | convnext_tiny: all 67 code/config files embedded in the executed notebook = repository files | [] |
| PASS | criteria | Phase-4b criteria file unchanged since fixed (SHA-256 as recorded before the runs) |  |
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
| PASS | earlier artifacts | all 4051 files recorded before the Phase-4b runs (results, backups, reports, code, assets) are unchanged | [] |
| PASS | earlier artifacts | Phase-4 backup unchanged: 708/708 files equal their manifest SHA-256 (the 20 A2 and 20 C0 reference runs among them) | [] |
