# Phase 4 – independent verification of 60 runs: PASS

1530/1530 checks PASS (`scripts/verify_phase4_results.py`; per-run tolerance 1e-12, aggregates 1e-9).

| Group | Passed | Total |
|---|---:|---:|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 6 | 6 |
| experimental conditions | 200 | 200 |
| integrity and identity | 220 | 220 |
| mixing records | 80 | 80 |
| checkpoints | 60 | 60 |
| Kaggle gates, logs and sources | 108 | 108 |
| criteria | 1 | 1 |
| cross-check of the analysis files | 9 | 9 |
| earlier artifacts | 1 | 1 |

## Not verifiable locally

- Inference on the validation images was not repeated locally: the image data are not stored locally. Predictions are verified against the split and the logs, not re-generated from the checkpoints.
- Logits and full probability vectors were not saved by the training runs; only the predicted class and its top probability.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches (which images were mixed with which) are not stored; the mixing decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- The baselines come from earlier sessions (seeds 0-2: Phase 2, container image de153e...; seeds 3-9: Phase-3 extension), the new runs from Phase-4 sessions.

## All checks

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | reference | val_strict_subset.csv: repository copy = Phase-1 backup (SHA-256) |  |
| PASS | reference | train.csv: repository copy = Phase-1 backup (SHA-256) |  |
| PASS | reference | val.csv: repository copy = Phase-1 backup (SHA-256) |  |
| PASS | reference | split sizes 3800 / 950 / 896, disjoint, strict within validation |  |
| PASS | reference | 7 minority classes (training count < N / C = 316.67) | ['Black-grass', 'Charlock', 'Cleavers', 'Common wheat', 'Maize', 'Shepherds Purse', 'Sugar beet'] |
| PASS | per-run artifacts | B0 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 0: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B0 seed 0: macro-F1 = metrics.json | 0.97934206143189739 vs 0.97934206143189728 |
| PASS | per-run artifacts | B0 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 0: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B0 seed 0: strict macro-F1 = strict_metrics.json | 0.97777722464078864 vs 0.97777722464078876 |
| PASS | per-run artifacts | B0 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.979342, final 0.982105/0.979342 |
| PASS | per-run artifacts | B0 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 1: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | B0 seed 1: macro-F1 = metrics.json | 0.97746429845502381 vs 0.97746429845502381 |
| PASS | per-run artifacts | B0 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 1: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | B0 seed 1: strict macro-F1 = strict_metrics.json | 0.97579958163006963 vs 0.97579958163006963 |
| PASS | per-run artifacts | B0 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.977464, final 0.980000/0.977464 |
| PASS | per-run artifacts | B0 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 2: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | B0 seed 2: macro-F1 = metrics.json | 0.98086754120289388 vs 0.98086754120289388 |
| PASS | per-run artifacts | B0 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 2: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | B0 seed 2: strict macro-F1 = strict_metrics.json | 0.97951296097578078 vs 0.97951296097578078 |
| PASS | per-run artifacts | B0 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.980868, final 0.983158/0.980868 |
| PASS | per-run artifacts | B0 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 3: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B0 seed 3: macro-F1 = metrics.json | 0.97641040399736456 vs 0.97641040399736478 |
| PASS | per-run artifacts | B0 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 3: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B0 seed 3: strict macro-F1 = strict_metrics.json | 0.9747456543090639 vs 0.9747456543090639 |
| PASS | per-run artifacts | B0 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | B0 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.976410, final 0.978947/0.976410 |
| PASS | per-run artifacts | B0 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 4: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B0 seed 4: macro-F1 = metrics.json | 0.98064095328902889 vs 0.98064095328902889 |
| PASS | per-run artifacts | B0 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 4: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B0 seed 4: strict macro-F1 = strict_metrics.json | 0.9792394418492808 vs 0.9792394418492808 |
| PASS | per-run artifacts | B0 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980641, final 0.982105/0.980641 |
| PASS | per-run artifacts | B0 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 5: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | B0 seed 5: macro-F1 = metrics.json | 0.97921473296500838 vs 0.97921473296500849 |
| PASS | per-run artifacts | B0 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 5: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | B0 seed 5: strict macro-F1 = strict_metrics.json | 0.9775657509087825 vs 0.97756575090878262 |
| PASS | per-run artifacts | B0 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.979215, final 0.980000/0.979215 |
| PASS | per-run artifacts | B0 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 6: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B0 seed 6: macro-F1 = metrics.json | 0.97676136733581742 vs 0.97676136733581742 |
| PASS | per-run artifacts | B0 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 6: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B0 seed 6: strict macro-F1 = strict_metrics.json | 0.97509656901722208 vs 0.97509656901722208 |
| PASS | per-run artifacts | B0 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.976761, final 0.978947/0.976761 |
| PASS | per-run artifacts | B0 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 7: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B0 seed 7: macro-F1 = metrics.json | 0.979514605169439 vs 0.979514605169439 |
| PASS | per-run artifacts | B0 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 7: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B0 seed 7: strict macro-F1 = strict_metrics.json | 0.97819110170322532 vs 0.97819110170322521 |
| PASS | per-run artifacts | B0 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.979515, final 0.982105/0.979515 |
| PASS | per-run artifacts | B0 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 8: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | B0 seed 8: macro-F1 = metrics.json | 0.97726684161866728 vs 0.97726684161866739 |
| PASS | per-run artifacts | B0 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 8: strict accuracy = strict_metrics.json | 0.9765625 vs 0.9765625 |
| PASS | per-run artifacts | B0 seed 8: strict macro-F1 = strict_metrics.json | 0.97554676419780728 vs 0.97554676419780728 |
| PASS | per-run artifacts | B0 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | B0 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.977267, final 0.977895/0.977267 |
| PASS | per-run artifacts | B0 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B0 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B0 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B0 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B0 seed 9: accuracy = metrics.json | 0.96631578947368424 vs 0.96631578947368424 |
| PASS | per-run artifacts | B0 seed 9: macro-F1 = metrics.json | 0.96386274897249746 vs 0.96386274897249746 |
| PASS | per-run artifacts | B0 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B0 seed 9: strict accuracy = strict_metrics.json | 0.9665178571428571 vs 0.9665178571428571 |
| PASS | per-run artifacts | B0 seed 9: strict macro-F1 = strict_metrics.json | 0.96334216643546433 vs 0.96334216643546433 |
| PASS | per-run artifacts | B0 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B0 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B0 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 6, epochs 13, early_stopped True |
| PASS | per-run artifacts | B0 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B0 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.966316/0.963863, final 0.966316/0.963863 |
| PASS | per-run artifacts | A1 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 0: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | A1 seed 0: macro-F1 = metrics.json | 0.97954414914447352 vs 0.97954414914447374 |
| PASS | per-run artifacts | A1 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 0: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | A1 seed 0: strict macro-F1 = strict_metrics.json | 0.97959801087091292 vs 0.97959801087091292 |
| PASS | per-run artifacts | A1 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.979544, final 0.982105/0.979544 |
| PASS | per-run artifacts | A1 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 1: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | A1 seed 1: macro-F1 = metrics.json | 0.9778425077737517 vs 0.9778425077737517 |
| PASS | per-run artifacts | A1 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 1: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | A1 seed 1: strict macro-F1 = strict_metrics.json | 0.97633331419240499 vs 0.97633331419240499 |
| PASS | per-run artifacts | A1 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 12, epochs 19, early_stopped True |
| PASS | per-run artifacts | A1 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.977843, final 0.978947/0.977843 |
| PASS | per-run artifacts | A1 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 2: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | A1 seed 2: macro-F1 = metrics.json | 0.98128775519708655 vs 0.98128775519708655 |
| PASS | per-run artifacts | A1 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 2: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | A1 seed 2: strict macro-F1 = strict_metrics.json | 0.97985591617028966 vs 0.97985591617028966 |
| PASS | per-run artifacts | A1 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981288, final 0.983158/0.981288 |
| PASS | per-run artifacts | A1 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 3: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | A1 seed 3: macro-F1 = metrics.json | 0.98065598259183784 vs 0.98065598259183806 |
| PASS | per-run artifacts | A1 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 3: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | A1 seed 3: strict macro-F1 = strict_metrics.json | 0.97924325506258014 vs 0.97924325506258025 |
| PASS | per-run artifacts | A1 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.980656, final 0.983158/0.980656 |
| PASS | per-run artifacts | A1 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 4: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | A1 seed 4: macro-F1 = metrics.json | 0.98171846990891509 vs 0.98171846990891509 |
| PASS | per-run artifacts | A1 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 4: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | A1 seed 4: strict macro-F1 = strict_metrics.json | 0.98046565643172023 vs 0.98046565643172023 |
| PASS | per-run artifacts | A1 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981718, final 0.983158/0.981718 |
| PASS | per-run artifacts | A1 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 5: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | A1 seed 5: macro-F1 = metrics.json | 0.97832460989501435 vs 0.97832460989501435 |
| PASS | per-run artifacts | A1 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 5: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | A1 seed 5: strict macro-F1 = strict_metrics.json | 0.97658802362334007 vs 0.97658802362334007 |
| PASS | per-run artifacts | A1 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 28, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.978325, final 0.980000/0.978325 |
| PASS | per-run artifacts | A1 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 6: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | A1 seed 6: macro-F1 = metrics.json | 0.97833717458020875 vs 0.97833717458020875 |
| PASS | per-run artifacts | A1 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 6: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | A1 seed 6: strict macro-F1 = strict_metrics.json | 0.97918115078495482 vs 0.97918115078495482 |
| PASS | per-run artifacts | A1 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.978337, final 0.980000/0.978337 |
| PASS | per-run artifacts | A1 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 7: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | A1 seed 7: macro-F1 = metrics.json | 0.98251404917401042 vs 0.98251404917401042 |
| PASS | per-run artifacts | A1 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 7: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | A1 seed 7: strict macro-F1 = strict_metrics.json | 0.98116619225244583 vs 0.98116619225244583 |
| PASS | per-run artifacts | A1 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982514, final 0.983158/0.982514 |
| PASS | per-run artifacts | A1 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 8: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | A1 seed 8: macro-F1 = metrics.json | 0.97635168119737692 vs 0.97635168119737692 |
| PASS | per-run artifacts | A1 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 8: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | A1 seed 8: strict macro-F1 = strict_metrics.json | 0.97479632933472615 vs 0.97479632933472615 |
| PASS | per-run artifacts | A1 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.976352, final 0.980000/0.976352 |
| PASS | per-run artifacts | A1 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A1 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A1 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A1 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A1 seed 9: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | A1 seed 9: macro-F1 = metrics.json | 0.980388216148667 vs 0.98038821614866711 |
| PASS | per-run artifacts | A1 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A1 seed 9: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | A1 seed 9: strict macro-F1 = strict_metrics.json | 0.97913995995062209 vs 0.97913995995062209 |
| PASS | per-run artifacts | A1 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A1 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A1 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | A1 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A1 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980388, final 0.982105/0.980388 |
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
| PASS | per-run artifacts | A3 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 0: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A3 seed 0: macro-F1 = metrics.json | 0.98314954612583672 vs 0.9831495461258366 |
| PASS | per-run artifacts | A3 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 0: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A3 seed 0: strict macro-F1 = strict_metrics.json | 0.98197201806298906 vs 0.98197201806298906 |
| PASS | per-run artifacts | A3 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | A3 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983150, final 0.985263/0.983150 |
| PASS | per-run artifacts | A3 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 1: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A3 seed 1: macro-F1 = metrics.json | 0.98426171104135751 vs 0.98426171104135751 |
| PASS | per-run artifacts | A3 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 1: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A3 seed 1: strict macro-F1 = strict_metrics.json | 0.98308086453453447 vs 0.98308086453453436 |
| PASS | per-run artifacts | A3 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | A3 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.984262, final 0.985263/0.984262 |
| PASS | per-run artifacts | A3 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 2: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A3 seed 2: macro-F1 = metrics.json | 0.98442079792695603 vs 0.9844207979269558 |
| PASS | per-run artifacts | A3 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 2: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A3 seed 2: strict macro-F1 = strict_metrics.json | 0.98310924316526871 vs 0.9831092431652686 |
| PASS | per-run artifacts | A3 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | A3 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.984421, final 0.985263/0.984421 |
| PASS | per-run artifacts | A3 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 3: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | A3 seed 3: macro-F1 = metrics.json | 0.98251740743847771 vs 0.98251740743847771 |
| PASS | per-run artifacts | A3 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 3: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | A3 seed 3: strict macro-F1 = strict_metrics.json | 0.98133327166076711 vs 0.98133327166076711 |
| PASS | per-run artifacts | A3 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 17, epochs 24, early_stopped True |
| PASS | per-run artifacts | A3 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982517, final 0.984211/0.982517 |
| PASS | per-run artifacts | A3 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 4: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | A3 seed 4: macro-F1 = metrics.json | 0.98273988368165321 vs 0.98273988368165321 |
| PASS | per-run artifacts | A3 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 4: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | A3 seed 4: strict macro-F1 = strict_metrics.json | 0.98134407015598901 vs 0.98134407015598901 |
| PASS | per-run artifacts | A3 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | A3 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982740, final 0.984211/0.982740 |
| PASS | per-run artifacts | A3 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 5: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A3 seed 5: macro-F1 = metrics.json | 0.98380799876300362 vs 0.98380799876300351 |
| PASS | per-run artifacts | A3 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 5: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A3 seed 5: strict macro-F1 = strict_metrics.json | 0.98252136069957519 vs 0.98252136069957519 |
| PASS | per-run artifacts | A3 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | A3 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983808, final 0.985263/0.983808 |
| PASS | per-run artifacts | A3 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 6: accuracy = metrics.json | 0.98736842105263156 vs 0.98736842105263156 |
| PASS | per-run artifacts | A3 seed 6: macro-F1 = metrics.json | 0.98652462878707226 vs 0.98652462878707226 |
| PASS | per-run artifacts | A3 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 6: strict accuracy = strict_metrics.json | 0.9866071428571429 vs 0.9866071428571429 |
| PASS | per-run artifacts | A3 seed 6: strict macro-F1 = strict_metrics.json | 0.98558171621777024 vs 0.98558171621777013 |
| PASS | per-run artifacts | A3 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | A3 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.987368/0.986525, final 0.987368/0.986525 |
| PASS | per-run artifacts | A3 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 7: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A3 seed 7: macro-F1 = metrics.json | 0.98325849782448804 vs 0.98325849782448804 |
| PASS | per-run artifacts | A3 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 7: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A3 seed 7: strict macro-F1 = strict_metrics.json | 0.98209732896545765 vs 0.98209732896545754 |
| PASS | per-run artifacts | A3 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | A3 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983258, final 0.985263/0.983258 |
| PASS | per-run artifacts | A3 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 8: accuracy = metrics.json | 0.98736842105263156 vs 0.98736842105263156 |
| PASS | per-run artifacts | A3 seed 8: macro-F1 = metrics.json | 0.98603357431255356 vs 0.98603357431255356 |
| PASS | per-run artifacts | A3 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 8: strict accuracy = strict_metrics.json | 0.9866071428571429 vs 0.9866071428571429 |
| PASS | per-run artifacts | A3 seed 8: strict macro-F1 = strict_metrics.json | 0.98503783661740052 vs 0.98503783661740052 |
| PASS | per-run artifacts | A3 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | A3 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.987368/0.986034, final 0.987368/0.986034 |
| PASS | per-run artifacts | A3 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A3 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A3 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A3 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A3 seed 9: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | A3 seed 9: macro-F1 = metrics.json | 0.9854763845054112 vs 0.98547638450541097 |
| PASS | per-run artifacts | A3 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A3 seed 9: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | A3 seed 9: strict macro-F1 = strict_metrics.json | 0.98433013290539517 vs 0.98433013290539517 |
| PASS | per-run artifacts | A3 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A3 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A3 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | A3 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A3 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985476, final 0.986316/0.985476 |
| PASS | per-run artifacts | A4 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 0: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | A4 seed 0: macro-F1 = metrics.json | 0.98362868612193022 vs 0.98362868612193022 |
| PASS | per-run artifacts | A4 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 0: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | A4 seed 0: strict macro-F1 = strict_metrics.json | 0.9822699528974379 vs 0.9822699528974379 |
| PASS | per-run artifacts | A4 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | A4 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983629, final 0.984211/0.983629 |
| PASS | per-run artifacts | A4 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 1: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A4 seed 1: macro-F1 = metrics.json | 0.98318313816204406 vs 0.98318313816204406 |
| PASS | per-run artifacts | A4 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 1: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A4 seed 1: strict macro-F1 = strict_metrics.json | 0.98206972977100904 vs 0.98206972977100904 |
| PASS | per-run artifacts | A4 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | A4 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983183, final 0.985263/0.983183 |
| PASS | per-run artifacts | A4 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 2: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | A4 seed 2: macro-F1 = metrics.json | 0.98545738312038267 vs 0.98545738312038267 |
| PASS | per-run artifacts | A4 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 2: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | A4 seed 2: strict macro-F1 = strict_metrics.json | 0.98437336607804449 vs 0.98437336607804449 |
| PASS | per-run artifacts | A4 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | A4 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985457, final 0.986316/0.985457 |
| PASS | per-run artifacts | A4 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 3: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A4 seed 3: macro-F1 = metrics.json | 0.98360956602059668 vs 0.9836095660205969 |
| PASS | per-run artifacts | A4 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 3: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A4 seed 3: strict macro-F1 = strict_metrics.json | 0.98247904416637288 vs 0.98247904416637288 |
| PASS | per-run artifacts | A4 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 14, epochs 21, early_stopped True |
| PASS | per-run artifacts | A4 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983610, final 0.985263/0.983610 |
| PASS | per-run artifacts | A4 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 4: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A4 seed 4: macro-F1 = metrics.json | 0.98374664125523026 vs 0.98374664125523015 |
| PASS | per-run artifacts | A4 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 4: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A4 seed 4: strict macro-F1 = strict_metrics.json | 0.98248336404254788 vs 0.98248336404254788 |
| PASS | per-run artifacts | A4 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 13, epochs 20, early_stopped True |
| PASS | per-run artifacts | A4 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983747, final 0.985263/0.983747 |
| PASS | per-run artifacts | A4 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 5: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A4 seed 5: macro-F1 = metrics.json | 0.98274607370877731 vs 0.98274607370877731 |
| PASS | per-run artifacts | A4 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 5: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A4 seed 5: strict macro-F1 = strict_metrics.json | 0.98152927029063386 vs 0.98152927029063397 |
| PASS | per-run artifacts | A4 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | A4 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.982746, final 0.985263/0.982746 |
| PASS | per-run artifacts | A4 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 6: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | A4 seed 6: macro-F1 = metrics.json | 0.98139706909449809 vs 0.98139706909449809 |
| PASS | per-run artifacts | A4 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 6: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | A4 seed 6: strict macro-F1 = strict_metrics.json | 0.98000125556883388 vs 0.98000125556883388 |
| PASS | per-run artifacts | A4 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 12, epochs 19, early_stopped True |
| PASS | per-run artifacts | A4 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981397, final 0.983158/0.981397 |
| PASS | per-run artifacts | A4 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 7: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | A4 seed 7: macro-F1 = metrics.json | 0.98345363906243843 vs 0.98345363906243843 |
| PASS | per-run artifacts | A4 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 7: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | A4 seed 7: strict macro-F1 = strict_metrics.json | 0.98222699559969062 vs 0.98222699559969062 |
| PASS | per-run artifacts | A4 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 20, epochs 27, early_stopped True |
| PASS | per-run artifacts | A4 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983454, final 0.985263/0.983454 |
| PASS | per-run artifacts | A4 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 8: accuracy = metrics.json | 0.98736842105263156 vs 0.98736842105263156 |
| PASS | per-run artifacts | A4 seed 8: macro-F1 = metrics.json | 0.98586707717651978 vs 0.98586707717651978 |
| PASS | per-run artifacts | A4 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 8: strict accuracy = strict_metrics.json | 0.9866071428571429 vs 0.9866071428571429 |
| PASS | per-run artifacts | A4 seed 8: strict macro-F1 = strict_metrics.json | 0.98476103993635367 vs 0.98476103993635389 |
| PASS | per-run artifacts | A4 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 18, epochs 25, early_stopped True |
| PASS | per-run artifacts | A4 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.987368/0.985867, final 0.987368/0.985867 |
| PASS | per-run artifacts | A4 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | A4 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | A4 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | A4 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | A4 seed 9: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | A4 seed 9: macro-F1 = metrics.json | 0.98555775735182782 vs 0.98555775735182782 |
| PASS | per-run artifacts | A4 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | A4 seed 9: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | A4 seed 9: strict macro-F1 = strict_metrics.json | 0.98448258808417 vs 0.98448258808417 |
| PASS | per-run artifacts | A4 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | A4 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | A4 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | A4 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | A4 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.985558, final 0.986316/0.985558 |
| PASS | run matrix | exactly 60 runs: 6 configurations x seeds 0-9, each once; 40 of them new |  |
| PASS | run matrix | efficientnet_b0: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | convnext_tiny: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | 60 different best.pt files (no run copied or repeated) |  |
| PASS | run matrix | 60 different val_predictions.csv files (no run copied or repeated) |  |
| PASS | run matrix | 60 different history.csv files (no run copied or repeated) |  |
| PASS | experimental conditions | B0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 0: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 1: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 2: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 3: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 4: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 5: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 6: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 7: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 8: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | B0 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 9: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | A1 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 0: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 0: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 0: no balancing record |  |
| PASS | experimental conditions | A1 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 1: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 1: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 1: no balancing record |  |
| PASS | experimental conditions | A1 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 2: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 2: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 2: no balancing record |  |
| PASS | experimental conditions | A1 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 3: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 3: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 3: no balancing record |  |
| PASS | experimental conditions | A1 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 4: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 4: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 4: no balancing record |  |
| PASS | experimental conditions | A1 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 5: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 5: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 5: no balancing record |  |
| PASS | experimental conditions | A1 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 6: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 6: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 6: no balancing record |  |
| PASS | experimental conditions | A1 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 7: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 7: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 7: no balancing record |  |
| PASS | experimental conditions | A1 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 8: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 8: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 8: no balancing record |  |
| PASS | experimental conditions | A1 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A1 seed 9: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a1_efficientnet_b0_mixup', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A1 seed 9: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A1 seed 9: no balancing record |  |
| PASS | experimental conditions | A2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 0: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 0: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 0: no balancing record |  |
| PASS | experimental conditions | A2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 1: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 1: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 1: no balancing record |  |
| PASS | experimental conditions | A2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 2: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 2: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 2: no balancing record |  |
| PASS | experimental conditions | A2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 3: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 3: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 3: no balancing record |  |
| PASS | experimental conditions | A2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 4: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 4: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 4: no balancing record |  |
| PASS | experimental conditions | A2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 5: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 5: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 5: no balancing record |  |
| PASS | experimental conditions | A2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 6: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 6: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 6: no balancing record |  |
| PASS | experimental conditions | A2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 7: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 7: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 7: no balancing record |  |
| PASS | experimental conditions | A2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 8: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 8: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 8: no balancing record |  |
| PASS | experimental conditions | A2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A2 seed 9: resolved config differs from B0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a2_efficientnet_b0_cutmix', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | A2 seed 9: validation files, order and labels = B0 |  |
| PASS | experimental conditions | A2 seed 9: no balancing record |  |
| PASS | experimental conditions | C0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 0: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 1: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 2: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 3: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 4: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 5: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 6: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 7: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 8: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | C0 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 9: baseline has no balancing and no mixing |  |
| PASS | experimental conditions | A3 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 0: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 0: no balancing record |  |
| PASS | experimental conditions | A3 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 1: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 1: no balancing record |  |
| PASS | experimental conditions | A3 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 2: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 2: no balancing record |  |
| PASS | experimental conditions | A3 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 3: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 3: no balancing record |  |
| PASS | experimental conditions | A3 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 4: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 4: no balancing record |  |
| PASS | experimental conditions | A3 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 5: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 5: no balancing record |  |
| PASS | experimental conditions | A3 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 6: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 6: no balancing record |  |
| PASS | experimental conditions | A3 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 7: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 7: no balancing record |  |
| PASS | experimental conditions | A3 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 8: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 8: no balancing record |  |
| PASS | experimental conditions | A3 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A3 seed 9: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (1.0, None), 'mixing.method': ('mixup', None), 'mixing.alpha': (0.2, None), 'experiment_name': ('a3_convnext_tiny_mixup', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A3 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A3 seed 9: no balancing record |  |
| PASS | experimental conditions | A4 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 0: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 0: no balancing record |  |
| PASS | experimental conditions | A4 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 1: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 1: no balancing record |  |
| PASS | experimental conditions | A4 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 2: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 2: no balancing record |  |
| PASS | experimental conditions | A4 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 3: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 3: no balancing record |  |
| PASS | experimental conditions | A4 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 4: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 4: no balancing record |  |
| PASS | experimental conditions | A4 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 5: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 5: no balancing record |  |
| PASS | experimental conditions | A4 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 6: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 6: no balancing record |  |
| PASS | experimental conditions | A4 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 7: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 7: no balancing record |  |
| PASS | experimental conditions | A4 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 8: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 8: no balancing record |  |
| PASS | experimental conditions | A4 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | A4 seed 9: resolved config differs from C0 only by name and the mixing section | {'mixing.prob': (0.5, None), 'mixing.method': ('cutmix', None), 'mixing.alpha': (1.0, None), 'experiment_name': ('a4_convnext_tiny_cutmix', 'e4_convnext_tiny')} |
| PASS | experimental conditions | A4 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | A4 seed 9: no balancing record |  |
| PASS | integrity and identity | B0 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 0: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 1: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 2: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A1 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A1 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A1 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A1 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 0: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 1: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 2: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A2 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A2 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A2 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A2 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 0: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 1: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 2: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A3 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A3 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A3 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A3 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 0: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 1: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 2: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | A4 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | A4 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | A4 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | A4 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | mixing records | A1 seed 0: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 0: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 1: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 1: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 19 epochs, 2261 of 2261 batches mixed |
| PASS | mixing records | A1 seed 2: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 2: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 3: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 3: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 4: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 4: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 5: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 5: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 6: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 6: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 7: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 7: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 8: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 8: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A1 seed 9: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A1 seed 9: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A2 seed 0: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 0: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1773 of 3570 batches mixed |
| PASS | mixing records | A2 seed 1: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 1: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 24 epochs, 1443 of 2856 batches mixed |
| PASS | mixing records | A2 seed 2: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 2: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1772 of 3570 batches mixed |
| PASS | mixing records | A2 seed 3: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 3: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1823 of 3570 batches mixed |
| PASS | mixing records | A2 seed 4: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 4: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 21 epochs, 1267 of 2499 batches mixed |
| PASS | mixing records | A2 seed 5: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 5: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1796 of 3570 batches mixed |
| PASS | mixing records | A2 seed 6: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 6: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 18 epochs, 1049 of 2142 batches mixed |
| PASS | mixing records | A2 seed 7: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 7: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1804 of 3570 batches mixed |
| PASS | mixing records | A2 seed 8: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 8: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 27 epochs, 1627 of 3213 batches mixed |
| PASS | mixing records | A2 seed 9: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A2 seed 9: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1762 of 3570 batches mixed |
| PASS | mixing records | A3 seed 0: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 0: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A3 seed 1: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 1: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A3 seed 2: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 2: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 23 epochs, 2737 of 2737 batches mixed |
| PASS | mixing records | A3 seed 3: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 3: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 24 epochs, 2856 of 2856 batches mixed |
| PASS | mixing records | A3 seed 4: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 4: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A3 seed 5: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 5: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A3 seed 6: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 6: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A3 seed 7: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 7: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A3 seed 8: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 8: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 25 epochs, 2975 of 2975 batches mixed |
| PASS | mixing records | A3 seed 9: mixing.json and saved configuration = mixup, alpha 0.2, probability 1 (written down independently) |  |
| PASS | mixing records | A3 seed 9: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 3570 of 3570 batches mixed |
| PASS | mixing records | A4 seed 0: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 0: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 23 epochs, 1368 of 2737 batches mixed |
| PASS | mixing records | A4 seed 1: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 1: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1788 of 3570 batches mixed |
| PASS | mixing records | A4 seed 2: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 2: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 23 epochs, 1341 of 2737 batches mixed |
| PASS | mixing records | A4 seed 3: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 3: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 21 epochs, 1263 of 2499 batches mixed |
| PASS | mixing records | A4 seed 4: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 4: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 20 epochs, 1203 of 2380 batches mixed |
| PASS | mixing records | A4 seed 5: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 5: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1796 of 3570 batches mixed |
| PASS | mixing records | A4 seed 6: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 6: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 19 epochs, 1102 of 2261 batches mixed |
| PASS | mixing records | A4 seed 7: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 7: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 27 epochs, 1623 of 3213 batches mixed |
| PASS | mixing records | A4 seed 8: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 8: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 25 epochs, 1513 of 2975 batches mixed |
| PASS | mixing records | A4 seed 9: mixing.json and saved configuration = cutmix, alpha 1, probability 0.5 (written down independently) |  |
| PASS | mixing records | A4 seed 9: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch | 30 epochs, 1762 of 3570 batches mixed |
| PASS | checkpoints | B0 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | B0 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | B0 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | B0 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 18, 4022920 parameters |
| PASS | checkpoints | B0 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | B0 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
| PASS | checkpoints | B0 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | B0 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | B0 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | B0 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 6, 4022920 parameters |
| PASS | checkpoints | A1 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | A1 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 12, 4022920 parameters |
| PASS | checkpoints | A1 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | A1 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | A1 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | A1 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 28, 4022920 parameters |
| PASS | checkpoints | A1 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | A1 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
| PASS | checkpoints | A1 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 25, 4022920 parameters |
| PASS | checkpoints | A1 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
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
| PASS | checkpoints | A3 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 27, 27829356 parameters |
| PASS | checkpoints | A3 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 24, 27829356 parameters |
| PASS | checkpoints | A3 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | A3 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 17, 27829356 parameters |
| PASS | checkpoints | A3 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 26, 27829356 parameters |
| PASS | checkpoints | A3 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 27, 27829356 parameters |
| PASS | checkpoints | A3 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | A3 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | A3 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 18, 27829356 parameters |
| PASS | checkpoints | A3 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 24, 27829356 parameters |
| PASS | checkpoints | A4 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | A4 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 24, 27829356 parameters |
| PASS | checkpoints | A4 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | A4 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 14, 27829356 parameters |
| PASS | checkpoints | A4 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 13, 27829356 parameters |
| PASS | checkpoints | A4 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | A4 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 12, 27829356 parameters |
| PASS | checkpoints | A4 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 20, 27829356 parameters |
| PASS | checkpoints | A4 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 18, 27829356 parameters |
| PASS | checkpoints | A4 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: start gates all PASS | 13/13 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: real-GPU pre-flight all PASS | 28/28, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the locked Phase-4 criteria hash |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: 3 original baseline checkpoints re-evaluated on Kaggle and passed |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | A1 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 19 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 24 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 21 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 18 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 27 epochs |
| PASS | Kaggle gates, logs and sources | A1 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A2 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | A1 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A1 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A2 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: notebook private, pinned Docker image, T4, original inputs | leonhirschpeck/psc-p4-efficientnet-b0-mixup-cutmix |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: executed notebook source = prepared local notebook (all cells) |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: all 54 code/config files embedded in the executed notebook = repository files | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: start gates all PASS | 13/13 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: real-GPU pre-flight all PASS | 28/28, cuda:0 (Tesla T4) |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the locked Phase-4 criteria hash |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: 3 original baseline checkpoints re-evaluated on Kaggle and passed |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: final line 'ALL 20 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: status.json: 20 jobs, all completed or resumed, none failed | {'completed': 20} |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no set-aside (failed) attempt in the output |  |
| PASS | Kaggle gates, logs and sources | A3 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 0: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 1: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 2: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 24 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 21 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 20 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 19 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 27 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 25 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 25 epochs |
| PASS | Kaggle gates, logs and sources | A3 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | A4 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | convnext_tiny: log has one block per new run | 20 |
| PASS | Kaggle gates, logs and sources | A3 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A3 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 0: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 1: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 2: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | A4 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: notebook private, pinned Docker image, T4, original inputs | leonhirschpeck/psc-p4-convnext-tiny-mixup-cutmix |
| PASS | Kaggle gates, logs and sources | convnext_tiny: executed notebook source = prepared local notebook (all cells) |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: all 54 code/config files embedded in the executed notebook = repository files | [] |
| PASS | criteria | Phase-4 criteria file unchanged since fixed (SHA-256 as recorded before the runs) |  |
| PASS | cross-check of the analysis files | per_run.csv: 60 rows x 15 metrics | [] |
| PASS | cross-check of the analysis files | descriptive.csv: mean, SD, median, minimum, maximum of every configuration and metric | [] |
| PASS | cross-check of the analysis files | intervals.csv: mean paired difference, 95 % interval, seeds higher / lower | [] |
| PASS | cross-check of the analysis files | sensitivity.csv: median and leave-one-seed-out range | [] |
| PASS | cross-check of the analysis files | paired_differences.csv: every per-seed difference |  |
| PASS | cross-check of the analysis files | analysis reports no missing run |  |
| PASS | cross-check of the analysis files | decision efficientnet_b0 = own application of the pre-defined rule (incl. the fragility flag) | A2 |
| PASS | cross-check of the analysis files | decision convnext_tiny = own application of the pre-defined rule (incl. the fragility flag) | None |
| PASS | cross-check of the analysis files | 2 decisions (one per architecture) |  |
| PASS | earlier artifacts | all 3161 files recorded before the runs (results, backups, reports, code) are unchanged except the 5 files of the documented pre-flight tolerance fix, which equal their recorded post-fix hashes | [] |
