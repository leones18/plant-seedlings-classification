# Phase 3 extension – independent verification of 60 runs: PASS

1681/1681 checks PASS (`scripts/verify_phase3_ext_results.py`, no import from the training package; per-run tolerance 1e-12, aggregates 1e-9).

| Group | Passed | Total |
|---|---:|---:|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 6 | 6 |
| experimental conditions | 340 | 340 |
| integrity and identity | 306 | 306 |
| checkpoints | 60 | 60 |
| criteria | 1 | 1 |
| Kaggle gates, logs and sources | 110 | 110 |
| cross-check of the analysis files | 11 | 11 |
| consistency with the three-seed report | 2 | 2 |

## Not verifiable locally

- Inference on the validation images was not repeated locally: the image data are not stored locally. Predictions are verified against the split and against logs, not re-generated from the checkpoints.
- Logits and full probability vectors were not saved by the training runs; only predicted class and top probability.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).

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
| PASS | per-run artifacts | B1 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 0: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | B1 seed 0: macro-F1 = metrics.json | 0.98210351749274727 vs 0.98210351749274716 |
| PASS | per-run artifacts | B1 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 0: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | B1 seed 0: strict macro-F1 = strict_metrics.json | 0.98076311783405601 vs 0.98076311783405601 |
| PASS | per-run artifacts | B1 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | B1 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.982104, final 0.983158/0.982104 |
| PASS | per-run artifacts | B1 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 1: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | B1 seed 1: macro-F1 = metrics.json | 0.98072821503016572 vs 0.98072821503016572 |
| PASS | per-run artifacts | B1 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 1: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | B1 seed 1: strict macro-F1 = strict_metrics.json | 0.97941588387298129 vs 0.97941588387298129 |
| PASS | per-run artifacts | B1 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | B1 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.980728, final 0.983158/0.980728 |
| PASS | per-run artifacts | B1 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 2: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | B1 seed 2: macro-F1 = metrics.json | 0.97873827111091349 vs 0.9787382711109136 |
| PASS | per-run artifacts | B1 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 2: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | B1 seed 2: strict macro-F1 = strict_metrics.json | 0.97709964744506494 vs 0.97709964744506494 |
| PASS | per-run artifacts | B1 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | B1 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.978738, final 0.980000/0.978738 |
| PASS | per-run artifacts | B1 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 3: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | B1 seed 3: macro-F1 = metrics.json | 0.98332469837358516 vs 0.98332469837358494 |
| PASS | per-run artifacts | B1 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 3: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | B1 seed 3: strict macro-F1 = strict_metrics.json | 0.98200541683645282 vs 0.98200541683645282 |
| PASS | per-run artifacts | B1 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | B1 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.983325, final 0.984211/0.983325 |
| PASS | per-run artifacts | B1 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 4: accuracy = metrics.json | 0.97473684210526312 vs 0.97473684210526312 |
| PASS | per-run artifacts | B1 seed 4: macro-F1 = metrics.json | 0.97096971654248587 vs 0.97096971654248587 |
| PASS | per-run artifacts | B1 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 4: strict accuracy = strict_metrics.json | 0.9732142857142857 vs 0.9732142857142857 |
| PASS | per-run artifacts | B1 seed 4: strict macro-F1 = strict_metrics.json | 0.96885033691124223 vs 0.96885033691124223 |
| PASS | per-run artifacts | B1 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 30, epochs 30, early_stopped False |
| PASS | per-run artifacts | B1 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.974737/0.970970, final 0.974737/0.970970 |
| PASS | per-run artifacts | B1 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 5: accuracy = metrics.json | 0.9715789473684211 vs 0.9715789473684211 |
| PASS | per-run artifacts | B1 seed 5: macro-F1 = metrics.json | 0.96980010649343351 vs 0.9698001064934334 |
| PASS | per-run artifacts | B1 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 5: strict accuracy = strict_metrics.json | 0.9709821428571429 vs 0.9709821428571429 |
| PASS | per-run artifacts | B1 seed 5: strict macro-F1 = strict_metrics.json | 0.96850123386100195 vs 0.96850123386100195 |
| PASS | per-run artifacts | B1 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | B1 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.971579/0.969800, final 0.971579/0.969800 |
| PASS | per-run artifacts | B1 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 6: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B1 seed 6: macro-F1 = metrics.json | 0.97489018624266388 vs 0.97489018624266388 |
| PASS | per-run artifacts | B1 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 6: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B1 seed 6: strict macro-F1 = strict_metrics.json | 0.97310528972251731 vs 0.97310528972251709 |
| PASS | per-run artifacts | B1 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | B1 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.974890, final 0.978947/0.974890 |
| PASS | per-run artifacts | B1 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 7: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B1 seed 7: macro-F1 = metrics.json | 0.98135553925356145 vs 0.98135553925356145 |
| PASS | per-run artifacts | B1 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 7: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B1 seed 7: strict macro-F1 = strict_metrics.json | 0.97978825474252484 vs 0.97978825474252484 |
| PASS | per-run artifacts | B1 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | B1 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.981356, final 0.982105/0.981356 |
| PASS | per-run artifacts | B1 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 8: accuracy = metrics.json | 0.97999999999999998 vs 0.97999999999999998 |
| PASS | per-run artifacts | B1 seed 8: macro-F1 = metrics.json | 0.97696608484274738 vs 0.97696608484274738 |
| PASS | per-run artifacts | B1 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 8: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | B1 seed 8: strict macro-F1 = strict_metrics.json | 0.97533307987922846 vs 0.97533307987922846 |
| PASS | per-run artifacts | B1 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 29, epochs 30, early_stopped False |
| PASS | per-run artifacts | B1 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.980000/0.976966, final 0.980000/0.976966 |
| PASS | per-run artifacts | B1 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B1 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B1 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B1 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B1 seed 9: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | B1 seed 9: macro-F1 = metrics.json | 0.97624833299265645 vs 0.97624833299265645 |
| PASS | per-run artifacts | B1 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B1 seed 9: strict accuracy = strict_metrics.json | 0.9765625 vs 0.9765625 |
| PASS | per-run artifacts | B1 seed 9: strict macro-F1 = strict_metrics.json | 0.97448676307271864 vs 0.97448676307271864 |
| PASS | per-run artifacts | B1 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B1 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B1 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 19, epochs 26, early_stopped True |
| PASS | per-run artifacts | B1 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B1 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.976248, final 0.977895/0.976248 |
| PASS | per-run artifacts | B2 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 0: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | B2 seed 0: macro-F1 = metrics.json | 0.98192464820321657 vs 0.98192464820321634 |
| PASS | per-run artifacts | B2 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 0: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | B2 seed 0: strict macro-F1 = strict_metrics.json | 0.98066120564640891 vs 0.9806612056464088 |
| PASS | per-run artifacts | B2 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | B2 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.981925, final 0.983158/0.981925 |
| PASS | per-run artifacts | B2 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 1: accuracy = metrics.json | 0.97684210526315784 vs 0.97684210526315784 |
| PASS | per-run artifacts | B2 seed 1: macro-F1 = metrics.json | 0.97384508459959518 vs 0.97384508459959507 |
| PASS | per-run artifacts | B2 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 1: strict accuracy = strict_metrics.json | 0.9754464285714286 vs 0.9754464285714286 |
| PASS | per-run artifacts | B2 seed 1: strict macro-F1 = strict_metrics.json | 0.97191755923980316 vs 0.97191755923980294 |
| PASS | per-run artifacts | B2 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 11, epochs 18, early_stopped True |
| PASS | per-run artifacts | B2 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.976842/0.973845, final 0.976842/0.973845 |
| PASS | per-run artifacts | B2 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 2: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | B2 seed 2: macro-F1 = metrics.json | 0.97915170313668709 vs 0.97915170313668709 |
| PASS | per-run artifacts | B2 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 2: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | B2 seed 2: strict macro-F1 = strict_metrics.json | 0.9777192676350418 vs 0.97771926763504169 |
| PASS | per-run artifacts | B2 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | B2 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.979152, final 0.981053/0.979152 |
| PASS | per-run artifacts | B2 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 3: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | B2 seed 3: macro-F1 = metrics.json | 0.97496975723261547 vs 0.97496975723261547 |
| PASS | per-run artifacts | B2 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 3: strict accuracy = strict_metrics.json | 0.9765625 vs 0.9765625 |
| PASS | per-run artifacts | B2 seed 3: strict macro-F1 = strict_metrics.json | 0.97319370036443742 vs 0.97319370036443742 |
| PASS | per-run artifacts | B2 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 20, epochs 27, early_stopped True |
| PASS | per-run artifacts | B2 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.974970, final 0.977895/0.974970 |
| PASS | per-run artifacts | B2 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 4: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | B2 seed 4: macro-F1 = metrics.json | 0.98218676760046775 vs 0.98218676760046775 |
| PASS | per-run artifacts | B2 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 4: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | B2 seed 4: strict macro-F1 = strict_metrics.json | 0.98101538641846275 vs 0.98101538641846275 |
| PASS | per-run artifacts | B2 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | B2 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982187, final 0.984211/0.982187 |
| PASS | per-run artifacts | B2 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 5: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | B2 seed 5: macro-F1 = metrics.json | 0.97889393889803766 vs 0.97889393889803766 |
| PASS | per-run artifacts | B2 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 5: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B2 seed 5: strict macro-F1 = strict_metrics.json | 0.97897821166926813 vs 0.97897821166926813 |
| PASS | per-run artifacts | B2 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 24, epochs 30, early_stopped False |
| PASS | per-run artifacts | B2 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.978894, final 0.981053/0.978894 |
| PASS | per-run artifacts | B2 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 6: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B2 seed 6: macro-F1 = metrics.json | 0.97780513882201259 vs 0.9778051388220127 |
| PASS | per-run artifacts | B2 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 6: strict accuracy = strict_metrics.json | 0.9787946428571429 vs 0.9787946428571429 |
| PASS | per-run artifacts | B2 seed 6: strict macro-F1 = strict_metrics.json | 0.97724844411481149 vs 0.97724844411481149 |
| PASS | per-run artifacts | B2 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | B2 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.977805, final 0.978947/0.977805 |
| PASS | per-run artifacts | B2 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 7: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B2 seed 7: macro-F1 = metrics.json | 0.97667131351380088 vs 0.97667131351380077 |
| PASS | per-run artifacts | B2 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 7: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B2 seed 7: strict macro-F1 = strict_metrics.json | 0.97504421069959435 vs 0.97504421069959435 |
| PASS | per-run artifacts | B2 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | B2 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.976671, final 0.978947/0.976671 |
| PASS | per-run artifacts | B2 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 8: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B2 seed 8: macro-F1 = metrics.json | 0.980341354241685 vs 0.980341354241685 |
| PASS | per-run artifacts | B2 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 8: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | B2 seed 8: strict macro-F1 = strict_metrics.json | 0.98012321074073194 vs 0.98012321074073194 |
| PASS | per-run artifacts | B2 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 21, epochs 28, early_stopped True |
| PASS | per-run artifacts | B2 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980341, final 0.982105/0.980341 |
| PASS | per-run artifacts | B2 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B2 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B2 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B2 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B2 seed 9: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | B2 seed 9: macro-F1 = metrics.json | 0.97567865970562051 vs 0.97567865970562062 |
| PASS | per-run artifacts | B2 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B2 seed 9: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B2 seed 9: strict macro-F1 = strict_metrics.json | 0.97524381735650545 vs 0.97524381735650545 |
| PASS | per-run artifacts | B2 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B2 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B2 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | B2 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B2 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.975679, final 0.977895/0.975679 |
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
| PASS | per-run artifacts | B3 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 0: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | B3 seed 0: macro-F1 = metrics.json | 0.98275438509273882 vs 0.98275438509273882 |
| PASS | per-run artifacts | B3 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 0: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | B3 seed 0: strict macro-F1 = strict_metrics.json | 0.9816574912927406 vs 0.98165749129274049 |
| PASS | per-run artifacts | B3 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | B3 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.982754, final 0.985263/0.982754 |
| PASS | per-run artifacts | B3 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 1: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | B3 seed 1: macro-F1 = metrics.json | 0.97911608164012953 vs 0.97911608164012964 |
| PASS | per-run artifacts | B3 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 1: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | B3 seed 1: strict macro-F1 = strict_metrics.json | 0.97761239661632526 vs 0.97761239661632526 |
| PASS | per-run artifacts | B3 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 26, epochs 30, early_stopped False |
| PASS | per-run artifacts | B3 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.979116, final 0.981053/0.979116 |
| PASS | per-run artifacts | B3 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 2: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B3 seed 2: macro-F1 = metrics.json | 0.98081996618029776 vs 0.98081996618029788 |
| PASS | per-run artifacts | B3 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 2: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B3 seed 2: strict macro-F1 = strict_metrics.json | 0.97933316589110697 vs 0.97933316589110697 |
| PASS | per-run artifacts | B3 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 17, epochs 24, early_stopped True |
| PASS | per-run artifacts | B3 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980820, final 0.982105/0.980820 |
| PASS | per-run artifacts | B3 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 3: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B3 seed 3: macro-F1 = metrics.json | 0.97507950186692194 vs 0.97507950186692194 |
| PASS | per-run artifacts | B3 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 3: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B3 seed 3: strict macro-F1 = strict_metrics.json | 0.97349721499555564 vs 0.97349721499555564 |
| PASS | per-run artifacts | B3 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 13, epochs 20, early_stopped True |
| PASS | per-run artifacts | B3 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.975080, final 0.978947/0.975080 |
| PASS | per-run artifacts | B3 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 4: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | B3 seed 4: macro-F1 = metrics.json | 0.97903071512134943 vs 0.97903071512134943 |
| PASS | per-run artifacts | B3 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 4: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | B3 seed 4: strict macro-F1 = strict_metrics.json | 0.97758139862677673 vs 0.97758139862677673 |
| PASS | per-run artifacts | B3 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 16, epochs 23, early_stopped True |
| PASS | per-run artifacts | B3 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.979031, final 0.981053/0.979031 |
| PASS | per-run artifacts | B3 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 5: accuracy = metrics.json | 0.98315789473684212 vs 0.98315789473684212 |
| PASS | per-run artifacts | B3 seed 5: macro-F1 = metrics.json | 0.98070611219907589 vs 0.98070611219907589 |
| PASS | per-run artifacts | B3 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 5: strict accuracy = strict_metrics.json | 0.9821428571428571 vs 0.9821428571428571 |
| PASS | per-run artifacts | B3 seed 5: strict macro-F1 = strict_metrics.json | 0.979447168649072 vs 0.979447168649072 |
| PASS | per-run artifacts | B3 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | B3 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.983158/0.980706, final 0.983158/0.980706 |
| PASS | per-run artifacts | B3 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 6: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | B3 seed 6: macro-F1 = metrics.json | 0.97615048249220127 vs 0.97615048249220127 |
| PASS | per-run artifacts | B3 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 6: strict accuracy = strict_metrics.json | 0.9765625 vs 0.9765625 |
| PASS | per-run artifacts | B3 seed 6: strict macro-F1 = strict_metrics.json | 0.97426604619550572 vs 0.97426604619550572 |
| PASS | per-run artifacts | B3 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 7, epochs 14, early_stopped True |
| PASS | per-run artifacts | B3 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.976150, final 0.977895/0.976150 |
| PASS | per-run artifacts | B3 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 7: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | B3 seed 7: macro-F1 = metrics.json | 0.98209342575069114 vs 0.98209342575069103 |
| PASS | per-run artifacts | B3 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 7: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | B3 seed 7: strict macro-F1 = strict_metrics.json | 0.9809845989292878 vs 0.98098459892928769 |
| PASS | per-run artifacts | B3 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | B3 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.982093, final 0.985263/0.982093 |
| PASS | per-run artifacts | B3 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 8: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | B3 seed 8: macro-F1 = metrics.json | 0.9828478024052697 vs 0.98284780240526981 |
| PASS | per-run artifacts | B3 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 8: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | B3 seed 8: strict macro-F1 = strict_metrics.json | 0.98176468954107554 vs 0.98176468954107543 |
| PASS | per-run artifacts | B3 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 25, epochs 30, early_stopped False |
| PASS | per-run artifacts | B3 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.982848, final 0.985263/0.982848 |
| PASS | per-run artifacts | B3 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B3 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B3 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B3 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B3 seed 9: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B3 seed 9: macro-F1 = metrics.json | 0.97721335941873111 vs 0.97721335941873111 |
| PASS | per-run artifacts | B3 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B3 seed 9: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B3 seed 9: strict macro-F1 = strict_metrics.json | 0.97561667492142234 vs 0.97561667492142234 |
| PASS | per-run artifacts | B3 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B3 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B3 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 14, epochs 21, early_stopped True |
| PASS | per-run artifacts | B3 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B3 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.977213, final 0.978947/0.977213 |
| PASS | per-run artifacts | B4 seed 0: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 0: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 0: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 0: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 0: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B4 seed 0: macro-F1 = metrics.json | 0.98065689011532464 vs 0.98065689011532464 |
| PASS | per-run artifacts | B4 seed 0: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 0: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B4 seed 0: strict macro-F1 = strict_metrics.json | 0.97900809203020567 vs 0.97900809203020567 |
| PASS | per-run artifacts | B4 seed 0: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 0: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 0: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 11, epochs 18, early_stopped True |
| PASS | per-run artifacts | B4 seed 0: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 0: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.980657, final 0.982105/0.980657 |
| PASS | per-run artifacts | B4 seed 1: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 1: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 1: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 1: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 1: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | B4 seed 1: macro-F1 = metrics.json | 0.98018648776541406 vs 0.98018648776541417 |
| PASS | per-run artifacts | B4 seed 1: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 1: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | B4 seed 1: strict macro-F1 = strict_metrics.json | 0.97865445415183372 vs 0.97865445415183361 |
| PASS | per-run artifacts | B4 seed 1: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 1: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 1: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 13, epochs 20, early_stopped True |
| PASS | per-run artifacts | B4 seed 1: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 1: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.980186, final 0.981053/0.980186 |
| PASS | per-run artifacts | B4 seed 2: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 2: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 2: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 2: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 2: accuracy = metrics.json | 0.98631578947368426 vs 0.98631578947368426 |
| PASS | per-run artifacts | B4 seed 2: macro-F1 = metrics.json | 0.98619299450789066 vs 0.98619299450789066 |
| PASS | per-run artifacts | B4 seed 2: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 2: strict accuracy = strict_metrics.json | 0.9854910714285714 vs 0.9854910714285714 |
| PASS | per-run artifacts | B4 seed 2: strict macro-F1 = strict_metrics.json | 0.98525565622381184 vs 0.98525565622381173 |
| PASS | per-run artifacts | B4 seed 2: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 2: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 2: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 17, epochs 24, early_stopped True |
| PASS | per-run artifacts | B4 seed 2: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 2: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.986316/0.986193, final 0.986316/0.986193 |
| PASS | per-run artifacts | B4 seed 3: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 3: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 3: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 3: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 3: accuracy = metrics.json | 0.97894736842105268 vs 0.97894736842105268 |
| PASS | per-run artifacts | B4 seed 3: macro-F1 = metrics.json | 0.97675391612333995 vs 0.97675391612333995 |
| PASS | per-run artifacts | B4 seed 3: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 3: strict accuracy = strict_metrics.json | 0.9776785714285714 vs 0.9776785714285714 |
| PASS | per-run artifacts | B4 seed 3: strict macro-F1 = strict_metrics.json | 0.97518351345437948 vs 0.97518351345437937 |
| PASS | per-run artifacts | B4 seed 3: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 3: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 3: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 9, epochs 16, early_stopped True |
| PASS | per-run artifacts | B4 seed 3: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 3: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.978947/0.976754, final 0.978947/0.976754 |
| PASS | per-run artifacts | B4 seed 4: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 4: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 4: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 4: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 4: accuracy = metrics.json | 0.98526315789473684 vs 0.98526315789473684 |
| PASS | per-run artifacts | B4 seed 4: macro-F1 = metrics.json | 0.98356757710888709 vs 0.98356757710888687 |
| PASS | per-run artifacts | B4 seed 4: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 4: strict accuracy = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | per-run artifacts | B4 seed 4: strict macro-F1 = strict_metrics.json | 0.98235685881800394 vs 0.98235685881800372 |
| PASS | per-run artifacts | B4 seed 4: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 4: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 4: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 27, epochs 30, early_stopped False |
| PASS | per-run artifacts | B4 seed 4: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 4: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.985263/0.983568, final 0.985263/0.983568 |
| PASS | per-run artifacts | B4 seed 5: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 5: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 5: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 5: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 5: accuracy = metrics.json | 0.97789473684210526 vs 0.97789473684210526 |
| PASS | per-run artifacts | B4 seed 5: macro-F1 = metrics.json | 0.97825295172164439 vs 0.97825295172164417 |
| PASS | per-run artifacts | B4 seed 5: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 5: strict accuracy = strict_metrics.json | 0.9765625 vs 0.9765625 |
| PASS | per-run artifacts | B4 seed 5: strict macro-F1 = strict_metrics.json | 0.97650381680260845 vs 0.97650381680260845 |
| PASS | per-run artifacts | B4 seed 5: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 5: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 5: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 11, epochs 18, early_stopped True |
| PASS | per-run artifacts | B4 seed 5: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 5: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.977895/0.978253, final 0.977895/0.978253 |
| PASS | per-run artifacts | B4 seed 6: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 6: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 6: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 6: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 6: accuracy = metrics.json | 0.98421052631578942 vs 0.98421052631578942 |
| PASS | per-run artifacts | B4 seed 6: macro-F1 = metrics.json | 0.9825572969304196 vs 0.98255729693041971 |
| PASS | per-run artifacts | B4 seed 6: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 6: strict accuracy = strict_metrics.json | 0.9832589285714286 vs 0.9832589285714286 |
| PASS | per-run artifacts | B4 seed 6: strict macro-F1 = strict_metrics.json | 0.98141105711691523 vs 0.98141105711691523 |
| PASS | per-run artifacts | B4 seed 6: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 6: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 6: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 21, epochs 28, early_stopped True |
| PASS | per-run artifacts | B4 seed 6: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 6: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.984211/0.982557, final 0.984211/0.982557 |
| PASS | per-run artifacts | B4 seed 7: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 7: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 7: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 7: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 7: accuracy = metrics.json | 0.9821052631578947 vs 0.9821052631578947 |
| PASS | per-run artifacts | B4 seed 7: macro-F1 = metrics.json | 0.97911089627948966 vs 0.97911089627948966 |
| PASS | per-run artifacts | B4 seed 7: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 7: strict accuracy = strict_metrics.json | 0.9810267857142857 vs 0.9810267857142857 |
| PASS | per-run artifacts | B4 seed 7: strict macro-F1 = strict_metrics.json | 0.97774383078747107 vs 0.97774383078747107 |
| PASS | per-run artifacts | B4 seed 7: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 7: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 7: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 23, epochs 30, early_stopped True |
| PASS | per-run artifacts | B4 seed 7: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 7: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.982105/0.979111, final 0.982105/0.979111 |
| PASS | per-run artifacts | B4 seed 8: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 8: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 8: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 8: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 8: accuracy = metrics.json | 0.97578947368421054 vs 0.97578947368421054 |
| PASS | per-run artifacts | B4 seed 8: macro-F1 = metrics.json | 0.97202893921801914 vs 0.97202893921801925 |
| PASS | per-run artifacts | B4 seed 8: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 8: strict accuracy = strict_metrics.json | 0.9754464285714286 vs 0.9754464285714286 |
| PASS | per-run artifacts | B4 seed 8: strict macro-F1 = strict_metrics.json | 0.97142036221682504 vs 0.97142036221682504 |
| PASS | per-run artifacts | B4 seed 8: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 8: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 8: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 5, epochs 12, early_stopped True |
| PASS | per-run artifacts | B4 seed 8: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 8: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.975789/0.972029, final 0.975789/0.972029 |
| PASS | per-run artifacts | B4 seed 9: model, seed, learning rate as designed |  |
| PASS | per-run artifacts | B4 seed 9: pinned fingerprint, 3800 / 950, class order |  |
| PASS | per-run artifacts | B4 seed 9: predictions cover exactly the 950 pinned validation images with the split labels |  |
| PASS | per-run artifacts | B4 seed 9: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict) |  |
| PASS | per-run artifacts | B4 seed 9: accuracy = metrics.json | 0.9810526315789474 vs 0.9810526315789474 |
| PASS | per-run artifacts | B4 seed 9: macro-F1 = metrics.json | 0.97857444981892761 vs 0.97857444981892761 |
| PASS | per-run artifacts | B4 seed 9: strict n = 896 = strict_metrics.json |  |
| PASS | per-run artifacts | B4 seed 9: strict accuracy = strict_metrics.json | 0.9799107142857143 vs 0.9799107142857143 |
| PASS | per-run artifacts | B4 seed 9: strict macro-F1 = strict_metrics.json | 0.97702726099884218 vs 0.97702726099884218 |
| PASS | per-run artifacts | B4 seed 9: confusion matrix = confusion_matrix.csv |  |
| PASS | per-run artifacts | B4 seed 9: per-class precision/recall/F1/support = per_class_report.csv |  |
| PASS | per-run artifacts | B4 seed 9: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule | best 11, epochs 18, early_stopped True |
| PASS | per-run artifacts | B4 seed 9: learning-rate column = cosine schedule (T_max 30) |  |
| PASS | per-run artifacts | B4 seed 9: final evaluation = history row of the best epoch (accuracy, macro-F1) | history 0.981053/0.978574, final 0.981053/0.978574 |
| PASS | run matrix | exactly 60 runs: 6 configurations x seeds 0-9, each once | 60 |
| PASS | run matrix | efficientnet_b0: output holds exactly the 21 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | convnext_tiny: output holds exactly the 21 new runs (no failed, duplicate or extra checkpoint) | [] |
| PASS | run matrix | 60 different best.pt files (no run copied or repeated) | 60 |
| PASS | run matrix | 60 different val_predictions.csv files (no run copied or repeated) | 60 |
| PASS | run matrix | 60 different history.csv files (no run copied or repeated) | 60 |
| PASS | experimental conditions | B0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 0: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 1: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 2: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 3: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 4: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 5: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 6: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 7: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 8: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 9: baseline has no balancing |  |
| PASS | experimental conditions | B1 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 0: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 0: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 0: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 0: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 1: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 1: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 1: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 1: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 2: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 2: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 2: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 2: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 3: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 3: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 3: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 3: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 3: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 3: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 4: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 4: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 4: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 4: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 4: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 4: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 5: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 5: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 5: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 5: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 5: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 5: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 6: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 6: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 6: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 6: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 6: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 6: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 7: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 7: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 7: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 7: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 7: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 7: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 8: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 8: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 8: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 8: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 8: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 8: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 9: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B1 seed 9: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 9: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 9: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 9: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 9: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 0: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 0: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 0: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 53.3 |
| PASS | experimental conditions | B2 seed 0: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 1: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 1: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 1: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 50.3 |
| PASS | experimental conditions | B2 seed 1: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 2: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 2: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 2: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 70.7 |
| PASS | experimental conditions | B2 seed 2: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 3: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 3: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 3: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 3: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 3: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 60.3 |
| PASS | experimental conditions | B2 seed 3: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 4: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 4: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 4: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 4: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 4: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 66.3 |
| PASS | experimental conditions | B2 seed 4: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 5: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 5: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 5: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 5: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 5: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 68.7 |
| PASS | experimental conditions | B2 seed 5: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 6: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 6: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 6: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 6: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 6: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 59.7 |
| PASS | experimental conditions | B2 seed 6: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 7: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 7: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 7: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 7: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 7: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 45.3 |
| PASS | experimental conditions | B2 seed 7: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 8: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 8: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 8: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 8: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 8: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 57.3 |
| PASS | experimental conditions | B2 seed 8: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 9: resolved config differs from B0 only by balancing (and name/paths) | {'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B2 seed 9: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 9: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 9: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 9: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 47.7 |
| PASS | experimental conditions | B2 seed 9: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | C0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 0: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 1: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 2: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 3: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 4: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 5: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 6: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 7: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 8: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 9: baseline has no balancing |  |
| PASS | experimental conditions | B3 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 0: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 0: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 0: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 1: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 1: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 1: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 2: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 2: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 2: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 3: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 3: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 3: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 3: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 3: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 4: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 4: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 4: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 4: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 4: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 5: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 5: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 5: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 5: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 5: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 6: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 6: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 6: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 6: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 6: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 7: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 7: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 7: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 7: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 7: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 8: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 8: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 8: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 8: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 8: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 9: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_loss', None)} |
| PASS | experimental conditions | B3 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 9: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 9: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 9: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 9: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B4 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 0: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 0: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 50.3 |
| PASS | experimental conditions | B4 seed 0: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 1: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 1: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 50.3 |
| PASS | experimental conditions | B4 seed 1: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 2: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 2: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 70.7 |
| PASS | experimental conditions | B4 seed 2: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 3: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 3: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 3: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 3: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 3: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 3: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 60.3 |
| PASS | experimental conditions | B4 seed 3: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 4: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 4: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 4: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 4: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 4: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 4: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 66.3 |
| PASS | experimental conditions | B4 seed 4: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 5: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 5: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 5: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 5: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 5: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 5: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 68.7 |
| PASS | experimental conditions | B4 seed 5: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 6: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 6: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 6: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 6: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 6: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 6: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 59.7 |
| PASS | experimental conditions | B4 seed 6: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 7: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 7: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 7: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 7: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 7: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 7: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 45.3 |
| PASS | experimental conditions | B4 seed 7: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 8: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 8: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 8: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 8: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 8: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 8: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 57.3 |
| PASS | experimental conditions | B4 seed 8: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 9: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 9: resolved config differs from C0 only by balancing (and name/paths) | {'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny'), 'balancing.strategy': ('weighted_sampler', None)} |
| PASS | experimental conditions | B4 seed 9: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 9: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 9: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 9: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 47.7 |
| PASS | experimental conditions | B4 seed 9: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 0: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 1: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 2: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 3: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 4: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 5: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 6: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 7: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 8: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 9: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 0: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 1: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 2: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 3: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 4: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 5: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 6: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 7: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 8: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 9: identical configs except the strategy |  |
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
| PASS | integrity and identity | B0 seed 3: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B0 seed 3: saved configuration = original B0 seed 0 except the seed | {'seed': (3, 0)} |
| PASS | integrity and identity | B0 seed 3: reference configuration in the repository = original B0 seed 0 config |  |
| PASS | integrity and identity | B0 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 4: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B0 seed 4: saved configuration = original B0 seed 0 except the seed | {'seed': (4, 0)} |
| PASS | integrity and identity | B0 seed 4: reference configuration in the repository = original B0 seed 0 config |  |
| PASS | integrity and identity | B0 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 5: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B0 seed 5: saved configuration = original B0 seed 0 except the seed | {'seed': (5, 0)} |
| PASS | integrity and identity | B0 seed 5: reference configuration in the repository = original B0 seed 0 config |  |
| PASS | integrity and identity | B0 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 6: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B0 seed 6: saved configuration = original B0 seed 0 except the seed | {'seed': (6, 0)} |
| PASS | integrity and identity | B0 seed 6: reference configuration in the repository = original B0 seed 0 config |  |
| PASS | integrity and identity | B0 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 7: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B0 seed 7: saved configuration = original B0 seed 0 except the seed | {'seed': (7, 0)} |
| PASS | integrity and identity | B0 seed 7: reference configuration in the repository = original B0 seed 0 config |  |
| PASS | integrity and identity | B0 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 8: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B0 seed 8: saved configuration = original B0 seed 0 except the seed | {'seed': (8, 0)} |
| PASS | integrity and identity | B0 seed 8: reference configuration in the repository = original B0 seed 0 config |  |
| PASS | integrity and identity | B0 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B0 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B0 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B0 seed 9: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B0 seed 9: saved configuration = original B0 seed 0 except the seed | {'seed': (9, 0)} |
| PASS | integrity and identity | B0 seed 9: reference configuration in the repository = original B0 seed 0 config |  |
| PASS | integrity and identity | B1 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B1 seed 3: saved configuration = original B1 seed 0 except the seed | {'seed': (3, 0)} |
| PASS | integrity and identity | B1 seed 3: reference configuration in the repository = original B1 seed 0 config |  |
| PASS | integrity and identity | B1 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B1 seed 4: saved configuration = original B1 seed 0 except the seed | {'seed': (4, 0)} |
| PASS | integrity and identity | B1 seed 4: reference configuration in the repository = original B1 seed 0 config |  |
| PASS | integrity and identity | B1 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B1 seed 5: saved configuration = original B1 seed 0 except the seed | {'seed': (5, 0)} |
| PASS | integrity and identity | B1 seed 5: reference configuration in the repository = original B1 seed 0 config |  |
| PASS | integrity and identity | B1 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B1 seed 6: saved configuration = original B1 seed 0 except the seed | {'seed': (6, 0)} |
| PASS | integrity and identity | B1 seed 6: reference configuration in the repository = original B1 seed 0 config |  |
| PASS | integrity and identity | B1 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B1 seed 7: saved configuration = original B1 seed 0 except the seed | {'seed': (7, 0)} |
| PASS | integrity and identity | B1 seed 7: reference configuration in the repository = original B1 seed 0 config |  |
| PASS | integrity and identity | B1 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B1 seed 8: saved configuration = original B1 seed 0 except the seed | {'seed': (8, 0)} |
| PASS | integrity and identity | B1 seed 8: reference configuration in the repository = original B1 seed 0 config |  |
| PASS | integrity and identity | B1 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B1 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B1 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B1 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B1 seed 9: saved configuration = original B1 seed 0 except the seed | {'seed': (9, 0)} |
| PASS | integrity and identity | B1 seed 9: reference configuration in the repository = original B1 seed 0 config |  |
| PASS | integrity and identity | B2 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B2 seed 3: saved configuration = original B2 seed 0 except the seed | {'seed': (3, 0)} |
| PASS | integrity and identity | B2 seed 3: reference configuration in the repository = original B2 seed 0 config |  |
| PASS | integrity and identity | B2 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B2 seed 4: saved configuration = original B2 seed 0 except the seed | {'seed': (4, 0)} |
| PASS | integrity and identity | B2 seed 4: reference configuration in the repository = original B2 seed 0 config |  |
| PASS | integrity and identity | B2 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B2 seed 5: saved configuration = original B2 seed 0 except the seed | {'seed': (5, 0)} |
| PASS | integrity and identity | B2 seed 5: reference configuration in the repository = original B2 seed 0 config |  |
| PASS | integrity and identity | B2 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B2 seed 6: saved configuration = original B2 seed 0 except the seed | {'seed': (6, 0)} |
| PASS | integrity and identity | B2 seed 6: reference configuration in the repository = original B2 seed 0 config |  |
| PASS | integrity and identity | B2 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B2 seed 7: saved configuration = original B2 seed 0 except the seed | {'seed': (7, 0)} |
| PASS | integrity and identity | B2 seed 7: reference configuration in the repository = original B2 seed 0 config |  |
| PASS | integrity and identity | B2 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B2 seed 8: saved configuration = original B2 seed 0 except the seed | {'seed': (8, 0)} |
| PASS | integrity and identity | B2 seed 8: reference configuration in the repository = original B2 seed 0 config |  |
| PASS | integrity and identity | B2 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B2 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B2 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B2 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B2 seed 9: saved configuration = original B2 seed 0 except the seed | {'seed': (9, 0)} |
| PASS | integrity and identity | B2 seed 9: reference configuration in the repository = original B2 seed 0 config |  |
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
| PASS | integrity and identity | C0 seed 3: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 3: saved configuration = original C0 seed 0 except the seed | {'seed': (3, 0)} |
| PASS | integrity and identity | C0 seed 3: reference configuration in the repository = original C0 seed 0 config |  |
| PASS | integrity and identity | C0 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 4: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 4: saved configuration = original C0 seed 0 except the seed | {'seed': (4, 0)} |
| PASS | integrity and identity | C0 seed 4: reference configuration in the repository = original C0 seed 0 config |  |
| PASS | integrity and identity | C0 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 5: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 5: saved configuration = original C0 seed 0 except the seed | {'seed': (5, 0)} |
| PASS | integrity and identity | C0 seed 5: reference configuration in the repository = original C0 seed 0 config |  |
| PASS | integrity and identity | C0 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 6: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 6: saved configuration = original C0 seed 0 except the seed | {'seed': (6, 0)} |
| PASS | integrity and identity | C0 seed 6: reference configuration in the repository = original C0 seed 0 config |  |
| PASS | integrity and identity | C0 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 7: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 7: saved configuration = original C0 seed 0 except the seed | {'seed': (7, 0)} |
| PASS | integrity and identity | C0 seed 7: reference configuration in the repository = original C0 seed 0 config |  |
| PASS | integrity and identity | C0 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 8: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 8: saved configuration = original C0 seed 0 except the seed | {'seed': (8, 0)} |
| PASS | integrity and identity | C0 seed 8: reference configuration in the repository = original C0 seed 0 config |  |
| PASS | integrity and identity | C0 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | C0 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | C0 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | C0 seed 9: all 13 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | C0 seed 9: saved configuration = original C0 seed 0 except the seed | {'seed': (9, 0)} |
| PASS | integrity and identity | C0 seed 9: reference configuration in the repository = original C0 seed 0 config |  |
| PASS | integrity and identity | B3 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B3 seed 3: saved configuration = original B3 seed 0 except the seed | {'seed': (3, 0)} |
| PASS | integrity and identity | B3 seed 3: reference configuration in the repository = original B3 seed 0 config |  |
| PASS | integrity and identity | B3 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B3 seed 4: saved configuration = original B3 seed 0 except the seed | {'seed': (4, 0)} |
| PASS | integrity and identity | B3 seed 4: reference configuration in the repository = original B3 seed 0 config |  |
| PASS | integrity and identity | B3 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B3 seed 5: saved configuration = original B3 seed 0 except the seed | {'seed': (5, 0)} |
| PASS | integrity and identity | B3 seed 5: reference configuration in the repository = original B3 seed 0 config |  |
| PASS | integrity and identity | B3 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B3 seed 6: saved configuration = original B3 seed 0 except the seed | {'seed': (6, 0)} |
| PASS | integrity and identity | B3 seed 6: reference configuration in the repository = original B3 seed 0 config |  |
| PASS | integrity and identity | B3 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B3 seed 7: saved configuration = original B3 seed 0 except the seed | {'seed': (7, 0)} |
| PASS | integrity and identity | B3 seed 7: reference configuration in the repository = original B3 seed 0 config |  |
| PASS | integrity and identity | B3 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B3 seed 8: saved configuration = original B3 seed 0 except the seed | {'seed': (8, 0)} |
| PASS | integrity and identity | B3 seed 8: reference configuration in the repository = original B3 seed 0 config |  |
| PASS | integrity and identity | B3 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B3 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B3 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B3 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B3 seed 9: saved configuration = original B3 seed 0 except the seed | {'seed': (9, 0)} |
| PASS | integrity and identity | B3 seed 9: reference configuration in the repository = original B3 seed 0 config |  |
| PASS | integrity and identity | B4 seed 0: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 0: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 0: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 1: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 1: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 1: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 2: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 2: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 2: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 3: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 3: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 3: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 3: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B4 seed 3: saved configuration = original B4 seed 0 except the seed | {'seed': (3, 0)} |
| PASS | integrity and identity | B4 seed 3: reference configuration in the repository = original B4 seed 0 config |  |
| PASS | integrity and identity | B4 seed 4: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 4: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 4: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 4: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B4 seed 4: saved configuration = original B4 seed 0 except the seed | {'seed': (4, 0)} |
| PASS | integrity and identity | B4 seed 4: reference configuration in the repository = original B4 seed 0 config |  |
| PASS | integrity and identity | B4 seed 5: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 5: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 5: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 5: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B4 seed 5: saved configuration = original B4 seed 0 except the seed | {'seed': (5, 0)} |
| PASS | integrity and identity | B4 seed 5: reference configuration in the repository = original B4 seed 0 config |  |
| PASS | integrity and identity | B4 seed 6: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 6: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 6: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 6: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B4 seed 6: saved configuration = original B4 seed 0 except the seed | {'seed': (6, 0)} |
| PASS | integrity and identity | B4 seed 6: reference configuration in the repository = original B4 seed 0 config |  |
| PASS | integrity and identity | B4 seed 7: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 7: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 7: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 7: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B4 seed 7: saved configuration = original B4 seed 0 except the seed | {'seed': (7, 0)} |
| PASS | integrity and identity | B4 seed 7: reference configuration in the repository = original B4 seed 0 config |  |
| PASS | integrity and identity | B4 seed 8: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 8: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 8: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 8: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B4 seed 8: saved configuration = original B4 seed 0 except the seed | {'seed': (8, 0)} |
| PASS | integrity and identity | B4 seed 8: reference configuration in the repository = original B4 seed 0 config |  |
| PASS | integrity and identity | B4 seed 9: class mapping, fingerprint and file list identical to B0 seed 0 |  |
| PASS | integrity and identity | B4 seed 9: 950 validation samples identical and in the same order as in all runs |  |
| PASS | integrity and identity | B4 seed 9: top-class probabilities finite and within [1/12, 1] |  |
| PASS | integrity and identity | B4 seed 9: all 15 files equal the SHA-256 recorded on Kaggle at completion | [] |
| PASS | integrity and identity | B4 seed 9: saved configuration = original B4 seed 0 except the seed | {'seed': (9, 0)} |
| PASS | integrity and identity | B4 seed 9: reference configuration in the repository = original B4 seed 0 config |  |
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
| PASS | checkpoints | B1 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | B1 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | B1 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 23, 4022920 parameters |
| PASS | checkpoints | B1 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
| PASS | checkpoints | B1 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 30, 4022920 parameters |
| PASS | checkpoints | B1 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 16, 4022920 parameters |
| PASS | checkpoints | B1 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | B1 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | B1 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 29, 4022920 parameters |
| PASS | checkpoints | B1 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 19, 4022920 parameters |
| PASS | checkpoints | B2 seed 0: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | B2 seed 1: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 11, 4022920 parameters |
| PASS | checkpoints | B2 seed 2: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 24, 4022920 parameters |
| PASS | checkpoints | B2 seed 3: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 20, 4022920 parameters |
| PASS | checkpoints | B2 seed 4: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 23, 4022920 parameters |
| PASS | checkpoints | B2 seed 5: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 24, 4022920 parameters |
| PASS | checkpoints | B2 seed 6: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 26, 4022920 parameters |
| PASS | checkpoints | B2 seed 7: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
| PASS | checkpoints | B2 seed 8: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 21, 4022920 parameters |
| PASS | checkpoints | B2 seed 9: strict load into efficientnet_b0, finite, parameters, best epoch, class order, embedded config | epoch 27, 4022920 parameters |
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
| PASS | checkpoints | B3 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | B3 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 26, 27829356 parameters |
| PASS | checkpoints | B3 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 17, 27829356 parameters |
| PASS | checkpoints | B3 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 13, 27829356 parameters |
| PASS | checkpoints | B3 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 16, 27829356 parameters |
| PASS | checkpoints | B3 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | B3 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 7, 27829356 parameters |
| PASS | checkpoints | B3 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | B3 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 25, 27829356 parameters |
| PASS | checkpoints | B3 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 14, 27829356 parameters |
| PASS | checkpoints | B4 seed 0: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 11, 27829356 parameters |
| PASS | checkpoints | B4 seed 1: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 13, 27829356 parameters |
| PASS | checkpoints | B4 seed 2: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 17, 27829356 parameters |
| PASS | checkpoints | B4 seed 3: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 9, 27829356 parameters |
| PASS | checkpoints | B4 seed 4: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 27, 27829356 parameters |
| PASS | checkpoints | B4 seed 5: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 11, 27829356 parameters |
| PASS | checkpoints | B4 seed 6: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 21, 27829356 parameters |
| PASS | checkpoints | B4 seed 7: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 23, 27829356 parameters |
| PASS | checkpoints | B4 seed 8: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 5, 27829356 parameters |
| PASS | checkpoints | B4 seed 9: strict load into convnext_tiny, finite, parameters, best epoch, class order, embedded config | epoch 11, 27829356 parameters |
| PASS | criteria | extended selection criteria file unchanged since fixed (2026-11-29, before any new run) | 5439ef94e0dedbc5f2c21a5050a5fe979ef7fec9b80abb92b1d6535a1900869b |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: start gates 14/14 PASS | 14/14 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: pre-flight 41/41 PASS | 41/41 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: comparison conditions of the notebook all PASS | 126/126 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: gate record shows the locked criteria hash |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: 3 original baseline checkpoints re-evaluated on Kaggle and passed |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: final line 'ALL 21 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | B0 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 25 epochs |
| PASS | Kaggle gates, logs and sources | B1 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B2 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 27 epochs |
| PASS | Kaggle gates, logs and sources | B0 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B1 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B2 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B0 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B1 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | B2 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B0 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B1 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B2 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B0 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B1 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B2 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B0 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B1 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B2 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 28 epochs |
| PASS | Kaggle gates, logs and sources | B0 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 13 epochs |
| PASS | Kaggle gates, logs and sources | B1 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 26 epochs |
| PASS | Kaggle gates, logs and sources | B2 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: log has one block per new run | 21 |
| PASS | Kaggle gates, logs and sources | B0 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B0 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B0 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B0 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B0 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B0 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B0 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B1 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B1 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B1 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B1 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B1 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B1 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B1 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B2 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B2 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B2 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B2 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B2 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B2 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B2 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: notebook private, pinned Docker image, T4, original inputs | leonhirschpeck/psc-p3ext-efficientnet-b0-seeds-3-9 |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: executed notebook source = prepared local notebook (all cells) |  |
| PASS | Kaggle gates, logs and sources | efficientnet_b0: all 42 code/config files embedded in the executed notebook = repository files | [] |
| PASS | Kaggle gates, logs and sources | convnext_tiny: start gates 14/14 PASS | 14/14 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: pre-flight 41/41 PASS | 41/41 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: comparison conditions of the notebook all PASS | 126/126 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the recorded pretrained commit and weight SHA-256 |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: gate record shows the locked criteria hash |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: 3 original baseline checkpoints re-evaluated on Kaggle and passed |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: final line 'ALL 21 RUNS COMPLETE AND VERIFIED' |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: no failed or unstarted run and no traceback in the log | [] |
| PASS | Kaggle gates, logs and sources | C0 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | B3 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 20 epochs |
| PASS | Kaggle gates, logs and sources | B4 seed 3: notebook log epoch lines and final line = history.csv / metrics.json | 16 epochs |
| PASS | Kaggle gates, logs and sources | C0 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | B3 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | B4 seed 4: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | C0 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | B3 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B4 seed 5: notebook log epoch lines and final line = history.csv / metrics.json | 18 epochs |
| PASS | Kaggle gates, logs and sources | C0 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 23 epochs |
| PASS | Kaggle gates, logs and sources | B3 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 14 epochs |
| PASS | Kaggle gates, logs and sources | B4 seed 6: notebook log epoch lines and final line = history.csv / metrics.json | 28 epochs |
| PASS | Kaggle gates, logs and sources | C0 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B3 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B4 seed 7: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | C0 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 29 epochs |
| PASS | Kaggle gates, logs and sources | B3 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | Kaggle gates, logs and sources | B4 seed 8: notebook log epoch lines and final line = history.csv / metrics.json | 12 epochs |
| PASS | Kaggle gates, logs and sources | C0 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 17 epochs |
| PASS | Kaggle gates, logs and sources | B3 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 21 epochs |
| PASS | Kaggle gates, logs and sources | B4 seed 9: notebook log epoch lines and final line = history.csv / metrics.json | 18 epochs |
| PASS | Kaggle gates, logs and sources | convnext_tiny: log has one block per new run | 21 |
| PASS | Kaggle gates, logs and sources | C0 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | C0 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | C0 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | C0 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | C0 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | C0 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | C0 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B3 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B3 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B3 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B3 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B3 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B3 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B3 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B4 seed 3: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B4 seed 4: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B4 seed 5: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B4 seed 6: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B4 seed 7: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B4 seed 8: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | B4 seed 9: train.log = history.csv / metrics.json |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: runs.csv of the notebook = independently recomputed values |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: notebook private, pinned Docker image, T4, original inputs | leonhirschpeck/psc-p3ext-convnext-tiny-seeds-3-9 |
| PASS | Kaggle gates, logs and sources | convnext_tiny: executed notebook source = prepared local notebook (all cells) |  |
| PASS | Kaggle gates, logs and sources | convnext_tiny: all 42 code/config files embedded in the executed notebook = repository files | [] |
| PASS | cross-check of the analysis files | per_run.csv: 60 rows x 15 metrics | [] |
| PASS | cross-check of the analysis files | descriptive.csv: 270 rows x 6 values | 270 |
| PASS | cross-check of the analysis files | per_class.csv: 648 rows x 5 values | 648 |
| PASS | cross-check of the analysis files | intervals.csv: 144 rows x 7 values | 144 |
| PASS | cross-check of the analysis files | paired_differences.csv: every per-seed difference | 960 |
| PASS | cross-check of the analysis files | analysis reports no missing run |  |
| PASS | cross-check of the analysis files | decision efficientnet_b0 original_0-2 = own application of the rule | None |
| PASS | cross-check of the analysis files | decision efficientnet_b0 all_0-9 = own application of the rule | None |
| PASS | cross-check of the analysis files | decision convnext_tiny original_0-2 = own application of the rule | None |
| PASS | cross-check of the analysis files | decision convnext_tiny all_0-9 = own application of the rule | None |
| PASS | cross-check of the analysis files | 4 decisions (2 architectures x original and extended rule) |  |
| PASS | consistency with the three-seed report | means and SDs of seeds 0-2 equal the published Phase-3 cross-check (6 arms) | [] |
| PASS | consistency with the three-seed report | original rule on seeds 0-2 gives the published decisions |  |
