# Phase 3 – independent cross-check against the original Kaggle outputs: PASS

432/432 checks PASS. Metrics, aggregates, paired differences and the selection rule are re-implemented in `scripts/verify_phase3_results.py` (no import from the training package), cross-checked with scikit-learn and compared unrounded (tolerance 1e-12 per run, 1e-9 for aggregates) with the files in `results/kaggle_backup/` (hashes: MANIFEST_PHASE3.csv).

| Group | Passed | Total |
|---|---:|---:|
| reference | 5 | 5 |
| per-run artifacts | 252 | 252 |
| experimental conditions | 102 | 102 |
| Kaggle comparison files | 34 | 34 |
| execution logs | 14 | 14 |
| repository files | 6 | 6 |
| smoke tests | 11 | 11 |
| code and criteria provenance | 8 | 8 |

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
| PASS | experimental conditions | B0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 0: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 1: baseline has no balancing |  |
| PASS | experimental conditions | B0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B0 seed 2: baseline has no balancing |  |
| PASS | experimental conditions | B1 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 0: resolved config differs from B0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_loss', None), 'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | B1 seed 0: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 0: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 0: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 1: resolved config differs from B0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_loss', None), 'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | B1 seed 1: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 1: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 1: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B1 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B1 seed 2: resolved config differs from B0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_loss', None), 'experiment_name': ('b1_efficientnet_b0_weighted_loss', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | B1 seed 2: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B1 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B1 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B1 seed 2: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B1 seed 2: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B2 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 0: resolved config differs from B0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_sampler', None), 'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | B2 seed 0: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 0: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 53.3 |
| PASS | experimental conditions | B2 seed 0: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 1: resolved config differs from B0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_sampler', None), 'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | B2 seed 1: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 1: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 50.3 |
| PASS | experimental conditions | B2 seed 1: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B2 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B2 seed 2: resolved config differs from B0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_sampler', None), 'experiment_name': ('b2_efficientnet_b0_weighted_sampler', 'e3_efficientnet_b0')} |
| PASS | experimental conditions | B2 seed 2: validation files, order and labels = B0 |  |
| PASS | experimental conditions | B2 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B2 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B2 seed 2: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 70.7 |
| PASS | experimental conditions | B2 seed 2: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | C0 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 0: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 1: baseline has no balancing |  |
| PASS | experimental conditions | C0 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | C0 seed 2: baseline has no balancing |  |
| PASS | experimental conditions | B3 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 0: resolved config differs from C0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_loss', None), 'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny')} |
| PASS | experimental conditions | B3 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 0: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 0: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 1: resolved config differs from C0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_loss', None), 'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny')} |
| PASS | experimental conditions | B3 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 1: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 1: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B3 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B3 seed 2: resolved config differs from C0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_loss', None), 'experiment_name': ('b3_convnext_tiny_weighted_loss', 'e4_convnext_tiny')} |
| PASS | experimental conditions | B3 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B3 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B3 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B3 seed 2: weights = N / (C n_c); sample-weighted mean 1 |  |
| PASS | experimental conditions | B3 seed 2: every training image once per epoch (class counts unchanged) |  |
| PASS | experimental conditions | B4 seed 0: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 0: resolved config differs from C0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_sampler', None), 'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny')} |
| PASS | experimental conditions | B4 seed 0: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 0: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 0: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 0: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 50.3 |
| PASS | experimental conditions | B4 seed 0: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 1: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 1: resolved config differs from C0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_sampler', None), 'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny')} |
| PASS | experimental conditions | B4 seed 1: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 1: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 1: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 1: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 50.3 |
| PASS | experimental conditions | B4 seed 1: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | B4 seed 2: library versions and GPU = B0 seed 0 | identical |
| PASS | experimental conditions | B4 seed 2: resolved config differs from C0 only by balancing (and name/paths) | {'balancing.strategy': ('weighted_sampler', None), 'experiment_name': ('b4_convnext_tiny_weighted_sampler', 'e4_convnext_tiny')} |
| PASS | experimental conditions | B4 seed 2: validation files, order and labels = C0 |  |
| PASS | experimental conditions | B4 seed 2: class counts = pinned training partition |  |
| PASS | experimental conditions | B4 seed 2: one row per trained epoch, 3800 draws each |  |
| PASS | experimental conditions | B4 seed 2: no loss weights; per-epoch class draws within 5 SD of N / C | max deviation 70.7 |
| PASS | experimental conditions | B4 seed 2: expected unique fraction = 1 - (1 - 1/(C n_c))^N |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 0: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 1: identical configs except the strategy |  |
| PASS | experimental conditions | ['B1', 'B2'] seed 2: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 0: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 1: identical configs except the strategy |  |
| PASS | experimental conditions | ['B3', 'B4'] seed 2: identical configs except the strategy |  |
| PASS | Kaggle comparison files | efficientnet_b0: runs.csv has 9 rows (3 arms x 3 seeds) |  |
| PASS | Kaggle comparison files | efficientnet_b0: runs.csv = recomputed values (15 metrics, unrounded) | [] |
| PASS | Kaggle comparison files | efficientnet_b0: summary_by_arm.csv means and SDs (n-1) = recomputed (90 values) | [] |
| PASS | Kaggle comparison files | efficientnet_b0: paired per-seed differences = recomputed | [] |
| PASS | Kaggle comparison files | efficientnet_b0: per_class.csv means and SDs = recomputed (3 arms x 12 classes x 3) | [] |
| PASS | Kaggle comparison files | B0: summed confusion matrix = recomputed |  |
| PASS | Kaggle comparison files | B1: summed confusion matrix = recomputed |  |
| PASS | Kaggle comparison files | B2: summed confusion matrix = recomputed |  |
| PASS | Kaggle comparison files | efficientnet_b0: selection.json = independently applied rule | selected None |
| PASS | Kaggle comparison files | efficientnet_b0: thresholds used on Kaggle = configs/phase3/selection_criteria.yaml |  |
| PASS | Kaggle comparison files | efficientnet_b0: summary.md metric table (10 rows) = recomputed, rounded | [] |
| PASS | Kaggle comparison files | efficientnet_b0: verify_B0/phase2_verification.json overall PASS | 47/47 |
| PASS | Kaggle comparison files | efficientnet_b0: verify_B1/phase2_verification.json overall PASS | 47/47 |
| PASS | Kaggle comparison files | efficientnet_b0: verify_B2/phase2_verification.json overall PASS | 47/47 |
| PASS | Kaggle comparison files | efficientnet_b0: preflight.json overall PASS | 41/41 |
| PASS | Kaggle comparison files | efficientnet_b0: comparison/phase3_conditions.json overall PASS | 54/54 |
| PASS | Kaggle comparison files | efficientnet_b0: run_status.json all true, no failed run, no missing artifact |  |
| PASS | Kaggle comparison files | convnext_tiny: runs.csv has 9 rows (3 arms x 3 seeds) |  |
| PASS | Kaggle comparison files | convnext_tiny: runs.csv = recomputed values (15 metrics, unrounded) | [] |
| PASS | Kaggle comparison files | convnext_tiny: summary_by_arm.csv means and SDs (n-1) = recomputed (90 values) | [] |
| PASS | Kaggle comparison files | convnext_tiny: paired per-seed differences = recomputed | [] |
| PASS | Kaggle comparison files | convnext_tiny: per_class.csv means and SDs = recomputed (3 arms x 12 classes x 3) | [] |
| PASS | Kaggle comparison files | C0: summed confusion matrix = recomputed |  |
| PASS | Kaggle comparison files | B3: summed confusion matrix = recomputed |  |
| PASS | Kaggle comparison files | B4: summed confusion matrix = recomputed |  |
| PASS | Kaggle comparison files | convnext_tiny: selection.json = independently applied rule | selected None |
| PASS | Kaggle comparison files | convnext_tiny: thresholds used on Kaggle = configs/phase3/selection_criteria.yaml |  |
| PASS | Kaggle comparison files | convnext_tiny: summary.md metric table (10 rows) = recomputed, rounded | [] |
| PASS | Kaggle comparison files | convnext_tiny: verify_C0/phase2_verification.json overall PASS | 47/47 |
| PASS | Kaggle comparison files | convnext_tiny: verify_B3/phase2_verification.json overall PASS | 47/47 |
| PASS | Kaggle comparison files | convnext_tiny: verify_B4/phase2_verification.json overall PASS | 47/47 |
| PASS | Kaggle comparison files | convnext_tiny: preflight.json overall PASS | 41/41 |
| PASS | Kaggle comparison files | convnext_tiny: comparison/phase3_conditions.json overall PASS | 54/54 |
| PASS | Kaggle comparison files | convnext_tiny: run_status.json all true, no failed run, no missing artifact |  |
| PASS | execution logs | B1 seed 0: log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | execution logs | B2 seed 0: log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | execution logs | B1 seed 1: log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | execution logs | B2 seed 1: log epoch lines and final line = history.csv / metrics.json | 18 epochs |
| PASS | execution logs | B1 seed 2: log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | execution logs | B2 seed 2: log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | execution logs | efficientnet_b0: 6 run blocks, library gate, RUN STATUS ALL PASS | {'library gate': True, 'run status': True} |
| PASS | execution logs | B3 seed 0: log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | execution logs | B4 seed 0: log epoch lines and final line = history.csv / metrics.json | 18 epochs |
| PASS | execution logs | B3 seed 1: log epoch lines and final line = history.csv / metrics.json | 30 epochs |
| PASS | execution logs | B4 seed 1: log epoch lines and final line = history.csv / metrics.json | 20 epochs |
| PASS | execution logs | B3 seed 2: log epoch lines and final line = history.csv / metrics.json | 24 epochs |
| PASS | execution logs | B4 seed 2: log epoch lines and final line = history.csv / metrics.json | 24 epochs |
| PASS | execution logs | convnext_tiny: 6 run blocks, library gate, RUN STATUS ALL PASS | {'library gate': True, 'run status': True} |
| PASS | repository files | results/phase3_kaggle/efficientnet_b0_full_runs.csv (transcribed) = recomputed | [] |
| PASS | repository files | results/phase3_kaggle/convnext_tiny_full_runs.csv (transcribed) = recomputed | [] |
| PASS | repository files | docs/phase3_plan.md section 9: 54 table values = recomputed | [] |
| PASS | repository files | docs/phase3_plan.md section 10: 54 table values = recomputed | [] |
| PASS | repository files | docs/phase3_plan.md section 11: 24 table values = recomputed | [] |
| PASS | repository files | baselines B0 / C0 = Phase-2 paper table (table7_all_runs.csv) | [] |
| PASS | smoke tests | V2: pre-flight 28 / 29, only the former B2 loss check failed | [{'check': 'B2: loss = unweighted mean nll', 'status': 'FAIL', 'detail': '4.475586 vs 4.475446 (unweighted 4.475446)'}] |
| PASS | smoke tests | V2: no training run was started |  |
| PASS | smoke tests | V3: pre-flight 33 / 33 | 33/33 |
| PASS | smoke tests | V4: pre-flight 41 / 41 | 41/41 |
| PASS | smoke tests | V4: failure = reload cell only (B3 0 of 950 differ, B4 1 of 950 differ, AssertionError) |  |
| PASS | smoke tests | V3: checkpoint reload identical for B1 and B2 |  |
| PASS | smoke tests | V6: preflight.json 41 / 41 | 41/41 |
| PASS | smoke tests | V6: preflight_efficientnet_b0.json 41 / 41 | 41/41 |
| PASS | smoke tests | V6 reload B3: logits recomputed from npz within 0.05, 0 differing of 950, checks pass | {'max_logit_difference': 0.0, 'mean_logit_difference': 0.0, 'differing_predictions': 0, 'images': 950, 'checks': '13/13', 'keys': ['logits_original', 'logits_reloaded', 'probabilities_original', 'probabilities_reloaded', 'filepaths', 'label |
| PASS | smoke tests | V6 reload B4: logits recomputed from npz within 0.05, 0 differing of 950, checks pass | {'max_logit_difference': 0.0009765625, 'mean_logit_difference': 4.818564967105263e-06, 'differing_predictions': 0, 'images': 950, 'checks': '13/13', 'keys': ['logits_original', 'logits_reloaded', 'probabilities_original', 'probabilities_rel |
| PASS | smoke tests | V6: reload reports for B3 and B4 found | ['B3', 'B4'] |
| PASS | code and criteria provenance | efficientnet_b0: all 30 embedded code/config files of the executed notebook = repository files | [] |
| PASS | code and criteria provenance | convnext_tiny: all 30 embedded code/config files of the executed notebook = repository files | [] |
| PASS | code and criteria provenance | smoke V2 carries the superseded draft criteria: only min_positive_seeds differs (3 then, 2 approved) | {'min_positive_seeds': (3, 2)} |
| PASS | code and criteria provenance | smoke V3: embedded selection criteria = approved criteria | identical |
| PASS | code and criteria provenance | smoke V4: embedded selection criteria = approved criteria | identical |
| PASS | code and criteria provenance | smoke V6: embedded selection criteria = approved criteria | identical |
| PASS | code and criteria provenance | both full runs used byte-identical code and configurations | [] |
| PASS | code and criteria provenance | training, data, model code and configs shared with the first approved smoke run (V3) unchanged in the full runs | 14 files identical |
