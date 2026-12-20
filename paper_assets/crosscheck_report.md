# Cross-check of paper assets against the original Kaggle outputs: PASS

294/294 checks PASS. Source: `results/kaggle_backup` (see MANIFEST.csv for SHA-256). Every metric is recomputed from `val_predictions.csv` / `history.csv` and compared with the files written on Kaggle (tolerance 1e-09).

| Status | Check | Detail |
|---|---|---|
| PASS | Phase 1: split manifest fingerprint = pinned v2d | d98495d83309da2e |
| PASS | Phase 1: 3800 train / 950 val / 896 strict, disjoint |  |
| PASS | Phase 1: Kaggle verification overall PASS | PASS |
| PASS | simple_cnn/lr0.0001_seed0: split fingerprint = pinned v2d |  |
| PASS | simple_cnn/lr0.0001_seed0: 3800 train / 950 val |  |
| PASS | simple_cnn/lr0.0001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | simple_cnn/lr0.0001_seed0: accuracy recomputed = metrics.json | 0.851578947368 vs 0.851578947368 |
| PASS | simple_cnn/lr0.0001_seed0: macro-F1 recomputed = metrics.json | 0.80721484393 vs 0.80721484393 |
| PASS | simple_cnn/lr0.0001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | simple_cnn/lr0.0001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | simple_cnn/lr0.0001_seed0: strict subset n = 896 |  |
| PASS | simple_cnn/lr0.0001_seed0: strict accuracy recomputed = strict_metrics.json | 0.849330357143 vs 0.849330357143 |
| PASS | simple_cnn/lr0.0001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.803674311898 vs 0.803674311898 |
| PASS | simple_cnn/lr0.0001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | simple_cnn/lr0.0003_seed0: split fingerprint = pinned v2d |  |
| PASS | simple_cnn/lr0.0003_seed0: 3800 train / 950 val |  |
| PASS | simple_cnn/lr0.0003_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | simple_cnn/lr0.0003_seed0: accuracy recomputed = metrics.json | 0.929473684211 vs 0.929473684211 |
| PASS | simple_cnn/lr0.0003_seed0: macro-F1 recomputed = metrics.json | 0.91793707982 vs 0.91793707982 |
| PASS | simple_cnn/lr0.0003_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | simple_cnn/lr0.0003_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | simple_cnn/lr0.0003_seed0: strict subset n = 896 |  |
| PASS | simple_cnn/lr0.0003_seed0: strict accuracy recomputed = strict_metrics.json | 0.926339285714 vs 0.926339285714 |
| PASS | simple_cnn/lr0.0003_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.912657686185 vs 0.912657686185 |
| PASS | simple_cnn/lr0.0003_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | simple_cnn/lr0.0003_seed1: split fingerprint = pinned v2d |  |
| PASS | simple_cnn/lr0.0003_seed1: 3800 train / 950 val |  |
| PASS | simple_cnn/lr0.0003_seed1: predictions = pinned val set (950, no test images) |  |
| PASS | simple_cnn/lr0.0003_seed1: accuracy recomputed = metrics.json | 0.934736842105 vs 0.934736842105 |
| PASS | simple_cnn/lr0.0003_seed1: macro-F1 recomputed = metrics.json | 0.925443367584 vs 0.925443367584 |
| PASS | simple_cnn/lr0.0003_seed1: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | simple_cnn/lr0.0003_seed1: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | simple_cnn/lr0.0003_seed1: strict subset n = 896 |  |
| PASS | simple_cnn/lr0.0003_seed1: strict accuracy recomputed = strict_metrics.json | 0.931919642857 vs 0.931919642857 |
| PASS | simple_cnn/lr0.0003_seed1: strict macro-F1 recomputed = strict_metrics.json | 0.921240231006 vs 0.921240231006 |
| PASS | simple_cnn/lr0.0003_seed1: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | simple_cnn/lr0.0003_seed2: split fingerprint = pinned v2d |  |
| PASS | simple_cnn/lr0.0003_seed2: 3800 train / 950 val |  |
| PASS | simple_cnn/lr0.0003_seed2: predictions = pinned val set (950, no test images) |  |
| PASS | simple_cnn/lr0.0003_seed2: accuracy recomputed = metrics.json | 0.933684210526 vs 0.933684210526 |
| PASS | simple_cnn/lr0.0003_seed2: macro-F1 recomputed = metrics.json | 0.920851239583 vs 0.920851239583 |
| PASS | simple_cnn/lr0.0003_seed2: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | simple_cnn/lr0.0003_seed2: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | simple_cnn/lr0.0003_seed2: strict subset n = 896 |  |
| PASS | simple_cnn/lr0.0003_seed2: strict accuracy recomputed = strict_metrics.json | 0.9296875 vs 0.9296875 |
| PASS | simple_cnn/lr0.0003_seed2: strict macro-F1 recomputed = strict_metrics.json | 0.91456918029 vs 0.91456918029 |
| PASS | simple_cnn/lr0.0003_seed2: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | simple_cnn/lr0.001_seed0: split fingerprint = pinned v2d |  |
| PASS | simple_cnn/lr0.001_seed0: 3800 train / 950 val |  |
| PASS | simple_cnn/lr0.001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | simple_cnn/lr0.001_seed0: accuracy recomputed = metrics.json | 0.913684210526 vs 0.913684210526 |
| PASS | simple_cnn/lr0.001_seed0: macro-F1 recomputed = metrics.json | 0.898167767027 vs 0.898167767027 |
| PASS | simple_cnn/lr0.001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | simple_cnn/lr0.001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | simple_cnn/lr0.001_seed0: strict subset n = 896 |  |
| PASS | simple_cnn/lr0.001_seed0: strict accuracy recomputed = strict_metrics.json | 0.910714285714 vs 0.910714285714 |
| PASS | simple_cnn/lr0.001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.893899275636 vs 0.893899275636 |
| PASS | simple_cnn/lr0.001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | resnet18/lr0.0001_seed0: split fingerprint = pinned v2d |  |
| PASS | resnet18/lr0.0001_seed0: 3800 train / 950 val |  |
| PASS | resnet18/lr0.0001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | resnet18/lr0.0001_seed0: accuracy recomputed = metrics.json | 0.951578947368 vs 0.951578947368 |
| PASS | resnet18/lr0.0001_seed0: macro-F1 recomputed = metrics.json | 0.94559608156 vs 0.94559608156 |
| PASS | resnet18/lr0.0001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | resnet18/lr0.0001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | resnet18/lr0.0001_seed0: strict subset n = 896 |  |
| PASS | resnet18/lr0.0001_seed0: strict accuracy recomputed = strict_metrics.json | 0.949776785714 vs 0.949776785714 |
| PASS | resnet18/lr0.0001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.942787948323 vs 0.942787948323 |
| PASS | resnet18/lr0.0001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | resnet18/lr0.0003_seed0: split fingerprint = pinned v2d |  |
| PASS | resnet18/lr0.0003_seed0: 3800 train / 950 val |  |
| PASS | resnet18/lr0.0003_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | resnet18/lr0.0003_seed0: accuracy recomputed = metrics.json | 0.972631578947 vs 0.972631578947 |
| PASS | resnet18/lr0.0003_seed0: macro-F1 recomputed = metrics.json | 0.968818866252 vs 0.968818866252 |
| PASS | resnet18/lr0.0003_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | resnet18/lr0.0003_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | resnet18/lr0.0003_seed0: strict subset n = 896 |  |
| PASS | resnet18/lr0.0003_seed0: strict accuracy recomputed = strict_metrics.json | 0.970982142857 vs 0.970982142857 |
| PASS | resnet18/lr0.0003_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.96625506209 vs 0.96625506209 |
| PASS | resnet18/lr0.0003_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | resnet18/lr0.001_seed0: split fingerprint = pinned v2d |  |
| PASS | resnet18/lr0.001_seed0: 3800 train / 950 val |  |
| PASS | resnet18/lr0.001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | resnet18/lr0.001_seed0: accuracy recomputed = metrics.json | 0.971578947368 vs 0.971578947368 |
| PASS | resnet18/lr0.001_seed0: macro-F1 recomputed = metrics.json | 0.96929079178 vs 0.96929079178 |
| PASS | resnet18/lr0.001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | resnet18/lr0.001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | resnet18/lr0.001_seed0: strict subset n = 896 |  |
| PASS | resnet18/lr0.001_seed0: strict accuracy recomputed = strict_metrics.json | 0.970982142857 vs 0.970982142857 |
| PASS | resnet18/lr0.001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.968034755811 vs 0.968034755811 |
| PASS | resnet18/lr0.001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | resnet18/lr0.001_seed1: split fingerprint = pinned v2d |  |
| PASS | resnet18/lr0.001_seed1: 3800 train / 950 val |  |
| PASS | resnet18/lr0.001_seed1: predictions = pinned val set (950, no test images) |  |
| PASS | resnet18/lr0.001_seed1: accuracy recomputed = metrics.json | 0.973684210526 vs 0.973684210526 |
| PASS | resnet18/lr0.001_seed1: macro-F1 recomputed = metrics.json | 0.9701451066 vs 0.9701451066 |
| PASS | resnet18/lr0.001_seed1: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | resnet18/lr0.001_seed1: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | resnet18/lr0.001_seed1: strict subset n = 896 |  |
| PASS | resnet18/lr0.001_seed1: strict accuracy recomputed = strict_metrics.json | 0.972098214286 vs 0.972098214286 |
| PASS | resnet18/lr0.001_seed1: strict macro-F1 recomputed = strict_metrics.json | 0.96780719506 vs 0.96780719506 |
| PASS | resnet18/lr0.001_seed1: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | resnet18/lr0.001_seed2: split fingerprint = pinned v2d |  |
| PASS | resnet18/lr0.001_seed2: 3800 train / 950 val |  |
| PASS | resnet18/lr0.001_seed2: predictions = pinned val set (950, no test images) |  |
| PASS | resnet18/lr0.001_seed2: accuracy recomputed = metrics.json | 0.975789473684 vs 0.975789473684 |
| PASS | resnet18/lr0.001_seed2: macro-F1 recomputed = metrics.json | 0.973805041986 vs 0.973805041986 |
| PASS | resnet18/lr0.001_seed2: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | resnet18/lr0.001_seed2: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | resnet18/lr0.001_seed2: strict subset n = 896 |  |
| PASS | resnet18/lr0.001_seed2: strict accuracy recomputed = strict_metrics.json | 0.974330357143 vs 0.974330357143 |
| PASS | resnet18/lr0.001_seed2: strict macro-F1 recomputed = strict_metrics.json | 0.97170453529 vs 0.97170453529 |
| PASS | resnet18/lr0.001_seed2: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | efficientnet_b0/lr0.0001_seed0: split fingerprint = pinned v2d |  |
| PASS | efficientnet_b0/lr0.0001_seed0: 3800 train / 950 val |  |
| PASS | efficientnet_b0/lr0.0001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | efficientnet_b0/lr0.0001_seed0: accuracy recomputed = metrics.json | 0.965263157895 vs 0.965263157895 |
| PASS | efficientnet_b0/lr0.0001_seed0: macro-F1 recomputed = metrics.json | 0.961922193655 vs 0.961922193655 |
| PASS | efficientnet_b0/lr0.0001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | efficientnet_b0/lr0.0001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | efficientnet_b0/lr0.0001_seed0: strict subset n = 896 |  |
| PASS | efficientnet_b0/lr0.0001_seed0: strict accuracy recomputed = strict_metrics.json | 0.963169642857 vs 0.963169642857 |
| PASS | efficientnet_b0/lr0.0001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.959120307416 vs 0.959120307416 |
| PASS | efficientnet_b0/lr0.0001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | efficientnet_b0/lr0.0003_seed0: split fingerprint = pinned v2d |  |
| PASS | efficientnet_b0/lr0.0003_seed0: 3800 train / 950 val |  |
| PASS | efficientnet_b0/lr0.0003_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | efficientnet_b0/lr0.0003_seed0: accuracy recomputed = metrics.json | 0.975789473684 vs 0.975789473684 |
| PASS | efficientnet_b0/lr0.0003_seed0: macro-F1 recomputed = metrics.json | 0.973448101456 vs 0.973448101456 |
| PASS | efficientnet_b0/lr0.0003_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | efficientnet_b0/lr0.0003_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | efficientnet_b0/lr0.0003_seed0: strict subset n = 896 |  |
| PASS | efficientnet_b0/lr0.0003_seed0: strict accuracy recomputed = strict_metrics.json | 0.975446428571 vs 0.975446428571 |
| PASS | efficientnet_b0/lr0.0003_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.972715686874 vs 0.972715686874 |
| PASS | efficientnet_b0/lr0.0003_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | efficientnet_b0/lr0.001_seed0: split fingerprint = pinned v2d |  |
| PASS | efficientnet_b0/lr0.001_seed0: 3800 train / 950 val |  |
| PASS | efficientnet_b0/lr0.001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | efficientnet_b0/lr0.001_seed0: accuracy recomputed = metrics.json | 0.982105263158 vs 0.982105263158 |
| PASS | efficientnet_b0/lr0.001_seed0: macro-F1 recomputed = metrics.json | 0.979342061432 vs 0.979342061432 |
| PASS | efficientnet_b0/lr0.001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | efficientnet_b0/lr0.001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | efficientnet_b0/lr0.001_seed0: strict subset n = 896 |  |
| PASS | efficientnet_b0/lr0.001_seed0: strict accuracy recomputed = strict_metrics.json | 0.981026785714 vs 0.981026785714 |
| PASS | efficientnet_b0/lr0.001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.977777224641 vs 0.977777224641 |
| PASS | efficientnet_b0/lr0.001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | efficientnet_b0/lr0.001_seed1: split fingerprint = pinned v2d |  |
| PASS | efficientnet_b0/lr0.001_seed1: 3800 train / 950 val |  |
| PASS | efficientnet_b0/lr0.001_seed1: predictions = pinned val set (950, no test images) |  |
| PASS | efficientnet_b0/lr0.001_seed1: accuracy recomputed = metrics.json | 0.98 vs 0.98 |
| PASS | efficientnet_b0/lr0.001_seed1: macro-F1 recomputed = metrics.json | 0.977464298455 vs 0.977464298455 |
| PASS | efficientnet_b0/lr0.001_seed1: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | efficientnet_b0/lr0.001_seed1: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | efficientnet_b0/lr0.001_seed1: strict subset n = 896 |  |
| PASS | efficientnet_b0/lr0.001_seed1: strict accuracy recomputed = strict_metrics.json | 0.978794642857 vs 0.978794642857 |
| PASS | efficientnet_b0/lr0.001_seed1: strict macro-F1 recomputed = strict_metrics.json | 0.97579958163 vs 0.97579958163 |
| PASS | efficientnet_b0/lr0.001_seed1: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | efficientnet_b0/lr0.001_seed2: split fingerprint = pinned v2d |  |
| PASS | efficientnet_b0/lr0.001_seed2: 3800 train / 950 val |  |
| PASS | efficientnet_b0/lr0.001_seed2: predictions = pinned val set (950, no test images) |  |
| PASS | efficientnet_b0/lr0.001_seed2: accuracy recomputed = metrics.json | 0.983157894737 vs 0.983157894737 |
| PASS | efficientnet_b0/lr0.001_seed2: macro-F1 recomputed = metrics.json | 0.980867541203 vs 0.980867541203 |
| PASS | efficientnet_b0/lr0.001_seed2: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | efficientnet_b0/lr0.001_seed2: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | efficientnet_b0/lr0.001_seed2: strict subset n = 896 |  |
| PASS | efficientnet_b0/lr0.001_seed2: strict accuracy recomputed = strict_metrics.json | 0.982142857143 vs 0.982142857143 |
| PASS | efficientnet_b0/lr0.001_seed2: strict macro-F1 recomputed = strict_metrics.json | 0.979512960976 vs 0.979512960976 |
| PASS | efficientnet_b0/lr0.001_seed2: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | convnext_tiny/lr0.0001_seed0: split fingerprint = pinned v2d |  |
| PASS | convnext_tiny/lr0.0001_seed0: 3800 train / 950 val |  |
| PASS | convnext_tiny/lr0.0001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | convnext_tiny/lr0.0001_seed0: accuracy recomputed = metrics.json | 0.984210526316 vs 0.984210526316 |
| PASS | convnext_tiny/lr0.0001_seed0: macro-F1 recomputed = metrics.json | 0.983394402881 vs 0.983394402881 |
| PASS | convnext_tiny/lr0.0001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | convnext_tiny/lr0.0001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | convnext_tiny/lr0.0001_seed0: strict subset n = 896 |  |
| PASS | convnext_tiny/lr0.0001_seed0: strict accuracy recomputed = strict_metrics.json | 0.983258928571 vs 0.983258928571 |
| PASS | convnext_tiny/lr0.0001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.982160852369 vs 0.982160852369 |
| PASS | convnext_tiny/lr0.0001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | convnext_tiny/lr0.0001_seed1: split fingerprint = pinned v2d |  |
| PASS | convnext_tiny/lr0.0001_seed1: 3800 train / 950 val |  |
| PASS | convnext_tiny/lr0.0001_seed1: predictions = pinned val set (950, no test images) |  |
| PASS | convnext_tiny/lr0.0001_seed1: accuracy recomputed = metrics.json | 0.985263157895 vs 0.985263157895 |
| PASS | convnext_tiny/lr0.0001_seed1: macro-F1 recomputed = metrics.json | 0.983449103064 vs 0.983449103064 |
| PASS | convnext_tiny/lr0.0001_seed1: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | convnext_tiny/lr0.0001_seed1: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | convnext_tiny/lr0.0001_seed1: strict subset n = 896 |  |
| PASS | convnext_tiny/lr0.0001_seed1: strict accuracy recomputed = strict_metrics.json | 0.984375 vs 0.984375 |
| PASS | convnext_tiny/lr0.0001_seed1: strict macro-F1 recomputed = strict_metrics.json | 0.982322571487 vs 0.982322571487 |
| PASS | convnext_tiny/lr0.0001_seed1: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | convnext_tiny/lr0.0001_seed2: split fingerprint = pinned v2d |  |
| PASS | convnext_tiny/lr0.0001_seed2: 3800 train / 950 val |  |
| PASS | convnext_tiny/lr0.0001_seed2: predictions = pinned val set (950, no test images) |  |
| PASS | convnext_tiny/lr0.0001_seed2: accuracy recomputed = metrics.json | 0.984210526316 vs 0.984210526316 |
| PASS | convnext_tiny/lr0.0001_seed2: macro-F1 recomputed = metrics.json | 0.984236583206 vs 0.984236583206 |
| PASS | convnext_tiny/lr0.0001_seed2: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | convnext_tiny/lr0.0001_seed2: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | convnext_tiny/lr0.0001_seed2: strict subset n = 896 |  |
| PASS | convnext_tiny/lr0.0001_seed2: strict accuracy recomputed = strict_metrics.json | 0.983258928571 vs 0.983258928571 |
| PASS | convnext_tiny/lr0.0001_seed2: strict macro-F1 recomputed = strict_metrics.json | 0.983023107036 vs 0.983023107036 |
| PASS | convnext_tiny/lr0.0001_seed2: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | convnext_tiny/lr0.0003_seed0: split fingerprint = pinned v2d |  |
| PASS | convnext_tiny/lr0.0003_seed0: 3800 train / 950 val |  |
| PASS | convnext_tiny/lr0.0003_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | convnext_tiny/lr0.0003_seed0: accuracy recomputed = metrics.json | 0.984210526316 vs 0.984210526316 |
| PASS | convnext_tiny/lr0.0003_seed0: macro-F1 recomputed = metrics.json | 0.981001849618 vs 0.981001849618 |
| PASS | convnext_tiny/lr0.0003_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | convnext_tiny/lr0.0003_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | convnext_tiny/lr0.0003_seed0: strict subset n = 896 |  |
| PASS | convnext_tiny/lr0.0003_seed0: strict accuracy recomputed = strict_metrics.json | 0.983258928571 vs 0.983258928571 |
| PASS | convnext_tiny/lr0.0003_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.979990598881 vs 0.979990598881 |
| PASS | convnext_tiny/lr0.0003_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | convnext_tiny/lr0.001_seed0: split fingerprint = pinned v2d |  |
| PASS | convnext_tiny/lr0.001_seed0: 3800 train / 950 val |  |
| PASS | convnext_tiny/lr0.001_seed0: predictions = pinned val set (950, no test images) |  |
| PASS | convnext_tiny/lr0.001_seed0: accuracy recomputed = metrics.json | 0.966315789474 vs 0.966315789474 |
| PASS | convnext_tiny/lr0.001_seed0: macro-F1 recomputed = metrics.json | 0.964508540878 vs 0.964508540878 |
| PASS | convnext_tiny/lr0.001_seed0: confusion matrix recomputed = confusion_matrix.csv |  |
| PASS | convnext_tiny/lr0.001_seed0: per-class P/R/F1 recomputed = per_class_report.csv |  |
| PASS | convnext_tiny/lr0.001_seed0: strict subset n = 896 |  |
| PASS | convnext_tiny/lr0.001_seed0: strict accuracy recomputed = strict_metrics.json | 0.964285714286 vs 0.964285714286 |
| PASS | convnext_tiny/lr0.001_seed0: strict macro-F1 recomputed = strict_metrics.json | 0.961877840862 vs 0.961877840862 |
| PASS | convnext_tiny/lr0.001_seed0: best epoch = argmax val macro-F1 in history.csv, no NaN |  |
| PASS | 20 runs found (5 per model) | 20 |
| PASS | LR selection recomputed = selected_lr.json (Kaggle) | {'simple_cnn': 0.0003, 'resnet18': 0.001, 'efficientnet_b0': 0.001, 'convnext_tiny': 0.0001} |
| PASS | simple_cnn: three seeds 0, 1, 2 at the selected LR |  |
| PASS | simple_cnn: mean val_accuracy = comparison_all_four/summary_by_model.csv | 0.932631578947 vs 0.932631578947 |
| PASS | simple_cnn: SD val_accuracy = comparison_all_four/summary_by_model.csv | 0.00278500138007 vs 0.00278500138007 |
| PASS | simple_cnn: mean val_accuracy = Phase-2a comparison/summary_by_model.csv | 0.932631578947 vs 0.932631578947 |
| PASS | simple_cnn: mean val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.921410562329 vs 0.921410562329 |
| PASS | simple_cnn: SD val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.00378427277704 vs 0.00378427277704 |
| PASS | simple_cnn: mean val_macro_f1 = Phase-2a comparison/summary_by_model.csv | 0.921410562329 vs 0.921410562329 |
| PASS | simple_cnn: mean strict_accuracy = comparison_all_four/summary_by_model.csv | 0.92931547619 vs 0.92931547619 |
| PASS | simple_cnn: SD strict_accuracy = comparison_all_four/summary_by_model.csv | 0.00280871816788 vs 0.00280871816788 |
| PASS | simple_cnn: mean strict_accuracy = Phase-2a comparison/summary_by_model.csv | 0.92931547619 vs 0.92931547619 |
| PASS | simple_cnn: mean strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.91615569916 vs 0.91615569916 |
| PASS | simple_cnn: SD strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.00450586290264 vs 0.00450586290264 |
| PASS | simple_cnn: mean strict_macro_f1 = Phase-2a comparison/summary_by_model.csv | 0.91615569916 vs 0.91615569916 |
| PASS | simple_cnn: mean best_epoch = comparison_all_four/summary_by_model.csv | 27 vs 27 |
| PASS | simple_cnn: SD best_epoch = comparison_all_four/summary_by_model.csv | 3 vs 3 |
| PASS | simple_cnn: mean best_epoch = Phase-2a comparison/summary_by_model.csv | 27 vs 27 |
| PASS | simple_cnn: mean train_seconds = comparison_all_four/summary_by_model.csv | 869.224767778 vs 869.224767778 |
| PASS | simple_cnn: SD train_seconds = comparison_all_four/summary_by_model.csv | 3.14874719985 vs 3.14874719985 |
| PASS | simple_cnn: mean train_seconds = Phase-2a comparison/summary_by_model.csv | 869.224767778 vs 869.224767778 |
| PASS | resnet18: three seeds 0, 1, 2 at the selected LR |  |
| PASS | resnet18: mean val_accuracy = comparison_all_four/summary_by_model.csv | 0.973684210526 vs 0.973684210526 |
| PASS | resnet18: SD val_accuracy = comparison_all_four/summary_by_model.csv | 0.00210526315789 vs 0.00210526315789 |
| PASS | resnet18: mean val_accuracy = Phase-2a comparison/summary_by_model.csv | 0.973684210526 vs 0.973684210526 |
| PASS | resnet18: mean val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.971080313456 vs 0.971080313456 |
| PASS | resnet18: SD val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.00239803515979 vs 0.00239803515979 |
| PASS | resnet18: mean val_macro_f1 = Phase-2a comparison/summary_by_model.csv | 0.971080313456 vs 0.971080313456 |
| PASS | resnet18: mean strict_accuracy = comparison_all_four/summary_by_model.csv | 0.972470238095 vs 0.972470238095 |
| PASS | resnet18: SD strict_accuracy = comparison_all_four/summary_by_model.csv | 0.00170482726747 vs 0.00170482726747 |
| PASS | resnet18: mean strict_accuracy = Phase-2a comparison/summary_by_model.csv | 0.972470238095 vs 0.972470238095 |
| PASS | resnet18: mean strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.969182162054 vs 0.969182162054 |
| PASS | resnet18: SD strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.00218740051899 vs 0.00218740051899 |
| PASS | resnet18: mean strict_macro_f1 = Phase-2a comparison/summary_by_model.csv | 0.969182162054 vs 0.969182162054 |
| PASS | resnet18: mean best_epoch = comparison_all_four/summary_by_model.csv | 27 vs 27 |
| PASS | resnet18: SD best_epoch = comparison_all_four/summary_by_model.csv | 4.35889894354 vs 4.35889894354 |
| PASS | resnet18: mean best_epoch = Phase-2a comparison/summary_by_model.csv | 27 vs 27 |
| PASS | resnet18: mean train_seconds = comparison_all_four/summary_by_model.csv | 832.912451943 vs 832.912451943 |
| PASS | resnet18: SD train_seconds = comparison_all_four/summary_by_model.csv | 24.0447763996 vs 24.0447763996 |
| PASS | resnet18: mean train_seconds = Phase-2a comparison/summary_by_model.csv | 832.912451943 vs 832.912451943 |
| PASS | efficientnet_b0: three seeds 0, 1, 2 at the selected LR |  |
| PASS | efficientnet_b0: mean val_accuracy = comparison_all_four/summary_by_model.csv | 0.981754385965 vs 0.981754385965 |
| PASS | efficientnet_b0: SD val_accuracy = comparison_all_four/summary_by_model.csv | 0.00160792129648 vs 0.00160792129648 |
| PASS | efficientnet_b0: mean val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.979224633697 vs 0.979224633697 |
| PASS | efficientnet_b0: SD val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.00170465751839 vs 0.00170465751839 |
| PASS | efficientnet_b0: mean strict_accuracy = comparison_all_four/summary_by_model.csv | 0.980654761905 vs 0.980654761905 |
| PASS | efficientnet_b0: SD strict_accuracy = comparison_all_four/summary_by_model.csv | 0.00170482726747 vs 0.00170482726747 |
| PASS | efficientnet_b0: mean strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.977696589082 vs 0.977696589082 |
| PASS | efficientnet_b0: SD strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.0018580024519 vs 0.0018580024519 |
| PASS | efficientnet_b0: mean best_epoch = comparison_all_four/summary_by_model.csv | 29.6666666667 vs 29.6666666667 |
| PASS | efficientnet_b0: SD best_epoch = comparison_all_four/summary_by_model.csv | 0.57735026919 vs 0.57735026919 |
| PASS | efficientnet_b0: mean train_seconds = comparison_all_four/summary_by_model.csv | 877.187358998 vs 877.187358998 |
| PASS | efficientnet_b0: SD train_seconds = comparison_all_four/summary_by_model.csv | 13.0501236582 vs 13.0501236582 |
| PASS | convnext_tiny: three seeds 0, 1, 2 at the selected LR |  |
| PASS | convnext_tiny: mean val_accuracy = comparison_all_four/summary_by_model.csv | 0.984561403509 vs 0.984561403509 |
| PASS | convnext_tiny: SD val_accuracy = comparison_all_four/summary_by_model.csv | 0.000607737125463 vs 0.000607737125463 |
| PASS | convnext_tiny: mean val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.98369336305 vs 0.98369336305 |
| PASS | convnext_tiny: SD val_macro_f1 = comparison_all_four/summary_by_model.csv | 0.000471236809256 vs 0.000471236809256 |
| PASS | convnext_tiny: mean strict_accuracy = comparison_all_four/summary_by_model.csv | 0.983630952381 vs 0.983630952381 |
| PASS | convnext_tiny: SD strict_accuracy = comparison_all_four/summary_by_model.csv | 0.000644364139721 vs 0.000644364139721 |
| PASS | convnext_tiny: mean strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.982502176964 vs 0.982502176964 |
| PASS | convnext_tiny: SD strict_macro_f1 = comparison_all_four/summary_by_model.csv | 0.000458327800942 vs 0.000458327800942 |
| PASS | convnext_tiny: mean best_epoch = comparison_all_four/summary_by_model.csv | 24.3333333333 vs 24.3333333333 |
| PASS | convnext_tiny: SD best_epoch = comparison_all_four/summary_by_model.csv | 5.68624070308 vs 5.68624070308 |
| PASS | convnext_tiny: mean train_seconds = comparison_all_four/summary_by_model.csv | 891.49297768 vs 891.49297768 |
| PASS | convnext_tiny: SD train_seconds = comparison_all_four/summary_by_model.csv | 88.7492704043 vs 88.7492704043 |
| PASS | LR sweep recomputed = comparison_all_four/lr_sweep.csv |  |
| PASS | all 20 runs recomputed = comparison_all_four/runs_table.csv (acc, F1, strict acc, strict F1) |  |
| PASS | per-class recall recomputed = comparison_all_four/per_class_recall.csv |  |
| PASS | per-class precision recomputed = comparison_all_four/per_class_precision.csv |  |
| PASS | Black-grass -> Loose Silky-bent counts = comparison_all_four/top_confusions.csv |  |
