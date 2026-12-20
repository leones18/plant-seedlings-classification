# Kaggle `notebookd88e9f6b27`, Version 1 (EfficientNet-B0 full run, B1 and B2, seeds 0-2): successful

Transcribed from the Logs tab on 2026-11-28; the **complete log and all outputs (`outputs_p3/` with the six run
directories incl. `best.pt`, verification, comparison; `phase3_efficientnet_b0_results.zip`) stay on Kaggle**.
Executed file: `notebooks/phase3/kaggle_phase3_efficientnet_b0_full.ipynb` (SHA-256 prefix `2434408ab1dd7465`).
"Successfully ran in 6188.7s". Per-run metrics: `efficientnet_b0_full_runs.csv` (transcribed from `comparison/runs.csv`).

```
54.1s    GPUs: ['Tesla T4', 'Tesla T4']
61.2s    fingerprint d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1
65.9s    B0 seeds 0-2: macro-F1 0.979342 / 0.977464 / 0.980868 (lr 0.001)
73.6s    47/47 checks PASS (B0)
78.1s    LIBRARY VERSIONS IDENTICAL TO THE BASELINE: YES
167.4s   65 passed, 14 warnings
213.5s   41/41 pre-flight checks PASS
1255.6s  [finished] B1 seed 0: best epoch 29/30 | train 1021 s
2347.0s  [finished] B2 seed 0: best epoch 26/30 | train 1076 s
3375.3s  [finished] B1 seed 1: best epoch 30/30 | train 1012 s
4049.6s  [finished] B2 seed 1: best epoch 11/18 | train 659 s   (early stopping)
5080.6s  [finished] B1 seed 2: best epoch 23/30 | train 1015 s
6158.0s  [finished] B2 seed 2: best epoch 24/30 | train 1062 s
6163.4s  47/47 checks PASS (run verification B1)
6169.3s  47/47 checks PASS (run verification B2)
6177.0s  54/54 condition checks against B0 PASS
         B1: mean paired gain +0.13 points; mean_gain fail, positive_seeds pass, accuracy_guard pass, strict_guard pass
         B2: mean paired gain -0.09 points; mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail
         Selected for EfficientNet-B0: none (keep B0)
6177.8s  failed runs: none | missing artifacts: none
6177.8s  RUN STATUS: ALL PASS
6178.0s  archive written, total 102.8 min
```
