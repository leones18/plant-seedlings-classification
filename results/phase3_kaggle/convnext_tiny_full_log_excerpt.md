# Kaggle `notebook65ee84282e`, Version 1 (ConvNeXt-Tiny full run, B3 and B4, seeds 0-2): successful

Transcribed from the Logs tab on 2026-11-29; the **complete log and all outputs (`outputs_p3/` with the six run
directories incl. `best.pt`, verification, comparison; `phase3_convnext_tiny_results.zip`, 2.39 MB) stay on Kaggle**.
Executed file: `notebooks/phase3/kaggle_phase3_convnext_tiny_full.ipynb` (SHA-256 prefix `71bfe4da58d9cc8b`).
"Successfully ran in 5134.0s", Tesla T4 x2 (one used). Per-run metrics: `convnext_tiny_full_runs.csv` (transcribed from
`comparison/runs.csv`).

```
47.0s    GPUs: ['Tesla T4', 'Tesla T4']
52.9s    fingerprint d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1
60.5s    C0 seeds 0-2: macro-F1 0.983394 / 0.983449 / 0.984237 (lr 0.0001)
64.9s    47/47 checks PASS (C0)
68.9s    LIBRARY VERSIONS IDENTICAL TO THE BASELINE: YES
146.1s   65 passed, 14 warnings
175.7s   41/41 pre-flight checks PASS
1153.2s  [finished] B3 seed 0: best epoch 23/30 | train 959 s
1793.7s  [finished] B4 seed 0: best epoch 11/18 | train 627 s   (early stopping)
2777.2s  [finished] B3 seed 1: best epoch 26/30 | train 969 s
3482.0s  [finished] B4 seed 1: best epoch 13/20 | train 691 s   (early stopping)
4277.2s  [finished] B3 seed 2: best epoch 17/24 | train 781 s   (early stopping)
5106.6s  [finished] B4 seed 2: best epoch 17/24 | train 815 s   (early stopping)
5111.4s  47/47 checks PASS (run verification B3)
5116.8s  47/47 checks PASS (run verification B4)
5124.5s  54/54 condition checks against C0 PASS
         B3: mean paired gain -0.28 points; mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail
         B4: mean paired gain -0.13 points; mean_gain fail, positive_seeds fail, accuracy_guard pass, strict_guard fail
         Selected for ConvNeXt-Tiny: none (keep C0)
5124.5s  failed runs: none | missing artifacts: none
5124.5s  RUN STATUS: ALL PASS
5124.6s  archive written, total 85.3 min
```
