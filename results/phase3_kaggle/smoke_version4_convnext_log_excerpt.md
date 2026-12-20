# Kaggle `notebookfb0a8015fb`, Version 4 (ConvNeXt-Tiny smoke, failed in the last check) – log excerpt

Transcribed from the Logs tab on 2026-11-28 (scriptVersionId 375379660); the **complete log and the outputs
(`outputs_p3/`, incl. checkpoints and `val_predictions.csv`) stay on Kaggle**. Executed file:
`notebooks/phase3/kaggle_phase3_convnext_tiny_smoke.ipynb`
(SHA-256 prefix `33e38608ff76e5a6`). "Version 4 failed to run after 318.6s".
**One-epoch numbers are pipeline checks, not results.**

```
46.7s   GPUs: ['Tesla T4', 'Tesla T4']
54.2s   fingerprint d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1 | [OK] pinned split intact
58-61s  C0 seeds 0-2: lr 0.0001, macro-F1 0.983394 / 0.983449 / 0.984237, mean epoch 31.2 / 31.6 / 31.5 s
65.0s   47/47 checks PASS (C0)
69.1s   LIBRARY VERSIONS IDENTICAL TO THE BASELINE: YES
111.7s  44 passed, 14 warnings (tests/test_phase3.py)
124.1s  B3/B4 seeds 0-2: config equals the Phase-2 run C0 except the balancing strategy (6/6); LR 0.0001
140.9s  B3 loss 2.4976797 (float32 = reference), step loss 2.4976060, difference 7.4e-05
143.8s  B4 loss 2.5556238 (float32 = reference), step loss 2.5556030, difference 2.1e-05
143.8s  41/41 pre-flight checks PASS
212.6s  B3 ep1 val acc 0.8842, macro-F1 0.8705, train 50.4 s
275.7s  B4 ep1 val acc 0.9063, macro-F1 0.9036, train 48.4 s
281.6s  19/19 run checks PASS (B3)     286.8s  19/19 run checks PASS (B4)
        B3 epoch-1 draws = training counts; B4 draws e.g. Black-grass 336, Common wheat 306, Loose Silky-bent 319
        B3, B4: missing artifacts: none; strict metrics on 896 images
293.4s  18/18 condition checks against C0 PASS
302.7s  B3: best.pt (111.4 MB) reloaded, predictions identical: True (0 of 950 differ)
308.8s  B4: best.pt (111.4 MB) reloaded, predictions identical: False (1 of 950 differ)
311.8s  AssertionError (reload cell). The runtime-estimate and archive cells did not run.
```
