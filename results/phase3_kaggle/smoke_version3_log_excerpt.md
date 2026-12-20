# Kaggle `notebookfb0a8015fb`, Version 3 (smoke revision 2, successful) – log excerpt

Transcribed from the Logs tab on 2026-11-28; the **complete log and output (`outputs_p3/`, `phase3_smoke_results.zip`)
stay on Kaggle**. Executed file: `notebooks/phase3/kaggle_phase3_smoke_r2.ipynb`
(SHA-256 `52a13b8303e53754a348db986d65413e47de7d21d06858c643393a627dae8698`). "Successfully ran in 354.2s".
**One-epoch numbers are pipeline checks, not results.**

```
56.1s   GPUs: ['Tesla T4', 'Tesla T4']
64.6s   fingerprint d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1 | train 3800 / val 950, strict 896
69.7s   B0 seeds 0-2 macro-F1 0.979342 / 0.977464 / 0.980868
74.4s   47/47 checks PASS (B0)
78.8s   LIBRARY VERSIONS IDENTICAL TO B0: YES (python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130,
        timm 1.0.30, numpy 2.1.3, sklearn 1.6.1, cuda 13.0, cudnn 92700)
110.9s  35 passed, 14 warnings (tests/test_phase3.py)
151.1s  B1 forward/backward loss 4.3300, grad norm 25.695; weights as specified (sum 13.8745);
        float32 4.3301249 = reference (difference 0); step loss 4.3299723, difference 1.5e-04, max per-sample 9.764
154.0s  B2 forward/backward loss 4.4772, grad norm 23.345; no weights;
        float32 4.4770699 = reference (difference 0); step loss 4.4772339, difference 1.6e-04, max per-sample 8.015
154.0s  33/33 pre-flight checks PASS
234.4s  B1 ep1 train_loss 1.1876 | val_loss 0.4293 acc 0.8579 macro-F1 0.8504 | 61.1 s
308.5s  B2 ep1 train_loss 1.0196 | val_loss 0.3842 acc 0.8811 macro-F1 0.8759 | 58.5 s
314.8s  19/19 run checks PASS (B1)       320.2s  19/19 run checks PASS (B2)
        B1 epoch-1 draws = training counts: 210 312 229 489 177 380 523 177 413 185 397 308
        B2 epoch-1 draws:                   336 297 330 289 306 317 319 321 325 330 297 333
        (class order: Black-grass ... Sugar beet; each sums to 3800)
327.3s  16/16 condition checks against B0 PASS
337.6s  B1 best.pt (16.4 MB) reloaded, predictions identical: True
343.7s  B2 best.pt (16.4 MB) reloaded, predictions identical: True
343.7s  estimate: 6 full runs expected 1.56 h, upper bound 3.15 h; optional B3 0.83 h
343.8s  [SMOKE ONLY] all checks passed; no full training was started. total 5.6 min
```
