# Kaggle `notebookfb0a8015fb`, Version 2 (smoke, failed) – log excerpt

Excerpt transcribed from the Logs tab on 2026-11-28; the **complete log stays on Kaggle** in the version history of the
private notebook. Executed file: `notebooks/phase3/kaggle_phase3_smoke.ipynb`
(SHA-256 `25ea41ccc35b1338f39005fa38209486b8d8cca33a4e597b24a29169f196baaf`). Version 1 was cancelled while queued
(never executed). Result: "Version 2 failed to run after 214.3s".

```
30.4s   code from: /kaggle/input/datasets/leonhirschpeck/plant-seedlings-code/plant-seedlings-ml-project | version 0.6.0
81.0s   GPUs: ['Tesla T4', 'Tesla T4']
91.3s   train dir   : /kaggle/input/competitions/plant-seedlings-classification/train
91.3s   fingerprint : d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1
91.3s   sizes       : train 3800 / val 950, strict subset 896
91.3s   [OK] pinned split intact, consistent with the image folder, no test images involved
95.1s   B0 runs found at: /kaggle/input/notebooks/leonhirschpeck/notebook428cc7fd3f/outputs_e3_e4/runs
96.7s     B0 seed 0: val_macro_f1 0.979342 | accuracy 0.982105 | mean epoch 28.7 s
98.1s     B0 seed 1: val_macro_f1 0.977464 | accuracy 0.980000 | mean epoch 29.5 s
99.6s     B0 seed 2: val_macro_f1 0.980868 | accuracy 0.983158 | mean epoch 29.5 s
104.5s  47/47 checks PASS -> OVERALL PASS
109.2s  LIBRARY VERSIONS IDENTICAL TO B0: YES | python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130,
        timm 1.0.30, numpy 2.1.3, sklearn 1.6.1, cuda 13.0, cudnn 92700
111.1s  ImageNet weights efficientnet_b0.ra_in1k loaded from timm/efficientnet_b0.ra_in1k
144.9s  23 passed, 14 warnings in 26.20s
162.4s  [PASS] B0/B1/B2: split fingerprint, pinned files, validation unchanged, train transform, 119 steps (15 checks)
162.4s  [PASS] B1: class weights = N / (C * n_c) from the training partition: min 0.6055 max 1.7891
162.4s  [PASS] sample-weighted mean class weight = 1
162.4s  [PASS] B0/B1: shuffling without replacement
162.4s  [PASS] B1: identical sample order as B0 (same seed)
162.4s  [PASS] B2: WeightedRandomSampler, with replacement, N draws per epoch: 3800
162.4s  [PASS] B2: same seed -> identical draws / other seed and next epoch differ / loader uses this sampler (3 checks)
162.4s  [PASS] B2: mean draws per class over 50 epochs within 3 % of N / C: max deviation 1.42%
162.4s  [PASS] B2: unique-image share matches the expectation (0.02): max deviation 0.0061
196.9s  [PASS] B1: forward/backward finite, non-zero gradient: loss 4.3305, grad norm 25.699, batch (32, 3, 224, 224)
196.9s  [PASS] B1: loss = weighted mean sum(w*nll)/sum(w): 4.330510 vs 4.330552 (unweighted 4.210215)
199.7s  [PASS] B2: forward/backward finite, non-zero gradient: loss 4.4756, grad norm 23.344, batch (32, 3, 224, 224)
199.7s  [FAIL] B2: loss = unweighted mean nll: 4.475586 vs 4.475446 (unweighted 4.475446)
199.7s  28/29 pre-flight checks PASS -> FAIL
206.9s  RuntimeError: command failed with exit code 1: python scripts/phase3_preflight.py ... --device cuda
```
