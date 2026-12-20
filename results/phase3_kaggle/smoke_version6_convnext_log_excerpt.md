# Kaggle `notebookfb0a8015fb`, Version 6 (ConvNeXt-Tiny smoke revision 2 + EfficientNet-B0 pre-flight): passed

Transcribed from the Logs tab on 2026-11-28; the **complete log and outputs (`outputs_p3/`, incl. checkpoints,
captured original evaluation, `reload_check/<arm>/` with logits and probabilities,
`phase3_convnext_tiny_smoke_results.zip`) stay on Kaggle**. Executed file:
`notebooks/phase3/kaggle_phase3_convnext_tiny_smoke_r2.ipynb` (SHA-256 prefix `f0d26023e90d065a`).
"Successfully ran in 443.3s". Version 5 (same file) was queued for more than an hour without executing and was
cancelled with approval. **One-epoch numbers are pipeline checks, not results.**

```
57.4s   GPUs: ['Tesla T4', 'Tesla T4']
64.1s   fingerprint d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1 | [OK] pinned split intact
67-69s  C0 seeds 0-2 macro-F1 0.983394 / 0.983449 / 0.984237
73.4s   47/47 checks PASS (C0)
77.3s   LIBRARY VERSIONS IDENTICAL TO THE BASELINE: YES
155.9s  65 passed, 14 warnings (test_phase3.py, test_reload_check.py)
167.4s  B3/B4 seeds 0-2 config == Phase-2 run C0 except balancing (6/6)
185.8s  B3 loss check: step 2.4976525 vs float32 2.4976549 (2.4e-06)
188.3s  B4 loss check: step 2.5556030 vs float32 2.5556185 (1.5e-05)
188.3s  41/41 pre-flight checks PASS (ConvNeXt-Tiny)
198.7s  47/47 checks PASS (B0)
211.7s  B1/B2 seeds 0-2 config == Phase-2 run B0 except balancing (6/6); sampler max draw deviation 1.42 %
235.3s  B1 loss check 3.0e-04 | 237.3s B2 loss check 5.4e-05
237.3s  41/41 pre-flight checks PASS (EfficientNet-B0)
299.8s  B3 ep1 val acc 0.8842, macro-F1 0.8705, train 48.3 s
362.7s  B4 ep1 val acc 0.9063, macro-F1 0.9036, train 48.7 s
368-374s 19/19 run checks each; no missing artifacts; B3 draws = training counts, B4 e.g. 336 / 306 / 319
380.0s  18/18 condition checks against C0 PASS

406.6s  B3: best.pt SHA-256 db5bafd983e6426e unchanged
        memory at save == best.pt == reload in fit() == fresh process (bitwise, 182 tensors: 182 parameters, 0 buffers)
        recorded logits reproduce predictions (max probability difference 1.9e-07) and accuracy 0.884211
        conditions identical (20 settings): cudnn benchmark=True deterministic=False, float16, batch 32, 950 images
        logits original vs reloaded: max 0.000000 | differing predictions 0
        metrics reloaded - original: accuracy, macro-F1, balanced, strict accuracy, strict macro-F1 all +0.000000
        not judged: repeated 0.000000 / 0 differing; cudnn.benchmark=False 0.000000 / 0 differing
        13/13 reload checks PASS
433.3s  B4: best.pt SHA-256 6152414a26f1ab53 unchanged; same bitwise equalities (182 tensors)
        recorded logits reproduce predictions (2.1e-07) and accuracy 0.906316; conditions identical (20 settings)
        logits original vs reloaded: max 0.000977, mean 4.82e-06 | differing predictions 0
        metric differences all +0.000000
        not judged: repeated 0.000000 / 0; cudnn.benchmark=False 0.000977 / 0 differing
        13/13 reload checks PASS
434.6s  estimate (6 ConvNeXt-Tiny runs): 1.67 h expected, 2.51 h upper bound
434.8s  SMOKE RESULT: ALL PASS {efficientnet_b0_preflight, reload_check_B3, reload_check_B4: true}
```
