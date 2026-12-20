# Phase-3 extension: launch record (2026-11-29, times in UTC)

Both notebooks were created and started with `kaggle kernels push` (equivalent to "Save & Run All"), private, GPU T4 x2,
Internet on, docker image `...python@sha256:fc720c15…27cacf` (the image of the Phase-3 runs of seeds 0-2), inputs
`plant-seedlings-code`, output of `notebook428cc7fd3f`, competition data. Pulled back from Kaggle: settings as sent,
code cells identical to the verified notebooks. (The Kaggle page labels the environment "Latest Container Image", as it
did for the earlier Phase-3 runs.)

| Notebook | Version | Pushed | State at 11:22 |
|---|---|---|---|
| `leonhirschpeck/psc-p3ext-efficientnet-b0-seeds-3-9` | 1 | 10:49:37 | **queued**, never started (33 min) |
| `leonhirschpeck/psc-p3ext-convnext-tiny-seeds-3-9` | 1 | 10:49:46 | running |

**Concurrent execution is not verified:** Kaggle accepted both sessions without an error, but only one has run so far.

ConvNeXt-Tiny, transcribed from the live log:

```
50.8s    gpus: ['Tesla T4', 'Tesla T4']
60.8s    [OK] pinned split intact
230.3s   102 passed, 1 skipped, 14 warnings (unit tests)
276.2s   [PASS] criteria unchanged 5439ef94e0dedbc5 | Tesla T4 | library versions identical to the original baseline runs
276.2s   [PASS] C0, B3, B4 configurations: only the seed differs; new C0 config = original seeds 0-2 except the seed
276.2s   [PASS] pretrained weights: commit b43a6303…, SHA-256 08b9dc9c…329276
276.2s   [PASS] original C0 checkpoints re-evaluated: 0 of 950 labels differ for seeds 0, 1, 2;
         largest probability difference 8.6e-4 / 1.6e-3 / 9.7e-4 (limit 0.01)
276.2s   14/14 gate checks PASS        (recorded: PIL 13.0.0, huggingface_hub 1.33.0, safetensors 0.8.0)
305.4s   41/41 pre-flight checks PASS
307.1s   [gates passed after 5.0 min] training starts now
1377.3s  [completed] C0 seed 3: 1063 s (best epoch 22 of 29)
1377.3s  B3 seed 3 started
```

## Restart of the queued EfficientNet run (approved by the user)

| Time (UTC) | Event |
|---|---|
| 12:04:4x | version 1 cancelled while queued (about 75 minutes without starting; no GPU time, no output) |
| 12:04:42 | unchanged folder pushed as **version 2**; settings and code verified on Kaggle |
| 12:15:36 | version 2 still queued; ConvNeXt-Tiny running with 5 of 21 runs completed, no failure |

Concurrent execution still not observed.
