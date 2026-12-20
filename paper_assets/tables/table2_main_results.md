| Experiment | Model | Pretraining | Parameters (M) | Selected LR | Val. accuracy (%) | Val. macro-F1 (%) | Strict accuracy (%) | Strict macro-F1 (%) | Gap acc. (pp) | Gap macro-F1 (pp) | Best epoch (mean) | Train time / run (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Simple CNN | none | 1.18 | 0.0003 | 93.26 ± 0.28 | 92.14 ± 0.38 | 92.93 ± 0.28 | 91.62 ± 0.45 | 0.33 | 0.53 | 27.0 | 869 |
| E2 | ResNet18 | ImageNet-1k | 11.18 | 0.001 | 97.37 ± 0.21 | 97.11 ± 0.24 | 97.25 ± 0.17 | 96.92 ± 0.22 | 0.12 | 0.19 | 27.0 | 833 |
| E3 | EfficientNet-B0 | ImageNet-1k | 4.02 | 0.001 | 98.18 ± 0.16 | 97.92 ± 0.17 | 98.07 ± 0.17 | 97.77 ± 0.19 | 0.11 | 0.15 | 29.7 | 877 |
| E4 | ConvNeXt-Tiny | ImageNet-1k | 27.83 | 0.0001 | 98.46 ± 0.06 | 98.37 ± 0.05 | 98.36 ± 0.06 | 98.25 ± 0.05 | 0.09 | 0.12 | 24.3 | 891 |
