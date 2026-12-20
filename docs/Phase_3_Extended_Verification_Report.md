# Phase 3 extension – final verification report

Date: 29 November 2026. Validation results only; supplementary analysis (not preregistered, not confirmatory).

## Result: PASS

| Area | Result | Evidence |
|---|---|---|
| New runs on Kaggle | 42/42 complete and verified in the notebooks (ConvNeXt-Tiny 5.30 h, EfficientNet-B0 5.09 h); no failed, repeated or resumed run | notebook logs in the backup |
| Extension backup | 723 files, 2.707 GB, 0 failures; output files 355/355 for both executed versions | MANIFEST_PHASE3_EXT_SUMMARY.md |
| extension backup files readable | 723/723 | manifest re-check |
| Phase-1/2 backup files unchanged (MANIFEST.csv) | 621/621 | manifest re-check |
| Phase-3 backup files unchanged (MANIFEST_PHASE3.csv) | 936/936 | manifest re-check |
| pre-existing project files unchanged | 2259/2259 | manifest re-check |
| Comparison conditions (analysis) | 360/360 | results/phase3_extension/analysis/conditions.json |
| Independent verification of 60 runs | 1681/1681 | verification_60_runs.md |
| Report, paper summary, figures, tables | 57/57 (1471 data values recomputed from the original files) | paper_assets/report_verification_phase3_extended.md |
| Repository test suite | 253 passed | `pytest -q` |
| Negative tests | a changed value in the report claims is detected; one changed prediction in a copied run fails 6 checks and the completion-marker hash | run manually on temporary copies |
| Visual inspection | all 25 report pages (with all 13 figures) viewed as contact sheets, two figures and one page also at larger size; after the last small fixes pages 7–12 were viewed again | PDF rendered with macOS PDFKit |

## Not verifiable locally

- Inference on the validation images was not repeated locally: the image data are not stored locally. Predictions are verified against the split and against logs, not re-generated from the checkpoints.
- Logits and full probability vectors were not saved by the training runs; only predicted class and top probability.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- The DOCX was not opened in Microsoft Word.

## Deviations and additions

- **Post-hoc sensitivity analysis** (median and leave-one-seed-out of the paired differences, table 32): added after seeing the ten-seed results, labelled as such, not part of any decision.
- The two Kaggle notebooks ran one after the other, not at the same time (second one stayed queued; the first EfficientNet-B0 save was cancelled while queued after the owner's approval).
- Logits requested for the backup do not exist: the training runs store the predicted class and its probability only.
- Local analysis scripts were run with Python isolated mode; for `phase3_ext_analysis.py` the script folder was added to the path explicitly. No analysis code was changed.
- Corrected during quality assurance, before the final build: definition of the early-stopping count (runs ended before epoch 30), PDF caption hyphenation, small wording and figure-label fixes.

## Unexpected observations

- B0 seed 9 stopped early (best epoch 6 of 13) with macro-F1 96.39 %, the lowest of all 60 runs; it determines the sign of the small EfficientNet-B0 mean differences.
- Three seeds understated the seed-to-seed standard deviation for five of six configurations.

## Scope kept

No commit, push, publication, Kaggle submission, paid service or Phase 4 work. No existing file recorded before this work was changed; training code, configurations, split and selection criteria are unchanged.

## Hashes of the deliverables

| File | SHA-256 |
|---|---|
| `docs/Phase_3_Extended_10_Seed_Results.docx` | `d1f922285b1889b7c0fc6a20b5c901ade2fae3bcc8e3ce525c4245aebfecaf63` |
| `docs/Phase_3_Extended_10_Seed_Results.pdf` | `248847ebba6f63a2336f3a147e3b097fa2ced0af26bee575ac33fae23f927d31` |
| `docs/paper_ready_results_phase3_extended.md` | `f72df28ecae126f61b45c9368b01ab08e85a66aff8fb03e06ea4657774fb1871` |
| `paper_assets/captions_phase3_extended.md` | `c7a7fe048526d0122d3644adcd0ae569cd56a61a3f64b82add9689f2391e6d5e` |
| `paper_assets/report_verification_phase3_extended.md` | `e49b57ea2628bb890e3baaa25ec877c60b69948d421ab18b69adcf905c0019e6` |
| `results/phase3_extension/verification/verification_60_runs.md` | `bcd831f74e4cfb4a0c579f356a04cb86174edf295505e3a980b7bbfadb4b853b` |
| `results/kaggle_backup_phase3_extension/MANIFEST_PHASE3_EXT.csv` | `3d0da187c979a73575d30bc3b391f7d18de271129a791cbe4ac3f39c8c90f141` |

## Rebuild

```bash
.venv/bin/python scripts/build_phase3_ext_backup_manifest.py
.venv/bin/python -I scripts/build_phase3_ext_assets.py --replace-own
NODE_PATH=<node_modules with docx, mammoth, puppeteer-core> node scripts/build_phase3_ext_report.cjs
NODE_PATH=<same> node scripts/build_phase3_ext_pdf.cjs
.venv/bin/python -I scripts/verify_phase3_ext_report.py
```

The analysis and the 60-run verification write into new folders only; to repeat them pass another `--out`.
