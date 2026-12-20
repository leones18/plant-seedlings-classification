# Phase 4 (MixUp and CutMix) – verification report

Scope: the 40 new runs (A1–A4, seeds 0–9), the 20 reused baseline runs (B0, C0, seeds 0–9), their Kaggle backups, the analysis, the assets and the reports. Validation results only; no test result exists.

## Result

- **Run verification** (`scripts/verify_phase4_results.py`, imports nothing from `plant_seedlings`): **1530 / 1530 checks PASS** (`results/phase4/verification/`).
- **Report verification** (`scripts/verify_phase4_report.py`): **61 / 61 checks PASS** (`paper_assets/report_verification_phase4.md`).
- **Backup manifest** (`scripts/build_phase4_backup_manifest.py`): 708 files, 2.579 GB, 0 failures; downloaded outputs equal the remote file lists (349 / 349 per notebook); the notebook source on Kaggle equals the local notebook (identical cells).

## What was verified and how

| Group | Checks passed |
|---|---|
| reference | 5 / 5 |
| per-run artifacts | 840 / 840 |
| run matrix | 6 / 6 |
| experimental conditions | 200 / 200 |
| integrity and identity | 220 / 220 |
| mixing records | 80 / 80 |
| checkpoints | 60 / 60 |
| Kaggle gates, logs and sources | 108 / 108 |
| criteria | 1 / 1 |
| cross-check of the analysis files | 9 / 9 |
| earlier artifacts | 1 / 1 |

Run verification, in words:

- Every run's metrics (accuracy, macro-F1, balanced accuracy, strict subset, per-class precision/recall/F1, minority recall, Black-grass / Loose Silky-bent counts) were recomputed from `val_predictions.csv` with an independent implementation and cross-checked with scikit-learn; they equal `metrics.json`, the training log and the notebook log.
- Configurations: each method run equals the baseline configuration of the same seed except for name and mixing section; mixing parameters equal MixUp α 0.2 / p 1.0 and CutMix α 1.0 / p 0.5 in all 40 runs; no balancing or label smoothing.
- Data identity: same 950 validation images in the same order for all 60 runs, same split fingerprint, training transform and 119 steps per epoch.
- Mixing: an independent NumPy replay of the random stream (decision, λ, partner order, CutMix box; seed + 200017) reproduces every epoch of every `train_mixing.csv` exactly (80 mixing checks).
- Checkpoints: all 60 `best.pt` load with strict state-dict loading (local timm 1.0.31 / torch 2.15.0).
- Kaggle gates: GPU and library identity, pretrained weights SHA-256, re-evaluation of the three original baseline checkpoints per architecture (no label of 950 differs), 13/13 start checks and 28/28 pre-flight checks passed in both real-GPU sessions before any training; both logs end with `RUN STATUS: ALL 20 RUNS COMPLETE AND VERIFIED`.
- Analysis files: aggregates, paired intervals, leave-one-seed-out sensitivity and decisions were re-implemented and equal `results/phase4/analysis/`.
- Earlier artifacts: Phase 1/2, Phase 3 and Phase 3 extension backups re-hashed against their manifests (621, 936 and 723 files unchanged); all 3161 project files recorded before the runs unchanged, except the five files of the documented pre-flight correction (see below), which equal their recorded post-correction hashes.

Report verification, in words:

- Every number in the DOCX and the paper-ready Markdown (1,368 inserted data values) was recomputed from the ORIGINAL run files (predictions, histories, mixing records, split and config files, logs) and compared with the text after independent formatting; the text runs of the DOCX equal the recorded runs in order.
- No digit remains outside data values and an explicit list of identifiers and design constants.
- Qualitative statements of the report (order of means, SD ranking, intervals including or excluding zero, fragility, early-stopping and best-epoch statements, mixing statistics, persistent errors) are tested against the run files.
- DOCX integrity (zip, well-formed XML, 23 tables with consistent columns, the 14 embedded images byte-identical to the Phase-4 PNGs), opening in macOS `textutil`, PDF text extraction (every number-bearing text run present), asset formats (SVG, PDF, 300-dpi PNG, CSV) and captions.
- The 27-page PDF was rendered page by page and inspected for layout (tables, figures, equations, page breaks).

## Deviations and how they were handled

- **First ConvNeXt-Tiny launch (Kaggle v1) failed its real-GPU pre-flight**, before any training: the tolerance for the baseline-criterion path under float16 autocast was 1e-5 instead of the 2e-3 used for the same computation in Phase 3 (observed difference 3.3e-5). `scripts/phase4_preflight.py` was corrected (float32 check kept at 1e-5, autocast step 2e-3, plus an additional float32 check) and both notebooks were rebuilt. No tolerance of any other check was relaxed. The five files changed by this correction are documented in `results/phase4/preparation/files_after_preflight_fix_sha256.json` (hashes before and after); the notebook cells of Kaggle v3 were verified equal to the local notebooks. The log of the failed launch is backed up separately (`results/kaggle_backup_phase4/convnext_tiny_v1_failed_preflight/`) and is not part of the evidence.
- **Kaggle versions.** Versions 1 and 2 of both notebooks were cancelled or failed without producing results (long GPU queue); version 3 of each produced all 40 runs, each exactly once, with no failed, repeated or resumed run.

## What cannot be verified

- Inference on the validation images was not repeated locally: the image data are not stored locally. Predictions are verified against the split and the logs, not re-generated from the checkpoints.
- Logits and full probability vectors were not saved by the training runs; only the predicted class and its top probability.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches (which images were mixed with which) are not stored; the mixing decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- The baselines come from earlier sessions (seeds 0-2: Phase 2, container image de153e...; seeds 3-9: Phase-3 extension), the new runs from Phase-4 sessions.
- The DOCX was not opened in Microsoft Word.
- Statements about the original MixUp / CutMix papers (parameter ranges, CutMix probability) rest on the extracted paper texts recorded in `docs/phase4_plan.md`; the CutMix probability 0.5 is presented as a design choice, not as a citation.

## GPU quota

Kaggle weekly GPU quota (reset 2026-12-12 00:00 UTC): used 9.73h, remaining 20.27h of 30.00h (the two Phase-4 sessions took about 4.8 h each plus 0.12 h for the failed pre-flight launch and the cancelled queue entries).

## Files

| File | SHA-256 |
|---|---|
| `docs/Phase_4_MixUp_CutMix_Results.docx` | `13d527c0dec64707c3a871301a437b32892b382fb9525d0bca30d6b8af26f8f7` |
| `docs/Phase_4_MixUp_CutMix_Results.pdf` | `77cde236804b194537b981f1aea0ffa92673f603a9a827e3d1da878086091e62` |
| `docs/paper_ready_results_phase4_mixing.md` | `a15cdae068a0db71bc498d9dd0d80531bcf07e652fa8ae14121a1e0bbfc8d480` |
| `results/kaggle_backup_phase4/MANIFEST_PHASE4.csv` | `4b6d98209906941257259e7d59b77d10418720bf85a79886b9f0a11015266e0b` |
