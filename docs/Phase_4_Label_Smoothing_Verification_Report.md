# Phase 4b (label smoothing) – verification report: PASS

Generated 20 December 2026 by `scripts/build_phase4ls_verification_report.py` from the JSON logs listed in Section 7. No number in this document was computed by hand.

## 1  Conclusion

- Run verification (60 runs: 40 new, 20 reused): **1945 of 1945** checks passed.
- Report verification (every number and result-dependent statement of the report): **42 of 42** checks passed.
- Wording rules: the build script's flip check changed 28 wording fields between a forced favourable and a forced unfavourable state (17 required); deterministic: True.
- Backup manifest: 730 files, 2,582,404,412 bytes, 0 failure(s).

The conclusion above is derived by the rule: PASS only if no check failed in either verifier, the manifest lists no failure, the flip check passed and no log is a stand-in.

## 2  Run verification by group

| Group | Passed | Total |
|---|---|---|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 7 | 7 |
| experimental conditions | 240 | 240 |
| integrity and identity | 220 | 220 |
| label smoothing records | 100 | 100 |
| validation logits | 260 | 260 |
| recovered reference logits | 82 | 82 |
| checkpoints | 60 | 60 |
| Kaggle gates, logs and sources | 110 | 110 |
| criteria | 2 | 2 |
| cross-check of the analysis files | 9 | 9 |
| calibration analysis (secondary) | 8 | 8 |
| earlier artifacts | 2 | 2 |

## 3  Report verification by group

| Group | Passed | Total |
|---|---|---|
| data values | 4 | 4 |
| literal numbers | 2 | 2 |
| wording rules | 15 | 15 |
| literature | 8 | 8 |
| files | 12 | 12 |
| earlier artifacts | 1 | 1 |

Documents covered (SHA-256 at verification time):

| File | SHA-256 |
|---|---|
| `Phase_4_Label_Smoothing_Results.docx` | `ad3562402e497a26a1b2db23bc8d245f8488b2fb6972208ca115963737ac6f3d` |
| `Phase_4_Label_Smoothing_Results.pdf` | `502ea5228a45153712a83bb49a1d14245c71c4278dc6c86a687cf60e3b44750e` |
| `paper_ready_results_phase4_label_smoothing.md` | `3e9f465b31061513765e6c50e4aa0354f35158f456f387786ada69deda2f060a` |

## 4  Literature claims

The report cites 13 claim ids from `docs/literature_claims_phase4b_report.json`. The report verifier fails if a cited claim is not marked `verified` (with real results) or a verified claim has no location in the original paper; in a stand-in run unverified claims are tolerated and marked in the text.

- PASS: literature claims file exists
- PASS: schema: every entry has id, claim, source, location, status (verified | unverified)
- PASS: ids are unique
- PASS: all 13 cited claim ids exist in the claims file
- PASS: every cited claim is marked verified (with real results no unverified claim may carry a statement)
- PASS: every verified claim names its location in the original paper
- PASS: unverified claims are marked in the text, verified ones are not
- PASS: reference list contains the eight directive references (arXiv ids)

## 5  Backup, snapshot and earlier artifacts

| Check | Passed | Total |
|---|---|---|
| Phase-4b backup files readable | 730 | 730 |
| Phase-1/2 backup files unchanged (MANIFEST.csv) | 621 | 621 |
| Phase-3 backup files unchanged (MANIFEST_PHASE3.csv) | 936 | 936 |
| Phase-3 extension backup files unchanged (MANIFEST_PHASE3_EXT.csv) | 723 | 723 |
| Phase-4 backup files unchanged (MANIFEST_PHASE4.csv) | 708 | 708 |
| project files recorded before the runs unchanged | 4051 | 4051 |

| Notebook folder | Kaggle notebook | Version | State | Files | Bytes | Checkpoints |
|---|---|---|---|---|---|---|
| convnext_tiny_ls_v1 | leonhirschpeck/psc-p4ls-convnext-tiny-ls | 1 | complete | 345 | 2,240,833,667 | 20 |
| efficientnet_b0_ls_v1 | leonhirschpeck/psc-p4ls-efficientnet-b0-cutmix-ls | 1 | complete | 385 | 341,570,745 | 20 |

- PASS: all 4051 files recorded before the Phase-4b runs are unchanged

## 6  Limitations recorded by the run verifier

- Inference on the validation images was not repeated locally: the image data are not stored locally. The logits of the new runs are those written by the training runs; the logits of the 20 reference runs were recovered inside Kaggle sessions from the saved checkpoints (manifest, SHA-256 and consistency with the saved predictions are checked here, the inference itself is not repeated).
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches (which images were mixed with which) are not stored; the CutMix decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- The training loss of the label-smoothing runs is the loss of the smoothed target and cannot be compared with the references; only the unsmoothed validation loss is comparable (it is verified to equal the hard-label NLL of the stored logits).
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- References come from earlier sessions (A2: Phase 4; C0 seeds 0-2: Phase 2, seeds 3-9: Phase-3 extension), the new runs from the Phase-4b sessions.
- Calibration is secondary and descriptive; the 95 % intervals are not adjusted for multiple comparisons and no decision rests on them.

Checkpoint environment: timm_local = 1.0.31, torch_local = 2.15.0, loaded = 60.

### Not covered by the report verifier

- Literal constants are checked by phrase and against the configurations, not re-derived from external sources.
- Qualitative statements about the original papers are covered only through the literature claims file and its `verified` status; the verifier does not re-read the papers.
- The DOCX was not opened in Microsoft Word; the layout was inspected on the rendered PDF pages.

## 7  Logs used

- `results/phase4_ls/verification/verification_60_runs.json` (scripts/verify_phase4ls_results.py)
- `results/phase4_ls/verification/report_verification_phase4ls.json` (scripts/verify_phase4ls_report.py)
- `paper_assets/phase4ls_report_claims.json` (scripts/build_phase4ls_report.cjs)
- `results/kaggle_backup_phase4ls/MANIFEST_PHASE4LS.json` (scripts/build_phase4ls_backup_manifest.py)
