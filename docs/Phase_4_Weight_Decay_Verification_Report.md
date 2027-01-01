# Phase 4d (weight decay) – verification report: PASS

Generated 1 January 2027 by `scripts/build_phase4wd_verification_report.py` from the JSON logs listed in Section 7. No number in this document was computed by hand.

## 1  Conclusion

- Run verification (60 runs: 40 new, 20 reused): **2052 of 2052** checks passed.
- Report verification (every number and result-dependent statement of the report): **49 of 49** checks passed.
- Wording rules: the build script's flip check changed 38 wording fields between a forced favourable and a forced unfavourable state (27 required); deterministic: True.
- Backup manifest: 708 files, 2,581,464,317 bytes, 0 failure(s).

The conclusion above is derived by the rule: PASS only if no check failed in either verifier, the manifest lists no failure, the flip check passed and no log is a stand-in.

## 2  Run verification by group

| Group | Passed | Total |
|---|---|---|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 7 | 7 |
| experimental conditions | 240 | 240 |
| integrity and identity | 220 | 220 |
| weight-decay records | 160 | 160 |
| validation logits | 260 | 260 |
| reused reference logits (Phase 4b) | 82 | 82 |
| checkpoints | 60 | 60 |
| Kaggle gates, logs and sources | 108 | 108 |
| criteria | 3 | 3 |
| cross-check of the analysis files | 9 | 9 |
| calibration analysis (secondary) | 8 | 8 |
| fitting analysis (descriptive) | 4 | 4 |
| treatment check (weight norms, decay strength) | 42 | 42 |
| earlier artifacts | 4 | 4 |

## 3  Report verification by group

| Group | Passed | Total |
|---|---|---|
| data values | 5 | 5 |
| literal numbers | 2 | 2 |
| wording rules | 18 | 18 |
| literature | 10 | 10 |
| files | 12 | 12 |
| earlier artifacts | 2 | 2 |

Documents covered (SHA-256 at verification time):

| File | SHA-256 |
|---|---|
| `Phase_4_Weight_Decay_Results.docx` | `7f5d53ae94f33ed2e2d7cefc015a845e24389c908b632b2d6cdacb9e717694be` |
| `Phase_4_Weight_Decay_Results.pdf` | `fe74f1867ea51acabe50116f441f212919e03205a6b22ec2a46456dece62acdc` |
| `paper_ready_results_phase4_weight_decay.md` | `5919bb29206d7e8a7df948cb39e643924cb2d624be8faff1ea4b784ee242d166` |

## 4  Literature claims

The report cites 18 claim ids from `docs/literature_claims_phase4d_report.json`. The report verifier fails if a cited claim is not marked `verified` (with real results) or a verified claim has no location in the original paper; in a stand-in run unverified claims are tolerated and marked in the text.

- PASS: literature claims file exists
- PASS: schema: every entry has id, claim, source, location, status (verified | unverified)
- PASS: ids are unique
- PASS: all 18 cited claim ids exist in the claims file
- PASS: every cited claim is marked verified (with real results no unverified claim may carry a statement)
- PASS: every verified claim names its location in the original paper
- PASS: unverified claims are marked in the text, verified ones are not
- PASS: reference list contains the eleven arXiv references, Krogh and Hertz (1991) and the three source-code references
- PASS: the missing direct evidence is stated (no source tests AdamW weight decay for fine-tuning pretrained CNNs on a small data set)
- PASS: the deviation from the official ConvNeXt code and timm (decay on all parameters) is stated as a limitation

## 5  Backup, snapshot and earlier artifacts

| Check | Passed | Total |
|---|---|---|
| Phase-4d backup files readable | 708 | 708 |
| Phase-1/2 backup files unchanged (MANIFEST.csv) | 621 | 621 |
| Phase-3 backup files unchanged (MANIFEST_PHASE3.csv) | 936 | 936 |
| Phase-3 extension backup files unchanged (MANIFEST_PHASE3_EXT.csv) | 723 | 723 |
| Phase-4 backup files unchanged (MANIFEST_PHASE4.csv) | 708 | 708 |
| Phase-4b backup files unchanged (MANIFEST_PHASE4LS.csv) | 730 | 730 |
| Phase-4c backup files unchanged (MANIFEST_PHASE4DO.csv) | 708 | 708 |
| project files of the Phase-4c snapshot unchanged (with its addendum) | 4937 | 4937 |
| project files recorded before the Phase-4d runs unchanged | 5819 | 5819 |

| Notebook folder | Kaggle notebook | Version | State | Files | Bytes | Checkpoints |
|---|---|---|---|---|---|---|
| efficientnet_b0_wd_v1 | leonhirschpeck/psc-p4wd-efficientnet-b0-cutmix-wd | 1 | complete | 374 | 341,059,818 | 20 |
| convnext_tiny_wd_v2 | leonhirschpeck/psc-p4wd-convnext-tiny-wd | 2 | complete | 334 | 2,240,404,499 | 20 |

- PASS: all 5819 files recorded before the Phase-4d runs are unchanged
- PASS: all 4937 files of the Phase-4c snapshot (with its addendum) are unchanged

## 6  Limitations recorded by the run verifier

- Inference on the validation images was not repeated locally: the image data are not stored locally. The logits of the new runs are those written by the training runs; the logits of the 20 reference runs are the ones recovered inside the Phase-4b Kaggle sessions from the saved checkpoints and reused (manifest, SHA-256, label flips and order are checked here, the inference itself is not repeated).
- The optimiser state is not stored. That the configured decay was applied rests on the resolved config.yaml of each run, on the tested optimiser construction (unit tests and GPU pre-flight) and on the weight norms of the saved checkpoints, which are compared with the reference of the same seed here.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches are not stored; the CutMix decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- Training loss and accuracy are measured in train mode (for EfficientNet-B0 half of the batches CutMix-mixed); they are reported and compared with validation for ConvNeXt-Tiny only.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- References come from earlier sessions (A2: Phase 4; C0 seeds 0-2: Phase 2, seeds 3-9: Phase-3 extension), the new runs from the Phase-4d sessions.
- Calibration and fitting analyses are secondary and descriptive; the 95 % intervals are not adjusted for multiple comparisons and no decision rests on them.

Checkpoint environment: timm_local = 1.0.31, torch_local = 2.15.0, loaded = 60.

### Not covered by the report verifier

- Literal constants are checked by phrase and against the configurations, not re-derived from external sources.
- Qualitative statements about the original papers are covered only through the literature claims file and its `verified` status; the verifier does not re-read the papers.
- The DOCX was not opened in Microsoft Word; the layout was inspected on the rendered PDF pages.

## 7  Logs used

- `results/phase4_wd/verification/verification_60_runs.json` (scripts/verify_phase4wd_results.py)
- `results/phase4_wd/verification/report_verification_phase4wd.json` (scripts/verify_phase4wd_report.py)
- `paper_assets/phase4wd_report_claims.json` (scripts/build_phase4wd_report.cjs)
- `results/kaggle_backup_phase4wd/MANIFEST_PHASE4WD.json` (scripts/build_phase4wd_backup_manifest.py)
