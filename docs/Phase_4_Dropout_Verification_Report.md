# Phase 4c (classifier dropout) – verification report: PASS

Generated 20 December 2026 by `scripts/build_phase4do_verification_report.py` from the JSON logs listed in Section 7. No number in this document was computed by hand.

## 1  Conclusion

- Run verification (60 runs: 40 new, 20 reused): **1949 of 1949** checks passed.
- Report verification (every number and result-dependent statement of the report): **48 of 48** checks passed.
- Wording rules: the build script's flip check changed 38 wording fields between a forced favourable and a forced unfavourable state (27 required); deterministic: True.
- Backup manifest: 708 files, 2,581,162,423 bytes, 0 failure(s).

The conclusion above is derived by the rule: PASS only if no check failed in either verifier, the manifest lists no failure, the flip check passed and no log is a stand-in.

## 2  Run verification by group

| Group | Passed | Total |
|---|---|---|
| reference | 5 | 5 |
| per-run artifacts | 840 | 840 |
| run matrix | 7 | 7 |
| experimental conditions | 240 | 240 |
| integrity and identity | 220 | 220 |
| dropout records | 100 | 100 |
| validation logits | 260 | 260 |
| reused reference logits (Phase 4b) | 82 | 82 |
| checkpoints | 60 | 60 |
| Kaggle gates, logs and sources | 108 | 108 |
| criteria | 3 | 3 |
| cross-check of the analysis files | 9 | 9 |
| calibration analysis (secondary) | 8 | 8 |
| fitting analysis (descriptive) | 4 | 4 |
| earlier artifacts | 3 | 3 |

## 3  Report verification by group

| Group | Passed | Total |
|---|---|---|
| data values | 4 | 4 |
| literal numbers | 2 | 2 |
| wording rules | 18 | 18 |
| literature | 10 | 10 |
| files | 12 | 12 |
| earlier artifacts | 2 | 2 |

Documents covered (SHA-256 at verification time):

| File | SHA-256 |
|---|---|
| `Phase_4_Dropout_Results.docx` | `ffbd0d66b58f748843af41529947b1aecff1a0b13bb8e46f677c3cc214215a7c` |
| `Phase_4_Dropout_Results.pdf` | `f95d38b735af6959b8e0617466bcd0b0e0c3a271500ae7ea3156c62a19504abb` |
| `paper_ready_results_phase4_dropout.md` | `b19264c918699f02292c5c2e7fd0bcdce7cc7b181eff6119514717f99c3a32df` |

## 4  Literature claims

The report cites 18 claim ids from `docs/literature_claims_phase4c_report.json`. The report verifier fails if a cited claim is not marked `verified` (with real results) or a verified claim has no location in the original paper; in a stand-in run unverified claims are tolerated and marked in the text.

- PASS: literature claims file exists
- PASS: schema: every entry has id, claim, source, location, status (verified | unverified)
- PASS: ids are unique
- PASS: all 18 cited claim ids exist in the claims file
- PASS: every cited claim is marked verified (with real results no unverified claim may carry a statement)
- PASS: every verified claim names its location in the original paper
- PASS: unverified claims are marked in the text, verified ones are not
- PASS: reference list contains Srivastava et al. (JMLR 2014), timm, torchvision and the six arXiv references of the directive
- PASS: Srivastava's retention probability is translated (drop probability p = one minus the retention probability)
- PASS: the ConvNeXt paper is not said to use 'no head dropout' (only that its recipe lists no dropout)

## 5  Backup, snapshot and earlier artifacts

| Check | Passed | Total |
|---|---|---|
| Phase-4c backup files readable | 708 | 708 |
| Phase-1/2 backup files unchanged (MANIFEST.csv) | 621 | 621 |
| Phase-3 backup files unchanged (MANIFEST_PHASE3.csv) | 936 | 936 |
| Phase-3 extension backup files unchanged (MANIFEST_PHASE3_EXT.csv) | 723 | 723 |
| Phase-4 backup files unchanged (MANIFEST_PHASE4.csv) | 708 | 708 |
| Phase-4b backup files unchanged (MANIFEST_PHASE4LS.csv) | 730 | 730 |
| Phase-4b artifacts (results, docs, assets, notebooks) of its snapshot unchanged (with its addendum) | 3863 | 3863 |
| project files recorded before the Phase-4c runs unchanged | 4937 | 4937 |

| Notebook folder | Kaggle notebook | Version | State | Files | Bytes | Checkpoints |
|---|---|---|---|---|---|---|
| efficientnet_b0_do_v1 | leonhirschpeck/psc-p4do-efficientnet-b0-cutmix-dropout | 1 | complete | 374 | 340,938,623 | 20 |
| convnext_tiny_do_v1 | leonhirschpeck/psc-p4do-convnext-tiny-dropout | 1 | complete | 334 | 2,240,223,800 | 20 |

- PASS: all 4937 files recorded before the Phase-4c runs are unchanged
- PASS: all 3863 Phase-4b artifacts of its snapshot (results, docs, assets, notebooks; with its addendum) are unchanged

## 6  Limitations recorded by the run verifier

- Inference on the validation images was not repeated locally: the image data are not stored locally. The logits of the new runs are those written by the training runs; the logits of the 20 reference runs are the ones recovered inside the Phase-4b Kaggle sessions from the saved checkpoints and reused (manifest, SHA-256, label flips and order are checked here, the inference itself is not repeated).
- That dropout was actually active during training rests on the resolved config.yaml of each run (and metrics.json where recorded) and on the tested model construction; dropout has no weights, so the checkpoint cannot show it.
- The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.
- The training batches are not stored; the CutMix decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.
- Training loss and accuracy are measured in train mode (dropout active; for EfficientNet-B0 half of the batches CutMix-mixed); they are reported but not compared with validation or across dropout rates.
- GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.
- Checkpoints were loaded locally with timm 1.0.31 / torch 2.15.0 (training: timm 1.0.30 / torch 2.11.0).
- References come from earlier sessions (A2: Phase 4; C0 seeds 0-2: Phase 2, seeds 3-9: Phase-3 extension), the new runs from the Phase-4c sessions.
- Calibration and fitting analyses are secondary and descriptive; the 95 % intervals are not adjusted for multiple comparisons and no decision rests on them.

Checkpoint environment: timm_local = 1.0.31, torch_local = 2.15.0, loaded = 60.

### Not covered by the report verifier

- Literal constants are checked by phrase and against the configurations, not re-derived from external sources.
- Qualitative statements about the original papers are covered only through the literature claims file and its `verified` status; the verifier does not re-read the papers.
- The DOCX was not opened in Microsoft Word; the layout was inspected on the rendered PDF pages.

## 7  Logs used

- `results/phase4_do/verification/verification_60_runs.json` (scripts/verify_phase4do_results.py)
- `results/phase4_do/verification/report_verification_phase4do.json` (scripts/verify_phase4do_report.py)
- `paper_assets/phase4do_report_claims.json` (scripts/build_phase4do_report.cjs)
- `results/kaggle_backup_phase4do/MANIFEST_PHASE4DO.json` (scripts/build_phase4do_backup_manifest.py)
