# Phase 4 – report verification: PASS

61/61 checks PASS (`scripts/verify_phase4_report.py`).

| File | SHA-256 |
|---|---|
| `docs/Phase_4_MixUp_CutMix_Results.docx` | `13d527c0dec64707c3a871301a437b32892b382fb9525d0bca30d6b8af26f8f7` |
| `docs/Phase_4_MixUp_CutMix_Results.pdf` | `77cde236804b194537b981f1aea0ffa92673f603a9a827e3d1da878086091e62` |
| `docs/paper_ready_results_phase4_mixing.md` | `a15cdae068a0db71bc498d9dd0d80531bcf07e652fa8ae14121a1e0bbfc8d480` |

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | data values | 1368 data values recomputed from the original files equal the inserted text (DOCX and paper summary) |  |
| PASS | data values | the 1675 text runs of the DOCX are exactly the recorded runs, in order |  |
| PASS | data values | paper summary file = recorded text |  |
| PASS | data values | all 1368 placed values stand at their recorded positions; every verified value appears |  |
| PASS | literal numbers | DOCX: no digit outside data values and listed identifiers / constants |  |
| PASS | literal numbers | paper summary: no digit outside data values and listed identifiers / constants |  |
| PASS | constants | training settings of the protocol table = all 60 run configurations |  |
| PASS | constants | mixing parameters (MixUp alpha 0.2 p 1.0; CutMix alpha 1.0 p 0.5) = the 40 run configurations; baselines unmixed |  |
| PASS | constants | mixing.json of all 40 runs names the method and parameters; seed offset 200017 in the code |  |
| PASS | constants | library versions and T4 = environment.json of the 40 method runs |  |
| PASS | constants | criteria table = rule file (0.0025, 7 of 10, 0.005, 0) |  |
| PASS | constants | rule file SHA-256 starts with 84a99381 and ends with …fe |  |
| PASS | constants | 950 validation, 896 strict, 12 classes, 7 minority classes |  |
| PASS | constants | every run has 119 batches per epoch in its mixing record; 30 epochs max |  |
| PASS | constants | no failed or repeated run in either Phase 4 log (20 runs each, one completion) |  |
| PASS | constants | re-evaluation of the three baseline checkpoints: no label differed (both notebooks) |  |
| PASS | constants | 28 pre-flight checks and 13 gate checks passed in both logs |  |
| PASS | constants | the failed first ConvNeXt launch is backed up separately and has no training output |  |
| PASS | constants | pre-flight fix: the tolerance constants LOSS_TOL 1e-5 and AMP_TOL 2e-3 are in scripts/phase4_preflight.py |  |
| PASS | statements | decisions: A1 and A2 qualify, A3 and A4 do not; only the mean-gain criterion fails for A3 and A4 |  |
| PASS | statements | A2 has the larger mean gain than A1 (selected); A1 fragile, A2 not |  |
| PASS | statements | seed 9 is the most influential seed of the macro-F1 mean for all four comparisons |  |
| PASS | statements | B0 seed 9 is the lowest macro-F1 of the ten B0 runs |  |
| PASS | statements | A1 mean without seed 9 below 0.25 points; median difference below the mean |  |
| PASS | statements | macro-F1 mean order: A3, A4, A2 highest, then C0, A1, B0 | ['A3', 'A4', 'A2', 'C0', 'A1', 'B0'] |
| PASS | statements | macro-F1 SD: B0 largest, the three ConvNeXt configurations smallest; A1 and A2 below B0 |  |
| PASS | statements | A2 interval excludes zero for seeds 0-2, 3-9 and 0-9; A1 interval (0-9) includes zero |  |
| PASS | statements | A3 and A4 intervals exclude zero and both mean differences are below 0.25 |  |
| PASS | statements | ConvNeXt accuracy gains correspond to between one and two validation images | [np.float64(1.6000000000000196), np.float64(1.4000000000000319)] |
| PASS | statements | A2 minority recall highest rise; A3 slightly negative, A4 slightly positive; both ConvNeXt intervals include zero |  |
| PASS | statements | A2: Black-grass to Loose Silky-bent and the reverse both lower than B0; reverse reduction larger |  |
| PASS | statements | A3 against C0: Black-grass precision higher, recall lower; Loose Silky-bent labelled Black-grass lower |  |
| PASS | statements | A2 Black-grass F1 interval excludes zero; A3 and A4 Black-grass F1 intervals include zero |  |
| PASS | statements | the Black-grass / Loose Silky-bent pair is the largest error pair in every configuration |  |
| PASS | statements | classes with mean recall below 98 % in some configuration: Black-grass, Cleavers, Loose Silky-bent, Maize, Shepherds Purse | ['Black-grass', 'Cleavers', 'Loose Silky-bent', 'Maize', 'Shepherds Purse'] |
| PASS | statements | the largest per-class F1 change against a baseline is Black-grass | Black-grass |
| PASS | statements | 4 images are wrong in all 60 runs; 31 in exactly one run |  |
| PASS | statements | B0 has the most runs with the best epoch in the last three epochs; A3 and A4 have none |  |
| PASS | statements | fewer runs with best epoch in last three for A1 and A2 than for B0; C0 more than A3 and A4 |  |
| PASS | statements | MixUp's mean best epoch is later than its baseline's, CutMix's earlier |  |
| PASS | statements | epochs to 99 % of the best differ by at most 1.5 epochs between methods and their baseline |  |
| PASS | statements | validation loss at the best epoch lower for CutMix than for its baseline |  |
| PASS | statements | early stopping: A2 4 vs B0 2 (difference of two); A4 = C0 = 7; A3 3; A1 1 |  |
| PASS | statements | for all four methods the early-ended runs gained less than the runs that ran to epoch 30 |  |
| PASS | statements | B0 is the only configuration whose best epoch is often at the budget limit (6 of 10; no other configuration above 3) |  |
| PASS | statements | MixUp mixed every batch; CutMix 48-52 % of batches; MixUp mean min(lambda, 1-lambda) in 0.095-0.11; CutMix replaced fraction in 0.30-0.34 |  |
| PASS | statements | independent run verification: all checks pass | (1530, 1530) |
| PASS | statements | no failed, repeated or resumed run: 40 new runs, each once, one result directory per run |  |
| PASS | files | 14 Phase-4 figures (29-42), each as SVG, PDF, PNG and CSV data |  |
| PASS | files | PNG resolution 300 dpi |  |
| PASS | files | SVG well-formed, PDF header, data CSV readable |  |
| PASS | files | 16 Phase-4 tables (33-48), readable and non-empty |  |
| PASS | files | every table and figure has a caption naming its file |  |
| PASS | files | DOCX: zip integrity |  |
| PASS | files | DOCX: 22 XML parts well-formed |  |
| PASS | files | DOCX: the 14 embedded images are byte-identical to the 14 Phase-4 PNGs |  |
| PASS | files | DOCX: 23 tables, every row has the column count of its header |  |
| PASS | files | DOCX: opens in an independent reader (macOS textutil) |  |
| PASS | files | PDF: readable, 20-35 pages, no empty page |  |
| PASS | files | PDF: every one of the 1390 DOCX text runs containing a number is present in the PDF text (7 matched word by word because the extraction reorders its lines) |  |
| PASS | earlier artifacts | all 3161 files recorded before the runs are unchanged (five of them equal their documented post-fix hashes) |  |

## Not covered

- Literal constants are checked by phrase and against configurations, not re-derived from external sources.
- Qualitative statements are checked where they can be computed; explanations marked as plausible or possible are not testable here.
- Statements about the original papers (parameter ranges) were taken from the extracted paper texts recorded in docs/phase4_plan.md, not re-read here.
- The DOCX was not opened in Microsoft Word; layout was inspected in the PDF rendering.
