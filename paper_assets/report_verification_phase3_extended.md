# Phase 3 extension – report verification: PASS

57/57 checks PASS (`scripts/verify_phase3_ext_report.py`).

| File | SHA-256 |
|---|---|
| `docs/Phase_3_Extended_10_Seed_Results.docx` | `d1f922285b1889b7c0fc6a20b5c901ade2fae3bcc8e3ce525c4245aebfecaf63` |
| `docs/Phase_3_Extended_10_Seed_Results.pdf` | `248847ebba6f63a2336f3a147e3b097fa2ced0af26bee575ac33fae23f927d31` |
| `docs/paper_ready_results_phase3_extended.md` | `f72df28ecae126f61b45c9368b01ab08e85a66aff8fb03e06ea4657774fb1871` |

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | data values | 1471 data values recomputed from the original files equal the inserted text (DOCX and paper summary) |  |
| PASS | data values | the 1973 text runs of the DOCX are exactly the recorded runs, in order |  |
| PASS | data values | paper summary file = recorded text |  |
| PASS | data values | all 1471 placed values stand at their recorded positions; every verified value appears |  |
| PASS | literal numbers | DOCX: no digit outside data values and listed identifiers / constants |  |
| PASS | literal numbers | paper summary: no digit outside data values and listed identifiers / constants |  |
| PASS | constants | training settings of the protocol table = all 60 run configurations |  |
| PASS | constants | library versions and T4 = environment.json of all 60 runs |  |
| PASS | constants | criteria table = both rule files |  |
| PASS | constants | 950 validation, 896 strict, 12 classes, 53 / 131 grass images |  |
| PASS | statements | B1 does not qualify (original_0-2) |  |
| PASS | statements | B2 does not qualify (original_0-2) |  |
| PASS | statements | B3 does not qualify (original_0-2) |  |
| PASS | statements | B4 does not qualify (original_0-2) |  |
| PASS | statements | B1 does not qualify (all_0-9) |  |
| PASS | statements | B2 does not qualify (all_0-9) |  |
| PASS | statements | B3 does not qualify (all_0-9) |  |
| PASS | statements | B4 does not qualify (all_0-9) |  |
| PASS | statements | C0 highest ten-seed mean on all six overall metrics |  |
| PASS | statements | C0 smallest SD of macro-F1; B0 largest |  |
| PASS | statements | lowest macro-F1 of all 60 runs is B0 seed 9 | ('B0', 9) |
| PASS | statements | C0 balanced variants lower on average for every overall metric |  |
| PASS | statements | B1, B2 mean macro-F1 differences positive, intervals include zero, 5 of 10 seeds each |  |
| PASS | statements | without seed 9 the B1 and B2 mean differences are negative; seed 9 is the most influential seed |  |
| PASS | statements | B3, B4 leave-one-out ranges below zero |  |
| PASS | statements | ten-seed SD of macro-F1 larger than three-seed SD for all arms except B2 | ['B0', 'B1', 'C0', 'B3', 'B4'] |
| PASS | statements | B3 accuracy and macro-F1 intervals below zero; B3 lower in 9 of 10 |  |
| PASS | statements | B4 macro-F1 interval includes zero |  |
| PASS | statements | B1, B2: all overall-metric intervals include zero |  |
| PASS | statements | B1 BG->LSB: interval below zero, never higher; LSB->BG mean higher with interval including zero |  |
| PASS | statements | the only EfficientNet interval excluding zero is B1 BG->LSB | [('B1', 'bg_as_lsb')] |
| PASS | statements | three-seed: only B1 has a positive macro-F1 gain |  |
| PASS | statements | B1 minority recall higher in all three original seeds |  |
| PASS | statements | B2 changed sign; B3 negative in both seed sets; B4 more negative with ten seeds |  |
| PASS | statements | intervals narrower with ten seeds for most comparisons | 20/20 |
| PASS | statements | early-stopped B0 seed 9: fewer epochs than every other B0 run |  |
| PASS | statements | every minority class except Black-grass: mean recall at least 95 % | 0.9603448275862068 |
| PASS | statements | all minority-recall difference intervals include zero |  |
| PASS | statements | the grass confusion is the largest group of errors in every configuration |  |
| PASS | statements | ConvNeXt: both balanced arms have lower mean Black-grass F1 than C0 |  |
| PASS | statements | images wrong in all 60 runs = images wrong in all 18 original runs |  |
| PASS | statements | persistent errors with high probability (all-60 images: at least two above 0.9) |  |
| PASS | statements | no label differed in any re-evaluation gate |  |
| PASS | statements | no failed, repeated or resumed run: 21 + 21 new runs, each once |  |
| PASS | files | 13 extension figures, each as SVG, PDF, PNG and CSV data |  |
| PASS | files | PNG resolution 300 dpi |  |
| PASS | files | SVG well-formed, PDF header, data CSV readable |  |
| PASS | files | 14 extension tables (19-32), readable and non-empty |  |
| PASS | files | every table and figure has a caption naming its file |  |
| PASS | files | DOCX: zip integrity |  |
| PASS | files | DOCX: 20 XML parts well-formed |  |
| PASS | files | DOCX: the 13 embedded images are byte-identical to the 13 extension PNGs |  |
| PASS | files | DOCX: 24 tables, every row has the column count of its header |  |
| PASS | files | DOCX: opens in an independent reader (macOS textutil) |  |
| PASS | files | PDF: readable, 20-30 pages, no empty page |  |
| PASS | files | PDF: every one of the 1680 DOCX text runs containing a number is present in the PDF text (0 matched word by word because the extraction reorders its lines) |  |
| PASS | earlier artifacts | all 2259 files recorded before the extension work are unchanged |  |

## Not covered

- Literal constants are checked by phrase and against configurations, not re-derived from external sources.
- Qualitative statements are checked where they can be computed; explanations marked as possible are not testable here.
- The DOCX was not opened in Microsoft Word; layout was inspected in the PDF rendering.
