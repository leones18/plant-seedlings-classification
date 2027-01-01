# Phase 4d – report verification: PASS

49/49 checks PASS (`scripts/verify_phase4wd_report.py`).

| File | SHA-256 |
|---|---|
| `Phase_4_Weight_Decay_Results.docx` | `7f5d53ae94f33ed2e2d7cefc015a845e24389c908b632b2d6cdacb9e717694be` |
| `Phase_4_Weight_Decay_Results.pdf` | `fe74f1867ea51acabe50116f441f212919e03205a6b22ec2a46456dece62acdc` |
| `paper_ready_results_phase4_weight_decay.md` | `5919bb29206d7e8a7df948cb39e643924cb2d624be8faff1ea4b784ee242d166` |

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | data values | 1066 data values recomputed from the original files equal the inserted text (DOCX and paper summary) |  |
| PASS | data values | confusion matrices (table 108) equal a count from the saved predictions, 6 x 9,500 predictions |  |
| PASS | data values | the 1363 text runs of the DOCX are exactly the recorded runs, in order |  |
| PASS | data values | paper summary file = recorded text |  |
| PASS | data values | all 1066 placed values stand at their recorded positions; every verified value appears |  |
| PASS | literal numbers | DOCX: no digit outside data values and listed identifiers / constants |  |
| PASS | literal numbers | paper summary: no digit outside data values and listed identifiers / constants |  |
| PASS | wording rules | generated wording 'fail' equals the independently re-derived value for 4 entries |  |
| PASS | wording rules | generated wording 'qual' equals the independently re-derived value for 4 entries |  |
| PASS | wording rules | generated wording 'dir' equals the independently re-derived value for 4 entries |  |
| PASS | wording rules | generated wording 'conf' equals the independently re-derived value for 6 entries |  |
| PASS | wording rules | generated wording 'selected' equals the independently re-derived value for 2 entries |  |
| PASS | wording rules | generated wording 'fit' equals the independently re-derived value for 4 entries |  |
| PASS | wording rules | decisions in the run verification file agree with the independent rule |  |
| PASS | wording rules | decision sentence for EfficientNet-B0 stands in the DOCX |  |
| PASS | wording rules | decision sentence for ConvNeXt-Tiny stands in the DOCX |  |
| PASS | wording rules | W1: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | W2: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | W3: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | W4: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | W1: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | W2: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | W3: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | W4: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | no selected arm contradicts the mean-gain threshold (selected => gain >= 0.25 points) |  |
| PASS | literature | literature claims file exists |  |
| PASS | literature | schema: every entry has id, claim, source, location, status (verified | unverified) |  |
| PASS | literature | ids are unique |  |
| PASS | literature | all 18 cited claim ids exist in the claims file |  |
| PASS | literature | every cited claim is marked verified (with real results no unverified claim may carry a statement) |  |
| PASS | literature | every verified claim names its location in the original paper |  |
| PASS | literature | unverified claims are marked in the text, verified ones are not |  |
| PASS | literature | reference list contains the eleven arXiv references, Krogh and Hertz (1991) and the three source-code references |  |
| PASS | literature | the missing direct evidence is stated (no source tests AdamW weight decay for fine-tuning pretrained CNNs on a small data set) |  |
| PASS | literature | the deviation from the official ConvNeXt code and timm (decay on all parameters) is stated as a limitation |  |
| PASS | files | 13 Phase-4d figures (64-76), each as SVG, PDF, PNG and CSV data |  |
| PASS | files | PNG resolution 300 dpi |  |
| PASS | files | SVG well-formed, PDF header, data CSV readable |  |
| PASS | files | 23 Phase-4d tables (86-108), readable and non-empty |  |
| PASS | files | every table and figure has a caption naming its file |  |
| PASS | files | DOCX: zip integrity |  |
| PASS | files | DOCX: 20 XML parts well-formed |  |
| PASS | files | DOCX: the 13 embedded images are byte-identical to the 13 Phase-4d PNGs |  |
| PASS | files | DOCX: 24 tables, every row has the column count of its header |  |
| PASS | files | DOCX: opens in an independent reader (macOS textutil) |  |
| PASS | files | PDF: readable, 12-45 pages, no empty page |  |
| PASS | files | PDF: every one of the 1033 DOCX text runs containing a number is present in the PDF text (10 matched word by word because the extraction reorders its lines) |  |
| PASS | earlier artifacts | all 5819 files recorded before the Phase-4d runs are unchanged |  |
| PASS | earlier artifacts | all 4937 files of the Phase-4c snapshot (with its addendum) are unchanged |  |
