# Phase 4b – report verification: PASS

42/42 checks PASS (`scripts/verify_phase4ls_report.py`).

| File | SHA-256 |
|---|---|
| `Phase_4_Label_Smoothing_Results.docx` | `ad3562402e497a26a1b2db23bc8d245f8488b2fb6972208ca115963737ac6f3d` |
| `Phase_4_Label_Smoothing_Results.pdf` | `502ea5228a45153712a83bb49a1d14245c71c4278dc6c86a687cf60e3b44750e` |
| `paper_ready_results_phase4_label_smoothing.md` | `3e9f465b31061513765e6c50e4aa0354f35158f456f387786ada69deda2f060a` |

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | data values | 786 data values recomputed from the original files equal the inserted text (DOCX and paper summary) |  |
| PASS | data values | the 1078 text runs of the DOCX are exactly the recorded runs, in order |  |
| PASS | data values | paper summary file = recorded text |  |
| PASS | data values | all 786 placed values stand at their recorded positions; every verified value appears |  |
| PASS | literal numbers | DOCX: no digit outside data values and listed identifiers / constants |  |
| PASS | literal numbers | paper summary: no digit outside data values and listed identifiers / constants |  |
| PASS | wording rules | generated wording 'fail' equals the independently re-derived value for 4 entries |  |
| PASS | wording rules | generated wording 'qual' equals the independently re-derived value for 4 entries |  |
| PASS | wording rules | generated wording 'dir' equals the independently re-derived value for 4 entries |  |
| PASS | wording rules | generated wording 'conf' equals the independently re-derived value for 6 entries |  |
| PASS | wording rules | generated wording 'selected' equals the independently re-derived value for 2 entries |  |
| PASS | wording rules | decisions in the run verification file agree with the independent rule |  |
| PASS | wording rules | decision sentence for EfficientNet-B0 stands in the DOCX |  |
| PASS | wording rules | decision sentence for ConvNeXt-Tiny stands in the DOCX |  |
| PASS | wording rules | L1: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | L2: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | L3: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | L4: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | L1: the report says 'excessive target smoothing' exactly when underconfident and the ECE is higher than A2's |  |
| PASS | wording rules | L2: the report says 'excessive target smoothing' exactly when underconfident and the ECE is higher than A2's |  |
| PASS | wording rules | no selected arm contradicts the mean-gain threshold (selected => gain >= 0.25 points) |  |
| PASS | literature | literature claims file exists |  |
| PASS | literature | schema: every entry has id, claim, source, location, status (verified | unverified) |  |
| PASS | literature | ids are unique |  |
| PASS | literature | all 13 cited claim ids exist in the claims file |  |
| PASS | literature | every cited claim is marked verified (with real results no unverified claim may carry a statement) |  |
| PASS | literature | every verified claim names its location in the original paper |  |
| PASS | literature | unverified claims are marked in the text, verified ones are not |  |
| PASS | literature | reference list contains the eight directive references (arXiv ids) |  |
| PASS | files | 10 Phase-4b figures (43-52), each as SVG, PDF, PNG and CSV data |  |
| PASS | files | PNG resolution 300 dpi |  |
| PASS | files | SVG well-formed, PDF header, data CSV readable |  |
| PASS | files | 17 Phase-4b tables (49-65), readable and non-empty |  |
| PASS | files | every table and figure has a caption naming its file |  |
| PASS | files | DOCX: zip integrity |  |
| PASS | files | DOCX: 21 XML parts well-formed |  |
| PASS | files | DOCX: the 10 embedded images are byte-identical to the 10 Phase-4b PNGs |  |
| PASS | files | DOCX: 19 tables, every row has the column count of its header |  |
| PASS | files | DOCX: opens in an independent reader (macOS textutil) |  |
| PASS | files | PDF: readable, 12-45 pages, no empty page |  |
| PASS | files | PDF: every one of the 819 DOCX text runs containing a number is present in the PDF text (6 matched word by word because the extraction reorders its lines) |  |
| PASS | earlier artifacts | all 4051 files recorded before the Phase-4b runs are unchanged |  |
