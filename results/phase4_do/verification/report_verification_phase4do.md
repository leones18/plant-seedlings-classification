# Phase 4c – report verification: PASS

48/48 checks PASS (`scripts/verify_phase4do_report.py`).

| File | SHA-256 |
|---|---|
| `Phase_4_Dropout_Results.docx` | `ffbd0d66b58f748843af41529947b1aecff1a0b13bb8e46f677c3cc214215a7c` |
| `Phase_4_Dropout_Results.pdf` | `f95d38b735af6959b8e0617466bcd0b0e0c3a271500ae7ea3156c62a19504abb` |
| `paper_ready_results_phase4_dropout.md` | `b19264c918699f02292c5c2e7fd0bcdce7cc7b181eff6119514717f99c3a32df` |

| Status | Group | Check | Detail |
|---|---|---|---|
| PASS | data values | 929 data values recomputed from the original files equal the inserted text (DOCX and paper summary) |  |
| PASS | data values | the 1260 text runs of the DOCX are exactly the recorded runs, in order |  |
| PASS | data values | paper summary file = recorded text |  |
| PASS | data values | all 929 placed values stand at their recorded positions; every verified value appears |  |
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
| PASS | wording rules | D1: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | D2: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | D3: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | D4: qualification and failed-criteria sentence stand in the DOCX |  |
| PASS | wording rules | D1: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | D2: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | D3: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | D4: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary |  |
| PASS | wording rules | no selected arm contradicts the mean-gain threshold (selected => gain >= 0.25 points) |  |
| PASS | literature | literature claims file exists |  |
| PASS | literature | schema: every entry has id, claim, source, location, status (verified | unverified) |  |
| PASS | literature | ids are unique |  |
| PASS | literature | all 18 cited claim ids exist in the claims file |  |
| PASS | literature | every cited claim is marked verified (with real results no unverified claim may carry a statement) |  |
| PASS | literature | every verified claim names its location in the original paper |  |
| PASS | literature | unverified claims are marked in the text, verified ones are not |  |
| PASS | literature | reference list contains Srivastava et al. (JMLR 2014), timm, torchvision and the six arXiv references of the directive |  |
| PASS | literature | Srivastava's retention probability is translated (drop probability p = one minus the retention probability) |  |
| PASS | literature | the ConvNeXt paper is not said to use 'no head dropout' (only that its recipe lists no dropout) |  |
| PASS | files | 11 Phase-4c figures (53-63), each as SVG, PDF, PNG and CSV data |  |
| PASS | files | PNG resolution 300 dpi |  |
| PASS | files | SVG well-formed, PDF header, data CSV readable |  |
| PASS | files | 20 Phase-4c tables (66-85), readable and non-empty |  |
| PASS | files | every table and figure has a caption naming its file |  |
| PASS | files | DOCX: zip integrity |  |
| PASS | files | DOCX: 21 XML parts well-formed |  |
| PASS | files | DOCX: the 11 embedded images are byte-identical to the 11 Phase-4c PNGs |  |
| PASS | files | DOCX: 22 tables, every row has the column count of its header |  |
| PASS | files | DOCX: opens in an independent reader (macOS textutil) |  |
| PASS | files | PDF: readable, 12-45 pages, no empty page |  |
| PASS | files | PDF: every one of the 935 DOCX text runs containing a number is present in the PDF text (14 matched word by word because the extraction reorders its lines) |  |
| PASS | earlier artifacts | all 4937 files recorded before the Phase-4c runs are unchanged |  |
| PASS | earlier artifacts | all 3863 Phase-4b artifacts of its snapshot (results, docs, assets, notebooks; with its addendum) are unchanged |  |
