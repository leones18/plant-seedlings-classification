# Paper assets – Phase 1 and Phase 2 (validation results)

Publication-ready tables and figures for the four-architecture comparison (E1 Simple CNN, E2 ResNet18,
E3 EfficientNet-B0, E4 ConvNeXt-Tiny). All values are **validation** results on the pinned split v2d; there are no
test-set results. Captions and the data source of every item: [`captions.md`](captions.md).

| Item | Files |
|---|---|
| Tables 1–8 | `tables/*.csv` (Table 2 also as Markdown) |
| Figures 1–8 | `figures/fig*.svg`, `.pdf` (vector), `.png` (300 dpi), `*_data.csv` (plotted values) |
| Cross-check | `crosscheck_report.md` – 294/294 PASS against the original Kaggle outputs |

Regenerate (reads only `results/kaggle_backup/`, never trains):

```bash
.venv/bin/python -I scripts/build_paper_assets.py
```

Provenance: the backup and its SHA-256 manifest are in `results/kaggle_backup/` (`MANIFEST_SUMMARY.md`).

## Phase 3 – class balancing (added 29 November 2026)

| Item | Files |
|---|---|
| Tables 9–18 | `tables/table9_p3_*` … `table18_p3_*.csv` |
| Figures 9–15 | `figures/fig9_p3_*` … `fig15_p3_*` (`.svg`, `.pdf`, `.png`, `_data.csv`) |
| Captions | [`captions_phase3.md`](captions_phase3.md) |
| Cross-check of the results | `crosscheck_report_phase3.md`, `crosscheck_phase3.json` |
| Check of the report text | `report_verification_phase3.md`, `phase3_report_claims.json` |

Regenerate (reads only `results/kaggle_backup/` and the repository split files, never trains):

```bash
.venv/bin/python -I scripts/verify_phase3_results.py
```

```bash
.venv/bin/python -I scripts/build_phase3_assets.py
```
