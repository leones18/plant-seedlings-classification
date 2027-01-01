# Scripts

Command-line entry points. Every Python script imports `plant_seedlings` (see `_bootstrap.py`, which makes `src/` importable when the
package is not installed, e.g. on Kaggle). Run them from the repository root. Scripts marked **private data** need the raw outputs of
the Kaggle sessions (checkpoints, logits, histories), which are not published; they document how the published numbers were computed.

## Data, splits and duplicate analysis (Phase 1)

`make_splits.py`, `make_group_split.py`, `pin_split.py`, `check_pinned_split.py`, `check_duplicates.py`, `check_leakage.py`,
`review_duplicates.py`, `apply_review.py`, `build_swap_exclusions.py`, `build_strict_val_subset.py`, `render_review_originals.py`,
`build_review_page.py`, `phase1_verification.py`, `make_synthetic_data.py` (synthetic test data, not plants).

## Environment, training and evaluation

`check_environment.py`, `train.py` (one configuration), `evaluate_subset.py` (strict validation subset), `probe_model.py`
(GPU memory/speed probe), `package_for_kaggle.py` (bundle the code for a private Kaggle dataset), `aggregate_runs.py`, `verify_phase2.py`.

## Phase runners, gates and analyses

| Phase | Pre-flight | Runner | Analysis | Notebook generator |
|---|---|---|---|---|
| 3 | `phase3_preflight.py`, `phase3_smoke_train.py`, `phase3_reload_check.py` | – (notebooks call `train.py`) | `phase3_report.py` | `build_phase3_notebook.py` |
| 3 extension | – | `phase3_ext.py` | `phase3_ext_analysis.py` | `build_phase3_ext_notebook.py` |
| 4a MixUp/CutMix | `phase4_preflight.py` | `phase4_run.py` | `phase4_analysis.py` | `build_phase4_notebook.py` |
| 4b Label Smoothing | `phase4ls_preflight.py` | `phase4ls_run.py` | `phase4ls_analysis.py` | `build_phase4ls_notebook.py` |
| 4c Classifier Dropout | `phase4do_preflight.py`, `check_phase4do_reference_logits.py` | `phase4do_run.py` | `phase4do_analysis.py` | `build_phase4do_notebook.py` |
| 4d Weight Decay | `phase4wd_preflight.py`, `check_phase4wd_reference_logits.py` | `phase4wd_run.py` | `phase4wd_analysis.py` | `build_phase4wd_notebook.py` |

## Verification and publication assets (private data)

- `verify_phase3_results.py`, `verify_phase3_ext_results.py`, `verify_phase4_results.py`, `verify_phase4ls_results.py`,
  `verify_phase4do_results.py`, `verify_phase4wd_results.py`: independent re-computation of every run of a phase from the backed-up Kaggle artifacts.
- `verify_phase*_report.py`: check every number of the unpublished DOCX/PDF reports against the original run files;
  `check_phase4wd_report_corruptions.py` tests that the Phase 4d report verifier notices planted errors.
- `build_paper_assets.py`, `build_phase3_assets.py`, `build_phase3_ext_assets.py`, `build_phase4_assets.py`, `build_phase4ls_assets.py`,
  `build_phase4do_assets.py`, `build_phase4wd_assets.py`: tables and figures in [`../paper_assets`](../paper_assets).
- `build_phase*_backup_manifest.py`, `build_backup_manifest.py`, `fetch_phase3_remote_lists.py`, `backup_*.sh`: backup and SHA-256 manifests of
  the Kaggle notebook outputs.
- `build_phase3_paper_summary.py`, `build_phase4*_verification_report.py`, `make_phase4ls_literature_file.py`,
  `make_phase4do_literature_file.py`, `make_phase4wd_literature_file.py`: Markdown documents in [`../docs`](../docs).
- `build_*_report.cjs`, `build_*_pdf.cjs` (Node.js, `docx` package): builders of the unpublished DOCX/PDF reports. Published only because
  their text is checked by tests and by the report verifiers.

The Phase 4b–4d asset builders (`build_phase4ls_assets.py`, `build_phase4do_assets.py`, `build_phase4wd_assets.py`) use Python 3.12 syntax.
The Kaggle user name of the original sessions appears in the backup scripts and the notebook generators.
