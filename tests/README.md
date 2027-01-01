# Tests

`pytest -q` from the repository root (CPU, synthetic data, no Kaggle data; about 10 minutes). Fixtures and the guard that fails the
session if a test modifies `configs/` or `splits/` are in `conftest.py`. Tests that need private Kaggle backups, dry-run trees or the
dataset skip themselves with a reason (`pytest -rs` lists them).

## By module

| Area | Files |
|---|---|
| Configuration, data, splits | `test_config.py`, `test_dataset.py`, `test_discovery.py`, `test_transforms.py`, `test_splits.py`, `test_group_split.py`, `test_pin_split.py`, `test_production_config.py` |
| Duplicates and leakage | `test_duplicates.py`, `test_duplicate_review.py`, `test_leakage.py`, `test_review_export.py` |
| Models, training, metrics | `test_models.py`, `test_training.py`, `test_e2e_smoke.py`, `test_calibration.py`, `test_mixing.py`, `test_label_smoothing.py`, `test_dropout.py`, `test_weight_decay.py` |
| Verification and reload checks | `test_verification.py`, `test_reload_check.py` |

## By experimental phase

| Phase | Files |
|---|---|
| 1 | `test_verification.py`, `test_duplicates.py`, `test_duplicate_review.py`, `test_group_split.py`, `test_pin_split.py`, `test_review_export.py` |
| 2 | `test_phase2.py`, `test_production_config.py` |
| 3 and extension | `test_phase3.py`, `test_reload_check.py`, `test_phase3_extension.py`, `test_phase3_ext_notebooks.py` |
| 4a MixUp/CutMix | `test_mixing.py`, `test_phase4.py`, `test_phase4_notebooks.py` |
| 4b Label Smoothing | `test_label_smoothing.py`, `test_calibration.py`, `test_phase4ls.py`, `test_phase4ls_analysis.py`, `test_phase4ls_notebooks.py` |
| 4c Classifier Dropout | `test_dropout.py`, `test_phase4do.py`, `test_phase4do_analysis.py`, `test_phase4do_notebooks.py` |
| 4d Weight Decay | `test_weight_decay.py`, `test_phase4wd.py`, `test_phase4wd_analysis.py`, `test_phase4wd_notebooks.py`, `test_phase4wd_report.py` |

The `*_notebooks.py` tests check that the generated Kaggle notebooks embed exactly the repository code (byte-for-byte, except for
files whose earlier version is archived under `results/*/preparation/code_before_*`) and the launch metadata of the executed sessions.
Changing a file under `src/` or `scripts/` that a notebook embeds therefore makes them fail until the notebooks are regenerated.
