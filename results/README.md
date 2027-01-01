# Results

Compact, verified results. Checkpoints, logits, per-epoch histories and predictions of the individual runs stay in private backups of
the Kaggle sessions (about 15 GB); the analysis files below were computed from them and each 60-run phase was verified independently.

| Folder | Phase |
|---|---|
| `phase1_run2/`, `phase1_run3/` | Dataset audit: duplicate candidates and analysis tables (derived from the dataset annotations, CC BY-SA 4.0) |
| `phase3_kaggle/` | Phase 3 (three seeds): run tables and log excerpts of the Kaggle sessions |
| `phase3_extension/` | Phase 3 extension (ten seeds) |
| `phase4/` | Phase 4a, MixUp and CutMix |
| `phase4_ls/` | Phase 4b, Label Smoothing |
| `phase4_do/` | Phase 4c, Classifier Dropout |
| `phase4_wd/` | Phase 4d, Weight Decay |

Phase 2 (architecture comparison) has no folder of its own here; its tables and figures are in [`../paper_assets`](../paper_assets) and
[`../docs/paper_ready_results.md`](../docs/paper_ready_results.md).

Inside a phase folder:

| Subfolder | Content |
|---|---|
| `analysis/` | The pre-defined analysis: `descriptive.csv`, `paired_differences.csv`, `intervals*.csv`, `decisions.json`, calibration and fitting tables (4b to 4d), weight-norm treatment check (4d), `per_class.csv`, `summary.md` (human-readable) |
| `verification/` | Independent re-computation of every run (`verification_60_runs.*`) and of the report numbers (`report_verification_*`) |
| `preparation/` | Evidence from before the runs: smoke runs, rehearsals, mutation tests, baseline compatibility, runtime estimates, and the code archived before a deliberate code change (`code_before_*`, used by tests) |
| `launch/` | Kaggle launch metadata (`kernel-metadata.json`) and the launch notes of the notebooks |

Percentages in the CSV files are fractions (0.9838 = 98.38 %). All results are validation results on split v2d; the Kaggle test set has no
public labels and is not used.
