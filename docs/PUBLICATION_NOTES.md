# Publication notes (release checks)

This file documents how the public repository was derived from the private research workspace and which checks were run before
publication. It is part of the release and is updated for every later release.

## What was published

A clean copy of the publishable subset of the workspace, produced by [`tools/export_from_workspace.py`](../tools/export_from_workspace.py)
(read-only on the workspace; it only copies). `docs/export_file_list.txt` lists every file taken from the workspace.

| Included | Source in the workspace |
|---|---|
| Source code, tests, scripts (incl. report builders and verifiers), configurations, pinned split, Kaggle notebooks | `src/`, `tests/`, `scripts/`, `configs/`, `splits/`, `notebooks/` |
| Compact results per phase (analysis CSV/JSON/Markdown, verification summaries, preparation evidence, launch metadata, pre-change code archives that tests compare against) | `results/phase1_run2`, `results/phase1_run3` (analysis, candidates), `results/phase3_*`, `results/phase4*` |
| Tables, figures, captions | `paper_assets/` (without the report-claim JSON files of the unpublished DOCX/PDF reports) |
| Markdown plans, paper-ready summaries, verification reports, literature claim checks | `docs/*.md`, `docs/literature_claims_phase4b/c.json` |

| Excluded (stays private) | Reason |
|---|---|
| Kaggle images and test data | dataset license and competition rules |
| Model checkpoints, logits, per-run histories and predictions (`kaggle_backup*`, about 12 GB) | size; reproducible from the notebooks |
| Raw Phase 1 outputs, review image crops and HTML, ZIP archives | size, contain image crops of the dataset |
| `launch` copies downloaded back from Kaggle (`as_on_kaggle_*`), overnight monitoring logs, PDF page renders | redundant or operational |
| DOCX/PDF reports | unpublished reports, not needed for reproducibility; their Markdown counterparts are included |
| SHA-256 snapshots of the private workspace (`files_before_the_runs_sha256.json` and addenda), except the Phase 4b list that one test reads | historical snapshots; not needed to use the code |
| Virtual environment, caches, `.claude/` session files, memory, `.DS_Store` | local tooling |

## Changes made to the copied files

Only two small kinds of change were made, nothing in a result:

1. In six verification files the absolute path of the private workspace was replaced by `<workspace>` (listed in
   `docs/export_path_normalised.txt`). No number, status or hash of a run was changed.
2. `scripts/backup_kaggle_notebooks.sh`: the final `echo` message no longer refers to the assistant that was used in the workspace.
The status-message edit is the `PATCHES` list of `tools/export_from_workspace.py`, so a later export reproduces them. All other files are byte-identical to
the workspace (verified by SHA-256 comparison of all exported files).

## Checks before publication

- **Secret and personal-data scan** of every file (credential patterns, API key words, e-mail addresses, absolute paths, user names, tool
  references) and of the Base64 code blobs embedded in the notebooks (decoded and scanned): no credentials, tokens or private keys; no e-mail
  address; the notebooks contain no outputs, no attachments and no execution metadata. The `*_notebooks.py` tests only assert that no token
  or password appears in the Kaggle metadata. The Kaggle user name that owned the original sessions appears in scripts, tests and
  verification logs because it identifies the public notebooks; `notebooks/phase1/kernel-metadata.json` contains a placeholder.
- **No large files:** the largest file is below 2 MB; no checkpoints, archives or pickles.
- **Published results match the verified originals:** every exported file was compared with the workspace by SHA-256, and the numbers of the
  README tables were compared programmatically with `results/*/analysis/*.csv` and `summary.md`.
- **Tests** were run on the final release tree (Python 3.12, torch 2.15, timm 1.0.31, CPU, no backup directory and no Kaggle data available):
  **631 passed, 7 skipped, 0 failed** in 10 min 18 s. The 7 skipped tests need private artifacts (local Kaggle backups, dry-run trees, the
  private dataset copy) and skip themselves when those are absent. Before the final run, tests that depended on private launch folders,
  pre-change code archives and report scripts failed in the first clean-tree run; the release now includes those small files instead of
  weakening any test. The package builds as a wheel (`pip wheel --no-deps .`).
- **Licenses:** MIT for code; CC BY-SA 4.0 for dataset-derived files (`DATA_LICENSE.md`).

## What is needed for a full reproduction

- A Kaggle account, acceptance of the competition rules, the competition data (`plant-seedlings-classification`).
- A private Kaggle dataset `plant-seedlings-code` built with `scripts/package_for_kaggle.py`, and, for Phases 3 and later, the output of the
  Phase 2 notebook (read by the baseline and re-evaluation gates).
- An NVIDIA T4 GPU session (the reported runs); other GPUs give statistically comparable but not identical results.
- The analysis and verification scripts of each phase (`scripts/phase*_analysis.py`, `scripts/verify_*_results.py`, …) read the raw outputs of the
  Kaggle sessions (checkpoints, logits, per-epoch histories). These are not published; the scripts document how the published numbers
  were computed.

## Publishing later phases to the same repository

1. In the private workspace, finish the phase (runs, backup, verification, analysis, assets, report) as before.
2. Run `python tools/export_from_workspace.py --workspace <private project> --target <clone of this repository>` (extend `RESULT_PHASES` with the new
   `results/<phase>` folder and add its `docs` and `paper_assets` files if they follow other patterns).
3. Inspect `git status` and `git diff --stat`; rerun the secret scan, the SHA-256 comparison and the tests.
4. Update the README (status table, results table, key findings) and this file, then commit with `git commit -s` and push.
