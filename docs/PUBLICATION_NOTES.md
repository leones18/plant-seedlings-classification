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
| Markdown plans, paper-ready summaries, verification reports, literature claim checks | `docs/*.md`, `docs/literature_claims_phase4b/c/d.json` |

| Excluded (stays private) | Reason |
|---|---|
| Kaggle images and test data | dataset license and competition rules |
| Model checkpoints, logits, per-run histories and predictions (`kaggle_backup*`, about 15 GB) | size; reproducible from the notebooks |
| Raw Phase 1 outputs, review image crops and HTML, ZIP archives | size, contain image crops of the dataset |
| `launch` copies downloaded back from Kaggle (`as_on_kaggle_*`), overnight monitoring logs, PDF page renders | redundant or operational |
| DOCX/PDF reports | unpublished reports, not needed for reproducibility; their Markdown counterparts are included |
| SHA-256 snapshots of the private workspace (`files_before_the_runs_sha256.json` and addenda), except the Phase 4b list that one test reads | historical snapshots; not needed to use the code |
| Virtual environment, caches, `.claude/` session files, memory, `.DS_Store` | local tooling |

## Changes made to the copied files

Only two small kinds of change were made, nothing in a result:

1. In nine verification files the absolute path of the private workspace was replaced by `<workspace>` (listed in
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
  **631 passed, 7 skipped, 0 failed** in 10 min 18 s (3 min 53 s on an idle machine). The 7 skipped tests need private artifacts (local Kaggle backups, dry-run trees, the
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

## Final quality review (v0.4.3)

- **Fresh clone, fresh environment:** `git clone`, a new virtual environment, `pip install ".[dev]"` (torch 2.16.0, torchvision 0.29.2,
  newest versions at the time) and the complete suite: 631 passed, 7 skipped, 0 failed. `pip wheel` and `python -m build --wheel` succeed.
- **Structure:** the directory layout was kept on purpose. The tests, scripts and notebooks refer to each other by relative path, and the
  layout must stay identical to the research workspace so that `tools/export_from_workspace.py` can publish later phases. Instead, index
  documents were added (`docs/README.md`, `scripts/README.md`, `tests/README.md`, `notebooks/README.md`, `results/README.md`) with the
  phase and arm naming, the tests grouped by module and phase, and which notebook produced which runs. Re-running the exporter into the
  working tree leaves every exported file unchanged and does not touch the authored files.
- **Lint:** `ruff.toml` enforces the rules that find real defects (E9, F63, F7, F82, F811): no findings. Style rules are not enforced; the code of
  the reported experiments is kept byte-identical to the workspace. 29 unused imports or variables and the line lengths are known and
  deliberately left alone. Two scripts (`build_phase4ls_assets.py`, `build_phase4do_assets.py`) use Python 3.12 syntax.
- **Notebooks:** all 27 notebooks are valid nbformat 4 without outputs; all 233 code cells (IPython magics aside) and all 694 Python files in their
  embedded code archives compile.
- **`tools/check_repository.py`** (also run in CI): relative links of the READMEs, notebook format, file sizes (< 5 MB), forbidden file types,
  credential patterns, e-mail addresses and absolute local paths, including inside the embedded archives. It was tested with planted findings.
- **Continuous integration** (`.github/workflows/ci.yml`): lint, repository checks, tests on Python 3.12 (CPU) and a wheel build.
- **Not changed:** no code, configuration, result or figure. The package version in `pyproject.toml` (0.6.0) is the workspace's internal
  version and independent of the release tag.

## Phase 4d update (v0.4.4)

- **Added with the exporter:** the weight-decay study (40 new runs, 234 in total): source, tests, scripts, configurations, the two executed
  notebooks, compact results, tables 86–108, figures 64–76, the plan, the paper-ready summary, the verification report and the source-checked literature claims.
- **Changed files of earlier phases:** three tests, no training, analysis or configuration code. Before the runs: `tests/test_phase4do_notebooks.py`. One test rebuilt the Phase 4c notebooks from the current source
  tree and would have picked up the new module `phase4wd.py`; it now rebuilds them from the recorded Phase 4c files. The old version and the reason are in
  `results/phase4_wd/preparation/`. After the runs: two tests in `test_phase4ls_analysis.py` and `test_phase4do_analysis.py`
  that check the numbering of tables and figures now ignore the files of Phase 4d; the asserted numbers are unchanged.
- **Kaggle sessions:** the first ConvNeXt-Tiny session hung before its first cell and was stopped without any run; the identical notebook was started
  again (`results/phase4_wd/kaggle_sessions.json`). No run was repeated or discarded.
- **Written after the results:** the discussion text in `scripts/build_phase4wd_report.cjs`, the confusion-matrix figure and table and the cost table. The
  selection criteria, the analysis and the run verifier were fixed before the runs.
- **Independent verification:** 2,052 of 2,052 checks of the 60 runs and 49 of 49 checks of the report
  ([`Phase_4_Weight_Decay_Verification_Report.md`](Phase_4_Weight_Decay_Verification_Report.md)).
- **Licensing:** no new kind of dataset-derived file. The per-image tables of Phase 4d match the patterns listed in `DATA_LICENSE.md` (CC BY-SA 4.0). No
  image, checkpoint, log or competition file is included, and no competition submission was made.
- **Competition rules:** the rules page of the Kaggle competition was read on 1 January 2027 (it could not be opened for v0.4.3). It allows pre-trained models and external
  data, forbids hand labelling and forbids *private* sharing of code or data outside teams; it contains no clause about publishing derived results. This
  repository is public, contains no competition images or test data, and no label was made or changed by hand. Users still have to accept the rules before they download the data.
- **Release checks:** 762 tests passed, 10 skipped (they need private artifacts), 0 failed on a clean copy of the release tree (Python 3.12, CPU); lint, the repository
  checks (links, notebooks, file sizes, credential, e-mail and path scan) and the wheel build pass. All 1,058 exported files are byte-identical to the
  workspace except the nine files with a normalised path and the one patched script. The Phase 4d numbers in the README were compared with the published analysis files.

## Publishing later phases to the same repository

1. In the private workspace, finish the phase (runs, backup, verification, analysis, assets, report) as before.
2. Run `python tools/export_from_workspace.py --workspace <private project> --target <clone of this repository>` (extend `RESULT_PHASES` with the new
   `results/<phase>` folder and add its `docs` and `paper_assets` files if they follow other patterns).
3. Inspect `git status` and `git diff --stat`; run `python tools/check_repository.py`, the SHA-256 comparison and the tests. The exporter only
   copies and patches exported files, so the README files, `LICENSE`, `ruff.toml`, `.github/` and the other authored files stay as they are.
4. Update the README (status table, results table, key findings) and this file, then commit with `git commit -s` and push.
