#!/usr/bin/env python3
"""Copy the publishable subset of the private research workspace into a clean release tree.

    python tools/export_from_workspace.py --workspace <private project dir> --target <release dir>

Read-only on the workspace: it only copies; it never moves, edits or deletes anything there. Files that are generated for
the release itself (README.md, LICENSE, .gitignore, CITATION.cff, docs/PUBLICATION_NOTES.md, tools/) are not touched in the target.
The rules below decide what is public; everything else (raw Kaggle outputs, checkpoints, complete backups, DOCX/PDF reports,
SHA-256 snapshots, launch folders, logs, caches, virtual environments) stays private.
"""
from __future__ import annotations

import argparse
import fnmatch
import shutil
from pathlib import Path

NEVER = ("__pycache__", ".DS_Store", ".ipynb_checkpoints", ".pytest_cache", ".venv", "*.pyc", "*.pt", "*.pth", "*.zip", "*.docx")

# (relative directory or file, pattern list or None for "everything", recursive)
TOP_FILES = ["pyproject.toml", "requirements.txt"]
TREES = ["src", "tests", "configs", "splits", "notebooks"]
SCRIPT_EXCLUDE = ()  # all scripts are published, including the report builders (they need the private raw outputs to run)
DOC_INCLUDE = ("*.md", "literature_claims_phase4b.json", "literature_claims_phase4c.json", "literature_claims_phase4d.json")
DOC_EXCLUDE = ("phase5_evaluation_proposal.md",)  # proposal under review; published once the protocol is agreed
ASSET_EXCLUDE = ("*_report_claims.json", "crosscheck_phase3.json")
EXTRA_FILES = ["results/phase4_ls/preparation/files_before_the_runs_sha256.json"]  # one SHA-256 list that tests/test_dropout.py compares an archived file with
RESULT_PHASES = ["phase3_extension", "phase3_kaggle", "phase4", "phase4_ls", "phase4_do", "phase4_wd"]
RESULT_SKIP_DIRS = {"overnight", "hung_session", "pdf_pages", "raw", "review", "verification_after_report_addendum", "as_on_kaggle_v1", "as_on_kaggle_v2"}  # launch/ and code_before_*/ are kept: tests use them
RESULT_SKIP_FILES = ("analysis_dry_run.json", "full_test_suite_log.txt", "files_before_the_runs_sha256.json", "files_after_*_sha256.json", "preexisting_files_sha256.json", "*.zip", "*.pt", "*.npy", "*.log")


# Small, documented edits of copied files (release only; the workspace is never touched). Each entry: file, old text, new text.
PATCHES = [
    ("scripts/backup_kaggle_notebooks.sh", 'echo "done - tell Claude to verify the backup"',
     'echo "done - now verify the backup (see scripts/build_backup_manifest.py)"'),
]


def apply_patches(dst: Path) -> None:
    for rel, old, new in PATCHES:
        f = dst / rel
        text = f.read_text(encoding="utf-8")
        assert old in text, f"patch target not found in {rel}"
        f.write_text(text.replace(old, new), encoding="utf-8")


def skipped(path: Path, patterns=NEVER) -> bool:
    return any(fnmatch.fnmatch(part, pat) for part in path.parts for pat in patterns)


TEXT_SUFFIXES = {".json", ".md", ".txt", ".csv", ".py", ".sh", ".yaml", ".yml", ".cjs", ".ipynb"}
WORKSPACE_PLACEHOLDER = "<workspace>"
NORMALISED: list[str] = []


def copy(src: Path, dst: Path, log: list[str], root: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    rel = src.relative_to(root)
    if rel.parts[0] == "results" and src.suffix in TEXT_SUFFIXES:
        text = src.read_text(encoding="utf-8")
        if str(root) in text:  # only the absolute path of the private workspace is replaced; no number or result is touched
            dst.write_text(text.replace(str(root), WORKSPACE_PLACEHOLDER), encoding="utf-8")
            NORMALISED.append(str(rel))
            log.append(str(rel))
            return
    if dst.exists():
        dst.chmod(0o644)
    shutil.copy2(src, dst)
    dst.chmod(0o644)  # the workspace keeps finished notebooks read-only; the release files are normal files
    log.append(str(rel))


def walk(root: Path, rel: str, log: list[str], dst_root: Path, exclude=(), skip_dirs=frozenset(), only=None) -> None:
    base = root / rel
    if base.is_file():
        copy(base, dst_root / rel, log, root)
        return
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        r = p.relative_to(root)
        if skipped(r) or any(part in skip_dirs for part in r.parts):
            continue
        if any(fnmatch.fnmatch(r.name, pat) for pat in exclude):
            continue
        if only is not None and not any(fnmatch.fnmatch(r.name, pat) for pat in only):
            continue
        copy(p, dst_root / r, log, root)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--target", required=True)
    a = ap.parse_args()
    ws, dst = Path(a.workspace).resolve(), Path(a.target).resolve()
    assert ws != dst and ws not in dst.parents, "the target must be a separate directory outside the workspace"
    log: list[str] = []
    for f in TOP_FILES:
        walk(ws, f, log, dst)
    for t in TREES:
        walk(ws, t, log, dst)
    walk(ws, "scripts", log, dst, exclude=SCRIPT_EXCLUDE)
    walk(ws, "docs", log, dst, exclude=DOC_EXCLUDE, only=DOC_INCLUDE)
    walk(ws, "paper_assets", log, dst, exclude=ASSET_EXCLUDE)
    for ph in RESULT_PHASES:
        walk(ws, f"results/{ph}", log, dst, exclude=RESULT_SKIP_FILES, skip_dirs=RESULT_SKIP_DIRS)
    for f in EXTRA_FILES:
        walk(ws, f, log, dst)
    for ph in ("phase1_run2", "phase1_run3"):
        for sub in ("analysis", "candidates"):
            walk(ws, f"results/{ph}/{sub}", log, dst, exclude=RESULT_SKIP_FILES, skip_dirs=RESULT_SKIP_DIRS)
    apply_patches(dst)
    out = dst / "docs" / "export_file_list.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sorted(log)) + "\n")
    (dst / "docs" / "export_path_normalised.txt").write_text("\n".join(sorted(NORMALISED)) + "\n")
    print(f"copied {len(log)} files into {dst}; workspace path replaced by {WORKSPACE_PLACEHOLDER} in {len(NORMALISED)} result files")


if __name__ == "__main__":
    main()
