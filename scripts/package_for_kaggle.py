"""Bundle the code (no data, no outputs, no credentials) for upload as a Kaggle dataset.

    python scripts/package_for_kaggle.py            # -> dist/plant-seedlings-code/ and .zip

Upload either the zip via the Kaggle web UI (Datasets -> New Dataset) or the
folder with the Kaggle CLI (see README, section "Kaggle").
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

REPO = _bootstrap.REPO_ROOT
INCLUDE = ["src", "scripts", "configs", "splits", "tests", "docs", "notebooks/phase1/kaggle_phase1.ipynb", "notebooks/phase2/kaggle_phase2.ipynb", "notebooks/phase2/kaggle_phase2b_e3_e4.ipynb", "notebooks/phase2/kaggle_phase2b_e3_e4_smoke.ipynb", "notebooks/phase3", "pyproject.toml", "requirements.txt", "README.md"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".DS_Store"}
FORBIDDEN_NAMES = {"kaggle.json", ".env"}


def iter_files():
    for item in INCLUDE:
        p = REPO / item
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not (set(f.relative_to(REPO).parts) & EXCLUDE_PARTS):
                    yield f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "dist"))
    ap.add_argument("--kaggle-user", default=None, help="writes dataset-metadata.json with this owner")
    args = ap.parse_args()

    out = Path(args.out)
    folder = out / "plant-seedlings-code"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    zip_path = out / "plant-seedlings-code.zip"

    files = list(iter_files())
    bad = [f for f in files if f.name in FORBIDDEN_NAMES]
    if bad:
        print(f"[ERROR] refusing to package credential files: {bad}")
        return 1
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            rel = Path("plant-seedlings-ml-project") / f.relative_to(REPO)
            zf.write(f, rel.as_posix())
    # the folder variant holds the zip, so the Kaggle dataset contains one archive
    shutil.copy(zip_path, folder / zip_path.name)
    if args.kaggle_user:
        meta = {
            "title": "plant-seedlings-code",
            "id": f"{args.kaggle_user}/plant-seedlings-code",
            "licenses": [{"name": "CC0-1.0"}],
        }
        (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[saved] {zip_path} ({len(files)} files, {zip_path.stat().st_size / 1024:.0f} KiB)")
    print(f"[saved] {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
