"""Gate before any training: the pinned split must be intact and consistent with the image folder.

    python scripts/check_pinned_split.py [--train-dir DIR] [--expected-fingerprint SHA256]

Checks (exit code 1 on any failure): split CSVs match their manifest and the expected fingerprint
(default: expected_split_fingerprint in configs/base.yaml), sizes 3800 / 950, every split file exists in the
training folder, the folder holds exactly the split's images, nothing outside the training folder is used
(no Kaggle test images), and configs/val_strict_subset.csv lists exactly the val images.
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

import pandas as pd

from plant_seedlings.config import load_config
from plant_seedlings.data.discovery import index_image_folder, resolve_train_dir
from plant_seedlings.data.splits import load_split


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--split-dir", default=None)
    ap.add_argument("--expected-fingerprint", default=None)
    ap.add_argument("--n-train", type=int, default=3800)
    ap.add_argument("--n-val", type=int, default=950)
    args = ap.parse_args()

    cfg = load_config(_bootstrap.REPO_ROOT / "configs" / "base.yaml")
    expected = args.expected_fingerprint or cfg["data"]["expected_split_fingerprint"]
    split_dir = args.split_dir or _bootstrap.REPO_ROOT / cfg["data"]["split_dir"]
    root = resolve_train_dir(args.train_dir)
    train, val, manifest = load_split(split_dir, train_dir=root)  # raises if modified or a file is missing
    index = index_image_folder(root)
    files = set(train["filepath"]) | set(val["filepath"])
    problems = []
    if manifest["fingerprint_sha256"] != expected:
        problems.append(f"fingerprint {manifest['fingerprint_sha256']} != expected {expected}")
    if (len(train), len(val)) != (args.n_train, args.n_val):
        problems.append(f"sizes {len(train)}/{len(val)} != {args.n_train}/{args.n_val}")
    if files != set(index["filepath"]):
        problems.append("the image folder and the split do not hold the same images")
    if any(f.split("/")[0].lower().startswith("test") or ".." in f for f in files):
        problems.append("a split path points outside the training folder")
    strict = pd.read_csv(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv")
    if set(strict["filepath"]) != set(val["filepath"]):
        problems.append("configs/val_strict_subset.csv does not list exactly the val images")
    print(f"train dir   : {root}")
    print(f"fingerprint : {manifest['fingerprint_sha256']}")
    print(f"sizes       : train {len(train)} / val {len(val)}, strict subset {int(strict['strict'].sum())}")
    for p in problems:
        print(f"[ERROR] {p}")
    if problems:
        return 1
    print("[OK] pinned split intact, consistent with the image folder, no test images involved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
