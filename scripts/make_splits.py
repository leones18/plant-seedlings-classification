"""Create (or re-create and verify) the stratified train/val split.

    python scripts/make_splits.py --out splits/v1
    python scripts/make_splits.py --out splits/v1 --expected-fingerprint <sha256>

Creates the stratified *base* split (v1). It depends only on the sorted file
list, val_size and seed; running this again after a Kaggle restart must print
the same fingerprint. The duplicate-aware split used for experiments (v2) is
derived from it with make_group_split.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from plant_seedlings.data.discovery import class_distribution, index_image_folder, resolve_train_dir
from plant_seedlings.data.splits import make_split, save_split, split_summary
from plant_seedlings.utils.plotting import plot_class_distribution


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--out", default="splits/v1")
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--expected-fingerprint", default=None,
                    help="fail if the generated split differs from this fingerprint")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split directory")
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "split_manifest.json").exists() and not args.force:
        print(f"[ERROR] {out} already contains a split. Use --force to overwrite or a new --out.")
        return 1

    train_dir = resolve_train_dir(args.train_dir)
    df = index_image_folder(train_dir)
    train_df, val_df = make_split(df, val_size=args.val_size, seed=args.seed)
    manifest = save_split(train_df, val_df, out, seed=args.seed, val_size=args.val_size,
                          train_dir=train_dir, extra={"split_version": "v1_base"})

    print(f"train dir   : {train_dir}")
    print(f"images      : {len(df)}  -> train {len(train_df)} / val {len(val_df)}")
    print(split_summary(train_df, val_df).to_string(index=False))
    print(f"fingerprint : {manifest['fingerprint_sha256']}")
    plot_class_distribution(class_distribution(df), out / "class_distribution.png")
    class_distribution(df).to_csv(out / "class_distribution.csv", index=False)

    if args.expected_fingerprint and manifest["fingerprint_sha256"] != args.expected_fingerprint:
        print(f"[ERROR] fingerprint mismatch, expected {args.expected_fingerprint}")
        return 2
    if args.expected_fingerprint:
        print("[OK] fingerprint matches the expected value - split is identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
