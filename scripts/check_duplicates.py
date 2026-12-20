"""Exact- and near-duplicate check between train and val (data-leakage check).

    python scripts/check_duplicates.py --split-dir splits --out outputs/duplicates --threshold 4

Writes summary.json, CSV tables of all flagged pairs, a contact sheet of the
closest train/val pairs for visual inspection, and hashes.pkl (incl. duplicate
group ids, usable with make_splits.py --groups-from). Limitations of the
method are documented in src/plant_seedlings/data/duplicates.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from plant_seedlings.data.dataset import load_rgb  # noqa: E402
from plant_seedlings.data.discovery import resolve_train_dir  # noqa: E402
from plant_seedlings.data.duplicates import compute_hashes, duplicate_groups, leakage_report  # noqa: E402
from plant_seedlings.data.splits import load_split  # noqa: E402


def contact_sheet(pairs: pd.DataFrame, root: Path, path: Path, n: int = 12) -> None:
    pairs = pairs.head(n)
    if pairs.empty:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(5, 2.4 * len(pairs)), squeeze=False)
    for i, r in enumerate(pairs.itertuples()):
        for j, (fp, lbl, side) in enumerate(((r.query_filepath, r.query_label, "val"),
                                             (r.ref_filepath, r.ref_label, "train"))):
            ax = axes[i, j]
            ax.imshow(load_rgb(root / fp))
            ax.set_title(f"{side}: {lbl}\n{Path(fp).name} (d={r.hamming})", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--out", default="outputs/duplicates")
    ap.add_argument("--threshold", type=int, default=4, help="max Hamming distance (of 64 bits) for near duplicates")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    train_dir = resolve_train_dir(args.train_dir)
    train_df, val_df, manifest = load_split(args.split_dir, train_dir=train_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"hashing {len(train_df) + len(val_df)} images with {args.workers} workers ...")
    hashed = compute_hashes(pd.concat([train_df, val_df], ignore_index=True), train_dir, num_workers=args.workers)
    train_h = hashed[hashed["split"] == "train"].reset_index(drop=True)
    val_h = hashed[hashed["split"] == "val"].reset_index(drop=True)

    rep = leakage_report(train_h, val_h, threshold=args.threshold)
    summary = rep["summary"] | {"split_fingerprint": manifest["fingerprint_sha256"]}
    hashed["group"] = duplicate_groups(hashed, threshold=args.threshold)
    group_sizes = hashed["group"].value_counts()
    summary["duplicate_groups_size_gt1"] = int((group_sizes > 1).sum())
    summary["images_in_duplicate_groups"] = int(group_sizes[group_sizes > 1].sum())
    summary["image_size_min_max"] = [int(hashed[["width", "height"]].min().min()),
                                     int(hashed[["width", "height"]].max().max())]

    for name in ("train_val_exact_file", "train_val_exact_pixel", "train_val_near",
                 "within_train_near", "within_val_near"):
        rep[name].to_csv(out / f"{name}.csv", index=False)
    hashed.to_pickle(out / "hashes.pkl")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    contact_sheet(rep["train_val_near"], train_dir, out / "train_val_near_examples.png")

    print(json.dumps(summary, indent=2))
    print(f"[saved] {out}")
    if summary["train_val_near_pairs"]:
        print("[WARN] near/exact duplicates between train and val found - inspect "
              f"{out / 'train_val_near_examples.png'} before the final evaluation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
