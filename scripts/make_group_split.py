"""Derive the duplicate-aware split (v2) from the base split (v1) by minimal repair.

    python scripts/make_group_split.py --base-split splits/v1 \
        --edges configs/duplicate_pairs.csv --out splits/v2_grouped \
        [--swap-exclusions configs/swap_exclusions.csv] [--expected-fingerprint <sha256>]

    # offline (no image files needed, e.g. locally from downloaded split CSVs)
    python scripts/make_group_split.py --offline --base-split results/.../splits/v1 ...

`--edges` is a candidate_pairs.csv (from review_duplicates.py, or the pinned copy
in configs/). Every pair is grouped unless its manual_verdict is `not_duplicate`.
Writes the split CSVs + manifest, split_changes.csv (every moved image) and
split_comparison.csv (per-class counts old vs. new).
`--swap-exclusions` is a CSV with a `filepath` column (build_swap_exclusions.py);
those images are never used for the same-class rebalancing swap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import pandas as pd

from plant_seedlings.data.discovery import resolve_train_dir
from plant_seedlings.data.duplicate_review import active_edges, edges_digest
from plant_seedlings.data.group_split import compare_splits, crossing_groups, groups_from_edges, repair_split
from plant_seedlings.data.similarity import exclusions_digest
from plant_seedlings.data.splits import load_split, save_split, split_summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--base-split", default="splits/v1")
    ap.add_argument("--edges", required=True)
    ap.add_argument("--out", default="splits/v2_grouped")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--swap-exclusions", default=None, help="CSV with a filepath column")
    ap.add_argument("--offline", action="store_true", help="do not resolve/verify the image folder")
    ap.add_argument("--expected-fingerprint", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "split_manifest.json").exists() and not args.force:
        print(f"[ERROR] {out} already contains a split. Use --force or a new --out.")
        return 1
    train_dir = None if args.offline else resolve_train_dir(args.train_dir)
    old_train, old_val, base_manifest = load_split(args.base_split, train_dir=train_dir)

    edges = pd.read_csv(args.edges, keep_default_na=False)
    used = active_edges(edges)
    all_files = pd.concat([old_train["filepath"], old_val["filepath"]])
    group_of = groups_from_edges(all_files, used)
    n_crossing_before = len(crossing_groups(old_train, old_val, group_of))

    exclusions: list[str] = []
    if args.swap_exclusions:
        exclusions = sorted(pd.read_csv(args.swap_exclusions)["filepath"].astype(str))
        unknown = set(exclusions) - set(all_files)
        if unknown:
            print(f"[ERROR] {len(unknown)} swap exclusions are not in the base split, e.g. {sorted(unknown)[:3]}")
            return 1
    new_train, new_val, changes = repair_split(old_train, old_val, group_of, seed=args.seed,
                                               swap_exclusions=exclusions)
    sizes = pd.Series(group_of).value_counts()
    manifest = save_split(
        new_train, new_val, out, seed=base_manifest["seed"], val_size=base_manifest["val_size"],
        train_dir=train_dir, grouped=True,
        extra={
            "split_version": "v2_grouped",
            "method": "minimal repair of base split: crossing duplicate groups moved to their majority side, "
                      "same-class singletons swapped back (seeded)"
                      + (", swap candidates filtered by an exclusion list" if args.swap_exclusions else ""),
            "repair_seed": args.seed,
            "base_split_fingerprint": base_manifest["fingerprint_sha256"],
            "edges_file": Path(args.edges).name,
            "edges_digest_sha256": edges_digest(edges),
            "n_edges_total": int(len(edges)),
            "n_edges_used": int(len(used)),
            "n_groups_size_gt1": int((sizes > 1).sum()),
            "n_images_in_groups": int(sizes[sizes > 1].sum()),
            "n_groups_crossing_before": n_crossing_before,
            "n_groups_crossing_after": len(crossing_groups(new_train, new_val, group_of)),
            "n_images_changed_side": int(len(changes)),
            "swap_exclusions_file": Path(args.swap_exclusions).name if args.swap_exclusions else None,
            "swap_exclusions_digest_sha256": exclusions_digest(exclusions) if args.swap_exclusions else None,
            "n_swap_exclusions": len(exclusions),
        },
    )
    changes.to_csv(out / "split_changes.csv", index=False)
    comparison = compare_splits(old_train, old_val, new_train, new_val)
    comparison.to_csv(out / "split_comparison.csv", index=False)

    print(f"base split  : {base_manifest['fingerprint_sha256']}")
    print(f"edges used  : {len(used)} of {len(edges)}  (digest {manifest['edges_digest_sha256'][:12]})")
    print(f"groups      : {manifest['n_groups_size_gt1']} groups, {manifest['n_images_in_groups']} images")
    if args.swap_exclusions:
        print(f"exclusions  : {len(exclusions)} images never used as swap partner "
              f"(digest {manifest['swap_exclusions_digest_sha256'][:12]})")
    print(f"crossing    : {n_crossing_before} before -> {manifest['n_groups_crossing_after']} after")
    print(f"changed     : {len(changes)} images ({(changes['reason'] == 'duplicate_group').sum()} group members, "
          f"{(changes['reason'] == 'rebalance').sum()} same-class swaps)")
    print(f"sizes       : train {len(new_train)} / val {len(new_val)}")
    print(comparison.to_string(index=False))
    if len(changes):
        print("\nchanged images:")
        print(changes.to_string(index=False))
    print(f"\nfingerprint : {manifest['fingerprint_sha256']}")
    pd.DataFrame(split_summary(new_train, new_val)).to_csv(out / "class_distribution.csv", index=False)

    if args.expected_fingerprint:
        if manifest["fingerprint_sha256"] != args.expected_fingerprint:
            print(f"[ERROR] fingerprint mismatch, expected {args.expected_fingerprint}")
            return 2
        print("[OK] fingerprint matches the expected value - split is identical")
    (out / "make_group_split.log.json").write_text(json.dumps(vars(args), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
