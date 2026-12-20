"""Pin a reviewed duplicate-aware split. Dry run by default - nothing is written without --apply.

    python scripts/pin_split.py --split-dir results/phase1_run2/candidates/v2b \
        --edges <reviewed candidate_pairs.csv> --swap-exclusions <swap_exclusions.csv> [--apply]

Checks before pinning:
  * split CSVs match their manifest fingerprint, no duplicate group crosses train/val
  * the edges / swap exclusions are exactly the ones the split was computed from (digests)
  * every label-conflict and every cross-split pair has a manual_verdict (unless --allow-unreviewed)

With --apply (only after the manual review has been approved):
  configs/duplicate_pairs.csv, configs/swap_exclusions.csv, configs/val_strict_subset.csv,
  configs/split_pin.json, splits/v2_grouped/*, `expected_split_fingerprint` in configs/base.yaml
  and EXPECTED_V2_FINGERPRINT in the Kaggle notebook.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import pandas as pd

from plant_seedlings.data.duplicate_review import MANUAL_VERDICTS, edges_digest
from plant_seedlings.data.similarity import exclusions_digest
from plant_seedlings.data.splits import load_split

SPLIT_FILES = ["train.csv", "val.csv", "split_manifest.json", "split_changes.csv", "split_comparison.csv",
               "class_distribution.csv"]
NOTEBOOK = Path("notebooks/phase1/kaggle_phase1.ipynb")


def validate(args) -> tuple[dict, list[str]]:
    errors = []
    split_dir = Path(args.split_dir)
    _, val_df, manifest = load_split(split_dir)  # raises on a modified split
    if manifest.get("n_groups_crossing_after") != 0:
        errors.append(f"{manifest.get('n_groups_crossing_after')} duplicate groups cross train/val")

    edges = pd.read_csv(args.edges, keep_default_na=False)
    if edges_digest(edges) != manifest.get("edges_digest_sha256"):
        errors.append("edges differ from the ones the split was computed from - rerun make_group_split.py")
    verdict = edges["manual_verdict"].astype(str).str.strip().str.lower()
    bad = sorted(set(verdict) - set(MANUAL_VERDICTS) - {""})
    if bad:
        errors.append(f"unknown manual_verdict values {bad}; allowed: {MANUAL_VERDICTS}")
    must = edges["label_conflict"].astype(str).eq("True") | edges["cross_split"].astype(str).eq("True")
    open_ = int((must & verdict.eq("")).sum())
    if open_ and not args.allow_unreviewed:
        errors.append(f"{open_} label-conflict / cross-split pairs have no manual_verdict")

    pinned_excl = manifest.get("swap_exclusions_digest_sha256")
    if args.swap_exclusions:
        digest = exclusions_digest(pd.read_csv(args.swap_exclusions)["filepath"].astype(str))
        if digest != pinned_excl:
            errors.append("swap exclusions differ from the ones the split was computed from")
    elif pinned_excl:
        errors.append("split was computed with swap exclusions - pass --swap-exclusions")

    strict = Path(args.strict_subset) if args.strict_subset else split_dir / "val_strict.csv"
    if strict.exists():
        s = pd.read_csv(strict)
        if sorted(s["filepath"]) != sorted(val_df["filepath"]):
            errors.append(f"{strict} does not list exactly the val images of this split")
    info = {"split_fingerprint": manifest["fingerprint_sha256"],
            "base_split_fingerprint": manifest.get("base_split_fingerprint"),
            "edges_digest_sha256": manifest.get("edges_digest_sha256"),
            "n_edges_used": manifest.get("n_edges_used"), "n_edges_total": manifest.get("n_edges_total"),
            "swap_exclusions_digest_sha256": pinned_excl, "n_swap_exclusions": manifest.get("n_swap_exclusions", 0),
            "strict_subset": str(strict) if strict.exists() else None,
            "n_unreviewed_required_pairs": open_}
    return info, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--edges", required=True, help="reviewed candidate_pairs.csv (manual_verdict filled in)")
    ap.add_argument("--swap-exclusions", default=None)
    ap.add_argument("--strict-subset", default=None, help="default: <split-dir>/val_strict.csv if present")
    ap.add_argument("--repo", default=str(_bootstrap.REPO_ROOT))
    ap.add_argument("--allow-unreviewed", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing splits/v2_grouped")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    info, errors = validate(args)
    print(json.dumps(info, indent=2))
    if errors:
        for e in errors:
            print(f"[ERROR] {e}")
        return 1
    repo, fp = Path(args.repo), info["split_fingerprint"]
    target = repo / "splits" / "v2_grouped"
    plan = [(Path(args.edges), repo / "configs" / "duplicate_pairs.csv")]
    if args.swap_exclusions:
        plan.append((Path(args.swap_exclusions), repo / "configs" / "swap_exclusions.csv"))
    if info["strict_subset"]:
        plan.append((Path(info["strict_subset"]), repo / "configs" / "val_strict_subset.csv"))
    plan += [(Path(args.split_dir) / f, target / f) for f in SPLIT_FILES if (Path(args.split_dir) / f).exists()]

    print("\nplanned actions:")
    for src, dst in plan:
        print(f"  copy {src} -> {dst}")
    print(f"  configs/base.yaml: expected_split_fingerprint: {fp}")
    print(f"  {NOTEBOOK}: EXPECTED_V2_FINGERPRINT = \"{fp}\"")
    print(f"  write {repo / 'configs' / 'split_pin.json'}")
    if not args.apply:
        print("\n[DRY RUN] nothing written. Re-run with --apply after the manual review is approved.")
        return 0
    if (target / "split_manifest.json").exists() and not args.force:
        print(f"[ERROR] {target} already holds a split - use --force to replace it")
        return 1

    for src, dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    cfg = repo / "configs" / "base.yaml"
    text, n = re.subn(r"(?m)^(\s*expected_split_fingerprint:).*$", rf"\g<1> {fp}", cfg.read_text())
    if n != 1:
        print(f"[ERROR] expected_split_fingerprint not found exactly once in {cfg}")
        return 1
    cfg.write_text(text)
    nb = repo / NOTEBOOK
    if nb.exists():
        text, n = re.subn(r'EXPECTED_V2_FINGERPRINT = \\"[0-9a-f]*\\"', f'EXPECTED_V2_FINGERPRINT = \\\\"{fp}\\\\"',
                          nb.read_text())
        if n != 1:
            print(f"[ERROR] EXPECTED_V2_FINGERPRINT not found exactly once in {nb}")
            return 1
        nb.write_text(text)
    (repo / "configs" / "split_pin.json").write_text(json.dumps(info | {"source_split_dir": args.split_dir}, indent=2))
    print(f"\n[OK] pinned split v2 {fp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
