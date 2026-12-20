"""Copy the manual decisions from a review table into candidate_pairs.csv.

    python scripts/apply_review.py --pairs outputs/duplicate_review/candidate_pairs.csv \
        --review results/phase1_run2/analysis/duplicate_review_table.csv --out reviewed_pairs.csv

Only `manual_verdict` and `notes` are taken over (matched by filepath_a/filepath_b);
labels and image files are never touched. Columns like `manual_label_action`
are kept in the review table for the report - they do not change any label.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import pandas as pd

from plant_seedlings.data.duplicate_review import MANUAL_VERDICTS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--review", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pairs = pd.read_csv(args.pairs, keep_default_na=False)
    review = pd.read_csv(args.review, keep_default_na=False)
    key = ["filepath_a", "filepath_b"]
    if review.duplicated(key).any():
        print("[ERROR] review table lists a pair twice")
        return 1
    merged = pairs.drop(columns=["manual_verdict", "notes"]).merge(
        review[key + ["manual_verdict", "notes"]], on=key, how="left", validate="one_to_one")
    missing = int(merged["manual_verdict"].isna().sum())
    if missing:
        print(f"[ERROR] {missing} candidate pairs are not in the review table")
        return 1
    merged["manual_verdict"] = merged["manual_verdict"].astype(str).str.strip().str.lower()
    bad = sorted(set(merged["manual_verdict"]) - set(MANUAL_VERDICTS) - {""})
    if bad:
        print(f"[ERROR] unknown manual_verdict values {bad}; allowed: {MANUAL_VERDICTS}")
        return 1
    merged = merged[pairs.columns]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    counts = merged["manual_verdict"].replace("", "(empty)").value_counts().to_dict()
    print(f"[saved] {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
