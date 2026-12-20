"""Assemble the final phase-1 verification from the outputs of the Kaggle notebook.

    python scripts/phase1_verification.py --root /kaggle/working/outputs --splits /kaggle/working/splits \
        --expected-base-fingerprint <v1> [--expected-split-fingerprint <v2>] \
        [--reviewed-pairs configs/duplicate_pairs.csv]

Every check is PASS / FAIL / PENDING; nothing is inferred - a missing input
file is reported as FAIL. Writes phase1_verification.json and .md to --root.
--reviewed-pairs (the pinned, manually reviewed pair list) exempts exactly the image pairs marked
`not_duplicate` from the v2 duplicate check and verifies that all other reviewed pairs lie on one side.
The checks themselves live in src/plant_seedlings/verification.py.
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from plant_seedlings.verification import run_checks, write_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--expected-base-fingerprint", required=True)
    ap.add_argument("--expected-split-fingerprint", default=None)
    ap.add_argument("--reviewed-pairs", default=None, help="pinned configs/duplicate_pairs.csv")
    args = ap.parse_args()

    checks = run_checks(args.root, args.splits, args.expected_base_fingerprint, args.expected_split_fingerprint,
                        args.reviewed_pairs)
    report = write_report(checks, args.root)
    for c in checks:
        print(f"[{c['status']:7s}] {c['check']}: {c['detail']}")
    print(f"\nOVERALL: {report['overall']}")
    return 1 if report["overall"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
