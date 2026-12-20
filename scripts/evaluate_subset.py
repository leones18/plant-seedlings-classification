"""Evaluate finished runs on the strict validation subset (no training, no GPU).

    python scripts/evaluate_subset.py --run-dir outputs/e1_simple_cnn/<run> [--run-dir ...] \
        [--subset configs/val_strict_subset.csv]

Reads val_predictions.csv / metrics.json of each run and writes strict_metrics.json (full-val and strict-subset
accuracy, macro-F1, per-class recall and the gap) into the run directory. Nothing else is touched.
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from plant_seedlings.training.subset_eval import evaluate_run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", action="append", required=True)
    ap.add_argument("--subset", default=str(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv"))
    args = ap.parse_args()
    for run in args.run_dir:
        r = evaluate_run(run, args.subset)
        print(f"{run}: full n={r['full']['n']} acc={r['full']['accuracy']:.4f} f1={r['full']['macro_f1']:.4f} | "
              f"strict n={r['strict']['n']} acc={r['strict']['accuracy']:.4f} f1={r['strict']['macro_f1']:.4f} | "
              f"gap acc={r['gap_accuracy']:+.4f} f1={r['gap_macro_f1']:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
