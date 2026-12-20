"""Compare finished Phase-2 runs: learning-rate choice, mean ± std over seeds, full vs. strict validation subset.

    python scripts/aggregate_runs.py --runs outputs/runs --out outputs/comparison [--sweep-seed 0]
    python scripts/aggregate_runs.py --runs outputs/runs --select-lr resnet18     # prints the chosen LR only

Run layout: <runs>/<model>/lr<lr>_seed<seed>/ (as written by the Phase-2 notebook). The learning rate of each model is
the one with the best val macro-F1 among its sweep runs (seed = --sweep-seed). Reads only artifacts, never trains.
Writes runs_table.csv, lr_sweep.csv, summary_by_model.csv, per_class_recall.csv, summary.md and comparison.png.
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from plant_seedlings.phase2 import collect_runs, select_lr, write_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="outputs/comparison")
    ap.add_argument("--subset", default=str(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv"))
    ap.add_argument("--sweep-seed", type=int, default=0)
    ap.add_argument("--select-lr", metavar="MODEL", default=None)
    args = ap.parse_args()

    runs = collect_runs(args.runs, args.subset)
    if runs.empty:
        print(f"[ERROR] no runs below {args.runs}")
        return 1
    if args.select_lr:
        print(f"{select_lr(runs, args.select_lr, args.sweep_seed):g}")
        return 0
    selected = {m: select_lr(runs, m, args.sweep_seed) for m in sorted(runs["model"].unique())}
    md = write_report(runs, selected, args.out, args.sweep_seed)
    print(f"selected learning rates: {selected}")
    print(md.read_text())
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
