"""Compare the balanced arms of one architecture with its existing Phase-2 baseline and check that only the balancing
differs (EfficientNet-B0: B1/B2 vs. B0; ConvNeXt-Tiny: B3/B4 vs. C0).

    python scripts/phase3_report.py --baseline <phase-2 runs dir> --runs outputs_p3/runs --out outputs_p3/comparison
        [--model efficientnet_b0|convnext_tiny] [--seeds 0 1 2] [--smoke]

Balanced runs: <runs>/<arm>/<model>/lr<lr>_seed<seed>/. Reads artifacts only. The selection criteria
(configs/phase3/selection_criteria.yaml) are applied only if every arm has all their seeds and --smoke is not set.
Exit code 1 if a condition check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from plant_seedlings.phase2 import overall
from plant_seedlings.phase3 import ARCHITECTURES, arm_dirs, check_conditions, collect, criteria_for, write_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=list(ARCHITECTURES), default="efficientnet_b0")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--smoke", action="store_true", help="1-epoch runs: tables and checks only, no selection")
    ap.add_argument("--subset", default=str(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv"))
    ap.add_argument("--split-dir", default=str(_bootstrap.REPO_ROOT / "splits" / "v2_grouped"))
    ap.add_argument("--criteria", default=str(_bootstrap.REPO_ROOT / "configs" / "phase3" / "selection_criteria.yaml"))
    args = ap.parse_args()

    spec = ARCHITECTURES[args.model]
    arms = {spec["baseline"]: arm_dirs(args.baseline, args.model, spec["lr"], args.seeds)}
    arms |= {a: arm_dirs(Path(args.runs) / a, args.model, spec["lr"], args.seeds) for a in spec["arms"]}
    train_csv = Path(args.split_dir) / "train.csv"
    rows = collect(arms, args.subset, train_csv)
    checks = check_conditions(rows, train_csv, smoke=args.smoke)
    status = overall(checks)
    criteria = None
    if not args.smoke and status == "PASS":
        criteria = criteria_for(yaml.safe_load(Path(args.criteria).read_text()), args.model)
        if sorted(args.seeds) != sorted(criteria["seeds"]):
            criteria = None
    md = write_report(rows, args.out, criteria)
    (Path(args.out) / "phase3_conditions.json").write_text(json.dumps({"overall": status, "checks": checks}, indent=2))
    print(md.read_text())
    for c in checks:
        if c["status"] != "PASS":
            print(f"[FAIL] {c['check']}: {c['detail']}")
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} condition checks PASS -> {status}")
    if args.smoke:
        print("[smoke] 1-epoch runs: the numbers above are NOT results; no selection applied")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
