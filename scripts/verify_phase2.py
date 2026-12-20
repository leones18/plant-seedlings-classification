"""Verify the Phase-2 outputs (all runs below --runs): same pinned split, full training set, no NaN, checkpoints,
independent metric re-computation, confusion matrices, strict-subset evaluation, identical conditions.

    python scripts/verify_phase2.py --runs outputs/runs --out outputs/comparison \
        [--models simple_cnn resnet18] [--seeds 0 1 2]

Writes phase2_verification.json/.md into --out; exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from plant_seedlings.config import load_config
from plant_seedlings.phase2 import overall, verify_runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="outputs/comparison")
    ap.add_argument("--subset", default=str(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv"))
    ap.add_argument("--split-dir", default=str(_bootstrap.REPO_ROOT / "splits" / "v2_grouped"))
    ap.add_argument("--expected-fingerprint", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--n-train", type=int, default=3800)
    ap.add_argument("--n-val", type=int, default=950)
    args = ap.parse_args()

    fp = args.expected_fingerprint or load_config(_bootstrap.REPO_ROOT / "configs" / "base.yaml")["data"]["expected_split_fingerprint"]
    checks = verify_runs(args.runs, fp, args.subset, n_train=args.n_train, n_val=args.n_val,
                         expected_models=args.models, expected_seeds=args.seeds, split_dir=args.split_dir)
    status = overall(checks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase2_verification.json").write_text(json.dumps({"overall": status, "checks": checks}, indent=2, ensure_ascii=False))
    lines = [f"# Phase 2 – Prüfung der Ausgaben: {status}", "", "| Status | Prüfung | Detail |", "|---|---|---|"]
    lines += [f"| {c['status']} | {c['check']} | {c['detail'].replace('|', '/')} |" for c in checks]
    (out / "phase2_verification.md").write_text("\n".join(lines) + "\n")
    for c in checks:
        if c["status"] != "PASS":
            print(f"[{c['status']}] {c['check']}: {c['detail']}")
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} checks PASS -> OVERALL {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
