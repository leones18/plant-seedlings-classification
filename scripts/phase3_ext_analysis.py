"""Combine the original runs (seeds 0-2) with the extension runs (seeds 3-9) and write the ten-seed analysis.

    python scripts/phase3_ext_analysis.py --extension <downloaded output folder> [--extension <second>] \
        --out results/phase3_extension/analysis [--backup results/kaggle_backup] [--descriptive-only]

Refuses to run if the output folder exists (nothing is overwritten), if the extended criteria file was changed, or if
a run is missing (use --descriptive-only for an interim look without decisions). Local, read-only on all runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from plant_seedlings import ext_stats
from plant_seedlings.extension import criteria_gate
from plant_seedlings.phase3 import ARCHITECTURES, check_conditions, collect


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extension", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backup", default=str(_bootstrap.REPO_ROOT / "results" / "kaggle_backup"))
    ap.add_argument("--subset", default=str(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv"))
    ap.add_argument("--split-dir", default=str(_bootstrap.REPO_ROOT / "splits" / "v2_grouped"))
    ap.add_argument("--descriptive-only", action="store_true")
    args = ap.parse_args()
    repo, out = _bootstrap.REPO_ROOT, Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists - choose a new folder, nothing is overwritten")
    gate = criteria_gate(repo)
    if gate["status"] != "PASS":
        raise SystemExit(f"extended criteria file changed: {gate['detail']}")
    train_csv = Path(args.split_dir) / "train.csv"
    runs, conditions = {}, []
    for model in ARCHITECTURES:
        old, new = ext_stats.original_dirs(args.backup, model), ext_stats.extension_dirs(args.extension, model)
        runs[model] = {a: {**old[a], **new[a]} for a in old}
        paired = sorted(set.intersection(*(set(v) for v in runs[model].values())))
        rows = collect({a: [runs[model][a][s] for s in paired] for a in runs[model]}, args.subset, train_csv)
        conditions += check_conditions(rows, train_csv)
    bad = [c for c in conditions if c["status"] != "PASS"]
    print(f"{len(conditions) - len(bad)}/{len(conditions)} comparison-condition checks PASS")
    for c in bad:
        print(f"[FAIL] {c['check']}: {c['detail']}")
    if bad:
        raise SystemExit("comparison conditions violated - no analysis written")
    result = ext_stats.analyse(runs, args.subset, train_csv, *ext_stats.load_criteria(repo),
                               require_complete=not args.descriptive_only)
    out.mkdir(parents=True)
    for name in ("per_run", "descriptive", "paired_differences", "intervals", "per_class"):
        result[name].to_csv(out / f"{name}.csv", index=False)
    ext_stats.comparison_table(result).to_csv(out / "comparison_3_vs_10.csv", index=False)
    (out / "decisions.json").write_text(json.dumps({"decisions": result["decisions"], "missing": result["missing"],
                                                    "assumptions": ext_stats.ASSUMPTIONS}, indent=2, default=str))
    (out / "conditions.json").write_text(json.dumps(conditions, indent=2))
    text = ext_stats.markdown(result)
    (out / "summary.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
