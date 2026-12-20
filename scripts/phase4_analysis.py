"""Phase 4 analysis: the 40 new runs (A1-A4) against the reused baseline runs (B0, C0), all ten seeds, with the criteria fixed
before any run (configs/phase4/selection_criteria.yaml). Local and read-only on all runs; writes only into a NEW folder.

    python scripts/phase4_analysis.py --extension <output folder of a Phase-4 notebook> [--extension <second>] --out results/phase4/analysis
        [--backup results/kaggle_backup] [--ext-backup results/kaggle_backup_phase3_extension]

Besides the pre-defined statistics (plant_seedlings.phase4.analyse) it writes the training-dynamics analysis the owner asked
for: whether the methods run longer / converge later and whether early stopping affects them differently. Nothing here changes
the protocol; every number is descriptive.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import yaml

from plant_seedlings import ext_stats
from plant_seedlings import extension as ext
from plant_seedlings import phase4 as p4
from plant_seedlings.phase3 import ARCHITECTURES, collect

MODELS = list(ARCHITECTURES)
SETS = {"original_0-2": [0, 1, 2], "new_3-9": list(range(3, 10)), "all_0-9": list(range(10))}


def new_dirs(roots, model: str) -> dict[str, dict[int, Path]]:
    out: dict[str, dict[int, Path]] = {a: {} for a in p4.arms_of(model)}
    for arm in out:
        for seed in p4.SEEDS:
            good = [c for c in ext.find_candidates(roots, model, arm, seed) if not ext.verify_marker(c, model, arm, seed)]
            if len({ext.sha256(c / "best.pt") + ext.sha256(c / "val_predictions.csv") for c in good}) > 1:
                raise ValueError(f"{arm} seed {seed}: several different completed runs")
            if good:
                out[arm][seed] = good[0]
    return out


def baseline_dirs(backup, ext_backup, model: str) -> dict[int, Path]:
    base = p4.baseline_of(model)
    old = ext_stats.original_dirs(backup, model)[base]
    new = ext_stats.extension_dirs([Path(ext_backup) / f"{model}_{v}" / "kaggle_output" for model, v in (("efficientnet_b0", "v2"), ("convnext_tiny", "v1"))], model)[base]
    return {**old, **new}


def dynamics(runs: dict, rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per run: epochs, best epoch, whether early stopping ended the run before epoch 30, whether the best epoch lies in the last
    three epochs (still improving when the budget ended), epochs needed to reach 99 % of the best macro-F1, validation loss at the
    best epoch, mixing records. Per arm and epoch: runs still training and their mean validation macro-F1."""
    per, curves = [], []
    for model, arms in runs.items():
        for arm in [p4.baseline_of(model), *p4.arms_of(model)]:
            for seed, d in arms[arm].items():
                h, m = pd.read_csv(d / "history.csv"), json.loads((d / "metrics.json").read_text())
                best = float(h.val_macro_f1.max())
                row = {"model": model, "arm": arm, "seed": seed, "epochs_run": m["epochs_run"], "best_epoch": m["best_epoch"],
                       "ended_before_epoch_30": m["epochs_run"] < 30, "best_in_last_3_epochs": m["best_epoch"] >= m["epochs_run"] - 2 and m["epochs_run"] == 30,
                       "epochs_to_99pct_of_best": int(h.epoch[h.val_macro_f1 >= 0.99 * best].iloc[0]), "val_macro_f1_best": best,
                       "val_macro_f1_last_epoch": float(h.val_macro_f1.iloc[-1]), "val_loss_at_best": float(h.val_loss[h.epoch == m["best_epoch"]].iloc[0]),
                       "val_loss_min": float(h.val_loss.min()), "train_seconds": m["train_seconds"]}
                if (d / "train_mixing.csv").is_file():
                    t = pd.read_csv(d / "train_mixing.csv")
                    row |= {"mixed_batch_fraction": float(t.mixed_batches.sum() / t.batches.sum()), "mean_lambda": float(t.mean_lambda.mean()),
                            "mean_min_lambda": float(t.mean_minor_share.mean())}
                per.append(row)
                curves.append(h.assign(model=model, arm=arm, seed=seed)[["model", "arm", "seed", "epoch", "val_macro_f1", "val_loss", "train_loss"]])
    c = pd.concat(curves)
    alive = c.groupby(["model", "arm", "epoch"]).agg(runs_alive=("seed", "size"), mean_val_macro_f1=("val_macro_f1", "mean"),
                                                      mean_val_loss=("val_loss", "mean")).reset_index()
    return pd.DataFrame(per), alive


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extension", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backup", default=str(_bootstrap.REPO_ROOT / "results" / "kaggle_backup"))
    ap.add_argument("--ext-backup", default=str(_bootstrap.REPO_ROOT / "results" / "kaggle_backup_phase3_extension"))
    ap.add_argument("--subset", default=str(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv"))
    ap.add_argument("--split-dir", default=str(_bootstrap.REPO_ROOT / "splits" / "v2_grouped"))
    ap.add_argument("--descriptive-only", action="store_true")
    args = ap.parse_args()
    repo, out = _bootstrap.REPO_ROOT, Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists - choose a new folder, nothing is overwritten")
    gate = p4.criteria_gate(repo)
    if gate["status"] != "PASS":
        raise SystemExit(f"criteria file changed: {gate['detail']}")
    criteria = p4.load_criteria(repo)
    train_csv = Path(args.split_dir) / "train.csv"
    runs = {}
    for model in MODELS:
        runs[model] = {p4.baseline_of(model): baseline_dirs(args.backup, args.ext_backup, model), **new_dirs(args.extension, model)}
    all_rows = []
    for model, arms in runs.items():
        paired = sorted(set.intersection(*(set(v) for v in arms.values())))
        all_rows += collect({a: [arms[a][s] for s in paired] for a in arms}, args.subset, train_csv)
    conditions = p4.conditions(all_rows, train_csv)
    bad = [c for c in conditions if c["status"] != "PASS"]
    print(f"{len(conditions) - len(bad)}/{len(conditions)} comparison-condition checks PASS")
    for c in bad:
        print(f"[FAIL] {c['check']}: {c['detail']}")
    if bad:
        raise SystemExit("comparison conditions violated - no analysis written")
    result = p4.analyse(runs, args.subset, train_csv, criteria, require_complete=not args.descriptive_only)
    out.mkdir(parents=True)
    for name in ("per_run", "descriptive", "paired_differences", "intervals", "sensitivity"):
        result[name].to_csv(out / f"{name}.csv", index=False)
    pc = []
    for r in all_rows:
        for q in ("precision", "recall", "f1"):
            pc += [{"model": MODELS[0] if r["arm"] in ("B0", "A1", "A2") else MODELS[1], "arm": r["arm"], "seed": r["seed"], "class": c, "metric": q, "value": float(v)}
                   for c, v in zip(r["class_names"], r["per_class"][q])]
    pc = pd.DataFrame(pc)
    pc.groupby(["model", "arm", "class", "metric"]).value.agg(["mean", "std", "median", "min", "max"]).reset_index().to_csv(out / "per_class.csv", index=False)
    # the same paired intervals for the original seeds 0-2 (Phase-2 baselines), the new seeds 3-9 (extension baselines) and all
    per = result["per_run"]
    rows = []
    for model in MODELS:
        base = p4.baseline_of(model)
        for arm in p4.arms_of(model):
            for st, seeds in SETS.items():
                for m in p4.INTERVAL_METRICS:
                    d = np.array([per[(per.arm == arm) & (per.seed == s)][m].iloc[0] - per[(per.arm == base) & (per.seed == s)][m].iloc[0] for s in seeds])
                    rows.append({"model": model, "arm": arm, "baseline": base, "seed_set": st, "metric": m, **ext_stats.paired_interval(d)})
    pd.DataFrame(rows).to_csv(out / "intervals_by_seed_set.csv", index=False)
    dyn, curves = dynamics(runs, all_rows)
    dyn.to_csv(out / "training_dynamics.csv", index=False)
    curves.to_csv(out / "curves_by_epoch.csv", index=False)
    (out / "conditions.json").write_text(json.dumps(conditions, indent=2))
    (out / "decisions.json").write_text(json.dumps({"decisions": result["decisions"], "missing": result["missing"], "assumptions": result["assumptions"],
                                                    "criteria": criteria}, indent=2, default=str))
    # compact text summary
    lines = ["# Phase 4 – MixUp / CutMix, ten seeds (validation only)", ""]
    d = result["descriptive"]
    for model in MODELS:
        for arm in [p4.baseline_of(model), *p4.arms_of(model)]:
            r = d[(d.arm == arm) & (d.metric == "val_macro_f1")].iloc[0]
            lines.append(f"- {arm}: macro-F1 {r['mean'] * 100:.2f} ± {r.sd * 100:.2f} (median {r['median'] * 100:.2f}, min {r['min'] * 100:.2f}, max {r['max'] * 100:.2f}), n = {int(r.n)}")
    lines.append("")
    iv = result["intervals"]
    for r in iv[iv.metric == "val_macro_f1"].itertuples():
        lines.append(f"- {r.arm} − {r.baseline}: {r.mean * 100:+.2f} [{r.low * 100:+.2f}, {r.high * 100:+.2f}] points, higher in {r.seeds_up}/{r.n}")
    lines.append("")
    for dec in result["decisions"]:
        if dec["decided"]:
            tests = "; ".join(f"{a}: " + ", ".join(f"{k} {'pass' if v else 'fail'}" for k, v in x["tests"].items()) + (" [fragile]" if x.get("fragile") else "")
                              for a, x in dec["verdicts"].items())
            lines.append(f"- {ARCHITECTURES[dec['model']]['label']}: **{dec['selected'] or 'none (keep ' + p4.baseline_of(dec['model']) + ')'}** — {tests}")
        else:
            lines.append(f"- {ARCHITECTURES[dec['model']]['label']}: no decision ({dec['reason']})")
    lines += ["", "Validation results only; supplementary to the pre-defined rule; 95 % intervals describe training variability on the fixed validation split.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
