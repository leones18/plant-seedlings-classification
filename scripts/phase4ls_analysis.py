"""Phase 4b analysis (label smoothing): the 40 new runs (L1-L4) against the reused reference runs (A2 for EfficientNet-B0,
C0 for ConvNeXt-Tiny), all ten seeds, with the criteria fixed before any run (configs/phase4_ls/selection_criteria.yaml).
Local and read-only on all runs; writes only into a NEW folder.

    python scripts/phase4ls_analysis.py --out results/phase4_ls/analysis
        [--phase4ls <outputs_p4ls folder> ...]   default: results/kaggle_backup_phase4ls/*/kaggle_output/outputs_p4ls
        [--phase4 <outputs_p4 folder> ...]       default: results/kaggle_backup_phase4/*/kaggle_output/outputs_p4 (A2 runs)
        [--backup results/kaggle_backup] [--ext-backup results/kaggle_backup_phase3_extension]
        [--descriptive-only] [--no-reference-logits]

PRIMARY analysis (decides): everything of the Phase-4 analysis against the reference arm, through plant_seedlings.phase4ls.analyse.
SECONDARY analysis (descriptive, NEVER fed into the decision): calibration from the unmodified float32 validation logits and the
ORIGINAL hard labels (ECE with 15 equal-width bins, NLL, multiclass Brier, confidence of correct / wrong predictions, pooled
reliability bins). The logits of the new runs are in their run folders (val_logits.npy); those of the reference runs were recovered by
deterministic inference of the saved checkpoints inside the Kaggle notebooks:
<outputs_p4ls>/reference_logits/<ref arm>/<model>/seed<N>/val_logits.npy (+ reference_logits_manifest.json).
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import yaml

from plant_seedlings import calibration as cal
from plant_seedlings import ext_stats
from plant_seedlings import extension as ext
from plant_seedlings import phase4 as p4
from plant_seedlings import phase4ls as ls
from plant_seedlings.phase3 import ARCHITECTURES, collect, config_differences

REPO = _bootstrap.REPO_ROOT
MODELS = list(ARCHITECTURES)
SETS = {"original_0-2": [0, 1, 2], "new_3-9": list(range(3, 10)), "all_0-9": list(range(10))}
CAL_FIELDS = ["ece", "nll", "brier", "mean_confidence", "confidence_correct", "confidence_wrong"]
CONF_BINS = 20  # bins of the confidence histograms (correct vs wrong), a figure aid only


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P4A = _load("phase4_analysis_mod", "phase4_analysis.py")  # baseline_dirs (C0), new_dirs (A2), dynamics


def reference_dirs(model: str, p4_roots, backup, ext_backup) -> dict[int, Path]:
    if model == "efficientnet_b0":
        return P4A.new_dirs(p4_roots, model)["A2"]
    return P4A.baseline_dirs(backup, ext_backup, model)


def new_dirs(roots, model: str) -> dict[str, dict[int, Path]]:
    out: dict[str, dict[int, Path]] = {a: {} for a in ls.arms_of(model)}
    for arm in out:
        for seed in ls.SEEDS:
            good = [c for c in ext.find_candidates(roots, model, arm, seed) if not ext.verify_marker(c, model, arm, seed)]
            if len({ext.sha256(c / "best.pt") + ext.sha256(c / "val_predictions.csv") for c in good}) > 1:
                raise ValueError(f"{arm} seed {seed}: several different completed runs")
            if good:
                out[arm][seed] = good[0]
    return out


def conditions(runs: dict, train_csv) -> list[dict]:
    """Every new run against the reference run of the same seed: identical but for epsilon (and the logits flag)."""
    out = []
    labels = pd.read_csv(train_csv)["label"]
    for model, arms in runs.items():
        ref_arm = ls.reference_of(model)
        for arm in ls.arms_of(model):
            for seed, run in sorted(arms[arm].items()):
                tag, base = f"{arm} seed {seed}", arms[ref_arm].get(seed)
                out.append(ext.check(f"{tag}: reference run {ref_arm} of the same seed present", base is not None))
                if base is None:
                    continue
                cfg, ref = (yaml.safe_load((p / "config.yaml").read_text()) for p in (run, base))
                diff = config_differences(cfg, ref, {("train", "label_smoothing"), ("output", "save_val_logits")})
                out.append(ext.check(f"{tag}: config equals {ref_arm} except name, label smoothing and the logits flag", not diff, diff or "no other difference"))
                out.append(ext.check(f"{tag}: label smoothing = {ls.EPSILONS[arm]:g}, no class balancing, mixing = that of {ref_arm}",
                                     cfg["train"]["label_smoothing"] == ls.EPSILONS[arm] and not cfg.get("balancing")
                                     and cfg.get("mixing") == ls.REFERENCE_MIXING[model], cfg.get("mixing")))
                p, q = pd.read_csv(run / "val_predictions.csv"), pd.read_csv(base / "val_predictions.csv")
                out.append(ext.check(f"{tag}: validation images, order and labels identical to {ref_arm}", p[["filepath", "true"]].equals(q[["filepath", "true"]]), f"{len(p)} images"))
                if ls.REFERENCE_MIXING[model]:
                    t = pd.read_csv(run / "train_mixing.csv")
                    steps = math.ceil(len(labels) / cfg["train"]["batch_size"])
                    out.append(ext.check(f"{tag}: mixing records cover every epoch with {steps} batches", (t["batches"] == steps).all() and len(t) == len(pd.read_csv(run / "history.csv"))))
    return out


def dynamics(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per run: epochs, best epoch, early stopping before epoch 30, best epoch in the last three epochs, epochs to 99 % of the best
    macro-F1, validation loss (always the UNSMOOTHED cross-entropy) at the best epoch. Per arm and epoch: runs still training and the
    mean validation macro-F1 / loss. The training loss is not comparable across epsilons and is not summarised."""
    per, curves = [], []
    for model, arms in runs.items():
        for arm in [ls.reference_of(model), *ls.arms_of(model)]:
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
                    row |= {"mixed_batch_fraction": float(t.mixed_batches.sum() / t.batches.sum()), "mean_lambda": float(t.mean_lambda.mean())}
                per.append(row)
                curves.append(h.assign(model=model, arm=arm, seed=seed)[["model", "arm", "seed", "epoch", "val_macro_f1", "val_loss", "train_loss"]])
    c = pd.concat(curves)
    alive = c.groupby(["model", "arm", "epoch"]).agg(runs_alive=("seed", "size"), mean_val_macro_f1=("val_macro_f1", "mean"),
                                                      mean_val_loss=("val_loss", "mean"), mean_train_loss=("train_loss", "mean")).reset_index()
    return pd.DataFrame(per), alive


# ------------------------------------------------------------------------------------------------ calibration (secondary)
def reference_logits_file(roots, ref_arm: str, model: str, seed: int) -> Path | None:
    for r in roots:
        f = Path(r) / "reference_logits" / ref_arm / model / f"seed{seed}" / "val_logits.npy"
        if f.is_file():
            return f
    return None


def run_logits(model: str, arm: str, seed: int, run: Path, roots) -> tuple[np.ndarray, np.ndarray, int] | None:
    """(logits, original hard labels, number of labels that differ from the saved predictions); None if the logits do not exist
    (reference not recovered). A new run must reproduce its saved predictions exactly (its logits come from the same evaluation);
    the recovered logits of a reference run are accepted with at most 2 different labels, the tolerance of every earlier
    re-evaluation of a stored checkpoint (extension.REEVAL_MAX_FLIPS) - the saved predictions of the reference stay untouched."""
    f = run / "val_logits.npy" if arm in ls.ARMS else reference_logits_file(roots, ls.reference_of(model), model, seed)
    if f is None or not f.is_file():
        return None
    man = json.loads((run / "split_manifest.json").read_text())
    pred = pd.read_csv(run / "val_predictions.csv")
    idx = man["class_to_idx"]
    labels = pred["true"].map(idx).to_numpy()
    logits = np.load(f)
    if logits.shape != (len(pred), len(idx)) or not np.isfinite(logits).all():
        raise ValueError(f"{f}: logits have shape {logits.shape} or are not finite")
    flips = int((logits.argmax(1) != pred["pred"].map(idx).to_numpy()).sum())
    if flips > (0 if arm in ls.ARMS else ext.REEVAL_MAX_FLIPS):
        raise ValueError(f"{f}: logits do not reproduce the saved predictions of {run} ({flips} different labels)")
    return logits, labels, flips


def calibration_analysis(runs: dict, roots, criteria: dict, use_reference: bool) -> dict[str, pd.DataFrame]:
    n_bins = criteria["calibration"]["ece_bins"]
    assert n_bins == cal.N_BINS
    per, pooled = [], {}
    for model, arms in runs.items():
        for arm in [ls.reference_of(model), *ls.arms_of(model)]:
            if arm == ls.reference_of(model) and not use_reference:
                continue
            for seed, d in sorted(arms[arm].items()):
                got = run_logits(model, arm, seed, d, roots)
                if got is None:
                    raise SystemExit(f"no logits for {arm} seed {seed} (reference logits missing: use --no-reference-logits to skip the reference arm)")
                z, y, flips = got
                per.append({"model": model, "arm": arm, "seed": seed, **cal.calibration_metrics(z, y), "label_flips_vs_saved": flips,
                            "logits_source": "run folder" if arm in ls.ARMS else "recovered by inference (reference)"})
                pooled.setdefault((model, arm), []).append((z, y))
    per = pd.DataFrame(per)
    desc, paired, intervals, rel, hist = [], [], [], [], []
    for (model, arm), items in pooled.items():
        sub = per[(per.model == model) & (per.arm == arm)]
        for m in CAL_FIELDS + ["accuracy"]:
            desc.append({"model": model, "arm": arm, "metric": m, **ext_stats.describe(sub[m].dropna())})
        z, y = np.concatenate([a for a, _ in items]), np.concatenate([b for _, b in items])
        for b in cal.reliability_bins(z, y, n_bins):
            rel.append({"model": model, "arm": arm, **b})
        p = cal.softmax64(z)
        conf, ok = p.max(1), p.argmax(1) == y
        edges = np.linspace(0, 1, CONF_BINS + 1)
        for correct in (True, False):
            counts, _ = np.histogram(conf[ok == correct], bins=edges)
            hist += [{"model": model, "arm": arm, "correct": correct, "lower": edges[i], "upper": edges[i + 1], "count": int(c)} for i, c in enumerate(counts)]
    for model in runs:
        ref = ls.reference_of(model)
        if not use_reference:
            continue
        for arm in ls.arms_of(model):
            for m in CAL_FIELDS:
                a = per[(per.arm == arm) & (per.model == model)].set_index("seed")[m]
                b = per[(per.arm == ref) & (per.model == model)].set_index("seed")[m]
                common = sorted(set(a.index) & set(b.index))
                d = np.array([a[s] - b[s] for s in common])
                d_ok = d[np.isfinite(d)]
                paired += [{"model": model, "arm": arm, "baseline": ref, "metric": m, "seed": s, "difference": x} for s, x in zip(common, d)]
                if len(d_ok) > 1 and len(d_ok) == len(d):
                    intervals.append({"model": model, "arm": arm, "baseline": ref, "metric": m, **ext_stats.paired_interval(d)})
    return {"calibration_per_run": per, "calibration_descriptive": pd.DataFrame(desc), "calibration_paired_differences": pd.DataFrame(paired),
            "calibration_intervals": pd.DataFrame(intervals), "calibration_reliability": pd.DataFrame(rel), "calibration_confidence_hist": pd.DataFrame(hist)}


# ------------------------------------------------------------------------------------------------ persistent errors
def error_tables(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per validation image: in how many of the 10 runs of every arm it is wrong (+ the most frequent wrong prediction), and the
    change against the reference arm (images fixed / broken, counted over seeds)."""
    cols, preds = {}, {}
    files = labels = None
    for model, arms in runs.items():
        for arm in [ls.reference_of(model), *ls.arms_of(model)]:
            wrong, wrong_labels = [], []
            for seed, d in sorted(arms[arm].items()):
                p = pd.read_csv(d / "val_predictions.csv")
                files, labels = p["filepath"].to_numpy(), p["true"].to_numpy()
                wrong.append((p["true"] != p["pred"]).to_numpy())
                wrong_labels.append(np.where(p["true"] != p["pred"], p["pred"], ""))
            cols[(model, arm)] = np.sum(wrong, axis=0)
            preds[(model, arm)] = wrong_labels
    base = pd.DataFrame({"filepath": files, "true": labels})
    for (model, arm), v in cols.items():
        base[f"wrong_{arm}"] = v
    names = [f"wrong_{a}" for _, a in cols]
    base["wrong_total"] = base[names].sum(axis=1)
    base["runs_total"] = sum(len(runs[m][a]) for m, a in cols)
    top = []
    for i in range(len(base)):
        c: dict[str, int] = {}
        for (model, arm), ws in preds.items():
            for w in ws:
                if w[i]:
                    c[w[i]] = c.get(w[i], 0) + 1
        top.append(max(c, key=c.get) if c else "")
    base["most_frequent_wrong_label"] = top
    errors = base[base.wrong_total > 0].sort_values(["wrong_total", "filepath"], ascending=[False, True]).reset_index(drop=True)
    changes = []
    for model in runs:
        ref = ls.reference_of(model)
        for arm in ls.arms_of(model):
            d = base[f"wrong_{arm}"].to_numpy() - base[f"wrong_{ref}"].to_numpy()
            changes.append({"model": model, "arm": arm, "reference": ref, "images_with_fewer_errors": int((d < 0).sum()), "images_with_more_errors": int((d > 0).sum()),
                            "net_error_count_change": int(d.sum()), "images_wrong_in_all_10_runs": int((base[f"wrong_{arm}"] == 10).sum()),
                            "images_wrong_in_all_10_runs_reference": int((base[f"wrong_{ref}"] == 10).sum())})
    return errors, pd.DataFrame(changes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase4ls", action="append", default=None)
    ap.add_argument("--phase4", action="append", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backup", default=str(REPO / "results" / "kaggle_backup"))
    ap.add_argument("--ext-backup", default=str(REPO / "results" / "kaggle_backup_phase3_extension"))
    ap.add_argument("--subset", default=str(REPO / "configs" / "val_strict_subset.csv"))
    ap.add_argument("--split-dir", default=str(REPO / "splits" / "v2_grouped"))
    ap.add_argument("--descriptive-only", action="store_true")
    ap.add_argument("--no-reference-logits", action="store_true", help="skip the calibration of the reference arms (their logits are not recovered yet)")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists - choose a new folder, nothing is overwritten")
    roots = args.phase4ls or sorted(glob.glob(str(REPO / "results/kaggle_backup_phase4ls/*/kaggle_output/outputs_p4ls")))
    p4_roots = args.phase4 or sorted(glob.glob(str(REPO / "results/kaggle_backup_phase4/*_v*/kaggle_output/outputs_p4")))
    if not roots:
        raise SystemExit("no Phase-4b output folder found (--phase4ls)")
    gate = ls.criteria_gate(REPO)
    if gate["status"] != "PASS":
        raise SystemExit(f"criteria file changed: {gate['detail']}")
    criteria = ls.load_criteria(REPO)
    train_csv = Path(args.split_dir) / "train.csv"
    runs = {}
    for model in MODELS:
        runs[model] = {ls.reference_of(model): reference_dirs(model, p4_roots, args.backup, args.ext_backup), **new_dirs(roots, model)}
    all_rows = []
    for model, arms in runs.items():
        paired = sorted(set.intersection(*(set(v) for v in arms.values())))
        all_rows += [{**r, "model": model} for r in collect({a: [arms[a][s] for s in paired] for a in arms}, args.subset, train_csv)]
    conds = conditions(runs, train_csv)
    bad = [c for c in conds if c["status"] != "PASS"]
    print(f"{len(conds) - len(bad)}/{len(conds)} comparison-condition checks PASS")
    for c in bad:
        print(f"[FAIL] {c['check']}: {c['detail']}")
    if bad:
        raise SystemExit("comparison conditions violated - no analysis written")
    result = ls.analyse(runs, args.subset, train_csv, criteria, require_complete=not args.descriptive_only)
    out.mkdir(parents=True)
    for name in ("per_run", "descriptive", "paired_differences", "intervals", "sensitivity"):
        result[name].to_csv(out / f"{name}.csv", index=False)
    pc = [{"model": r["model"], "arm": r["arm"], "seed": r["seed"], "class": c, "metric": q, "value": float(v)}
          for r in all_rows for q in ("precision", "recall", "f1") for c, v in zip(r["class_names"], r["per_class"][q])]
    pd.DataFrame(pc).groupby(["model", "arm", "class", "metric"]).value.agg(["mean", "std", "median", "min", "max"]).reset_index().to_csv(out / "per_class.csv", index=False)
    per, rows = result["per_run"], []
    for model in MODELS:
        base = ls.reference_of(model)
        for arm in ls.arms_of(model):
            for st, seeds in SETS.items():
                seeds = [s for s in seeds if ((per.arm == arm) & (per.seed == s)).any() and ((per.arm == base) & (per.seed == s)).any()]
                for m in ls.INTERVAL_METRICS:
                    if len(seeds) < 2:
                        continue
                    d = np.array([per[(per.arm == arm) & (per.seed == s)][m].iloc[0] - per[(per.arm == base) & (per.seed == s)][m].iloc[0] for s in seeds])
                    rows.append({"model": model, "arm": arm, "baseline": base, "seed_set": st, "metric": m, **ext_stats.paired_interval(d)})
    pd.DataFrame(rows).to_csv(out / "intervals_by_seed_set.csv", index=False)
    dyn, curves = dynamics(runs)
    dyn.to_csv(out / "training_dynamics.csv", index=False)
    curves.to_csv(out / "curves_by_epoch.csv", index=False)
    errors, changes = error_tables(runs)
    errors.to_csv(out / "misclassified_images.csv", index=False)
    changes.to_csv(out / "image_changes.csv", index=False)
    cal_tables = calibration_analysis(runs, roots, criteria, use_reference=not args.no_reference_logits)
    for name, table in cal_tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "conditions.json").write_text(json.dumps(conds, indent=2))
    (out / "decisions.json").write_text(json.dumps({"decisions": result["decisions"], "missing": result["missing"], "assumptions": result["assumptions"],
                                                    "criteria": criteria, "calibration_is_secondary": True,
                                                    "calibration_reference_included": not args.no_reference_logits}, indent=2, default=str))
    lines = ["# Phase 4b – label smoothing, ten seeds (validation only)", ""]
    d = result["descriptive"]
    for model in MODELS:
        for arm in [ls.reference_of(model), *ls.arms_of(model)]:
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
            lines.append(f"- {ARCHITECTURES[dec['model']]['label']}: **{dec['selected'] or 'none (keep ' + ls.reference_of(dec['model']) + ')'}** — {tests}")
        else:
            lines.append(f"- {ARCHITECTURES[dec['model']]['label']}: no decision ({dec['reason']})")
    ci = cal_tables["calibration_intervals"]
    if len(ci):
        lines += ["", "Secondary (calibration, descriptive, never part of the decision), paired difference to the reference [95 % interval]:"]
        for r in ci[ci.metric.isin(["ece", "nll", "brier"])].itertuples():
            lines.append(f"- {r.arm} − {r.baseline}, {r.metric}: {r.mean:+.4f} [{r.low:+.4f}, {r.high:+.4f}], lower in {r.seeds_down}/{r.n}")
    lines += ["", "Validation results only; supplementary to the pre-defined rule; 95 % intervals describe training variability on the fixed validation split.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
