"""Phase 4d analysis (weight decay): the 40 new runs (W1-W4) against the reused reference runs (A2 for EfficientNet-B0 + CutMix,
C0 for ConvNeXt-Tiny), all ten seeds, with the criteria fixed before any run (configs/phase4_wd/selection_criteria.yaml, same thresholds
as Phases 3-4c). Local and read-only on all runs; writes only into a NEW folder.

    python scripts/phase4wd_analysis.py --out results/phase4_wd/analysis
        [--phase4wd <outputs_p4wd folder> ...]   default: results/kaggle_backup_phase4wd/*/kaggle_output/outputs_p4wd
        [--phase4ls <outputs_p4ls folder> ...]   default: results/kaggle_backup_phase4ls/*/kaggle_output/outputs_p4ls (reference logits)
        [--phase4 <outputs_p4 folder> ...]       default: results/kaggle_backup_phase4/*_v*/kaggle_output/outputs_p4 (A2 runs)
        [--backup results/kaggle_backup] [--ext-backup results/kaggle_backup_phase3_extension] [--descriptive-only]

PRIMARY analysis (decides): the Phase-4b analysis against the reference arm (plant_seedlings.phase4ls.analyse with the Phase-4d arms).
SECONDARY (descriptive, never part of the decision): calibration from unmodified float32 logits and the original hard labels (15 equal-
width bins, NLL, multiclass Brier, confidence of correct / wrong predictions). The reference logits are NOT recomputed: those recovered
in Phase 4b are reused after the checks of scripts/check_phase4wd_reference_logits.py (logits / checkpoint / predictions SHA-256,
label flips, sample and class order), which this script repeats.
FITTING (descriptive, rules fixed here before any result): validation-loss trajectory, early stopping, best epoch; training metrics are
reported but not compared with validation for EfficientNet-B0 (half of the batches are CutMix mixed), so no rule uses them.
TREATMENT CHECK (descriptive, fixed here before any result): strength of the decay per run (shrinkage by the decay alone, from the learning
rates of history.csv) and the weight norms of the best checkpoint by parameter kind against the reference of the same seed.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
import types
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import yaml

from plant_seedlings import ext_stats
from plant_seedlings import extension as ext
from plant_seedlings import phase4ls as ls
from plant_seedlings import phase4wd as wd
from plant_seedlings.phase3 import ARCHITECTURES, collect, config_differences

REPO = _bootstrap.REPO_ROOT
MODELS = list(ARCHITECTURES)
SETS = {"original_0-2": [0, 1, 2], "new_3-9": list(range(3, 10)), "all_0-9": list(range(10))}
CRITERIA = getattr(wd, "CRITERIA", "configs/phase4_wd/selection_criteria.yaml")
WEIGHT_DECAY = wd.WEIGHT_DECAY
REFERENCE = {"efficientnet_b0": "A2", "convnext_tiny": "C0"}
REFERENCE_WEIGHT_DECAY = {"efficientnet_b0": 1e-4, "convnext_tiny": 1e-4}  # docs/phase4_weight_decay_plan.md, Sec. 1
REFERENCE_MIXING = ls.REFERENCE_MIXING
ARM_MODEL = {a: (v[0] if isinstance(v, (tuple, list)) else v) for a, v in wd.ARMS.items()}
assert set(ARM_MODEL) == set(WEIGHT_DECAY) == {"W1", "W2", "W3", "W4"}, (ARM_MODEL, WEIGHT_DECAY)
assert getattr(wd, "REFERENCE", REFERENCE) == REFERENCE

# fitting rules (pre-declared): a direction is stated only if the paired 95 % interval excludes zero
FIT_RULES = {
    "val_loss_rise": "validation loss of the last epoch minus the minimum validation loss of the run (rise after the minimum = overfitting signal)",
    "less_overfitting": "paired difference of val_loss_rise (arm - reference) < 0 with the 95 % interval below zero",
    "more_overfitting": "paired difference of val_loss_rise > 0 with the 95 % interval above zero",
    "underfitting": "paired difference of the minimum validation loss > 0 AND of the best validation macro-F1 < 0, both intervals excluding zero",
    "train_metrics": "reported per epoch, compared with validation for ConvNeXt-Tiny only (CutMix on half of the EfficientNet batches)",
}


def arms_of(model: str) -> list[str]:
    return [a for a, m in ARM_MODEL.items() if m == model]


def reference_of(model: str) -> str:
    return REFERENCE[model]


# the Phase-4b shim: the verified Phase-4b functions run unchanged with the Phase-4d arm list
SHIM = types.SimpleNamespace(**{**vars(ls), "ARMS": {a: (m, None) for a, m in ARM_MODEL.items()}, "arms_of": arms_of, "reference_of": reference_of})


def _rebind(fn, **glob_over):
    return types.FunctionType(fn.__code__, {**fn.__globals__, **glob_over}, fn.__name__, fn.__defaults__, fn.__closure__)


analyse = _rebind(ls.analyse, arms_of=arms_of, reference_of=reference_of,
                  criteria_for=_rebind(ls.criteria_for, arms_of=arms_of, reference_of=reference_of))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LSA = _load("phase4ls_analysis_mod", "phase4ls_analysis.py")
REFCHK = _load("check_phase4wd_reference_logits_mod", "check_phase4wd_reference_logits.py")
dynamics_ls = _rebind(LSA.dynamics, ls=SHIM)
calibration_analysis = _rebind(LSA.calibration_analysis, ls=SHIM, run_logits=_rebind(LSA.run_logits, ls=SHIM, reference_logits_file=LSA.reference_logits_file))
error_tables = _rebind(LSA.error_tables, ls=SHIM)
reference_dirs = LSA.reference_dirs


def criteria_gate(repo) -> dict:
    locked = (Path(repo) / CRITERIA.replace(".yaml", ".sha256")).read_text().split()[0]
    now = ext.sha256(Path(repo) / CRITERIA)
    return ext.check("Phase-4d selection criteria unchanged since they were fixed", now == locked, f"{now[:16]} (locked {locked[:16]})")


def load_criteria(repo) -> dict:
    return yaml.safe_load((Path(repo) / CRITERIA).read_text())


def new_dirs(roots, model: str) -> dict[str, dict[int, Path]]:
    out: dict[str, dict[int, Path]] = {a: {} for a in arms_of(model)}
    for arm in out:
        for seed in range(10):
            good = [c for c in ext.find_candidates(roots, model, arm, seed) if not ext.verify_marker(c, model, arm, seed)]
            if len({ext.sha256(c / "best.pt") + ext.sha256(c / "val_predictions.csv") for c in good}) > 1:
                raise ValueError(f"{arm} seed {seed}: several different completed runs")
            if good:
                out[arm][seed] = good[0]
    return out


def conditions(runs: dict, train_csv) -> list[dict]:
    """Every new run against the reference run of the same seed: identical but for the weight decay (and the logits flag)."""
    out = []
    labels = pd.read_csv(train_csv)["label"]
    for model, arms in runs.items():
        ref_arm = reference_of(model)
        for arm in arms_of(model):
            for seed, run in sorted(arms[arm].items()):
                tag, base = f"{arm} seed {seed}", arms[ref_arm].get(seed)
                out.append(ext.check(f"{tag}: reference run {ref_arm} of the same seed present", base is not None))
                if base is None:
                    continue
                cfg, ref = (yaml.safe_load((p / "config.yaml").read_text()) for p in (run, base))
                diff = config_differences(cfg, ref, {("train", "weight_decay"), ("output", "save_val_logits")})
                out.append(ext.check(f"{tag}: config equals {ref_arm} except name, weight decay and the logits flag", not diff, diff or "no other difference"))
                m = json.loads((run / "metrics.json").read_text())
                ok = (cfg["train"]["weight_decay"] == WEIGHT_DECAY[arm] and ref["train"]["weight_decay"] == REFERENCE_WEIGHT_DECAY[model]
                      and cfg["train"]["optimizer"] == ref["train"]["optimizer"] == "adamw" and m["lr"] == cfg["train"]["lr"]
                      and not cfg["model"].get("dropout") and not ref["model"].get("dropout") and "drop_path_rate" not in cfg["model"] and "drop_path_rate" not in ref["model"]
                      and not cfg["train"].get("label_smoothing") and not cfg.get("balancing") and cfg.get("mixing") == REFERENCE_MIXING[model])
                out.append(ext.check(f"{tag}: AdamW weight decay {WEIGHT_DECAY[arm]:g} (reference {REFERENCE_WEIGHT_DECAY[model]:g}), no dropout, no drop path, no label smoothing, "
                                     f"no balancing, mixing = that of {ref_arm}", ok, {"weight_decay": cfg["train"]["weight_decay"], "mixing": cfg.get("mixing")}))
                p, q = pd.read_csv(run / "val_predictions.csv"), pd.read_csv(base / "val_predictions.csv")
                out.append(ext.check(f"{tag}: validation images, order and labels identical to {ref_arm}", p[["filepath", "true"]].equals(q[["filepath", "true"]]), f"{len(p)} images"))
                c1, c2 = (json.loads((x / "split_manifest.json").read_text())["class_to_idx"] for x in (run, base))
                out.append(ext.check(f"{tag}: class order identical to {ref_arm}", c1 == c2))
                if REFERENCE_MIXING[model]:
                    t = pd.read_csv(run / "train_mixing.csv")
                    steps = -(-len(labels) // cfg["train"]["batch_size"])
                    out.append(ext.check(f"{tag}: mixing records cover every epoch with {steps} batches", (t["batches"] == steps).all() and len(t) == len(pd.read_csv(run / "history.csv"))))
    return out


def reference_logit_checks(roots) -> dict:
    """Repeats scripts/check_phase4wd_reference_logits.py (into a temporary file) and returns its result."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        argv = sys.argv
        sys.argv = ["check", "--out", str(Path(tmp) / "r.json"), *sum((["--ls-roots", str(r)] for r in roots), [])]
        try:
            REFCHK.main()
        finally:
            sys.argv = argv
        return json.loads((Path(tmp) / "r.json").read_text())


def fitting(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per run: minimum validation loss, its epoch, rise of the validation loss after the minimum, best validation macro-F1, last-epoch
    training loss / accuracy (train mode: mixing for EfficientNet-B0) and train-minus-validation loss at the best epoch
    (descriptive, ConvNeXt-Tiny only, see FIT_RULES). Paired differences against the reference with 95 % intervals and the rule outcome."""
    per = []
    for model, arms in runs.items():
        for arm in [reference_of(model), *arms_of(model)]:
            for seed, d in sorted(arms[arm].items()):
                h, m = pd.read_csv(d / "history.csv"), json.loads((d / "metrics.json").read_text())
                i_min = int(h.val_loss.idxmin())
                best = h[h.epoch == m["best_epoch"]].iloc[0]
                per.append({"model": model, "arm": arm, "seed": seed, "val_loss_min": float(h.val_loss.min()), "epoch_of_val_loss_min": int(h.epoch[i_min]),
                            "val_loss_last": float(h.val_loss.iloc[-1]), "val_loss_rise": float(h.val_loss.iloc[-1] - h.val_loss.min()),
                            "val_macro_f1_best": float(h.val_macro_f1.max()), "best_epoch": int(m["best_epoch"]), "epochs_run": int(m["epochs_run"]),
                            "train_loss_last": float(h.train_loss.iloc[-1]), "train_accuracy_last": float(h.train_accuracy.iloc[-1]),
                            "train_minus_val_loss_at_best": float(best.train_loss - best.val_loss) if REFERENCE_MIXING[model] is None else np.nan,
                            "train_accuracy_minus_val_accuracy_at_best": float(best.train_accuracy - best.val_accuracy) if REFERENCE_MIXING[model] is None else np.nan})
    per = pd.DataFrame(per)
    iv, verdicts = [], []
    for model in runs:
        ref = reference_of(model)
        for arm in arms_of(model):
            res = {}
            for col in ("val_loss_rise", "val_loss_min", "val_macro_f1_best", "epoch_of_val_loss_min", "best_epoch"):
                a = per[(per.arm == arm)].set_index("seed")[col]
                b = per[(per.arm == ref)].set_index("seed")[col]
                common = sorted(set(a.index) & set(b.index))
                d = np.array([a[s] - b[s] for s in common], dtype=float)
                if len(d) > 1:
                    r = ext_stats.paired_interval(d)
                    iv.append({"model": model, "arm": arm, "baseline": ref, "metric": col, **r})
                    res[col] = r
            def above(c):
                return c in res and res[c]["low"] > 0

            def below(c):
                return c in res and res[c]["high"] < 0
            verdicts.append({"model": model, "arm": arm, "baseline": ref,
                             "overfitting": "less" if below("val_loss_rise") else "more" if above("val_loss_rise") else "not distinguishable",
                             "underfitting_signs": bool(above("val_loss_min") and below("val_macro_f1_best"))})
    return per, pd.DataFrame(iv), pd.DataFrame(verdicts)


KINDS = ("weights", "head", "norm_scale", "bias", "layer_scale")


def parameter_kind(key: str, ndim: int) -> str | None:
    """Kind of a state_dict entry; None for buffers (batch statistics), which the optimiser never touches."""
    last = key.rsplit(".", 1)[-1]
    if last in ("running_mean", "running_var", "num_batches_tracked"):
        return None
    if key in ("classifier.weight", "head.fc.weight"):
        return "head"
    return "weights" if ndim > 1 else "bias" if last == "bias" else "layer_scale" if last == "gamma" else "norm_scale"


def treatment(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strength of the decay and weight norms of the best checkpoint. `shrink_*_pct`: percentage by which the decay ALONE would shrink every
    parameter up to the best / last epoch (gradient updates ignored). `norm_*`: L2 norm of all entries of one parameter kind.
    Second table: paired relative difference (percent) of the norms to the reference of the same seed."""
    import torch
    per = []
    for model, arms in runs.items():
        for arm in [reference_of(model), *arms_of(model)]:
            for seed, d in sorted(arms[arm].items()):
                cfg, m, h = yaml.safe_load((d / "config.yaml").read_text()), json.loads((d / "metrics.json").read_text()), pd.read_csv(d / "history.csv")
                steps = -(-m["n_train"] // cfg["train"]["batch_size"])
                value = cfg["train"]["weight_decay"]
                sq = dict.fromkeys(KINDS, 0.0)
                for k, v in torch.load(d / "best.pt", map_location="cpu", weights_only=True)["model_state"].items():
                    kind = parameter_kind(k, v.ndim)
                    if kind:
                        sq[kind] += float((v.double() ** 2).sum())
                pct = lambda lrs: 100 * (1 - np.exp(-wd.log_shrinkage(lrs, value, steps)))  # noqa: E731
                per.append({"model": model, "arm": arm, "seed": seed, "weight_decay": value, "lr_times_wd": cfg["train"]["lr"] * value, "steps_per_epoch": steps,
                            "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "shrink_to_best_pct": pct(h.lr[h.epoch <= m["best_epoch"]]),
                            "shrink_total_pct": pct(h.lr), **{f"norm_{k}": v ** 0.5 if v else np.nan for k, v in sq.items()}})
    per = pd.DataFrame(per)
    iv = []
    for model in runs:
        ref = per[per.arm == reference_of(model)].set_index("seed")
        for arm in arms_of(model):
            a = per[per.arm == arm].set_index("seed")
            common = sorted(set(a.index) & set(ref.index))
            for k in KINDS:
                d = np.array([100 * (a[f"norm_{k}"][s] / ref[f"norm_{k}"][s] - 1) for s in common])
                if len(d) > 1 and np.isfinite(d).all():
                    iv.append({"model": model, "arm": arm, "baseline": reference_of(model), "metric": f"norm_{k}_change_pct", **ext_stats.paired_interval(d)})
    return per, pd.DataFrame(iv)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase4wd", action="append", default=None)
    ap.add_argument("--phase4ls", action="append", default=None)
    ap.add_argument("--phase4", action="append", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backup", default=str(REPO / "results" / "kaggle_backup"))
    ap.add_argument("--ext-backup", default=str(REPO / "results" / "kaggle_backup_phase3_extension"))
    ap.add_argument("--subset", default=str(REPO / "configs" / "val_strict_subset.csv"))
    ap.add_argument("--split-dir", default=str(REPO / "splits" / "v2_grouped"))
    ap.add_argument("--descriptive-only", action="store_true")
    ap.add_argument("--skip-reference-check", action="store_true", help="stand-in dry run only: the reference logits are not those of Phase 4b")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists - choose a new folder, nothing is overwritten")
    roots = args.phase4wd or sorted(glob.glob(str(REPO / "results/kaggle_backup_phase4wd/*/kaggle_output/outputs_p4wd")))
    ls_roots = args.phase4ls or sorted(glob.glob(str(REPO / "results/kaggle_backup_phase4ls/*/kaggle_output/outputs_p4ls")))
    p4_roots = args.phase4 or sorted(glob.glob(str(REPO / "results/kaggle_backup_phase4/*_v*/kaggle_output/outputs_p4")))
    if not roots:
        raise SystemExit("no Phase-4d output folder found (--phase4wd)")
    gate = criteria_gate(REPO)
    if gate["status"] != "PASS":
        raise SystemExit(f"criteria file changed: {gate['detail']}")
    criteria = load_criteria(REPO)
    refchk = {"status": "SKIPPED (stand-in dry run)"} if args.skip_reference_check else reference_logit_checks(ls_roots)
    if refchk["status"] not in ("PASS", "SKIPPED (stand-in dry run)"):
        raise SystemExit(f"reference logits may not be reused: {refchk['problems']}")
    train_csv = Path(args.split_dir) / "train.csv"
    runs = {}
    for model in MODELS:
        runs[model] = {reference_of(model): reference_dirs(model, p4_roots, args.backup, args.ext_backup), **new_dirs(roots, model)}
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
    result = analyse(runs, args.subset, train_csv, {**criteria}, require_complete=not args.descriptive_only)
    out.mkdir(parents=True)
    for name in ("per_run", "descriptive", "paired_differences", "intervals", "sensitivity"):
        result[name].to_csv(out / f"{name}.csv", index=False)
    pc = [{"model": r["model"], "arm": r["arm"], "seed": r["seed"], "class": c, "metric": q, "value": float(v)}
          for r in all_rows for q in ("precision", "recall", "f1") for c, v in zip(r["class_names"], r["per_class"][q])]
    pd.DataFrame(pc).groupby(["model", "arm", "class", "metric"]).value.agg(["mean", "std", "median", "min", "max"]).reset_index().to_csv(out / "per_class.csv", index=False)
    per, rows = result["per_run"], []
    for model in MODELS:
        base = reference_of(model)
        for arm in arms_of(model):
            for st, seeds in SETS.items():
                seeds = [s for s in seeds if ((per.arm == arm) & (per.seed == s)).any() and ((per.arm == base) & (per.seed == s)).any()]
                for m in ls.INTERVAL_METRICS:
                    if len(seeds) < 2:
                        continue
                    d = np.array([per[(per.arm == arm) & (per.seed == s)][m].iloc[0] - per[(per.arm == base) & (per.seed == s)][m].iloc[0] for s in seeds])
                    rows.append({"model": model, "arm": arm, "baseline": base, "seed_set": st, "metric": m, **ext_stats.paired_interval(d)})
    pd.DataFrame(rows).to_csv(out / "intervals_by_seed_set.csv", index=False)
    dyn, curves = dynamics_ls(runs)
    dyn.to_csv(out / "training_dynamics.csv", index=False)
    # train accuracy per epoch is added to the curves (descriptive only)
    acc = pd.concat([pd.read_csv(d / "history.csv").assign(model=m, arm=a, seed=s)[["model", "arm", "seed", "epoch", "train_accuracy", "val_accuracy"]]
                     for m, arms in runs.items() for a, sd in arms.items() for s, d in sd.items()])
    acc = acc.groupby(["model", "arm", "epoch"]).agg(mean_train_accuracy=("train_accuracy", "mean"), mean_val_accuracy=("val_accuracy", "mean")).reset_index()
    curves.merge(acc, on=["model", "arm", "epoch"], how="left").to_csv(out / "curves_by_epoch.csv", index=False)
    fit_per, fit_iv, fit_v = fitting(runs)
    fit_per.to_csv(out / "fitting_per_run.csv", index=False)
    fit_iv.to_csv(out / "fitting_intervals.csv", index=False)
    fit_v.to_csv(out / "fitting_verdicts.csv", index=False)
    tr_per, tr_iv = treatment(runs)
    tr_per.to_csv(out / "treatment_per_run.csv", index=False)
    tr_iv.to_csv(out / "treatment_intervals.csv", index=False)
    errors, changes = error_tables(runs)
    errors.to_csv(out / "misclassified_images.csv", index=False)
    changes.to_csv(out / "image_changes.csv", index=False)
    cal_tables = calibration_analysis(runs, ls_roots, criteria, use_reference=True)
    for name, table in cal_tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "conditions.json").write_text(json.dumps(conds, indent=2))
    (out / "reference_logits_reuse.json").write_text(json.dumps(refchk, indent=1))
    (out / "decisions.json").write_text(json.dumps({"decisions": result["decisions"], "missing": result["missing"], "assumptions": result["assumptions"],
                                                    "criteria": criteria, "calibration_is_secondary": True, "fitting_rules": FIT_RULES,
                                                    "weight_decay": WEIGHT_DECAY, "reference_weight_decay": REFERENCE_WEIGHT_DECAY,
                                                    "reference_logits_reused_from_phase4b": refchk.get("status")}, indent=2, default=str))
    lines = ["# Phase 4d – weight decay, ten seeds (validation only)", ""]
    d = result["descriptive"]
    for model in MODELS:
        for arm in [reference_of(model), *arms_of(model)]:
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
            lines.append(f"- {ARCHITECTURES[dec['model']]['label']}: **{dec['selected'] or 'none (keep ' + reference_of(dec['model']) + ')'}** — {tests}")
        else:
            lines.append(f"- {ARCHITECTURES[dec['model']]['label']}: no decision ({dec['reason']})")
    lines += ["", "Fitting (descriptive, pre-declared rules):"]
    for r in fit_v.itertuples():
        lines.append(f"- {r.arm} − {r.baseline}: overfitting {r.overfitting}; underfitting signs: {'yes' if r.underfitting_signs else 'no'}")
    lines += ["", "Treatment check (descriptive): shrinkage by the decay alone up to the best epoch, and norm of the backbone weights of the best checkpoint:"]
    for (m, a), g in tr_per.groupby(["model", "arm"], sort=False):
        lines.append(f"- {a}: wd {g.weight_decay.iloc[0]:g}, shrinkage {g.shrink_to_best_pct.mean():.3g} % (total {g.shrink_total_pct.mean():.3g} %), norm {g.norm_weights.mean():.2f}")
    ci = cal_tables["calibration_intervals"]
    if len(ci):
        lines += ["", "Secondary (calibration, descriptive, never part of the decision), paired difference to the reference [95 % interval]:"]
        for r in ci[ci.metric.isin(["ece", "nll", "brier"])].itertuples():
            lines.append(f"- {r.arm} − {r.baseline}, {r.metric}: {r.mean:+.4f} [{r.low:+.4f}, {r.high:+.4f}], lower in {r.seeds_down}/{r.n}")
    lines += ["", f"Reference logits reused from Phase 4b: {refchk.get('status')}.",
              "Validation results only; supplementary to the pre-defined rule; 95 % intervals describe training variability on the fixed validation split.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
