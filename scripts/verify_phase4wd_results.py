"""Independent verification of the 60 runs of Phase 4d: 40 new weight-decay runs (W1-W4) and the 20 reused reference runs
(A2: EfficientNet-B0 + CutMix, C0: ConvNeXt-Tiny baseline; weight decay 1e-4), seeds 0-9, plus the secondary calibration analysis
the descriptive fitting analysis and the treatment check (weight norms of the checkpoints).

    .venv/bin/python -I scripts/verify_phase4wd_results.py --analysis results/phase4_wd/analysis --out results/phase4_wd/verification
        [--wd-root results/kaggle_backup_phase4wd] [--wd-folder efficientnet_b0=<folder> --wd-folder convnext_tiny=<folder>]
        [--ls-root results/kaggle_backup_phase4ls] [--stand-in]

Imports nothing from plant_seedlings. Adapted from scripts/verify_phase4ls_results.py (per-run recomputation of Phase 3, checkpoint /
log / overlay helpers of the Phase-3 extension, independent replay of the CutMix stream of Phase 4). New here: the weight-decay records
(values written down a second time, learning rates against the closed cosine form, weight norms read from the 60 checkpoints), the reuse of the Phase-4b recovered reference logits (manifest, SHA-256 of checkpoint /
predictions / logits, label flips, order), the own recomputation of the fitting tables and their pre-declared rules. Reads only.
--stand-in: PIPELINE TEST ONLY on a stand-in tree; skips the checks of Kaggle session artifacts (gates, logs, notebook sources) and says so.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P4V = load_module("verify_p4", "verify_phase4_results.py")
E3, V = P4V.E3, P4V.V
V.SEEDS = list(range(10))
SEEDS = list(range(10))
P4_BACKUP = REPO / "results" / "kaggle_backup_phase4"
# written down here a second time, from docs/phase4_weight_decay_plan.md (not imported)
WD = {"W1": 0.05, "W2": 0.5, "W3": 0.5, "W4": 5.0}
REF_WD = {"efficientnet_b0": 1e-4, "convnext_tiny": 1e-4}
STEPS_PER_EPOCH = 119  # ceil(3800 / 32)
NEWARMS = {"efficientnet_b0": ["W1", "W2"], "convnext_tiny": ["W3", "W4"]}
REF = {"efficientnet_b0": "A2", "convnext_tiny": "C0"}
MODEL_OF = {a: m for m, arms in NEWARMS.items() for a in arms} | {r: m for m, r in REF.items()}
CUTMIX = {"method": "cutmix", "alpha": 1.0, "prob": 0.5}
MIXING_OF = {"efficientnet_b0": CUTMIX, "convnext_tiny": None}
SUBDIR = "kaggle_output/outputs_p4wd"
LS_SUBDIR = "kaggle_output/outputs_p4ls"
ALLOWED = {"experiment_name", "train.weight_decay", "output.save_val_logits"}
N_BINS, CONF_BINS = 15, 20
CRITERIA_FILE = REPO / "configs/phase4_wd/selection_criteria.yaml"
CRITERIA_SHA = (REPO / "configs/phase4_wd/selection_criteria.sha256").read_text().split()[0]
CAL = ["ece", "nll", "brier", "mean_confidence", "confidence_correct", "confidence_wrong"]
AGG_TOL, CAL_TOL = 1e-9, 1e-9


def arms_all(model: str) -> list[str]:
    return [REF[model], *NEWARMS[model]]


# ------------------------------------------------------------------------------------------------ own calibration (naive)
def own_softmax(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def own_calibration(z, y) -> dict:
    """Loop implementation straight from the definitions (Guo et al. 2017): bins (b/15, (b+1)/15], NLL, Brier."""
    p = own_softmax(z)
    n = len(y)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    ece = 0.0
    for b in range(N_BINS):
        idx = [i for i in range(n) if b / N_BINS < conf[i] <= (b + 1) / N_BINS]
        if idx:
            acc = sum(pred[i] == y[i] for i in idx) / len(idx)
            ece += len(idx) / n * abs(acc - sum(conf[i] for i in idx) / len(idx))
    nll = -sum(math.log(p[i, y[i]]) for i in range(n)) / n
    brier = sum(sum((p[i, k] - (1.0 if k == y[i] else 0.0)) ** 2 for k in range(p.shape[1])) for i in range(n)) / n
    ok = [pred[i] == y[i] for i in range(n)]
    cc = [conf[i] for i in range(n) if ok[i]]
    cw = [conf[i] for i in range(n) if not ok[i]]
    return {"ece": ece, "nll": nll, "brier": brier, "mean_confidence": sum(conf) / n,
            "confidence_correct": sum(cc) / len(cc) if cc else float("nan"), "confidence_wrong": sum(cw) / len(cw) if cw else float("nan"),
            "accuracy": sum(ok) / n, "n": n, "n_wrong": len(cw)}


# ------------------------------------------------------------------------------------------------ locating runs
def folders_of(root: Path, overrides: dict, tag: str) -> dict[str, str]:
    out = {}
    for model in NEWARMS:
        if model in overrides:
            out[model] = overrides[model]
            continue
        found = sorted(p.name for p in root.glob(f"{model}_{tag}_v*") if p.is_dir())
        if len(found) != 1:
            raise SystemExit(f"{root}: expected exactly one {model}_{tag}_v<K> folder, found {found}; pass --{tag}-folder {model}=<folder>")
        out[model] = found[0]
    return out


def run_path(arm: str, seed: int, ctx: dict) -> Path:
    model = MODEL_OF[arm]
    lr = V.ARCH[model]["lr"]
    if arm in WD:
        return ctx["root"] / ctx["folders"][model] / SUBDIR / "runs" / arm / model / f"lr{lr:g}_seed{seed}"
    if arm == "A2":
        return ctx["p4"] / "efficientnet_b0_v3/kaggle_output/outputs_p4/runs/A2/efficientnet_b0" / f"lr{lr:g}_seed{seed}"
    return V.run_dir(ctx["backup"], arm, model, seed) if seed < 3 else E3.ext_run_dir(ctx["ext3"], arm, model, seed)


def labels_of(r: dict) -> np.ndarray:
    idx = {c: i for i, c in enumerate(r["names"])}
    return r["pred"]["true"].map(idx).to_numpy()


def logits_path(arm: str, model: str, seed: int, r: dict, ctx: dict) -> Path:
    if arm in WD:
        return r["dir"] / "val_logits.npy"
    return ctx["lsroot"] / ctx["lsfolders"][model] / LS_SUBDIR / "reference_logits" / REF[model] / model / f"seed{seed}" / "val_logits.npy"


# ------------------------------------------------------------------------------------------------ checks
def check_matrix(runs: dict, ctx: dict, ck) -> None:
    g = "run matrix"
    ck.add(g, "exactly 60 runs: 6 configurations x seeds 0-9, each once; 40 of them new",
           len(runs) == 60 and set(runs) == {(a, s) for m in NEWARMS for a in arms_all(m) for s in SEEDS} and sum(a in WD for a, _ in runs) == 40)
    for model in NEWARMS:
        root = ctx["root"] / ctx["folders"][model] / SUBDIR
        found = sorted(str(p.parent.relative_to(root)) for p in (root / "runs").rglob("best.pt"))
        want = sorted(f"runs/{a}/{model}/lr{V.ARCH[model]['lr']:g}_seed{s}" for a in NEWARMS[model] for s in SEEDS)
        ck.add(g, f"{model}: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint)", found == want, sorted(set(found) ^ set(want)))
    for name in ("best.pt", "val_predictions.csv", "history.csv"):
        ck.add(g, f"60 different {name} files (no run copied or repeated)", len({V.sha(r["dir"] / name) for r in runs.values()}) == 60)
    ck.add(g, "40 different val_logits.npy files among the new runs", len({V.sha(r["dir"] / "val_logits.npy") for (a, _), r in runs.items() if a in WD}) == 40)


def check_conditions(runs: dict, ctx: dict, ck) -> None:
    g = "experimental conditions"
    first = json.loads((V.run_dir(ctx["backup"], "B0", "efficientnet_b0", 0) / "environment.json").read_text())
    libs = ("python", "torch", "torchvision", "timm", "numpy", "sklearn", "cuda_version", "cudnn_version", "device")
    for (arm, seed), r in runs.items():
        tag, model = f"{arm} seed {seed}", r["model"]
        ck.add(g, f"{tag}: library versions and GPU = B0 seed 0", all(r["env"][k] == first[k] for k in libs), {k: r["env"][k] for k in libs if r["env"][k] != first[k]} or "identical")
        cfg = r["config"]
        if arm in WD:
            ref = runs[(REF[model], seed)]
            a, b = V.flat(cfg), V.flat(ref["config"])
            diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
            ck.add(g, f"{tag}: resolved config differs from {REF[model]} only by name, weight decay and the logits flag", set(diff) == ALLOWED, diff)
            ck.add(g, f"{tag}: AdamW weight decay = {WD[arm]:g} (written down independently), cosine schedule, no dropout, no drop path, no label smoothing, no balancing, mixing = {MIXING_OF[model]}",
                   cfg["train"]["weight_decay"] == WD[arm] and cfg["train"]["optimizer"] == "adamw" and cfg["train"]["scheduler"] == "cosine" and cfg["model"]["dropout"] == 0 and "drop_path_rate" not in cfg["model"] and not cfg["train"].get("label_smoothing")
                   and not cfg.get("balancing") and cfg.get("mixing") == MIXING_OF[model] and cfg["output"].get("save_val_logits") is True)
            ck.add(g, f"{tag}: validation files, order and labels = {REF[model]}", r["pred"][["filepath", "true"]].equals(ref["pred"][["filepath", "true"]]))
            ck.add(g, f"{tag}: no balancing record", not (r["dir"] / "balancing.json").is_file())
        else:
            ck.add(g, f"{tag}: reference has AdamW weight decay {REF_WD[model]:g}, no dropout, no drop path, no label smoothing, no balancing, mixing = {MIXING_OF[model]}",
                   cfg["train"]["weight_decay"] == REF_WD[model] and cfg["train"]["optimizer"] == "adamw" and cfg["model"].get("dropout") == 0 and "drop_path_rate" not in cfg["model"] and cfg["train"]["label_smoothing"] == 0 and not cfg.get("balancing") and cfg.get("mixing") == MIXING_OF[model] and "label_smoothing" not in r["metrics"]
                   and not (r["dir"] / "balancing.json").is_file())


def check_integrity(runs: dict, ref: dict, ck) -> None:
    g = "integrity and identity"
    first = runs[("A2", 0)]
    fm = json.loads((first["dir"] / "split_manifest.json").read_text())
    for (arm, seed), r in runs.items():
        tag = f"{arm} seed {seed}"
        man = json.loads((r["dir"] / "split_manifest.json").read_text())
        ck.add(g, f"{tag}: class mapping, fingerprint and file list identical to A2 seed 0", man["class_to_idx"] == fm["class_to_idx"] and man["fingerprint_sha256"] == V.FP and r["names"] == first["names"])
        ck.add(g, f"{tag}: 950 validation samples identical and in the same order as in all runs", r["pred"][["filepath", "true"]].equals(first["pred"][["filepath", "true"]]))
        p = r["pred"]["prob_max"].to_numpy()
        ck.add(g, f"{tag}: top-class probabilities finite and within [1/12, 1]", bool(np.isfinite(p).all() and (p >= 1 / 12 - 1e-6).all() and (p <= 1 + 1e-6).all()))
        if arm not in WD:
            continue
        info = json.loads((r["dir"] / "run_complete.json").read_text())
        bad = [n for n, h in info["files"].items() if not (r["dir"] / n).is_file() or V.sha(r["dir"] / n) != h]
        need = {"best.pt", "val_predictions.csv", "metrics.json", "config.yaml", "val_logits.npy"} | ({"mixing.json", "train_mixing.csv"} if MIXING_OF[r["model"]] else set())
        ck.add(g, f"{tag}: all {len(info['files'])} files equal the SHA-256 recorded on Kaggle at completion",
               not bad and (info["model"], info["arm"], info["seed"]) == (r["model"], arm, seed) and need <= set(info["files"]), bad)


def check_decay_records(runs: dict, ck) -> None:
    g = "weight-decay records"
    for (arm, seed), r in runs.items():
        h = r["history"]
        cos = [0.5 * V.ARCH[r["model"]]["lr"] * (1 + math.cos(math.pi * (e - 1) / 30)) for e in h.epoch]
        ck.add(g, f"{arm} seed {seed}: learning rate of every epoch = closed cosine form from the initial rate over 30 epochs", bool(np.allclose(h.lr, cos, rtol=1e-9, atol=1e-15)), f"{len(h)} epochs")
        if arm not in WD:
            continue
        tag, model, d, m = f"{arm} seed {seed}", r["model"], r["dir"], r["metrics"]
        ck.add(g, f"{tag}: metrics.json records the learning rate of the configuration and no label smoothing", m["lr"] == V.ARCH[model]["lr"] and "label_smoothing" not in m)
        mix = MIXING_OF[model]
        if mix:
            info = json.loads((d / "mixing.json").read_text())
            ck.add(g, f"{tag}: mixing.json = CutMix alpha 1, probability 0.5, no label smoothing",
                   (info["method"], info["alpha"], info["prob"]) == ("cutmix", 1.0, 0.5) and not info.get("label_smoothing") and m.get("mixing") == "cutmix")
            t = pd.read_csv(d / "train_mixing.csv")
            sim = P4V.replay(seed, "cutmix", int(m["epochs_run"]))
            ok = len(t) == len(sim) and all(
                row.batches == s["batches"] and row.mixed_batches == s["mixed_batches"]
                and (np.isnan(s["mean_lambda"]) and np.isnan(row.mean_lambda) or abs(row.mean_lambda - s["mean_lambda"]) < 1e-9)
                and (np.isnan(s["mean_minor_share"]) and np.isnan(row.mean_minor_share) or abs(row.mean_minor_share - s["mean_minor_share"]) < 1e-9)
                for row, s in zip(t.itertuples(), sim))
            ck.add(g, f"{tag}: train_mixing.csv = independent numpy replay of the CutMix stream in every epoch", ok, f"{len(t)} epochs")
        else:
            ck.add(g, f"{tag}: no mixing record in a run without mixing", not (d / "mixing.json").is_file() and not (d / "train_mixing.csv").is_file() and "mixing" not in m)


def check_logits(runs: dict, ctx: dict, ck) -> dict:
    g = "validation logits"
    own = {}
    for (arm, seed), r in runs.items():
        tag, model = f"{arm} seed {seed}", r["model"]
        f = logits_path(arm, model, seed, r, ctx)
        if not f.is_file():
            ck.add(g, f"{tag}: logits file present ({'run folder' if arm in WD else 'recovered reference logits'})", False, str(f))
            continue
        z, y = np.load(f), labels_of(r)
        ok_shape = z.shape == (950, 12) and z.dtype == np.float32 and bool(np.isfinite(z).all())
        ck.add(g, f"{tag}: logits are float32 [950, 12] and finite", ok_shape, f"{z.dtype} {z.shape}")
        if not ok_shape:
            continue
        flips = int((z.argmax(1) != r["pred"]["pred"].map({c: i for i, c in enumerate(r["names"])}).to_numpy()).sum())
        limit = 0 if arm in WD else 2
        ck.add(g, f"{tag}: argmax of the logits = saved predictions ({flips} different labels; at most {limit})", flips <= limit)
        mp = own_softmax(z).max(1)
        diff = float(np.abs(mp - r["pred"]["prob_max"].to_numpy()).max())
        ck.add(g, f"{tag}: top probability of the logits = prob_max of val_predictions.csv (largest difference {diff:.2e}; limit {1e-4 if arm in WD else 1e-2})", diff <= (1e-4 if arm in WD else 1e-2))
        own[(arm, seed)] = own_calibration(z, y)
        if arm in WD:
            ck.add(g, f"{tag}: hard-label NLL of the logits = validation loss of metrics.json and of the best history row (eval mode)",
                   abs(own[(arm, seed)]["nll"] - r["metrics"]["val_loss"]) < 1e-4 and abs(float(r["history"].loc[r["history"].epoch == r["metrics"]["best_epoch"], "val_loss"].iloc[0]) - r["metrics"]["val_loss"]) < 1e-4,
                   f"{own[(arm, seed)]['nll']:.6f} vs {r['metrics']['val_loss']:.6f}")
            ck.add(g, f"{tag}: accuracy of the logits = accuracy of metrics.json", abs(own[(arm, seed)]["accuracy"] - r["metrics"]["val_accuracy"]) < 1e-12)
    return own


def check_reference_logits(runs: dict, ctx: dict, ck) -> None:
    g = "reused reference logits (Phase 4b)"
    for model in NEWARMS:
        arm, mf = REF[model], ctx["lsroot"] / ctx["lsfolders"][model] / LS_SUBDIR / "reference_logits_manifest.json"
        if not mf.is_file():
            ck.add(g, f"{model}: reference_logits_manifest.json present", False, str(mf))
            continue
        man = json.loads(mf.read_text())
        ck.add(g, f"{model}: manifest declares reference {arm}, all runs consistent, 10 seeds", man["reference_arm"] == arm and man["all_ok"] is True
               and sorted(e["seed"] for e in man["runs"]) == SEEDS and man["model"] == model)
        for e in man["runs"]:
            seed, r = e["seed"], runs[(arm, e["seed"])]
            f = logits_path(arm, model, seed, r, ctx)
            tag = f"{arm} seed {seed}"
            ck.add(g, f"{tag}: manifest checkpoint SHA-256 = best.pt of the verified reference run in the local backup", e["checkpoint_sha256"] == V.sha(r["dir"] / "best.pt"))
            ck.add(g, f"{tag}: manifest SHA-256 of the saved predictions = local val_predictions.csv", e["saved_predictions_sha256"] == V.sha(r["dir"] / "val_predictions.csv"))
            ck.add(g, f"{tag}: manifest SHA-256 of the logits = file in the backup", f.is_file() and e["logits_sha256"] == V.sha(f))
            if not f.is_file():
                continue
            z = np.load(f)
            flips = int((z.argmax(1) != r["pred"]["pred"].map({c: i for i, c in enumerate(r["names"])}).to_numpy()).sum())
            diff = float(np.abs(own_softmax(z).max(1) - r["pred"]["prob_max"].to_numpy()).max())
            ck.add(g, f"{tag}: recomputed label flips ({flips}) <= 2, probability difference ({diff:.2e}) <= 0.01 and equal to the manifest",
                   flips <= 2 and diff <= 0.01 and e["label_flips"] == flips and abs(e["max_prob_max_difference"] - diff) < 1e-5 and e["ok"] and e["true_labels_ok"] and e["same_validation_files"])


def aggregate(runs: dict) -> dict:
    desc, paired, intervals, sens = {}, {}, {}, {}
    for model in NEWARMS:
        for arm in arms_all(model):
            for m in V.METRICS:
                v = np.array([runs[(arm, s)]["values"][m] for s in SEEDS], float)
                desc[(arm, m)] = {"n": 10, "mean": math.fsum(v) / 10, "sd": float(v.std(ddof=1)), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
        for arm in NEWARMS[model]:
            for m in V.METRICS:
                d = np.array([runs[(arm, s)]["values"][m] - runs[(REF[model], s)]["values"][m] for s in SEEDS], float)
                paired[(arm, m)] = dict(zip(SEEDS, d.tolist()))
                mean, sd = math.fsum(d) / 10, float(d.std(ddof=1))
                half = float(stats.t.ppf(0.975, 9)) * sd / math.sqrt(10)
                intervals[(arm, m)] = {"mean": mean, "low": mean - half, "high": mean + half, "seeds_up": int((d > 1e-12).sum()), "seeds_down": int((d < -1e-12).sum())}
                loo = np.array([np.delete(d, i).mean() for i in range(10)])
                sens[(arm, m)] = {"median": float(np.median(d)), "leave_one_out_min": float(loo.min()), "leave_one_out_max": float(loo.max())}
    return {"desc": desc, "paired": paired, "intervals": intervals, "sens": sens}


def decide(agg: dict, crit: dict) -> dict:
    out = {}
    for model in NEWARMS:
        verdicts = {}
        for arm in NEWARMS[model]:
            d = lambda m: list(agg["paired"][(arm, m)].values())  # noqa: E731
            gain = math.fsum(d("val_macro_f1")) / 10
            tests = {"mean_gain": gain >= crit["min_mean_gain"] - 1e-12, "positive_seeds": sum(x > 1e-12 for x in d("val_macro_f1")) >= crit["min_positive_seeds"],
                     "accuracy_guard": math.fsum(d("val_accuracy")) / 10 >= -crit["max_accuracy_drop"] - 1e-12, "strict_guard": math.fsum(d("strict_macro_f1")) / 10 >= crit["min_strict_gain"] - 1e-12}
            q = all(tests.values())
            verdicts[arm] = {"mean_gain": gain, "tests": tests, "qualifies": q, "fragile": bool(q and agg["sens"][(arm, "val_macro_f1")]["leave_one_out_min"] < crit["min_mean_gain"])}
        ok = [a for a in NEWARMS[model] if verdicts[a]["qualifies"]]
        winner = None
        if ok:
            mean = lambda a, m: agg["desc"][(a, m)]["mean"]  # noqa: E731
            best = max(mean(a, "val_macro_f1") for a in ok)
            close = [a for a in ok if best - mean(a, "val_macro_f1") < crit["min_mean_gain"]]
            # tie rule: higher Black-grass F1, then the smaller epsilon (the order of NEWARMS)
            winner = max(close, key=lambda a: (round(mean(a, "black_grass_f1"), 12), -NEWARMS[model].index(a)))
        out[model] = {"verdicts": verdicts, "selected": winner}
    return out


def check_analysis(analysis: Path, runs, agg, decisions, own_cal_runs, ck) -> None:
    g = "cross-check of the analysis files"
    per = pd.read_csv(analysis / "per_run.csv")
    bad = [(r.arm, r.seed, m) for r in per.itertuples() for m in V.METRICS if abs(getattr(r, m) - runs[(r.arm, r.seed)]["values"][m]) > 1e-12]
    ck.add(g, f"per_run.csv: 60 rows x {len(V.METRICS)} metrics", len(per) == 60 and not bad, bad[:5])
    d = pd.read_csv(analysis / "descriptive.csv")
    bad = [(r.arm, r.metric, f) for r in d.itertuples() for f in ("mean", "sd", "median", "min", "max") if abs(getattr(r, f) - agg["desc"][(r.arm, r.metric)][f]) > AGG_TOL]
    ck.add(g, "descriptive.csv: mean, SD, median, minimum, maximum of every configuration and metric", len(d) == 6 * len(V.METRICS) and not bad, bad[:5])
    iv = pd.read_csv(analysis / "intervals.csv")
    bad = [(r.arm, r.metric, f) for r in iv.itertuples() for f in ("mean", "low", "high", "seeds_up", "seeds_down") if abs(getattr(r, f) - agg["intervals"][(r.arm, r.metric)][f]) > AGG_TOL]
    ck.add(g, "intervals.csv: mean paired difference, 95 % interval, seeds higher / lower", len(iv) == 4 * 12 and not bad, bad[:5])
    sn = pd.read_csv(analysis / "sensitivity.csv")
    bad = [(r.arm, r.metric) for r in sn.itertuples() if any(abs(getattr(r, f) - agg["sens"][(r.arm, r.metric)][f]) > AGG_TOL for f in ("median", "leave_one_out_min", "leave_one_out_max"))]
    ck.add(g, "sensitivity.csv: median and leave-one-seed-out range", len(sn) == 4 * 12 and not bad, bad[:5])
    pd_ = pd.read_csv(analysis / "paired_differences.csv")
    bad = [r for r in pd_.itertuples() if abs(r.difference - agg["paired"][(r.arm, r.metric)][r.seed]) > AGG_TOL]
    ck.add(g, "paired_differences.csv: every per-seed difference", len(pd_) == 4 * 12 * 10 and not bad)
    dec = json.loads((analysis / "decisions.json").read_text())
    ck.add(g, "analysis reports no missing run and marks calibration as secondary", dec["missing"] == [] and dec.get("calibration_is_secondary") is True)
    for dd in dec["decisions"]:
        own = decisions[dd["model"]]
        same = dd["decided"] and dd["selected"] == own["selected"] and all(v["tests"] == own["verdicts"][a]["tests"] and v["qualifies"] == own["verdicts"][a]["qualifies"]
                                                                          and v["fragile"] == own["verdicts"][a]["fragile"] and abs(v["mean_gain"] - own["verdicts"][a]["mean_gain"]) < AGG_TOL
                                                                          for a, v in dd["verdicts"].items())
        ck.add(g, f"decision {dd['model']} = own application of the pre-defined rule (incl. the fragility flag)", same, own["selected"])
    ck.add(g, "2 decisions (one per architecture)", len(dec["decisions"]) == 2)
    # ---- secondary calibration analysis, recomputed with the naive implementation
    g = "calibration analysis (secondary)"
    cp = pd.read_csv(analysis / "calibration_per_run.csv")
    bad = [(r.arm, r.seed, f) for r in cp.itertuples() for f in CAL + ["accuracy", "n_wrong"]
           if (r.arm, r.seed) not in own_cal_runs or not np.isclose(getattr(r, f), own_cal_runs[(r.arm, r.seed)][f], rtol=0, atol=CAL_TOL, equal_nan=True)]
    ck.add(g, "calibration_per_run.csv: ECE (15 bins), NLL, Brier, confidences of every run = own naive implementation", len(cp) == len(own_cal_runs) == 60 and not bad, bad[:5])
    cd = pd.read_csv(analysis / "calibration_descriptive.csv")
    bad = []
    for r in cd.itertuples():
        v = np.array([own_cal_runs[(r.arm, s)][r.metric] for s in SEEDS], float)
        v = v[np.isfinite(v)]
        for f, x in (("mean", v.mean()), ("sd", v.std(ddof=1)), ("median", np.median(v)), ("min", v.min()), ("max", v.max())):
            if abs(getattr(r, f) - x) > CAL_TOL:
                bad.append((r.arm, r.metric, f))
    ck.add(g, "calibration_descriptive.csv: mean, SD, median, min, max per arm", len(cd) == 6 * 7 and not bad, bad[:5])
    ci = pd.read_csv(analysis / "calibration_intervals.csv")
    bad = []
    for r in ci.itertuples():
        dv = np.array([own_cal_runs[(r.arm, s)][r.metric] - own_cal_runs[(r.baseline, s)][r.metric] for s in SEEDS])
        half = float(stats.t.ppf(0.975, 9)) * dv.std(ddof=1) / math.sqrt(10)
        for f, x in (("mean", dv.mean()), ("low", dv.mean() - half), ("high", dv.mean() + half), ("seeds_up", (dv > 1e-12).sum()), ("seeds_down", (dv < -1e-12).sum())):
            if abs(getattr(r, f) - x) > CAL_TOL:
                bad.append((r.arm, r.metric, f))
    ck.add(g, "calibration_intervals.csv: paired difference to the reference with 95 % t-interval", len(ci) == 4 * len(CAL) and not bad and all(r.baseline == REF[MODEL_OF[r.arm]] for r in ci.itertuples()), bad[:5])
    cpd = pd.read_csv(analysis / "calibration_paired_differences.csv")
    bad = [r for r in cpd.itertuples() if abs(r.difference - (own_cal_runs[(r.arm, r.seed)][r.metric] - own_cal_runs[(r.baseline, r.seed)][r.metric])) > CAL_TOL]
    ck.add(g, "calibration_paired_differences.csv: every per-seed difference", len(cpd) == 4 * len(CAL) * 10 and not bad)
    rel = pd.read_csv(analysis / "calibration_reliability.csv")
    ck.add(g, "calibration_reliability.csv: 15 bins x 6 arms", len(rel) == 6 * N_BINS and set(rel.bin) == set(range(N_BINS)))
    ck.add(g, "calibration analysis never enters the decision (decisions.json is built from the primary metrics only)", dec.get("calibration_is_secondary") is True)


def check_pooled_reliability(analysis: Path, runs: dict, ctx: dict, ck) -> None:
    g = "calibration analysis (secondary)"
    rel, hist = pd.read_csv(analysis / "calibration_reliability.csv"), pd.read_csv(analysis / "calibration_confidence_hist.csv")
    bad_rel, bad_hist = [], []
    for model in NEWARMS:
        for arm in arms_all(model):
            zs = np.concatenate([np.load(logits_path(arm, model, s, runs[(arm, s)], ctx)) for s in SEEDS])
            ys = np.concatenate([labels_of(runs[(arm, s)]) for s in SEEDS])
            p = own_softmax(zs)
            conf, ok = p.max(1), p.argmax(1) == ys
            sub = rel[(rel.arm == arm) & (rel.model == model)].sort_values("bin")
            for b, row in zip(range(N_BINS), sub.itertuples()):
                m = (conf > b / N_BINS) & (conf <= (b + 1) / N_BINS)
                want_acc = ok[m].mean() if m.any() else float("nan")
                want_conf = conf[m].mean() if m.any() else float("nan")
                if row.count != int(m.sum()) or not (np.isclose(row.accuracy, want_acc, atol=CAL_TOL, equal_nan=True) and np.isclose(row.mean_confidence, want_conf, atol=CAL_TOL, equal_nan=True)):
                    bad_rel.append((arm, b))
            edges = np.linspace(0, 1, CONF_BINS + 1)
            for correct in (True, False):
                counts, _ = np.histogram(conf[ok == correct], bins=edges)
                got = hist[(hist.arm == arm) & (hist.model == model) & (hist.correct == correct)].sort_values("lower")["count"].to_numpy()
                if not np.array_equal(got, counts):
                    bad_hist.append((arm, correct))
    ck.add(g, "calibration_reliability.csv: pooled counts, accuracy and mean confidence of every bin of every arm = own recomputation from the logits", not bad_rel, bad_rel[:5])
    ck.add(g, "calibration_confidence_hist.csv: counts of correct and wrong predictions per confidence bin", not bad_hist, bad_hist[:5])


def check_kaggle(runs: dict, ctx: dict, ck) -> dict:
    g, info = "Kaggle gates, logs and sources", {}
    for model in NEWARMS:
        folder = ctx["folders"][model]
        base, out = ctx["root"] / folder, ctx["root"] / folder / SUBDIR
        gates, pre = (json.loads((out / n).read_text()) for n in ("gates/gates.json", "preflight.json"))
        npass = lambda rows: sum(c["status"] == "PASS" for c in rows)  # noqa: E731
        ck.add(g, f"{model}: start gates all PASS", gates["overall"] == "PASS" and npass(gates["checks"]) == len(gates["checks"]) > 8, f"{npass(gates['checks'])}/{len(gates['checks'])}")
        ck.add(g, f"{model}: real-GPU pre-flight all PASS", pre["overall"] == "PASS" and npass(pre["checks"]) == len(pre["checks"]) > 20 and "cuda" in str(pre.get("device", "")).lower() or "Tesla T4" in str(pre.get("device", "")),
               f"{npass(pre['checks'])}/{len(pre['checks'])}, {pre.get('device')}")
        text = " ".join(f"{c['check']} {c['detail']}" for c in gates["checks"])
        rev, digest = E3.WEIGHTS[model]
        ck.add(g, f"{model}: gate record shows the recorded pretrained commit and weight SHA-256", rev in text and digest in text)
        ck.add(g, f"{model}: gate record shows the locked Phase-4d criteria hash", CRITERIA_SHA[:16] in text)
        slug = next(iter(sorted((base / "kaggle_output").glob("*.log"))), None)
        log = "".join(r["data"] for r in json.loads(slug.read_text())) if slug else ""
        total = re.search(r"RUN STATUS: ALL 20 RUNS COMPLETE AND VERIFIED \| total ([\d.]+) h", log)
        ck.add(g, f"{model}: final line 'ALL 20 RUNS COMPLETE AND VERIFIED'", bool(total))
        bad = [x for x in ("[failed]", "[not_started]", "Traceback (most recent call last)") if x in log]
        ck.add(g, f"{model}: no failed or unstarted run and no traceback in the log", not bad, bad)
        gm = re.search(r"\[gates passed after ([\d.]+) min\]", log)
        info[model] = {"session_hours": float(total[1]) if total else None, "gate_minutes": float(gm[1]) if gm else None, "unit_tests": re.findall(r"(\d+) passed", log)}
        status = json.loads((out / "status.json").read_text())
        ck.add(g, f"{model}: status.json: 20 jobs, all completed or resumed, none failed", set(status["summary"]) <= {"completed", "resumed"} and sum(status["summary"].values()) == 20, status["summary"])
        ck.add(g, f"{model}: no set-aside (failed) attempt in the output", not (out / "failed").exists())
        parts = re.split(r"===== (W\d)\s+(\S+)\s+seed=(\d) =====", log)
        seen = []
        for i in range(1, len(parts), 4):
            arm, seed, body = parts[i], int(parts[i + 2]), parts[i + 3]
            ok, n = E3.log_matches(body, runs[(arm, seed)])
            seen.append((arm, seed))
            ck.add(g, f"{arm} seed {seed}: notebook log epoch lines and final line = history.csv / metrics.json", ok, f"{n} epochs")
        ck.add(g, f"{model}: log has one block per new run", sorted(seen) == sorted((a, s) for a in NEWARMS[model] for s in SEEDS), len(seen))
        for a in NEWARMS[model]:
            for s in SEEDS:
                ok, _ = E3.log_matches((runs[(a, s)]["dir"] / "train.log").read_text(), runs[(a, s)])
                ck.add(g, f"{a} seed {s}: train.log = history.csv / metrics.json", ok)
        csv_ = pd.read_csv(out / "runs.csv")
        ck.add(g, f"{model}: runs.csv of the notebook = independently recomputed values", len(csv_) == 20 and all(
            abs(r.val_accuracy - runs[(r.arm, r.seed)]["values"]["val_accuracy"]) < 1e-12 and abs(r.val_macro_f1 - runs[(r.arm, r.seed)]["values"]["val_macro_f1"]) < 1e-12
            and r.best_epoch == runs[(r.arm, r.seed)]["values"]["best_epoch"] for r in csv_.itertuples()))
        meta = json.loads((base / "notebook_source/kernel-metadata.json").read_text())
        ck.add(g, f"{model}: notebook private, pinned Docker image, T4, code dataset and competition inputs", meta["is_private"] and meta["docker_image"] == E3.IMAGE
               and meta["machine_shape"] == "NvidiaTeslaT4" and "leonhirschpeck/plant-seedlings-code" in meta["dataset_sources"]
               and meta["competition_sources"] == ["plant-seedlings-classification"], meta["id"])
        known = {"leonhirschpeck/notebook428cc7fd3f", "leonhirschpeck/psc-p4-efficientnet-b0-mixup-cutmix", "leonhirschpeck/psc-p3ext-convnext-tiny-seeds-3-9"}
        ck.add(g, f"{model}: attached notebook sources are only the earlier verified reference notebooks ({sorted(meta.get('kernel_sources', []))})", set(meta.get("kernel_sources", [])) <= known)
        local = next(iter(sorted((REPO / "notebooks/phase4_wd").glob(f"*{model}*.ipynb"))), None)
        pulled = next((base / "notebook_source").glob("*.ipynb"))
        ck.add(g, f"{model}: executed notebook source = prepared local notebook (all cells)", local is not None and E3.cells(pulled) == E3.cells(local), local)
        files = V.overlay_files(ctx["root"], folder)
        differ = [n for n, b in files.items() if not (REPO / n).is_file() or (REPO / n).read_bytes() != b]
        ck.add(g, f"{model}: all {len(files)} code/config files embedded in the executed notebook = repository files", bool(files) and not differ, differ)
    return info


def check_earlier_artifacts(ctx: dict, stand_in: bool, ck) -> None:
    g = "earlier artifacts"
    snap_file = REPO / "results/phase4_wd/preparation/files_before_the_runs_sha256.json"
    if snap_file.is_file():
        snap = json.loads(snap_file.read_text())
        snap = snap.get("files", snap)
        addendum = snap_file.with_name("files_after_report_additions_sha256.json")  # documented post-run changes of report/verifier code; the snapshot itself is not modified
        fix = json.loads(addendum.read_text())["files"] if addendum.is_file() else {}
        changed = [k for k, h in snap.items() if not (REPO / k).is_file()
                   or V.sha(REPO / k) != (fix[k]["sha256_after_fix"] if k in fix else h if isinstance(h, str) else h["sha256"])]
        ck.add(g, f"all {len(snap)} files recorded before the Phase-4d runs (results, backups, reports, code, assets) are unchanged", not changed, changed[:10])
    else:
        ck.add(g, "snapshot of the project files before the Phase-4d runs exists", stand_in, "missing" + (" (stand-in dry run: not applicable)" if stand_in else ""))
    for root, name, what in ((P4_BACKUP, "MANIFEST_PHASE4.csv", "Phase-4 backup (the 20 A2 and 10 C0 reference runs of Phase 4 among them)"),
                             (ctx["lsroot"], "MANIFEST_PHASE4LS.csv", "Phase-4b backup (the reused reference logits among them)"),
                             (REPO / "results" / "kaggle_backup_phase4do", "MANIFEST_PHASE4DO.csv", "Phase-4c backup")):
        manifest = root / name
        if manifest.is_file():
            rows = list(csv.DictReader(open(manifest, newline="")))
            bad = [r["relative_path"] for r in rows if not (root / r["relative_path"]).is_file() or V.sha(root / r["relative_path"]) != r["sha256"]]
            ck.add(g, f"{what} unchanged: {len(rows) - len(bad)}/{len(rows)} files equal their manifest SHA-256", not bad and bool(rows), bad[:5])
        else:
            ck.add(g, f"{name} present", False, str(manifest))


def check_fitting(analysis: Path, runs: dict, ck) -> None:
    """Own recomputation of fitting_per_run.csv / fitting_intervals.csv / fitting_verdicts.csv from history.csv and metrics.json, and
    of the pre-declared rules (written down here a second time): less / more overfitting = paired difference of (last minus minimum
    validation loss) with the 95 % interval below / above zero; underfitting signs = minimum validation loss higher AND best validation
    macro-F1 lower, both intervals excluding zero."""
    g = "fitting analysis (descriptive)"
    own = {}
    for (arm, seed), r in runs.items():
        h, m = r["history"], r["metrics"]
        best = h[h.epoch == m["best_epoch"]].iloc[0]
        nomix = MIXING_OF[r["model"]] is None
        own[(arm, seed)] = {"val_loss_min": float(h.val_loss.min()), "epoch_of_val_loss_min": int(h.epoch.iloc[int(np.argmin(h.val_loss.to_numpy()))]),
                            "val_loss_last": float(h.val_loss.iloc[-1]), "val_loss_rise": float(h.val_loss.iloc[-1] - h.val_loss.min()),
                            "val_macro_f1_best": float(h.val_macro_f1.max()), "best_epoch": int(m["best_epoch"]), "epochs_run": int(m["epochs_run"]),
                            "train_loss_last": float(h.train_loss.iloc[-1]), "train_accuracy_last": float(h.train_accuracy.iloc[-1]),
                            "train_minus_val_loss_at_best": float(best.train_loss - best.val_loss) if nomix else float("nan"),
                            "train_accuracy_minus_val_accuracy_at_best": float(best.train_accuracy - best.val_accuracy) if nomix else float("nan")}
    fp = pd.read_csv(analysis / "fitting_per_run.csv")
    bad = [(x.arm, x.seed, c) for x in fp.itertuples() for c, v in own[(x.arm, x.seed)].items() if not np.isclose(getattr(x, c), v, atol=1e-12, equal_nan=True)]
    ck.add(g, "fitting_per_run.csv: validation-loss minimum / rise, best epoch, training metrics of all 60 runs = own recomputation", len(fp) == 60 and not bad, bad[:5])
    fi = pd.read_csv(analysis / "fitting_intervals.csv")
    want, bad = {}, []
    for model in NEWARMS:
        for arm in NEWARMS[model]:
            for c in ("val_loss_rise", "val_loss_min", "val_macro_f1_best", "epoch_of_val_loss_min", "best_epoch"):
                d = np.array([own[(arm, s)][c] - own[(REF[model], s)][c] for s in SEEDS], float)
                half = float(stats.t.ppf(0.975, 9)) * d.std(ddof=1) / math.sqrt(10)
                want[(arm, c)] = (d.mean(), d.mean() - half, d.mean() + half)
    for x in fi.itertuples():
        w = want.get((x.arm, x.metric))
        if w is None or any(abs(a - b) > AGG_TOL for a, b in zip((x.mean, x.low, x.high), w)):
            bad.append((x.arm, x.metric))
    ck.add(g, "fitting_intervals.csv: paired differences to the reference with 95 % t-intervals", len(fi) == len(want) and not bad, bad[:5])
    fv = pd.read_csv(analysis / "fitting_verdicts.csv")
    bad = []
    for x in fv.itertuples():
        rise, vmin, f1 = (want[(x.arm, c)] for c in ("val_loss_rise", "val_loss_min", "val_macro_f1_best"))
        over = "less" if rise[2] < 0 else "more" if rise[1] > 0 else "not distinguishable"
        under = bool(vmin[1] > 0 and f1[2] < 0)
        if x.overfitting != over or bool(x.underfitting_signs) != under:
            bad.append(x.arm)
    ck.add(g, "fitting_verdicts.csv = own application of the pre-declared fitting rules", len(fv) == 4 and not bad, bad)
    dec = json.loads((analysis / "decisions.json").read_text())
    ck.add(g, "fitting rules are recorded in decisions.json and never enter the selection", "fitting_rules" in dec and all("fitting" not in str(v.get("tests", {})) for d in dec["decisions"] for v in d.get("verdicts", {}).values()))


def check_treatment(analysis: Path, runs: dict, ck) -> None:
    """Own recomputation of treatment_per_run.csv / treatment_intervals.csv: shrinkage from the closed product over all steps (float64, step by
    step) and the weight norms read from the 60 checkpoints with an own classification of the parameters. Pre-declared treatment check:
    the norm of the backbone weights is smaller than in the reference of the same seed in all 40 new runs."""
    import torch
    g = "treatment check (weight norms, decay strength)"
    own = {}
    for (arm, seed), r in runs.items():
        sums = {"weights": 0.0, "head": 0.0, "norm_scale": 0.0, "bias": 0.0, "layer_scale": 0.0}
        for name, v in torch.load(r["dir"] / "best.pt", map_location="cpu", weights_only=True)["model_state"].items():
            if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
                continue
            kind = "head" if name in ("classifier.weight", "head.fc.weight") else "bias" if name.endswith(".bias") else "layer_scale" if name.endswith(".gamma") else "norm_scale" if v.ndim == 1 else "weights"
            a = v.numpy().astype(np.float64).ravel()
            sums[kind] += float(a @ a)
        value, h = r["config"]["train"]["weight_decay"], r["history"]
        factor, at_best = 1.0, None
        for e, lr in zip(h.epoch, h.lr):
            for _ in range(STEPS_PER_EPOCH):
                factor *= 1.0 - lr * value
            if e == r["metrics"]["best_epoch"]:
                at_best = factor
        own[(arm, seed)] = {"shrink_to_best_pct": 100 * (1 - at_best), "shrink_total_pct": 100 * (1 - factor), "weight_decay": value,
                            **{f"norm_{k}": math.sqrt(x) if x else float("nan") for k, x in sums.items()}}
    t = pd.read_csv(analysis / "treatment_per_run.csv")
    bad = [(x.arm, x.seed, c) for x in t.itertuples() for c, v in own[(x.arm, x.seed)].items() if not np.isclose(getattr(x, c), v, rtol=1e-9, atol=1e-9, equal_nan=True)]
    ck.add(g, "treatment_per_run.csv: decay strength and weight norms by parameter kind of all 60 runs = own recomputation from history.csv and best.pt", len(t) == 60 and not bad, bad[:5])
    iv, want = pd.read_csv(analysis / "treatment_intervals.csv"), {}
    for model in NEWARMS:
        for arm in NEWARMS[model]:
            for k in ("weights", "head", "norm_scale", "bias", "layer_scale"):
                d = np.array([100 * (own[(arm, s)][f"norm_{k}"] / own[(REF[model], s)][f"norm_{k}"] - 1) for s in SEEDS])
                if np.isfinite(d).all():
                    half = float(stats.t.ppf(0.975, 9)) * d.std(ddof=1) / math.sqrt(10)
                    want[(arm, f"norm_{k}_change_pct")] = (d.mean(), d.mean() - half, d.mean() + half)
    bad = [(x.arm, x.metric) for x in iv.itertuples() if (x.arm, x.metric) not in want or any(abs(a - b) > 1e-8 for a, b in zip((x.mean, x.low, x.high), want[(x.arm, x.metric)]))]
    ck.add(g, "treatment_intervals.csv: paired relative change of the weight norms with 95 % t-intervals", len(iv) == len(want) == 18 and not bad, bad[:5])
    for model in NEWARMS:
        for arm in NEWARMS[model]:
            for s in SEEDS:
                a, b = own[(arm, s)]["norm_weights"], own[(REF[model], s)]["norm_weights"]
                ck.add(g, f"{arm} seed {s}: norm of the backbone weights smaller than in {REF[model]} (the decay reached the checkpoint)", a < b, f"{a:.2f} vs {b:.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup", default=str(REPO / "results/kaggle_backup"))
    ap.add_argument("--ext3", default=str(REPO / "results/kaggle_backup_phase3_extension"))
    ap.add_argument("--p4", default=str(P4_BACKUP))
    ap.add_argument("--wd-root", default=str(REPO / "results/kaggle_backup_phase4wd"))
    ap.add_argument("--wd-folder", action="append", default=[], metavar="MODEL=FOLDER")
    ap.add_argument("--ls-root", default=str(REPO / "results/kaggle_backup_phase4ls"))
    ap.add_argument("--ls-folder", action="append", default=[], metavar="MODEL=FOLDER")
    ap.add_argument("--analysis", default=str(REPO / "results/phase4_wd/analysis"))
    ap.add_argument("--out", default=str(REPO / "results/phase4_wd/verification"))
    ap.add_argument("--stand-in", action="store_true", help="PIPELINE TEST ONLY: stand-in tree, skips the Kaggle-session artifact checks")
    args = ap.parse_args()
    analysis, out = Path(args.analysis), Path(args.out)
    if (out / "verification_60_runs.json").exists():
        raise SystemExit(f"{out} already holds a verification - nothing is overwritten")
    ctx = {"backup": Path(args.backup), "ext3": Path(args.ext3), "p4": Path(args.p4), "root": Path(args.wd_root), "lsroot": Path(args.ls_root)}
    ctx["folders"] = folders_of(ctx["root"], dict(x.split("=", 1) for x in args.wd_folder), "wd")
    ctx["lsfolders"] = folders_of(ctx["lsroot"], dict(x.split("=", 1) for x in args.ls_folder), "ls")
    ck = V.Checks()
    ref = V.load_reference(ctx["backup"], ck)
    runs = {(arm, s): V.load_run(run_path(arm, s, ctx), arm, MODEL_OF[arm], s, ref, ck) for m in NEWARMS for arm in arms_all(m) for s in SEEDS}
    check_matrix(runs, ctx, ck)
    check_conditions(runs, ctx, ck)
    check_integrity(runs, ref, ck)
    check_decay_records(runs, ck)
    own_runs = check_logits(runs, ctx, ck)
    check_reference_logits(runs, ctx, ck)
    ckpt = E3.check_checkpoints(runs, ck)
    kaggle = {} if args.stand_in else check_kaggle(runs, ctx, ck)
    agg = aggregate(runs)
    crit = yaml.safe_load(CRITERIA_FILE.read_text())
    ck.add("criteria", "Phase-4d criteria file unchanged since fixed (SHA-256 as recorded before the runs)", hashlib.sha256(CRITERIA_FILE.read_bytes()).hexdigest() == CRITERIA_SHA)
    old = yaml.safe_load((REPO / "configs/phase4_do/selection_criteria.yaml").read_text())
    ck.add("criteria", "thresholds identical to Phases 3-4c (+0.25 points, 7 of 10 seeds, accuracy -0.5 points, strict subset not lower)",
           all(crit[k] == old[k] for k in ("min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain", "primary_metric")),
           {k: (crit.get(k), old.get(k)) for k in ("min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain")})
    ck.add("criteria", "calibration settings of the criteria file: 15 equal-width bins, source = unmodified logits, secondary only", crit["calibration"]["ece_bins"] == N_BINS and "unmodified" in crit["calibration"]["source"])
    decisions = decide(agg, crit)
    check_analysis(analysis, runs, agg, decisions, own_runs, ck)
    check_pooled_reliability(analysis, runs, ctx, ck)
    check_fitting(analysis, runs, ck)
    check_treatment(analysis, runs, ck)
    check_earlier_artifacts(ctx, args.stand_in, ck)
    limitations = [
        "Inference on the validation images was not repeated locally: the image data are not stored locally. The logits of the new runs are those written by the training runs; the logits of the 20 reference runs are the ones recovered "
        "inside the Phase-4b Kaggle sessions from the saved checkpoints and reused (manifest, SHA-256, label flips and order are checked here, the inference itself is not repeated).",
        "The optimiser state is not stored. That the configured decay was applied rests on the resolved config.yaml of each run, on the tested optimiser construction (unit tests and GPU pre-flight) and on the weight norms of the saved checkpoints, which are compared with the reference of the same seed here.",
        "The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.",
        "The training batches are not stored; the CutMix decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.",
        "Training loss and accuracy are measured in train mode (for EfficientNet-B0 half of the batches CutMix-mixed); they are reported and compared with validation for ConvNeXt-Tiny only.",
        "GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.",
        f"Checkpoints were loaded locally with timm {ckpt['timm_local']} / torch {ckpt['torch_local']} (training: timm 1.0.30 / torch 2.11.0).",
        "References come from earlier sessions (A2: Phase 4; C0 seeds 0-2: Phase 2, seeds 3-9: Phase-3 extension), the new runs from the Phase-4d sessions.",
        "Calibration and fitting analyses are secondary and descriptive; the 95 % intervals are not adjusted for multiple comparisons and no decision rests on them."]
    if args.stand_in:
        limitations.insert(0, "STAND-IN DRY RUN: not Phase-4d results; the Kaggle-session artifact checks (gates, logs, notebook sources) were skipped.")
    n_fail = sum(r["status"] == "FAIL" for r in ck.rows)
    groups = pd.DataFrame(ck.rows).groupby("group", sort=False).status.agg(total="size", passed=lambda s: int((s == "PASS").sum()))
    keyed = lambda d: {"|".join(map(str, k)): v for k, v in d.items()}  # noqa: E731
    table = [{"arm": a, "seed": s, "model": r["model"], "dir": str(r["dir"]), **r["values"], **{f"cal_{k}": v for k, v in own_runs.get((a, s), {}).items()}} for (a, s), r in runs.items()]
    result = {"stand_in": args.stand_in, "passed": len(ck.rows) - n_fail, "total": len(ck.rows), "groups": groups.reset_index().to_dict("records"), "limitations": limitations,
              "checkpoints": ckpt, "kaggle": kaggle, "decisions": decisions, "runs": table, "desc": keyed(agg["desc"]), "intervals": keyed(agg["intervals"]), "sens": keyed(agg["sens"]), "checks": ck.rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification_60_runs.json").write_text(json.dumps(result, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    lines = [f"# Phase 4d – independent verification of 60 runs{' (STAND-IN DRY RUN)' if args.stand_in else ''}: {'PASS' if n_fail == 0 else 'FAIL'}", "",
             f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS (`scripts/verify_phase4wd_results.py`; per-run tolerance 1e-12, aggregates and calibration 1e-9).", "",
             "| Group | Passed | Total |", "|---|---:|---:|"]
    lines += [f"| {r.group} | {r.passed} | {r.total} |" for r in groups.reset_index().itertuples()]
    lines += ["", "## Not verifiable locally", ""] + [f"- {x}" for x in limitations]
    lines += ["", "## All checks", "", "| Status | Group | Check | Detail |", "|---|---|---|---|"]
    lines += [f"| {r['status']} | {r['group']} | {r['check']} | {r['detail'].replace('|', '/')[:240]} |" for r in ck.rows]
    (out / "verification_60_runs.md").write_text("\n".join(lines) + "\n")
    print(f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS")
    print(groups.to_string())
    for r in [r for r in ck.rows if r["status"] == "FAIL"][:40]:
        print("FAIL:", r["group"], "|", r["check"], "|", r["detail"][:400])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
