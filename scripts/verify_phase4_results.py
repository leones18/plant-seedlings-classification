"""Independent verification of the 60 runs of Phase 4: 40 new MixUp / CutMix runs and the 20 reused baseline runs (seeds 0-9).

    .venv/bin/python -I scripts/verify_phase4_results.py --analysis results/phase4/analysis --out results/phase4/verification

Imports nothing from plant_seedlings. The per-run recomputation (own implementation, cross-checked with scikit-learn) is that of
scripts/verify_phase3_results.py; the notebook, log, checkpoint and file checks reuse scripts/verify_phase3_ext_results.py. New
here: the mixing records are checked against an independent numpy replay of the random stream (decision, lambda, partner order,
CutMix box) that must reproduce every epoch of every `train_mixing.csv` exactly; aggregates, paired intervals, the leave-one-seed-out
sensitivity and the decision rule are re-implemented and compared with the analysis files. Reads only; writes into --out (new).
"""
from __future__ import annotations

import argparse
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


E3 = load_module("verify_ext3", "verify_phase3_ext_results.py")
V = E3.V
V.SEEDS = list(range(10))
SEEDS, ORIG, NEW = list(range(10)), [0, 1, 2], list(range(3, 10))
P4 = REPO / "results" / "kaggle_backup_phase4"
FOLDER = {"efficientnet_b0": ("efficientnet_b0_v3", "psc-p4-efficientnet-b0-mixup-cutmix"), "convnext_tiny": ("convnext_tiny_v3", "psc-p4-convnext-tiny-mixup-cutmix")}
NEWARMS = {"efficientnet_b0": ["A1", "A2"], "convnext_tiny": ["A3", "A4"]}
BASE = {"efficientnet_b0": "B0", "convnext_tiny": "C0"}
METHOD = {"A1": "mixup", "A2": "cutmix", "A3": "mixup", "A4": "cutmix"}
PARAMS = {"mixup": (0.2, 1.0), "cutmix": (1.0, 0.5)}  # written down here a second time, from docs/phase4_plan.md
MODEL_OF = {a: m for m, arms in NEWARMS.items() for a in arms} | {b: m for m, b in BASE.items()}
CRITERIA_SHA = (REPO / "configs/phase4/selection_criteria.sha256").read_text().split()[0]
SEED_OFFSET, BATCH, TRAIN_N, SIDE = 200_017, 32, 3800, 224
AGG_TOL = 1e-9


def arms_all(model: str) -> list[str]:
    return [BASE[model], *NEWARMS[model]]


def run_path(arm: str, seed: int, backup: Path, ext3: Path) -> Path:
    model = MODEL_OF[arm]
    if arm in METHOD:
        return P4 / FOLDER[model][0] / "kaggle_output/outputs_p4/runs" / arm / model / f"lr{V.ARCH[model]['lr']:g}_seed{seed}"
    return V.run_dir(backup, arm, model, seed) if seed < 3 else E3.ext_run_dir(ext3, arm, model, seed)


def replay(seed: int, method: str, epochs: int) -> list[dict]:
    """The mixing decisions of a run, re-derived from the specification with numpy only."""
    alpha, prob = PARAMS[method]
    rng = np.random.default_rng(seed + SEED_OFFSET)
    out = []
    for _ in range(epochs):
        lams = []
        for step in range(math.ceil(TRAIN_N / BATCH)):
            size = BATCH if step < TRAIN_N // BATCH else TRAIN_N - BATCH * (TRAIN_N // BATCH)
            if not rng.random() < prob:
                continue
            lam = float(rng.beta(alpha, alpha))
            rng.permutation(size)
            if method == "cutmix":
                cut = int(SIDE * math.sqrt(1.0 - lam))
                cy, cx = int(rng.integers(SIDE)), int(rng.integers(SIDE))
                y1, y2 = min(max(cy - cut // 2, 0), SIDE), min(max(cy + cut // 2, 0), SIDE)
                x1, x2 = min(max(cx - cut // 2, 0), SIDE), min(max(cx + cut // 2, 0), SIDE)
                lam = 1.0 - (y2 - y1) * (x2 - x1) / (SIDE * SIDE)
            lams.append(lam)
        out.append({"batches": math.ceil(TRAIN_N / BATCH), "mixed_batches": len(lams), "mean_lambda": float(np.mean(lams)) if lams else float("nan"),
                    "mean_minor_share": float(np.mean([min(x, 1 - x) for x in lams])) if lams else float("nan")})
    return out


def check_mixing(runs: dict, ck) -> None:
    g = "mixing records"
    for (arm, seed), r in runs.items():
        if arm not in METHOD:
            continue
        tag, method, d = f"{arm} seed {seed}", METHOD[arm], r["dir"]
        alpha, prob = PARAMS[method]
        info = json.loads((d / "mixing.json").read_text())
        cfg_mix = r["config"].get("mixing")
        ck.add(g, f"{tag}: mixing.json and saved configuration = {method}, alpha {alpha:g}, probability {prob:g} (written down independently)",
               (info["method"], info["alpha"], info["prob"]) == (method, alpha, prob) and cfg_mix == {"method": method, "alpha": alpha, "prob": prob}
               and r["metrics"].get("mixing") == method and not r["config"].get("balancing") and r["config"]["train"]["label_smoothing"] == 0)
        t = pd.read_csv(d / "train_mixing.csv")
        sim = replay(seed, method, int(r["metrics"]["epochs_run"]))
        ok = len(t) == len(sim) and all(
            row.batches == s["batches"] and row.mixed_batches == s["mixed_batches"]
            and (np.isnan(s["mean_lambda"]) and np.isnan(row.mean_lambda) or abs(row.mean_lambda - s["mean_lambda"]) < 1e-9)
            and (np.isnan(s["mean_minor_share"]) and np.isnan(row.mean_minor_share) or abs(row.mean_minor_share - s["mean_minor_share"]) < 1e-9)
            for row, s in zip(t.itertuples(), sim))
        ck.add(g, f"{tag}: train_mixing.csv = independent numpy replay of the random stream (decisions, lambda, CutMix boxes) in every epoch", ok,
               f"{len(t)} epochs, {int(t.mixed_batches.sum())} of {int(t.batches.sum())} batches mixed")


def check_conditions(runs: dict, ref: dict, ck) -> None:
    g = "experimental conditions"
    first = runs[("B0", 0)]["env"]
    libs = ("python", "torch", "torchvision", "timm", "numpy", "sklearn", "cuda_version", "cudnn_version", "device")
    for (arm, seed), r in runs.items():
        tag = f"{arm} seed {seed}"
        ck.add(g, f"{tag}: library versions and GPU = B0 seed 0", all(r["env"][k] == first[k] for k in libs),
               {k: r["env"][k] for k in libs if r["env"][k] != first[k]} or "identical")
        if arm in BASE.values():
            ck.add(g, f"{tag}: baseline has no balancing and no mixing", not r["config"].get("balancing") and not r["config"].get("mixing")
                   and not (r["dir"] / "balancing.json").is_file() and not (r["dir"] / "mixing.json").is_file())
            continue
        base = runs[(BASE[MODEL_OF[arm]], seed)]
        a, b = V.flat(r["config"]), V.flat(base["config"])
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        ck.add(g, f"{tag}: resolved config differs from {BASE[MODEL_OF[arm]]} only by name and the mixing section", set(diff) == {"experiment_name", "mixing.method", "mixing.alpha", "mixing.prob"}, diff)
        ck.add(g, f"{tag}: validation files, order and labels = {BASE[MODEL_OF[arm]]}", r["pred"][["filepath", "true"]].equals(base["pred"][["filepath", "true"]]))
        ck.add(g, f"{tag}: no balancing record", not (r["dir"] / "balancing.json").is_file())


def check_integrity(runs: dict, ref: dict, ck) -> None:
    g = "integrity and identity"
    first = runs[("B0", 0)]
    fm = json.loads((first["dir"] / "split_manifest.json").read_text())
    for (arm, seed), r in runs.items():
        tag = f"{arm} seed {seed}"
        man = json.loads((r["dir"] / "split_manifest.json").read_text())
        ck.add(g, f"{tag}: class mapping, fingerprint and file list identical to B0 seed 0",
               man["class_to_idx"] == fm["class_to_idx"] and man["fingerprint_sha256"] == V.FP and r["names"] == first["names"])
        ck.add(g, f"{tag}: 950 validation samples identical and in the same order as in all runs", r["pred"][["filepath", "true"]].equals(first["pred"][["filepath", "true"]]))
        p = r["pred"]["prob_max"].to_numpy()
        ck.add(g, f"{tag}: top-class probabilities finite and within [1/12, 1]", bool(np.isfinite(p).all() and (p >= 1 / 12 - 1e-6).all() and (p <= 1 + 1e-6).all()))
        if arm not in METHOD:
            continue
        info = json.loads((r["dir"] / "run_complete.json").read_text())
        bad = [n for n, h in info["files"].items() if not (r["dir"] / n).is_file() or V.sha(r["dir"] / n) != h]
        ck.add(g, f"{tag}: all {len(info['files'])} files equal the SHA-256 recorded on Kaggle at completion",
               not bad and (info["model"], info["arm"], info["seed"]) == (r["model"], arm, seed) and {"best.pt", "val_predictions.csv", "metrics.json", "config.yaml", "mixing.json", "train_mixing.csv"} <= set(info["files"]), bad)


def check_matrix(runs: dict, ck) -> None:
    g = "run matrix"
    ck.add(g, "exactly 60 runs: 6 configurations x seeds 0-9, each once; 40 of them new", len(runs) == 60 and set(runs) == {(a, s) for m in BASE for a in arms_all(m) for s in SEEDS}
           and sum(a in METHOD for a, _ in runs) == 40)
    for model, (folder, _) in FOLDER.items():
        root = P4 / folder / "kaggle_output/outputs_p4"
        found = sorted(str(p.parent.relative_to(root)) for p in root.rglob("best.pt"))
        want = sorted(f"runs/{a}/{model}/lr{V.ARCH[model]['lr']:g}_seed{s}" for a in NEWARMS[model] for s in SEEDS)
        ck.add(g, f"{model}: output holds exactly the 20 new runs (no failed, duplicate or extra checkpoint)", found == want, sorted(set(found) ^ set(want)))
    for name in ("best.pt", "val_predictions.csv", "history.csv"):
        ck.add(g, f"60 different {name} files (no run copied or repeated)", len({V.sha(r["dir"] / name) for r in runs.values()}) == 60)


def check_notebooks(runs: dict, ck) -> dict:
    g, info = "Kaggle gates, logs and sources", {}
    for model, (folder, slug) in FOLDER.items():
        base, out = P4 / folder, P4 / folder / "kaggle_output/outputs_p4"
        gates, pre = (json.loads((out / n).read_text()) for n in ("gates/gates.json", "preflight.json"))
        npass = lambda rows: sum(c["status"] == "PASS" for c in rows)  # noqa: E731
        ck.add(g, f"{model}: start gates all PASS", gates["overall"] == "PASS" and npass(gates["checks"]) == len(gates["checks"]) > 8, f"{npass(gates['checks'])}/{len(gates['checks'])}")
        ck.add(g, f"{model}: real-GPU pre-flight all PASS", pre["overall"] == "PASS" and npass(pre["checks"]) == len(pre["checks"]) > 20 and "Tesla T4" in str(pre.get("device", "")) or "cuda" in str(pre.get("device", "")),
               f"{npass(pre['checks'])}/{len(pre['checks'])}, {pre.get('device')}")
        text = " ".join(f"{c['check']} {c['detail']}" for c in gates["checks"])
        rev, digest = E3.WEIGHTS[model]
        ck.add(g, f"{model}: gate record shows the recorded pretrained commit and weight SHA-256", rev in text and digest in text)
        ck.add(g, f"{model}: gate record shows the locked Phase-4 criteria hash", CRITERIA_SHA[:16] in text)
        reeval = [c for c in gates["checks"] if "re-evaluated original checkpoint" in c["check"]]
        info[f"{model}_reeval"] = [f"{c['check'].split(':')[0]}: {c['detail']}" for c in reeval]
        ck.add(g, f"{model}: 3 original baseline checkpoints re-evaluated on Kaggle and passed", len(reeval) == 3 and npass(reeval) == 3)
        log = "".join(r["data"] for r in json.loads((base / "kaggle_output" / f"{slug}.log").read_text()))
        total = re.search(r"RUN STATUS: ALL 20 RUNS COMPLETE AND VERIFIED \| total ([\d.]+) h", log)
        ck.add(g, f"{model}: final line 'ALL 20 RUNS COMPLETE AND VERIFIED'", bool(total))
        bad = [x for x in ("[failed]", "[not_started]", "Traceback (most recent call last)") if x in log]
        ck.add(g, f"{model}: no failed or unstarted run and no traceback in the log", not bad, bad)
        tests = re.findall(r"(\d+) passed(?:, (\d+) skipped)?", log)
        gm = re.search(r"\[gates passed after ([\d.]+) min\]", log)
        info[model] = {"session_hours": float(total[1]) if total else None, "unit_tests": [t[0] for t in tests], "gate_minutes": float(gm[1]) if gm else None}
        status = json.loads((out / "status.json").read_text())
        ck.add(g, f"{model}: status.json: 20 jobs, all completed or resumed, none failed", status["summary"] in ({"completed": 20}, {"completed": 20, "resumed": 0}) or
               (set(status["summary"]) <= {"completed", "resumed"} and sum(status["summary"].values()) == 20), status["summary"])
        ck.add(g, f"{model}: no set-aside (failed) attempt in the output", not (out / "failed").exists())
        parts = re.split(r"===== (A\d)\s+(\S+)\s+seed=(\d) =====", log)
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
        csv = pd.read_csv(out / "runs.csv")
        ck.add(g, f"{model}: runs.csv of the notebook = independently recomputed values", len(csv) == 20 and all(
            abs(r.val_accuracy - runs[(r.arm, r.seed)]["values"]["val_accuracy"]) < 1e-12 and abs(r.val_macro_f1 - runs[(r.arm, r.seed)]["values"]["val_macro_f1"]) < 1e-12
            and r.best_epoch == runs[(r.arm, r.seed)]["values"]["best_epoch"] for r in csv.itertuples()))
        meta = json.loads((base / "notebook_source/kernel-metadata.json").read_text())
        ck.add(g, f"{model}: notebook private, pinned Docker image, T4, original inputs", meta["is_private"] and meta["docker_image"] == E3.IMAGE and meta["machine_shape"] == "NvidiaTeslaT4"
               and meta["dataset_sources"] == ["leonhirschpeck/plant-seedlings-code"] and meta["kernel_sources"] == ["leonhirschpeck/notebook428cc7fd3f"]
               and meta["competition_sources"] == ["plant-seedlings-classification"], meta["id"])
        local = REPO / "notebooks/phase4" / f"kaggle_phase4_{model}_mixup_cutmix.ipynb"
        pulled = next((base / "notebook_source").glob("*.ipynb"))
        ck.add(g, f"{model}: executed notebook source = prepared local notebook (all cells)", E3.cells(pulled) == E3.cells(local))
        files = V.overlay_files(P4, folder)
        differ = [n for n, b in files.items() if not (REPO / n).is_file() or (REPO / n).read_bytes() != b]
        ck.add(g, f"{model}: all {len(files)} code/config files embedded in the executed notebook = repository files", bool(files) and not differ, differ)
    return info


def aggregate(runs: dict, ref: dict) -> dict:
    desc, paired, intervals, sens = {}, {}, {}, {}
    for model in BASE:
        for arm in arms_all(model):
            for m in V.METRICS:
                v = np.array([runs[(arm, s)]["values"][m] for s in SEEDS], float)
                desc[(arm, m)] = {"n": 10, "mean": math.fsum(v) / 10, "sd": float(v.std(ddof=1)), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
        for arm in NEWARMS[model]:
            for m in V.METRICS:
                d = np.array([runs[(arm, s)]["values"][m] - runs[(BASE[model], s)]["values"][m] for s in SEEDS], float)
                paired[(arm, m)] = dict(zip(SEEDS, d.tolist()))
                mean, sd = math.fsum(d) / 10, float(d.std(ddof=1))
                half = float(stats.t.ppf(0.975, 9)) * sd / math.sqrt(10)
                intervals[(arm, m)] = {"mean": mean, "low": mean - half, "high": mean + half, "seeds_up": int((d > 1e-12).sum()), "seeds_down": int((d < -1e-12).sum())}
                loo = np.array([np.delete(d, i).mean() for i in range(10)])
                sens[(arm, m)] = {"median": float(np.median(d)), "leave_one_out_min": float(loo.min()), "leave_one_out_max": float(loo.max())}
    return {"desc": desc, "paired": paired, "intervals": intervals, "sens": sens}


def decide(agg: dict, crit: dict) -> dict:
    out = {}
    for model in BASE:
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
            winner = max(close, key=lambda a: (round(mean(a, "black_grass_f1"), 12), -NEWARMS[model].index(a)))
        out[model] = {"verdicts": verdicts, "selected": winner}
    return out


def check_analysis(analysis: Path, runs, agg, decisions, ck) -> None:
    g = "cross-check of the analysis files"
    per = pd.read_csv(analysis / "per_run.csv")
    bad = [(r.arm, r.seed, m) for r in per.itertuples() for m in V.METRICS if abs(getattr(r, m) - runs[(r.arm, r.seed)]["values"][m]) > 1e-12]
    ck.add(g, f"per_run.csv: 60 rows x {len(V.METRICS)} metrics", len(per) == 60 and not bad, bad[:5])
    d = pd.read_csv(analysis / "descriptive.csv")
    bad = [(r.arm, r.metric, f) for r in d.itertuples() for f in ("mean", "sd", "median", "min", "max") if abs(getattr(r, f) - agg["desc"][(r.arm, r.metric)][f]) > AGG_TOL]
    ck.add(g, "descriptive.csv: mean, SD, median, minimum, maximum of every configuration and metric", len(d) == 6 * len(V.METRICS) and not bad, bad[:5])
    iv = pd.read_csv(analysis / "intervals.csv")
    bad = [(r.arm, r.metric, f) for r in iv.itertuples() for f, key in (("mean", "mean"), ("low", "low"), ("high", "high"), ("seeds_up", "seeds_up"), ("seeds_down", "seeds_down"))
           if abs(getattr(r, f) - agg["intervals"][(r.arm, r.metric)][key]) > AGG_TOL]
    ck.add(g, "intervals.csv: mean paired difference, 95 % interval, seeds higher / lower", len(iv) == 4 * 12 and not bad, bad[:5])
    sn = pd.read_csv(analysis / "sensitivity.csv")
    bad = [(r.arm, r.metric) for r in sn.itertuples() if abs(r.median - agg["sens"][(r.arm, r.metric)]["median"]) > AGG_TOL or abs(r.leave_one_out_min - agg["sens"][(r.arm, r.metric)]["leave_one_out_min"]) > AGG_TOL
           or abs(r.leave_one_out_max - agg["sens"][(r.arm, r.metric)]["leave_one_out_max"]) > AGG_TOL]
    ck.add(g, "sensitivity.csv: median and leave-one-seed-out range", len(sn) == 4 * 12 and not bad, bad[:5])
    pd_ = pd.read_csv(analysis / "paired_differences.csv")
    bad = [r for r in pd_.itertuples() if abs(r.difference - agg["paired"][(r.arm, r.metric)][r.seed]) > AGG_TOL]
    ck.add(g, "paired_differences.csv: every per-seed difference", len(pd_) == 4 * 12 * 10 and not bad)
    dec = json.loads((analysis / "decisions.json").read_text())
    ck.add(g, "analysis reports no missing run", dec["missing"] == [])
    for dd in dec["decisions"]:
        own = decisions[dd["model"]]
        same = dd["decided"] and dd["selected"] == own["selected"] and all(v["tests"] == own["verdicts"][a]["tests"] and v["qualifies"] == own["verdicts"][a]["qualifies"]
                                                                          and v["fragile"] == own["verdicts"][a]["fragile"] and abs(v["mean_gain"] - own["verdicts"][a]["mean_gain"]) < AGG_TOL
                                                                          for a, v in dd["verdicts"].items())
        ck.add(g, f"decision {dd['model']} = own application of the pre-defined rule (incl. the fragility flag)", same, own["selected"])
    ck.add(g, "2 decisions (one per architecture)", len(dec["decisions"]) == 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup", default=str(REPO / "results/kaggle_backup"))
    ap.add_argument("--ext3", default=str(REPO / "results/kaggle_backup_phase3_extension"))
    ap.add_argument("--analysis", default=str(REPO / "results/phase4/analysis"))
    ap.add_argument("--out", default=str(REPO / "results/phase4/verification"))
    args = ap.parse_args()
    backup, ext3, analysis, out = Path(args.backup), Path(args.ext3), Path(args.analysis), Path(args.out)
    if (out / "verification_60_runs.json").exists():
        raise SystemExit(f"{out} already holds a verification - nothing is overwritten")
    ck = V.Checks()
    ref = V.load_reference(backup, ck)
    runs = {(arm, s): V.load_run(run_path(arm, s, backup, ext3), arm, MODEL_OF[arm], s, ref, ck) for m in BASE for arm in arms_all(m) for s in SEEDS}
    check_matrix(runs, ck)
    check_conditions(runs, ref, ck)
    check_integrity(runs, ref, ck)
    check_mixing(runs, ck)
    ckpt = E3.check_checkpoints(runs, ck)
    kaggle = check_notebooks(runs, ck)
    agg = aggregate(runs, ref)
    crit = yaml.safe_load((REPO / "configs/phase4/selection_criteria.yaml").read_text())
    ck.add("criteria", "Phase-4 criteria file unchanged since fixed (SHA-256 as recorded before the runs)", hashlib.sha256((REPO / "configs/phase4/selection_criteria.yaml").read_bytes()).hexdigest() == CRITERIA_SHA)
    decisions = decide(agg, crit)
    check_analysis(analysis, runs, agg, decisions, ck)
    snap = json.loads((REPO / "results/phase4/preparation/files_before_the_runs_sha256.json").read_text())
    fix = json.loads((REPO / "results/phase4/preparation/files_after_preflight_fix_sha256.json").read_text())["files"]
    # five files were replaced by the documented pre-flight tolerance fix; each is compared with its recorded post-fix hash
    expected = {k: (fix[k]["sha256_after_fix"] if k in fix else h) for k, h in snap.items()}
    changed = [k for k, h in expected.items() if not (REPO / k).is_file() or V.sha(REPO / k) != h]
    ck.add("earlier artifacts", f"all {len(snap)} files recorded before the runs (results, backups, reports, code) are unchanged except the {len(fix)} files of the documented pre-flight tolerance fix, which equal their recorded post-fix hashes", not changed and all(snap[k] == fix[k]["sha256_before_fix"] for k in fix), changed[:10])
    limitations = [
        "Inference on the validation images was not repeated locally: the image data are not stored locally. Predictions are verified against the split and the logs, not re-generated from the checkpoints.",
        "Logits and full probability vectors were not saved by the training runs; only the predicted class and its top probability.",
        "The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.",
        "The training batches (which images were mixed with which) are not stored; the mixing decisions are verified by an independent replay of the random stream and by the per-epoch records, not by the pixels.",
        "GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.",
        f"Checkpoints were loaded locally with timm {ckpt['timm_local']} / torch {ckpt['torch_local']} (training: timm 1.0.30 / torch 2.11.0).",
        "The baselines come from earlier sessions (seeds 0-2: Phase 2, container image de153e...; seeds 3-9: Phase-3 extension), the new runs from Phase-4 sessions."]
    n_fail = sum(r["status"] == "FAIL" for r in ck.rows)
    groups = pd.DataFrame(ck.rows).groupby("group", sort=False).status.agg(total="size", passed=lambda s: int((s == "PASS").sum()))
    keyed = lambda d: {"|".join(map(str, k)): v for k, v in d.items()}  # noqa: E731
    table = [{"arm": a, "seed": s, "model": r["model"], "dir": str(r["dir"].relative_to(REPO)), **r["values"]} for (a, s), r in runs.items()]
    result = {"passed": len(ck.rows) - n_fail, "total": len(ck.rows), "groups": groups.reset_index().to_dict("records"), "limitations": limitations, "checkpoints": ckpt,
              "kaggle": kaggle, "decisions": decisions, "runs": table, "desc": keyed(agg["desc"]), "intervals": keyed(agg["intervals"]), "sens": keyed(agg["sens"]), "checks": ck.rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification_60_runs.json").write_text(json.dumps(result, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    lines = [f"# Phase 4 – independent verification of 60 runs: {'PASS' if n_fail == 0 else 'FAIL'}", "",
             f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS (`scripts/verify_phase4_results.py`; per-run tolerance 1e-12, aggregates 1e-9).", "",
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
