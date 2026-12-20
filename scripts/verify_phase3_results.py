"""Independent re-computation and verification of every Phase-3 result from the backed-up Kaggle artifacts.

    .venv/bin/python -I scripts/verify_phase3_results.py [--backup results/kaggle_backup] [--out paper_assets]

Deliberately imports NOTHING from plant_seedlings: metrics, aggregates, paired differences and the selection rule are
implemented here a second time (cross-checked against scikit-learn) and compared, unrounded, with everything the Kaggle
notebooks wrote, with the files transcribed into the repository and with the tables of docs/phase3_plan.md.
Writes paper_assets/crosscheck_report_phase3.md and crosscheck_phase3.json. Reads only; modifies no result.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
FP = "d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1"
P1 = "phase1_final_notebookaaee266647_v2/kaggle_output"
P2B = "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4"
FULL = {"efficientnet_b0": "phase3_efficientnet_b0_notebookd88e9f6b27_v1",
        "convnext_tiny": "phase3_convnext_tiny_notebook65ee84282e_v1"}
SMOKE = "phase3_smoke_notebookfb0a8015fb_v{}"
ARCH = {"efficientnet_b0": {"baseline": "B0", "arms": ["B1", "B2"], "lr": 0.001, "label": "EfficientNet-B0"},
        "convnext_tiny": {"baseline": "C0", "arms": ["B3", "B4"], "lr": 0.0001, "label": "ConvNeXt-Tiny"}}
STRATEGY = {"B0": "none", "C0": "none", "B1": "weighted_loss", "B2": "weighted_sampler", "B3": "weighted_loss",
            "B4": "weighted_sampler"}
SEEDS = [0, 1, 2]
METRICS = ["val_accuracy", "val_macro_f1", "val_balanced_accuracy", "strict_accuracy", "strict_macro_f1",
           "strict_balanced_accuracy", "minority_recall", "black_grass_recall", "black_grass_precision",
           "black_grass_f1", "bg_as_lsb", "lsb_as_bg", "best_epoch", "epochs_run", "train_seconds"]
BG, LSB = "Black-grass", "Loose Silky-bent"
TOL = 1e-12


class Checks:
    def __init__(self):
        self.rows, self.findings = [], []

    def add(self, group, what, ok, detail=""):
        self.rows.append({"group": group, "check": what, "status": "PASS" if ok else "FAIL", "detail": str(detail)})
        return ok

    def close(self, group, a, b, what, tol=TOL):
        return self.add(group, what, abs(float(a) - float(b)) <= tol, f"{float(a):.17g} vs {float(b):.17g}")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scores(yt: np.ndarray, yp: np.ndarray, k: int) -> dict:
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(yt, yp):
        cm[t, p] += 1
    tp, sup, pre = np.diag(cm).astype(float), cm.sum(1), cm.sum(0)
    rec = np.array([tp[i] / sup[i] if sup[i] else 0.0 for i in range(k)])
    prec = np.array([tp[i] / pre[i] if pre[i] else 0.0 for i in range(k)])
    f1 = np.array([2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0 for i in range(k)])
    return {"cm": cm, "accuracy": tp.sum() / cm.sum(), "macro_f1": math.fsum(f1) / k,
            "balanced_accuracy": math.fsum(rec[sup > 0]) / int((sup > 0).sum()), "precision": prec, "recall": rec,
            "f1": f1, "support": sup}


def load_reference(backup: Path, ck: Checks) -> dict:
    strict_csv = REPO / "configs" / "val_strict_subset.csv"
    train_csv, val_csv = REPO / "splits/v2_grouped/train.csv", REPO / "splits/v2_grouped/val.csv"
    for local, orig in ((strict_csv, backup / P1 / "plant-seedlings-ml-project/configs/val_strict_subset.csv"),
                        (train_csv, backup / P1 / "splits/v2_grouped/train.csv"),
                        (val_csv, backup / P1 / "splits/v2_grouped/val.csv")):
        ck.add("reference", f"{local.name}: repository copy = Phase-1 backup (SHA-256)", sha(local) == sha(orig))
    sd = pd.read_csv(strict_csv)
    strict = set(sd.loc[sd["strict"].astype(str).str.lower() == "true", "filepath"])
    train, val = pd.read_csv(train_csv), pd.read_csv(val_csv)
    ck.add("reference", "split sizes 3800 / 950 / 896, disjoint, strict within validation",
           (len(train), len(val), len(strict)) == (3800, 950, 896) and not set(train.filepath) & set(val.filepath)
           and strict <= set(val.filepath))
    counts = train.label.value_counts().sort_index()
    names = list(counts.index)
    minority = [c for c in names if counts[c] < len(train) / len(names)]
    ck.add("reference", "7 minority classes (training count < N / C = 316.67)", len(minority) == 7, minority)
    return {"strict": strict, "train": train, "val": val, "counts": counts, "names": names, "minority": minority}


def run_dir(backup: Path, arm: str, model: str, seed: int) -> Path:
    spec = ARCH[model]
    tail = f"{model}/lr{spec['lr']:g}_seed{seed}"
    if arm == spec["baseline"]:
        return backup / P2B / "runs" / tail
    return backup / FULL[model] / "kaggle_output/outputs_p3/runs" / arm / tail


def load_run(d: Path, arm: str, model: str, seed: int, ref: dict, ck: Checks) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    tag, g = f"{arm} seed {seed}", "per-run artifacts"
    m = json.loads((d / "metrics.json").read_text())
    man = json.loads((d / "split_manifest.json").read_text())
    names = [c for c, _ in sorted(man["class_to_idx"].items(), key=lambda kv: kv[1])]
    idx = {c: i for i, c in enumerate(names)}
    pred = pd.read_csv(d / "val_predictions.csv")
    yt, yp = pred["true"].map(idx).to_numpy(), pred["pred"].map(idx).to_numpy()
    ck.add(g, f"{tag}: model, seed, learning rate as designed",
           (m["model"], m["seed"]) == (model, seed) and math.isclose(m["lr"], ARCH[model]["lr"]))
    ck.add(g, f"{tag}: pinned fingerprint, 3800 / 950, class order",
           m["split_fingerprint"] == man["fingerprint_sha256"] == FP and (m["n_train"], m["n_val"]) == (3800, 950)
           and names == ref["names"])
    truth = ref["val"].set_index("filepath").label
    ck.add(g, f"{tag}: predictions cover exactly the 950 pinned validation images with the split labels",
           len(pred) == 950 and set(pred.filepath) == set(truth.index) and (truth.loc[pred.filepath].to_numpy() == pred["true"].to_numpy()).all())
    full = scores(yt, yp, len(names))
    mask = pred.filepath.isin(ref["strict"]).to_numpy()
    st = scores(yt[mask], yp[mask], len(names))
    lab = np.arange(len(names))
    p_, r_, f_, _ = precision_recall_fscore_support(yt, yp, labels=lab, zero_division=0)
    ck.add(g, f"{tag}: own metrics = scikit-learn (accuracy, macro-F1, balanced, per class, confusion; full and strict)",
           np.allclose(p_, full["precision"], atol=TOL) and np.allclose(r_, full["recall"], atol=TOL)
           and np.allclose(f_, full["f1"], atol=TOL) and abs(f1_score(yt, yp, average="macro") - full["macro_f1"]) < TOL
           and abs(balanced_accuracy_score(yt, yp) - full["balanced_accuracy"]) < TOL
           and abs(f1_score(yt[mask], yp[mask], average="macro") - st["macro_f1"]) < TOL
           and abs(balanced_accuracy_score(yt[mask], yp[mask]) - st["balanced_accuracy"]) < TOL
           and np.array_equal(confusion_matrix(yt, yp, labels=lab), full["cm"]))
    ck.close(g, full["accuracy"], m["val_accuracy"], f"{tag}: accuracy = metrics.json")
    ck.close(g, full["macro_f1"], m["val_macro_f1"], f"{tag}: macro-F1 = metrics.json")
    sj = json.loads((d / "strict_metrics.json").read_text())
    ck.add(g, f"{tag}: strict n = 896 = strict_metrics.json", int(mask.sum()) == sj["strict"]["n"] == 896)
    ck.close(g, st["accuracy"], sj["strict"]["accuracy"], f"{tag}: strict accuracy = strict_metrics.json")
    ck.close(g, st["macro_f1"], sj["strict"]["macro_f1"], f"{tag}: strict macro-F1 = strict_metrics.json")
    cmf = pd.read_csv(d / "confusion_matrix.csv", index_col=0)
    ck.add(g, f"{tag}: confusion matrix = confusion_matrix.csv", list(cmf.index) == names and np.array_equal(cmf.to_numpy(), full["cm"]))
    rep = pd.read_csv(d / "per_class_report.csv", index_col=0).loc[names]
    ck.add(g, f"{tag}: per-class precision/recall/F1/support = per_class_report.csv",
           np.allclose(rep["precision"], full["precision"], atol=TOL) and np.allclose(rep["recall"], full["recall"], atol=TOL)
           and np.allclose(rep["f1-score"], full["f1"], atol=TOL) and np.array_equal(rep["support"], full["support"]))
    h = pd.read_csv(d / "history.csv")
    best = int(h.epoch[h.val_macro_f1.idxmax()])
    stop = min(30, best + 7)
    ck.add(g, f"{tag}: history finite, epochs 1..n, best epoch = first maximum, patience-7 stopping rule",
           np.isfinite(h.select_dtypes("number").to_numpy()).all() and list(h.epoch) == list(range(1, len(h) + 1))
           and best == m["best_epoch"] and len(h) == m["epochs_run"] == stop and m["early_stopped"] == (best + 7 <= 30),
           f"best {best}, epochs {len(h)}, early_stopped {m['early_stopped']}")
    lr = ARCH[model]["lr"]
    expect_lr = [lr * (1 + math.cos(math.pi * (e - 1) / 30)) / 2 for e in h.epoch]
    ck.add(g, f"{tag}: learning-rate column = cosine schedule (T_max 30)", np.allclose(h.lr, expect_lr, rtol=1e-9, atol=0))
    b = h[h.epoch == best].iloc[0]
    ck.add(g, f"{tag}: final evaluation = history row of the best epoch (accuracy, macro-F1)",
           abs(b.val_accuracy - m["val_accuracy"]) < TOL and abs(b.val_macro_f1 - m["val_macro_f1"]) < TOL,
           f"history {b.val_accuracy:.6f}/{b.val_macro_f1:.6f}, final {m['val_accuracy']:.6f}/{m['val_macro_f1']:.6f}")
    bi, li = idx[BG], idx[LSB]
    return {"arm": arm, "model": model, "seed": seed, "dir": d, "names": names, "pred": pred, "history": h, "metrics": m,
            "config": yaml.safe_load((d / "config.yaml").read_text()), "env": json.loads((d / "environment.json").read_text()),
            "full": full, "strict": st,
            "values": {"val_accuracy": full["accuracy"], "val_macro_f1": full["macro_f1"],
                       "val_balanced_accuracy": full["balanced_accuracy"], "strict_accuracy": st["accuracy"],
                       "strict_macro_f1": st["macro_f1"], "strict_balanced_accuracy": st["balanced_accuracy"],
                       "minority_recall": math.fsum(full["recall"][idx[c]] for c in ref["minority"]) / len(ref["minority"]),
                       "black_grass_recall": full["recall"][bi], "black_grass_precision": full["precision"][bi],
                       "black_grass_f1": full["f1"][bi], "bg_as_lsb": int(full["cm"][bi, li]),
                       "lsb_as_bg": int(full["cm"][li, bi]), "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                       "train_seconds": m["train_seconds"]}}


def flat(d: dict, prefix=()) -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, (*prefix, k)) if isinstance(v, dict) else {".".join((*prefix, k)): v})
    return out


def check_conditions(runs: dict, ref: dict, ck: Checks) -> None:
    g = "experimental conditions"
    libs = ("python", "torch", "torchvision", "timm", "numpy", "sklearn", "cuda_version", "cudnn_version", "device")
    first = runs[("B0", 0)]["env"]
    for (arm, seed), r in runs.items():
        tag = f"{arm} seed {seed}"
        ck.add(g, f"{tag}: library versions and GPU = B0 seed 0", all(r["env"][k] == first[k] for k in libs),
               {k: r["env"][k] for k in libs if r["env"][k] != first[k]} or "identical")
        spec = ARCH[r["model"]]
        if arm == spec["baseline"]:
            ck.add(g, f"{tag}: baseline has no balancing", r["config"].get("balancing", {}).get("strategy", "none") == "none"
                   and not (r["dir"] / "balancing.json").is_file())
            continue
        base = runs[(spec["baseline"], seed)]
        a, b = flat(r["config"]), flat(base["config"])
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        allowed = {"balancing.strategy", "experiment_name", "output.root", "data.train_dir", "data.split_dir"}
        ck.add(g, f"{tag}: resolved config differs from {spec['baseline']} only by balancing (and name/paths)",
               set(diff) <= allowed and r["config"]["balancing"]["strategy"] == STRATEGY[arm],
               {k: v for k, v in diff.items()})
        ck.add(g, f"{tag}: validation files, order and labels = {spec['baseline']}",
               r["pred"][["filepath", "true"]].equals(base["pred"][["filepath", "true"]]))
        info = json.loads((r["dir"] / "balancing.json").read_text())
        counts = ref["counts"]
        ck.add(g, f"{tag}: class counts = pinned training partition",
               info["class_counts"] == {c: int(counts[c]) for c in ref["names"]} and info["n_train"] == 3800
               and info["strategy"] == STRATEGY[arm])
        ep = pd.read_csv(r["dir"] / "train_class_counts.csv").set_index("epoch")[ref["names"]]
        ck.add(g, f"{tag}: one row per trained epoch, 3800 draws each", len(ep) == r["values"]["epochs_run"] and (ep.sum(axis=1) == 3800).all())
        n_c = counts[ref["names"]].to_numpy()
        if STRATEGY[arm] == "weighted_loss":
            w = np.array([info["class_weights"][c] for c in ref["names"]])
            ck.add(g, f"{tag}: weights = N / (C n_c); sample-weighted mean 1",
                   np.allclose(w, 3800 / (12 * n_c), rtol=1e-12) and abs((w * n_c).sum() / 3800 - 1) < 1e-12)
            ck.add(g, f"{tag}: every training image once per epoch (class counts unchanged)", (ep.to_numpy() == n_c).all())
        else:
            mean = 3800 / 12
            sd = math.sqrt(3800 * (1 / 12) * (11 / 12))
            ck.add(g, f"{tag}: no loss weights; per-epoch class draws within 5 SD of N / C", "class_weights" not in info
                   and np.abs(ep.to_numpy() - mean).max() <= 5 * sd, f"max deviation {np.abs(ep.to_numpy() - mean).max():.1f}")
            u = 1 - (1 - 1 / (12 * n_c)) ** 3800
            got = np.array([info["expected_unique_fraction"][c] for c in ref["names"]])
            ck.add(g, f"{tag}: expected unique fraction = 1 - (1 - 1/(C n_c))^N", np.allclose(got, u, rtol=1e-9))
    for model, spec in ARCH.items():
        for seed in SEEDS:
            a, b = [runs[(x, seed)] for x in spec["arms"]]
            ck.add(g, f"{spec['arms']} seed {seed}: identical configs except the strategy",
                   {k for k, v in flat(a["config"]).items() if flat(b["config"]).get(k) != v} == {"balancing.strategy", "experiment_name"})


def aggregate(runs: dict) -> tuple[pd.DataFrame, dict, dict]:
    table = pd.DataFrame([{"arm": a, "seed": s, "model": r["model"], "strategy": STRATEGY[a], **r["values"]}
                          for (a, s), r in runs.items()])
    summary = {a: {m: (math.fsum(g[m]) / len(g), float(np.std(g[m].to_numpy(dtype=float), ddof=1))) for m in METRICS}
               for a, g in table.groupby("arm")}
    deltas = {}
    for model, spec in ARCH.items():
        for arm in spec["arms"]:
            deltas[arm] = {m: [runs[(arm, s)]["values"][m] - runs[(spec["baseline"], s)]["values"][m] for s in SEEDS]
                           for m in METRICS}
    return table, summary, deltas


def select(deltas: dict, summary: dict, crit: dict) -> dict:
    out = {}
    for model, spec in ARCH.items():
        verdict = {}
        for arm in spec["arms"]:
            d = deltas[arm]
            gain = math.fsum(d[crit["primary_metric"]]) / 3
            tests = {"mean_gain": gain >= crit["min_mean_gain"] - 1e-12,
                     "positive_seeds": sum(x > 1e-12 for x in d[crit["primary_metric"]]) >= crit["min_positive_seeds"],
                     "accuracy_guard": math.fsum(d["val_accuracy"]) / 3 >= -crit["max_accuracy_drop"] - 1e-12,
                     "strict_guard": math.fsum(d["strict_macro_f1"]) / 3 >= crit["min_strict_gain"] - 1e-12}
            verdict[arm] = {"mean_gain": gain, "seeds_up": sum(x > 1e-12 for x in d[crit["primary_metric"]]), "tests": tests,
                            "qualifies": all(tests.values())}
        ok = [a for a in spec["arms"] if verdict[a]["qualifies"]]
        winner = None
        if ok:
            metric = crit["primary_metric"]
            best = max(summary[a][metric][0] for a in ok)
            close = [a for a in ok if best - summary[a][metric][0] < crit["min_mean_gain"]]
            winner = max(close, key=lambda a: (summary[a][crit["tie_metric"]][0], -spec["arms"].index(a)))
        out[model] = {"verdicts": verdict, "selected": winner}
    return out


def check_notebook_outputs(backup: Path, runs, summary, deltas, selection, crit, ref, ck: Checks) -> None:
    g = "Kaggle comparison files"
    for model, spec in ARCH.items():
        c = backup / FULL[model] / "kaggle_output/outputs_p3/comparison"
        arms = [spec["baseline"], *spec["arms"]]
        k = pd.read_csv(c / "runs.csv")
        ck.add(g, f"{model}: runs.csv has 9 rows (3 arms x 3 seeds)", len(k) == 9 and set(k.arm) == set(arms))
        bad = [(row.arm, row.seed, m) for row in k.itertuples() for m in METRICS
               if m in k.columns and abs(getattr(row, m) - runs[(row.arm, row.seed)]["values"][m]) > TOL]
        ck.add(g, f"{model}: runs.csv = recomputed values ({sum(m in k.columns for m in METRICS)} metrics, unrounded)", not bad, bad[:5])
        s = pd.read_csv(c / "summary_by_arm.csv").set_index("arm")
        bad, n = [], 0
        for arm in arms:
            for m in METRICS:
                for j, suffix in enumerate(("mean", "std")):
                    col = f"{m}_{suffix}"
                    if col in s.columns:
                        n += 1
                        if abs(s.loc[arm, col] - summary[arm][m][j]) > 1e-9:
                            bad.append((arm, col, s.loc[arm, col], summary[arm][m][j]))
        ck.add(g, f"{model}: summary_by_arm.csv means and SDs (n-1) = recomputed ({n} values)", n > 0 and not bad, bad[:5])
        d = pd.read_csv(c / f"paired_deltas_vs_{spec['baseline'].lower()}.csv")
        bad = [(row.arm, row.seed, m) for row in d.itertuples() for m in METRICS
               if m in d.columns and abs(getattr(row, m) - deltas[row.arm][m][SEEDS.index(row.seed)]) > TOL]
        ck.add(g, f"{model}: paired per-seed differences = recomputed", len(d) == 6 and not bad, bad[:5])
        pc = pd.read_csv(c / "per_class.csv").set_index(["arm", "class"])
        bad = []
        for arm in arms:
            for i, cname in enumerate(ref["names"]):
                for q in ("precision", "recall", "f1"):
                    v = np.array([runs[(arm, s_)]["full"][q][i] for s_ in SEEDS])
                    if abs(pc.loc[(arm, cname), f"{q}_mean"] - v.mean()) > 1e-9 or abs(pc.loc[(arm, cname), f"{q}_std"] - v.std(ddof=1)) > 1e-9:
                        bad.append((arm, cname, q))
        ck.add(g, f"{model}: per_class.csv means and SDs = recomputed (3 arms x 12 classes x 3)", not bad, bad[:5])
        for arm in arms:
            cm = sum(runs[(arm, s_)]["full"]["cm"] for s_ in SEEDS)
            f = pd.read_csv(c / f"confusion_{arm}_sum_over_seeds.csv", index_col=0)
            ck.add(g, f"{arm}: summed confusion matrix = recomputed", np.array_equal(f.to_numpy(), cm) and list(f.columns) == ref["names"])
        sj = json.loads((c / "selection.json").read_text())
        ok = sj["selected"] == selection[model]["selected"]
        for arm in spec["arms"]:
            v, w = sj["verdicts"][arm], selection[model]["verdicts"][arm]
            ok &= v["tests"] == w["tests"] and v["qualifies"] == w["qualifies"] and abs(v["mean_gain"] - w["mean_gain"]) < TOL
        ck.add(g, f"{model}: selection.json = independently applied rule", ok, f"selected {sj['selected']}")
        used = sj["criteria"]
        ck.add(g, f"{model}: thresholds used on Kaggle = configs/phase3/selection_criteria.yaml",
               all(used[k_] == crit[k_] for k_ in ("seeds", "primary_metric", "min_mean_gain", "min_positive_seeds",
                                                   "max_accuracy_drop", "min_strict_gain", "tie_metric")))
        md = (c / "summary.md").read_text()
        labels = {"Macro-F1 (%)": "val_macro_f1", "Accuracy (%)": "val_accuracy", "Balanced accuracy (%)": "val_balanced_accuracy",
                  "Strict macro-F1 (%)": "strict_macro_f1", "Strict accuracy (%)": "strict_accuracy",
                  "Strict balanced acc. (%)": "strict_balanced_accuracy", "Mean minority-class recall (%)": "minority_recall",
                  "Black-grass recall (%)": "black_grass_recall", "Black-grass precision (%)": "black_grass_precision",
                  "Black-grass F1 (%)": "black_grass_f1"}
        seen, bad = 0, []
        for line in md.splitlines():
            cells = [x.strip() for x in line.strip("|").split("|")]
            if len(cells) != 4:
                continue
            key = next((m for lab, m in labels.items() if cells[0].split(" –")[0] == lab), None)
            if key:
                seen += 1
                want = [f"{summary[a][key][0] * 100:.2f} ± {summary[a][key][1] * 100:.2f}" for a in arms]
                if cells[1:] != want:
                    bad.append((key, cells[1:], want))
        ck.add(g, f"{model}: summary.md metric table ({seen} rows) = recomputed, rounded", seen == 10 and not bad, bad[:3])
        v = backup / FULL[model] / "kaggle_output/outputs_p3"
        for name in [f"verify_{a}/phase2_verification.json" for a in arms]:
            j = json.loads((v / name).read_text())
            n_pass = sum(x["status"] == "PASS" for x in j["checks"])
            ck.add(g, f"{model}: {name} overall PASS", j["overall"] == "PASS" and n_pass == len(j["checks"]), f"{n_pass}/{len(j['checks'])}")
        for name in ("preflight.json", "comparison/phase3_conditions.json"):
            j = json.loads((v / name).read_text())
            n_pass = sum(x["status"] == "PASS" for x in j["checks"])
            ck.add(g, f"{model}: {name} overall PASS", j["overall"] == "PASS" and n_pass == len(j["checks"]), f"{n_pass}/{len(j['checks'])}")
        rs = json.loads((v / "run_status.json").read_text())
        ck.add(g, f"{model}: run_status.json all true, no failed run, no missing artifact",
               all(rs["status"].values()) and not rs["failed_runs"] and not rs["missing_artifacts"])


def kaggle_log(backup: Path, folder: str, slug: str) -> str:
    return "".join(r["data"] for r in json.loads((backup / folder / "kaggle_output" / f"{slug}.log").read_text()))


def check_logs(backup: Path, runs, ck: Checks) -> dict:
    g, info = "execution logs", {}
    for model, folder in FULL.items():
        slug = folder.split("_")[-2]
        text = kaggle_log(backup, folder, slug)
        blocks = re.split(r"===== (B\d)\s+(\S+)\s+lr=\S+\s+seed=(\d) =====", text)
        found = 0
        for i in range(1, len(blocks), 4):
            arm, seed, body = blocks[i], int(blocks[i + 2]), blocks[i + 3]
            r = runs[(arm, seed)]
            rows = re.findall(r"\[ep\s+(\d+)\] train_loss=([\d.]+) acc=([\d.]+) \| val_loss=([\d.]+) acc=([\d.]+) f1=([\d.]+)", body)
            h = r["history"]
            ok = len(rows) == len(h) and all(
                int(x[0]) == row.epoch and all(abs(float(x[j]) - getattr(row, c)) <= 5.01e-5 for j, c in
                                               enumerate(("train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1"), 1))
                for x, row in zip(rows, h.itertuples()))
            done = re.search(r"\[done\] best epoch (\d+): val_acc=([\d.]+) val_macro_f1=([\d.]+) train_time=([\d.]+)s", body)
            ok &= bool(done) and int(done[1]) == r["values"]["best_epoch"] and abs(float(done[4]) - r["values"]["train_seconds"]) <= 0.051
            ck.add(g, f"{arm} seed {seed}: log epoch lines and final line = history.csv / metrics.json", ok, f"{len(rows)} epochs")
            found += 1
        total = re.search(r"total ([\d.]+) min", text)
        gates = {"library gate": "LIBRARY VERSIONS IDENTICAL TO THE BASELINE: YES" in text, "run status": "RUN STATUS: ALL PASS" in text}
        tests = re.search(r"(\d+) passed", text)
        ck.add(g, f"{model}: 6 run blocks, library gate, RUN STATUS ALL PASS", found == 6 and all(gates.values()), gates)
        info[model] = {"notebook_minutes": float(total[1]), "unit_tests_passed": int(tests[1])}
    return info


def check_repository_files(runs, summary, deltas, selection, ref, ck: Checks) -> None:
    g = "repository files"
    for model, spec in ARCH.items():
        k = pd.read_csv(REPO / "results/phase3_kaggle" / f"{model}_full_runs.csv")
        bad = [(row.arm, row.seed, m) for row in k.itertuples() for m in METRICS
               if abs(getattr(row, m) - runs[(row.arm, row.seed)]["values"][m]) > TOL]
        ck.add(g, f"results/phase3_kaggle/{model}_full_runs.csv (transcribed) = recomputed", len(k) == 9 and not bad, bad[:5])
    doc = (REPO / "docs/phase3_plan.md").read_text()
    keys = {"Macro-F1": "val_macro_f1", "Macro-F1 (primary)": "val_macro_f1", "Accuracy": "val_accuracy",
            "Balanced accuracy": "val_balanced_accuracy", "Strict macro-F1": "strict_macro_f1", "Strict accuracy": "strict_accuracy",
            "Minority-class recall": "minority_recall", "Black-grass recall": "black_grass_recall",
            "Black-grass precision": "black_grass_precision", "Black-grass F1": "black_grass_f1"}
    num = lambda s: s.replace("−", "-")  # noqa: E731
    for sec, model in (("## 9.", "efficientnet_b0"), ("## 10.", "convnext_tiny")):
        body = doc[doc.index(sec):]
        body = body[:body.index("\n## ", 5)] if "\n## " in body[5:] else body
        spec = ARCH[model]
        arms = [spec["baseline"], *spec["arms"]]
        n, bad = 0, []
        for line in body.splitlines():
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) != 6:
                continue
            if c[0] in keys:
                m = keys[c[0]]
                for j, a in enumerate(arms):
                    want = f"{summary[a][m][0] * 100:.2f} ± {summary[a][m][1] * 100:.2f}"
                    n += 1
                    if c[1 + j] != want:
                        bad.append((c[0], a, c[1 + j], want))
                for j, a in enumerate(spec["arms"]):
                    if c[4 + j]:
                        d = deltas[a][m]
                        want = f"{math.fsum(d) / 3 * 100:+.2f} ({sum(x > 1e-12 for x in d)}/3)"
                        n += 1
                        if num(c[4 + j]) != want:
                            bad.append((c[0], a, c[4 + j], want))
            elif c[0].startswith("Black-grass →"):
                for j, a in enumerate(arms):
                    want = f"{summary[a]['bg_as_lsb'][0]:.1f} / {summary[a]['lsb_as_bg'][0]:.1f}"
                    n += 1
                    if c[1 + j] != want:
                        bad.append((c[0], a, c[1 + j], want))
            elif c[0] in ("Best epoch", "Training time per run (s)"):
                m, fmt = ("best_epoch", "{:.1f}") if c[0] == "Best epoch" else ("train_seconds", "{:.0f}")
                for j, a in enumerate(arms):
                    n += 1
                    if c[1 + j] != fmt.format(summary[a][m][0]):
                        bad.append((c[0], a, c[1 + j], fmt.format(summary[a][m][0])))
        ck.add(g, f"docs/phase3_plan.md section {sec[3:-1]}: {n} table values = recomputed", n >= 50 and not bad, bad[:6])
    body = doc[doc.index("## 11."):]
    n, bad = 0, []
    for line in body.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and c[0] in ("B1", "B2", "B3", "B4"):
            a = c[0]
            model = "efficientnet_b0" if a in ("B1", "B2") else "convnext_tiny"
            mean = lambda m: math.fsum(deltas[a][m]) / 3 * 100  # noqa: E731
            want = [f"{summary[a]['val_macro_f1'][0] * 100:.2f} ± {summary[a]['val_macro_f1'][1] * 100:.2f}", f"{mean('val_macro_f1'):+.2f}",
                    f"{sum(x > 1e-12 for x in deltas[a]['val_macro_f1'])}/3", f"{mean('minority_recall'):+.2f}",
                    f"{mean('black_grass_f1'):+.2f}", "yes" if selection[model]["verdicts"][a]["qualifies"] else "no"]
            got = [c[3], num(c[4]), c[5], num(c[6]), num(c[7]), c[8]]
            n += len(want)
            if got != want:
                bad.append((a, got, want))
    ck.add(g, f"docs/phase3_plan.md section 11: {n} table values = recomputed", n == 24 and not bad, bad[:4])
    p2 = pd.read_csv(REPO / "paper_assets/tables/table7_all_runs.csv")
    bad = []
    for (arm, seed), r in runs.items():
        if arm not in ("B0", "C0"):
            continue
        row = p2[(p2.model == r["model"]) & np.isclose(p2.lr, ARCH[r["model"]]["lr"]) & (p2.seed == seed)].iloc[0]
        bad += [(arm, seed, m) for m in ("val_accuracy", "val_macro_f1", "strict_accuracy", "strict_macro_f1", "best_epoch", "train_seconds")
                if abs(row[m] - r["values"][m]) > 1e-9]
    ck.add(g, "baselines B0 / C0 = Phase-2 paper table (table7_all_runs.csv)", not bad, bad[:5])


def overlay_files(backup: Path, folder: str) -> dict[str, bytes]:
    """Code overlay embedded in a pulled notebook source (base64 zip with SHA-256), decoded in memory, never executed."""
    nb = json.loads(next((backup / folder / "notebook_source").glob("*.ipynb")).read_text())
    src = "\n".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in nb["cells"])
    want = re.search(r'PATCH_SHA256\s*=\s*"([0-9a-f]{64})"', src)[1]
    raw = base64.b64decode(re.search(r'PATCH_B64\s*=\s*"([A-Za-z0-9+/=]+)"', src)[1])
    if hashlib.sha256(raw).hexdigest() != want:
        raise ValueError(f"{folder}: overlay SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}


def check_provenance(backup: Path, crit: dict, ck: Checks) -> dict:
    g, info = "code and criteria provenance", {}
    for model, folder in FULL.items():
        files = overlay_files(backup, folder)
        differ = [n for n, b in files.items() if not (REPO / n).is_file() or (REPO / n).read_bytes() != b]
        ck.add(g, f"{model}: all {len(files)} embedded code/config files of the executed notebook = repository files", files and not differ, differ)
        info[folder] = {"overlay_files": len(files), "differ_from_repository": differ}
    for name in ("2_failed", "3_passed", "4_failed", "6_passed"):
        folder = SMOKE.format(name)
        files = overlay_files(backup, folder)
        c = yaml.safe_load(files["configs/phase3/selection_criteria.yaml"])
        diff = {k: (c.get(k), crit.get(k)) for k in set(c) | set(crit) if c.get(k) != crit.get(k)}
        differ = [n for n, b in files.items() if not (REPO / n).is_file() or (REPO / n).read_bytes() != b]
        info[folder] = {"overlay_files": len(files), "differ_from_repository": differ, "criteria_differences": diff}
        if name == "2_failed":
            ck.add(g, "smoke V2 carries the superseded draft criteria: only min_positive_seeds differs (3 then, 2 approved)",
                   diff == {"min_positive_seeds": (3, 2)}, diff)
        else:
            ck.add(g, f"smoke V{name[0]}: embedded selection criteria = approved criteria", not diff, diff or "identical")
    frozen = [n for n in overlay_files(backup, FULL["efficientnet_b0"]) if n.startswith(("src/plant_seedlings/training/",
              "src/plant_seedlings/data/", "src/plant_seedlings/models/", "configs/"))]
    a, b_, s3 = (overlay_files(backup, f) for f in (FULL["efficientnet_b0"], FULL["convnext_tiny"], SMOKE.format("3_passed")))
    ck.add(g, "both full runs used byte-identical code and configurations", a == b_, [n for n in set(a) | set(b_) if a.get(n) != b_.get(n)])
    changed = sorted(n for n in frozen if n in s3 and s3[n] != a[n])
    ck.add(g, "training, data, model code and configs shared with the first approved smoke run (V3) unchanged in the full runs",
           not changed, changed or f"{sum(n in s3 for n in frozen)} files identical")
    return info


def check_smoke(backup: Path, crit: dict, ck: Checks) -> dict:
    g, info = "smoke tests", {}
    v = lambda n, s: backup / SMOKE.format(f"{n}_{s}") / "kaggle_output"  # noqa: E731

    def checks_of(p: Path):
        j = json.loads(p.read_text())
        return sum(x["status"] == "PASS" for x in j["checks"]), len(j["checks"]), j
    n_ok, n, j = checks_of(v(2, "failed") / "outputs_p3/preflight.json")
    failed = [x for x in j["checks"] if x["status"] != "PASS"]
    ck.add(g, "V2: pre-flight 28 / 29, only the former B2 loss check failed", (n_ok, n) == (28, 29) and len(failed) == 1
           and "mean nll" in failed[0]["check"], failed)
    ck.add(g, "V2: no training run was started", not list((v(2, "failed") / "outputs_p3").glob("smoke_runs/**/metrics.json")))
    info["v2"] = {"preflight": f"{n_ok}/{n}", "failed_check": failed[0] if failed else None}
    n_ok, n, _ = checks_of(v(3, "passed") / "outputs_p3/preflight.json")
    ck.add(g, "V3: pre-flight 33 / 33", (n_ok, n) == (33, 33), f"{n_ok}/{n}")
    info["v3"] = {"preflight": f"{n_ok}/{n}"}
    text4 = kaggle_log(backup, SMOKE.format("4_failed"), "notebookfb0a8015fb")
    n_ok, n, _ = checks_of(v(4, "failed") / "outputs_p3/preflight.json")
    ck.add(g, "V4: pre-flight 41 / 41", (n_ok, n) == (41, 41), f"{n_ok}/{n}")
    ck.add(g, "V4: failure = reload cell only (B3 0 of 950 differ, B4 1 of 950 differ, AssertionError)",
           "B3: best.pt (111.4 MB) reloaded, predictions identical: True (0 of 950 differ)" in text4
           and "B4: best.pt (111.4 MB) reloaded, predictions identical: False (1 of 950 differ)" in text4
           and "AssertionError" in text4 and "[FAIL]" not in text4)
    text3 = kaggle_log(backup, SMOKE.format("3_passed"), "notebookfb0a8015fb")
    ck.add(g, "V3: checkpoint reload identical for B1 and B2",
           all(f"{a}: best.pt (16.4 MB) reloaded, predictions identical: True" in text3 for a in ("B1", "B2")))
    est = json.loads((v(6, "passed") / "outputs_p3/runtime_estimate.json").read_text())
    info["v4"] = {"preflight": f"{n_ok}/{n}"}
    info["v6_estimate"] = est
    base = v(6, "passed") / "outputs_p3"
    for pf in ("preflight.json", "preflight_efficientnet_b0.json"):
        n_ok, n, _ = checks_of(base / pf)
        ck.add(g, f"V6: {pf} 41 / 41", (n_ok, n) == (41, 41), f"{n_ok}/{n}")
    reload = {}
    for rep in sorted(base.rglob("reload_check.json")):
        arm = rep.parent.name
        j = json.loads(rep.read_text())
        npz = np.load(rep.parent / "logits_and_probabilities.npz", allow_pickle=False)
        keys = list(npz.files)
        ko = next(k for k in keys if "orig" in k and "logit" in k)
        kr = next(k for k in keys if ("reload" in k or "fresh" in k) and "logit" in k and "repeat" not in k and "bench" not in k)
        a, b = npz[ko].astype(np.float64), npz[kr].astype(np.float64)
        diff = np.abs(a - b)
        mism = int((a.argmax(1) != b.argmax(1)).sum())
        cj = j["checks"] if isinstance(j.get("checks"), list) else []
        n_ok = sum(x["status"] == "PASS" for x in cj)
        reload[arm] = {"max_logit_difference": float(diff.max()), "mean_logit_difference": float(diff.mean()),
                       "differing_predictions": mism, "images": int(a.shape[0]), "checks": f"{n_ok}/{len(cj)}", "keys": keys}
        ck.add(g, f"V6 reload {arm}: logits recomputed from npz within 0.05, 0 differing of 950, checks pass",
               a.shape == b.shape == (950, 12) and diff.max() <= 0.05 and mism == 0 and n_ok == len(cj) and len(cj) > 0, reload[arm])
    ck.add(g, "V6: reload reports for B3 and B4 found", set(reload) == {"B3", "B4"}, list(reload))
    info["v6"] = {"reload": reload}
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup", default=str(REPO / "results/kaggle_backup"))
    ap.add_argument("--out", default=str(REPO / "paper_assets"))
    args = ap.parse_args()
    backup, out = Path(args.backup), Path(args.out)
    ck = Checks()
    ref = load_reference(backup, ck)
    crit = yaml.safe_load((REPO / "configs/phase3/selection_criteria.yaml").read_text())
    runs = {(arm, s): load_run(run_dir(backup, arm, model, s), arm, model, s, ref, ck)
            for model, spec in ARCH.items() for arm in [spec["baseline"], *spec["arms"]] for s in SEEDS}
    check_conditions(runs, ref, ck)
    table, summary, deltas = aggregate(runs)
    selection = select(deltas, summary, crit)
    check_notebook_outputs(backup, runs, summary, deltas, selection, crit, ref, ck)
    logs = check_logs(backup, runs, ck)
    check_repository_files(runs, summary, deltas, selection, ref, ck)
    smoke = check_smoke(backup, crit, ck)
    provenance = check_provenance(backup, crit, ck)

    n_fail = sum(r["status"] == "FAIL" for r in ck.rows)
    groups = pd.DataFrame(ck.rows).groupby("group", sort=False).status.agg(total="size", passed=lambda s: int((s == "PASS").sum()))
    result = {"passed": len(ck.rows) - n_fail, "total": len(ck.rows), "groups": groups.reset_index().to_dict("records"),
              "summary": summary, "deltas": deltas, "selection": selection, "logs": logs, "smoke": smoke,
              "runs": table.to_dict("records"), "provenance": provenance, "checks": ck.rows}
    (out / "crosscheck_phase3.json").write_text(json.dumps(result, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    lines = [f"# Phase 3 – independent cross-check against the original Kaggle outputs: {'PASS' if n_fail == 0 else 'FAIL'}", "",
             f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS. Metrics, aggregates, paired differences and the selection rule are "
             "re-implemented in `scripts/verify_phase3_results.py` (no import from the training package), cross-checked with "
             "scikit-learn and compared unrounded (tolerance 1e-12 per run, 1e-9 for aggregates) with the files in "
             "`results/kaggle_backup/` (hashes: MANIFEST_PHASE3.csv).", "", "| Group | Passed | Total |", "|---|---:|---:|"]
    lines += [f"| {r.group} | {r.passed} | {r.total} |" for r in groups.reset_index().itertuples()]
    lines += ["", "## All checks", "", "| Status | Group | Check | Detail |", "|---|---|---|---|"]
    lines += [f"| {r['status']} | {r['group']} | {r['check']} | {r['detail'].replace('|', '/')[:240]} |" for r in ck.rows]
    (out / "crosscheck_report_phase3.md").write_text("\n".join(lines) + "\n")
    print(f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS")
    print(groups.to_string())
    for r in ck.rows:
        if r["status"] == "FAIL":
            print("FAIL:", r["group"], "|", r["check"], "|", r["detail"][:400])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
