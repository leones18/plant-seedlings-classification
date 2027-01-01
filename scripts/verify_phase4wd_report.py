"""Verify every number and every result-dependent statement of the Phase-4d (weight decay) report against the ORIGINAL run files.
Adapted from scripts/verify_phase4do_report.py.

    .venv/bin/python -I scripts/verify_phase4wd_report.py [--stand-in]
        [--claims paper_assets/phase4wd_report_claims.json] [--docx docs/Phase_4_Weight_Decay_Results.docx]
        [--pdf docs/Phase_4_Weight_Decay_Results.pdf] [--md docs/paper_ready_results_phase4_weight_decay.md]
        [--wd-root results/kaggle_backup_phase4wd] [--wd-folder MODEL=FOLDER] [--ls-root results/kaggle_backup_phase4ls] [--ls-folder MODEL=FOLDER]
        [--assets paper_assets] [--literature docs/literature_claims_phase4d_report.json]
        [--verification results/phase4_wd/verification/verification_60_runs.json] [--manifest ...]
        [--out results/phase4_wd/verification]       writes report_verification_phase4wd.json / .md here

1. Data values: every value inserted by scripts/build_phase4wd_report.cjs is recomputed here from the files the Kaggle notebooks wrote
   (predictions, histories, metrics, validation logits of the new runs and the Phase-4b recovered logits of the reference runs) with NumPy,
   SciPy and scikit-learn and with an own naive implementation of ECE / NLL / Brier - not from the derived tables of paper_assets and
   without the analysis code - formatted independently and compared with the text of the DOCX, PDF and the paper summary.
2. Result-dependent wording: the decisions of the pre-defined rule, the direction of the paired calibration differences, the
   over- / underconfidence labels and the fitting reading (from history.csv) are re-derived independently and must equal the sentences that the build script generated.
3. Literal numbers: after removing the data values, every remaining digit must belong to a listed identifier or constant.
4. Literature: every cited claim exists in the claims file; with real results all cited claims must be verified.
5. Files: DOCX integrity, embedded figures, tables, PDF text, asset files, and the pre-execution snapshot of earlier files.
Read-only apart from the files written into --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from xml.dom import minidom

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--claims", default=str(REPO / "paper_assets/phase4wd_report_claims.json"))
ap.add_argument("--docx", default=str(REPO / "docs/Phase_4_Weight_Decay_Results.docx"))
ap.add_argument("--pdf", default=str(REPO / "docs/Phase_4_Weight_Decay_Results.pdf"))
ap.add_argument("--md", default=str(REPO / "docs/paper_ready_results_phase4_weight_decay.md"))
ap.add_argument("--backup", default=str(REPO / "results/kaggle_backup"))
ap.add_argument("--ext3", default=str(REPO / "results/kaggle_backup_phase3_extension"))
ap.add_argument("--p4", default=str(REPO / "results/kaggle_backup_phase4"))
ap.add_argument("--wd-root", default=str(REPO / "results/kaggle_backup_phase4wd"))
ap.add_argument("--wd-folder", action="append", default=[], metavar="MODEL=FOLDER")
ap.add_argument("--ls-root", default=str(REPO / "results/kaggle_backup_phase4ls"))
ap.add_argument("--ls-folder", action="append", default=[], metavar="MODEL=FOLDER")
ap.add_argument("--assets", default=str(REPO / "paper_assets"))
ap.add_argument("--literature", default=str(REPO / "docs/literature_claims_phase4d_report.json"))
ap.add_argument("--verification", default=str(REPO / "results/phase4_wd/verification/verification_60_runs.json"))
ap.add_argument("--manifest", default=str(REPO / "results/kaggle_backup_phase4wd/MANIFEST_PHASE4WD.json"))
ap.add_argument("--snapshot", default=str(REPO / "results/phase4_wd/preparation/files_before_the_runs_sha256.json"))
ap.add_argument("--out", default=str(REPO / "results/phase4_wd/verification"))
ap.add_argument("--stand-in", action="store_true", help="PIPELINE TEST ONLY: stand-in tree; literature status and manifest are not required")
ARGS = ap.parse_args()
DOCX, PDF, MDF, CLAIMS = Path(ARGS.docx), Path(ARGS.pdf), Path(ARGS.md), Path(ARGS.claims)
ASSETS = Path(ARGS.assets)
BK, EXT, P4, LSR, WDR = Path(ARGS.backup), Path(ARGS.ext3), Path(ARGS.p4), Path(ARGS.ls_root), Path(ARGS.wd_root)

ARMS, NEW, SEEDS = ["A2", "W1", "W2", "C0", "W3", "W4"], ["W1", "W2", "W3", "W4"], list(range(10))
SETS = {"original_0-2": [0, 1, 2], "new_3-9": list(range(3, 10)), "all_0-9": SEEDS}
WD = {"A2": "0.0001", "W1": "0.05", "W2": "0.5", "C0": "0.0001", "W3": "0.5", "W4": "5.0"}  # written down a second time (docs/phase4_weight_decay_plan.md)
MODELS = ["efficientnet_b0", "convnext_tiny"]
LR = {"efficientnet_b0": "0.001", "convnext_tiny": "0.0001"}
REFARM = {"efficientnet_b0": "A2", "convnext_tiny": "C0"}
ARMS_OF = {"efficientnet_b0": ["W1", "W2"], "convnext_tiny": ["W3", "W4"]}
BG, LSB, K = "Black-grass", "Loose Silky-bent", 12
GAP_TOL = 0.005
model_of = lambda a: "efficientnet_b0" if a in ("A2", "W1", "W2") else "convnext_tiny"  # noqa: E731
ref_of = lambda a: REFARM[model_of(a)]  # noqa: E731
P2B = BK / "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
EXT_FOLDER = {"efficientnet_b0": "efficientnet_b0_v2", "convnext_tiny": "convnext_tiny_v1"}
rows: list[tuple[str, str, bool, str]] = []


def add(group: str, what: str, ok, detail="") -> None:
    rows.append((group, what, bool(ok), str(detail)))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def outputs(root: Path, given_list: list, tag: str, model: str) -> Path:
    given = dict(x.split("=", 1) for x in given_list)
    if model in given:
        folder = root / given[model]
    else:
        found = sorted(root.glob(f"{model}_{tag}_v*"), key=lambda p: int(re.search(r"_v(\d+)$", p.name).group(1)))
        if len(found) != 1:
            raise SystemExit(f"expected exactly one folder {model}_{tag}_v* in {root}, found {[p.name for p in found]}; pass --{tag}-folder")
        folder = found[0]
    return folder / f"kaggle_output/outputs_p4{tag}"


wd_outputs = lambda model: outputs(WDR, ARGS.wd_folder, "wd", model)  # noqa: E731
ls_outputs = lambda model: outputs(LSR, ARGS.ls_folder, "ls", model)  # noqa: E731


def run_dir(arm: str, seed: int) -> Path:
    m = model_of(arm)
    tail = f"{m}/lr{LR[m]}_seed{seed}"
    if arm in NEW:
        return wd_outputs(m) / "runs" / arm / tail
    if arm == "A2":
        return P4 / "efficientnet_b0_v3/kaggle_output/outputs_p4/runs/A2" / tail
    if seed >= 3:
        return EXT / EXT_FOLDER[m] / "kaggle_output/outputs_p3ext/runs/C0" / tail
    return P2B / tail


def logits_file(arm: str, seed: int) -> Path:
    if arm in NEW:
        return run_dir(arm, seed) / "val_logits.npy"
    return ls_outputs(model_of(arm)) / "reference_logits" / arm / model_of(arm) / f"seed{seed}" / "val_logits.npy"


# ------------------------------------------------------------------------------------------------ independent calibration (naive loops)
def calibration(z: np.ndarray, y: np.ndarray) -> dict:
    z = z.astype(np.float64)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    conf, pred = p.max(1), p.argmax(1)
    ok = pred == y
    n = len(y)
    ece = 0.0
    for b in range(15):
        lo, hi = b / 15, (b + 1) / 15
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.sum() / n * abs(ok[m].mean() - conf[m].mean())
    nll = float(-np.mean(np.log(p[np.arange(n), y])))
    brier = float(np.mean([(p[i] - np.eye(K)[y[i]]).dot(p[i] - np.eye(K)[y[i]]) for i in range(n)]))
    return {"ece": float(ece), "nll": nll, "brier": brier, "accuracy": float(ok.mean()), "mean_confidence": float(conf.mean()),
            "confidence_correct": float(conf[ok].mean()) if ok.any() else float("nan"),
            "confidence_wrong": float(conf[~ok].mean()) if (~ok).any() else float("nan"), "n_wrong": int((~ok).sum()), "flips": 0}


class Originals:
    def __init__(self):
        train = pd.read_csv(REPO / "splits/v2_grouped/train.csv")
        val = pd.read_csv(REPO / "splits/v2_grouped/val.csv")
        s = pd.read_csv(REPO / "configs/val_strict_subset.csv")
        self.strict = set(s.loc[s["strict"].astype(str).str.lower() == "true", "filepath"])
        self.train_n, self.val_n = train.label.value_counts(), val.label.value_counts()
        self.names = sorted(self.train_n.index)
        self.N, self.C = len(train), len(self.names)
        self.idx = {c: i for i, c in enumerate(self.names)}
        self.minority = [c for c in self.names if self.train_n[c] < self.N / self.C]
        self.run, self.pred, self.metrics, self.per_class, self.hist, self.cal = {}, {}, {}, {}, {}, {}
        k = self.names
        for a in ARMS:
            for seed in SEEDS:
                d = run_dir(a, seed)
                raw = pd.read_csv(d / "val_predictions.csv")
                p = raw.sort_values("filepath").reset_index(drop=True)
                m = json.loads((d / "metrics.json").read_text())
                h = pd.read_csv(d / "history.csv")
                mask = p.filepath.isin(self.strict).to_numpy()
                pr, rc, f1, _ = precision_recall_fscore_support(p.true, p.pred, labels=k, zero_division=0)
                cm = confusion_matrix(p.true, p.pred, labels=k)
                bi, li = k.index(BG), k.index(LSB)
                self.run[(a, seed)] = {
                    "val_accuracy": accuracy_score(p.true, p.pred), "val_macro_f1": f1_score(p.true, p.pred, average="macro"),
                    "val_balanced_accuracy": balanced_accuracy_score(p.true, p.pred),
                    "strict_accuracy": accuracy_score(p.true[mask], p.pred[mask]), "strict_macro_f1": f1_score(p.true[mask], p.pred[mask], average="macro"),
                    "strict_balanced_accuracy": balanced_accuracy_score(p.true[mask], p.pred[mask]),
                    "minority_recall": float(np.mean([rc[k.index(c)] for c in self.minority])), "black_grass_recall": rc[bi],
                    "black_grass_precision": pr[bi], "black_grass_f1": f1[bi], "bg_as_lsb": int(cm[bi, li]), "lsb_as_bg": int(cm[li, bi])}
                self.pred[(a, seed)], self.metrics[(a, seed)], self.hist[(a, seed)] = p, m, h
                self.per_class[(a, seed)] = {"precision": pr, "recall": rc, "f1": f1}
                z = np.load(logits_file(a, seed))
                y = raw["true"].map(self.idx).to_numpy()
                c = calibration(z, y)
                c["flips"] = int((z.argmax(1) != raw["pred"].map(self.idx).to_numpy()).sum())
                self.cal[(a, seed)] = c
        files = self.pred[("A2", 0)].filepath.to_numpy()
        truth = self.pred[("A2", 0)].true.to_numpy()
        self.files, self.truth = files, truth
        self.fit = {}
        for (a, s), h in self.hist.items():  # own recomputation of the fitting measures (scripts/phase4wd_analysis.py FIT_RULES)
            m = self.metrics[(a, s)]
            at = h[h.epoch == m["best_epoch"]].iloc[0]
            nomix = model_of(a) == "convnext_tiny"
            self.fit[(a, s)] = {"val_loss_min": float(h.val_loss.min()), "epoch_of_val_loss_min": int(h.epoch.to_numpy()[np.argmin(h.val_loss.to_numpy())]),
                                "val_loss_rise": float(h.val_loss.to_numpy()[-1] - h.val_loss.min()), "val_macro_f1_best": float(h.val_macro_f1.max()),
                                "train_loss_last": float(h.train_loss.to_numpy()[-1]), "train_accuracy_last": float(h.train_accuracy.to_numpy()[-1]),
                                "train_minus_val_loss_at_best": float(at.train_loss - at.val_loss) if nomix else float("nan")}
        self.wrong = {k_: (p.pred.to_numpy() != p.true.to_numpy()) for k_, p in self.pred.items()}
        self.cache = {}

    def vals(self, a, st, m):
        src = self.cal if m in CAL_METRICS else self.fit if m in FIT_METRICS else self.run
        return np.array([src[(a, s)][m] for s in SETS[st]], dtype=float)

    def diffs(self, a, st, m):
        return self.vals(a, st, m) - self.vals(ref_of(a), st, m)

    def interval(self, d):
        n = len(d)
        h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
        return d.mean() - h, d.mean() + h

    def dyn(self, a, col):
        m = {s: self.metrics[(a, s)] for s in SEEDS}
        h = {s: self.hist[(a, s)] for s in SEEDS}
        if col == "runs_ended_early":
            return sum(m[s]["epochs_run"] < 30 for s in SEEDS)
        if col == "runs_best_last3":
            return sum(m[s]["best_epoch"] >= m[s]["epochs_run"] - 2 and m[s]["epochs_run"] == 30 for s in SEEDS)
        if col == "epochs_run_mean":
            return np.mean([m[s]["epochs_run"] for s in SEEDS])
        if col == "best_epoch_mean":
            return np.mean([m[s]["best_epoch"] for s in SEEDS])
        if col == "epochs99_mean":
            return np.mean([int(h[s].epoch[h[s].val_macro_f1 >= 0.99 * h[s].val_macro_f1.max()].iloc[0]) for s in SEEDS])
        if col == "loss_at_best_mean":
            return np.mean([float(h[s].val_loss[h[s].epoch == m[s]["best_epoch"]].iloc[0]) for s in SEEDS])
        raise KeyError(col)

    def wrong_counts(self, a):
        return np.sum([self.wrong[(a, s)] for s in SEEDS], axis=0)

    def treatment(self, a, s):
        """Own computation from best.pt and history.csv: shrinkage by the decay alone (product over steps) and L2 norms by parameter kind."""
        if (a, s) in self.cache:
            return self.cache[(a, s)]
        import torch

        ck = torch.load(run_dir(a, s) / "best.pt", map_location="cpu", weights_only=True)["model_state"]
        sq = dict.fromkeys(("weights", "head", "norm_scale", "bias", "layer_scale"), 0.0)
        for name, x in ck.items():
            if "running_" in name or "num_batches" in name:
                continue
            kind = ("head" if name in ("classifier.weight", "head.fc.weight") else "layer_scale" if name.endswith(".gamma") else "bias" if name.endswith(".bias")
                    else "norm_scale" if x.dim() == 1 else "weights")
            sq[kind] += float(np.square(x.numpy().astype(np.float64)).sum())
        h, keep = self.hist[(a, s)], 1.0
        for lr in h.lr[h.epoch <= self.metrics[(a, s)]["best_epoch"]]:
            keep *= (1 - float(lr) * float(WD[a])) ** math.ceil(self.N / 32)
        self.cache[(a, s)] = {**{k: math.sqrt(v) if v else float("nan") for k, v in sq.items()}, "shrink_to_best_pct": 100 * (1 - keep)}
        return self.cache[(a, s)]

    def value(self, key: str):
        p = key.split("|")
        k = p[0]
        if k == "d":
            v = self.vals(p[1], "all_0-9", p[2])
            return {"mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v), "min": v.min(), "max": v.max()}[p[3]]
        if k == "iv":
            d = self.diffs(p[1], p[2], p[3])
            lo, hi = self.interval(d)
            return {"mean": d.mean(), "low": lo, "high": hi, "seeds_up": int((d > 0).sum()), "seeds_down": int((d < 0).sum())}[p[4]]
        if k == "sens":
            d = self.diffs(p[1], "all_0-9", p[2])
            loo = [np.delete(d, i).mean() for i in range(len(d))]
            return {"mean": d.mean(), "median": np.median(d), "leave_one_out_min": min(loo), "leave_one_out_max": max(loo)}[p[3]]
        if k == "cal":
            v = self.vals(p[1], "all_0-9", p[2])
            return {"mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v), "min": v.min(), "max": v.max()}[p[3]]
        if k == "calpd":
            d = self.diffs(p[1], "all_0-9", p[2])
            lo, hi = self.interval(d)
            return {"mean": d.mean(), "low": lo, "high": hi, "seeds_up": int((d > 0).sum()), "seeds_down": int((d < 0).sum())}[p[3]]
        if k == "des":  # design quantities, second implementation: explicit product over all 3,570 steps
            lr, wd = float(LR[model_of(p[1])]), float(WD[p[1]])
            if p[2] == "step":
                return lr * wd
            if p[2] == "norm":
                return lr * wd * math.sqrt(3800 * 30 / 32)
            keep = 1.0
            for epoch in range(30):
                for _ in range(119):
                    keep *= 1 - wd * lr * 0.5 * (1 + math.cos(math.pi * epoch / 30))
            return 100 * (1 - keep)
        if k == "trt":
            v = [self.treatment(p[1], s)[p[2]] for s in SEEDS]
            return {"mean": float(np.mean(v)), "min": min(v), "max": max(v)}[p[3]]
        if k == "tiv":
            d = np.array([100 * (self.treatment(p[1], s)[p[2]] / self.treatment(ref_of(p[1]), s)[p[2]] - 1) for s in SEEDS])
            lo, hi = self.interval(d)
            return {"mean": d.mean(), "low": lo, "high": hi}[p[3]]
        if k in ("ls", "do"):  # calibration intervals of Phase 4b / 4c (their own verified analysis files); used only in Section 7.4
            r = pd.read_csv(REPO / f"results/phase4_{k}/analysis/calibration_intervals.csv")
            r = r[(r.arm == p[1]) & (r.metric == p[2])]
            assert len(r) == 1, key
            return float(r.iloc[0][p[3]])
        if k == "gap":
            return self.vals(p[1], "all_0-9", "mean_confidence").mean() - self.vals(p[1], "all_0-9", "accuracy").mean()
        if k == "fit":
            return self.vals(p[1], "all_0-9", p[2]).mean()
        if k == "fiv":
            d = self.diffs(p[1], "all_0-9", p[2])
            lo, hi = self.interval(d)
            return {"mean": d.mean(), "low": lo, "high": hi}[p[3]]
        if k == "tr":
            return self.dyn(p[1], p[2])
        if k == "cost":
            if p[1] == "sessions":
                return sum(s.get("session_hours", 0) for s in json.loads((REPO / "results/phase4_wd/kaggle_sessions.json").read_text())["sessions"])
            m = [self.metrics[(a, s)] for a in (NEW if p[1] == "new" else [p[1]]) for s in SEEDS]
            return {"minutes": lambda: np.mean([x["train_seconds"] for x in m]) / 60, "hours": lambda: sum(x["train_seconds"] for x in m) / 3600,
                    "epoch_seconds": lambda: np.mean([x["train_seconds"] / x["epochs_run"] for x in m])}[p[2]]()
        if k == "err":
            return sum(self.cal[(p[1], s)]["n_wrong"] for s in SEEDS)
        if k == "bgls":
            return sum(self.run[(p[1], s)]["bg_as_lsb"] + self.run[(p[1], s)]["lsb_as_bg"] for s in SEEDS)
        if k == "chg":
            a = p[1]
            wa, wr = self.wrong_counts(a), self.wrong_counts(ref_of(a))
            return {"images_with_fewer_errors": int((wa < wr).sum()), "images_with_more_errors": int((wa > wr).sum()),
                    "net_error_count_change": int(wa.sum() - wr.sum()), "images_wrong_in_all_10_runs": int((wa == 10).sum()),
                    "images_wrong_in_all_10_runs_reference": int((wr == 10).sum())}[p[2]]
        if k == "mis":
            tot = sum(self.wrong_counts(a) for a in ARMS)
            return {"images": int((tot > 0).sum()), "once": int((tot == 1).sum()), "all": int((tot == 60).sum()), "atleast30": int((tot >= 30).sum()), "errors": int(tot.sum())}[p[1]]
        if k == "pc":
            v = np.array([self.per_class[(p[1], s)][p[3]][self.names.index(p[2])] for s in SEEDS])
            return v.mean() if p[4] == "mean" else v.std(ddof=1)
        if k == "n":
            return len(self.truth) if p[1] == "val" else len(self.run)
        if k == "calflip":
            return max(self.cal[(a, s)]["flips"] for a in ARMS for s in SEEDS if (a in NEW) != (p[1] == "ref"))
        if k == "ver":
            v = VER
            return v["passed"] if p[1] == "passed" else v["total"] if p[1] == "total" else next(g for g in v["groups"] if g["group"] == p[2])["passed" if p[1] == "gpassed" else "total"]
        if k == "man":
            m = json.loads(Path(ARGS.manifest).read_text())
            return len(m["files"]) if p[1] == "files" else m["total_bytes"]
        if k == "lit":
            lit = json.loads(Path(ARGS.literature).read_text())
            return sum(c["status"] == "verified" for c in lit) if p[1] == "verified" else len(lit)
        raise KeyError(key)


CAL_METRICS = {"ece", "nll", "brier", "accuracy", "mean_confidence", "confidence_correct", "confidence_wrong"}
FIT_METRICS = {"val_loss_min", "epoch_of_val_loss_min", "val_loss_rise", "val_macro_f1_best", "train_loss_last", "train_accuracy_last", "train_minus_val_loss_at_best"}
VER = json.loads(Path(ARGS.verification).read_text())


# ------------------------------------------------------------------------------------------------ formats (independent implementation)
def fixed(v, nd):
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)) if nd else str(Decimal(repr(float(v))).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def signed(v, nd):
    v = float(v)
    if abs(v) < 0.5 * 10 ** -nd:
        return fixed(0, nd)
    return ("+" if v > 0 else "−") + fixed(abs(v), nd)


def integer(v):
    assert abs(float(v) - round(float(v))) < 1e-9, v
    return str(int(round(float(v))))


FORMATS = {"p1": lambda v: fixed(v * 100, 1), "p2": lambda v: fixed(v * 100, 2), "s1": lambda v: signed(v * 100, 1), "s2": lambda v: signed(v * 100, 2),
           "i": integer, "si": lambda v: signed(v, 0), "c": lambda v: f"{int(round(v)):,}", "f0": lambda v: fixed(v, 0), "f1": lambda v: fixed(v, 1),
           "f2": lambda v: fixed(v, 2), "f3": lambda v: fixed(v, 3), "s1raw": lambda v: signed(v, 1),
           "sci": lambda v: (lambda m, e: f"{m}e{int(e)}")(*f"{float(v):.0e}".split("e")), "sg2": lambda v: f"{float(v):#.2g}".rstrip("."), "f4": lambda v: fixed(v, 4), "s2raw": lambda v: signed(v, 2), "s4raw": lambda v: signed(v, 4),
           "mb": lambda v: fixed(v / 1e6, 1), "gb": lambda v: fixed(v / 1e9, 2)}

ALLOWED = [
    ("constant: page range of Krogh and Hertz", r"Systems 4, 950–957"),
    ("constant: design counts 2", r"\b(?:40|20) (?:new|reference|verified|reused)\b|\b10 \(seeds 0–9\)|\b10 (?:seeds|runs)\b|\(10 seeds\)|\bPhase-4[bcd]\b|^0\.00?$|\b2020s\b|\bone-hot\b"),
    ("constant: literature numbers", r"0\.025 and 0\.05|weight decay 0\.05 and base learning rate 4e-3|weight decay 1e-[58]|learning rate 5e-5|CIFAR-10|ImageNet32x32|the value 0\.05|For ConvNeXt-Tiny 0\.05|less than 1 %|\bL2\b|L2-SP"),
    ("constant: weight decays of the design", r"weight decay (?:of )?0\.0001|(?:weight decay|wd|\() ?(?:0\.05|0\.5|5\.0)\b|^(?:0\.0001|0\.05|0\.5|5\.0)$"),
    ("identifier: file or folder path", r"(?:results|paper_assets|configs|docs|scripts|splits|notebooks|analysis|src)/[\w./*…-]*"),
    ("identifier: file name", r"[\w…*-]+\.(?:csv|json|md|png|svg|pdf|py|cjs|yaml|ipynb|pt|sh|zip|\*)"),
    ("identifier: asset name", r"`?(?:table|fig)\d+(?:_p4wd)?(?:_[a-z_]+)?_?\*?`?|`?fig\d+`?|`?fig\d+`?[–-]`?fig\d+`?"),
    ("identifier: cross-reference", r"\b(?:Section|Table|Figure|Equation|equation)s? \d+(?:\.\d+)?(?: to \d(?:\.\d)?\b)?|\bequation \(\d\)|\((?:Table|Figure) \d+\)|equations? \(\d\)"),
    ("identifier: arm, split, phase", r"\b(?:[AW][1-4]|[AC][0-4]|v2d|Phases? [1-5][bcd]?(?: and [1-5][bcd]?)?|li_l2sp)\b"),
    ("identifier: arm minus reference", r"\b[AW]\d−[AC]\d\b"),
    ("identifier: hypotheses, arms of earlier phases", r"\bH[1-4]\b|\b[LD][1-4]\b"),
    ("identifier: model, metric, hardware, hash names", r"EfficientNet-B0|efficientnet_b0(?:\.ra_in1k)?|convnext_tiny(?:\.fb_in1k)?|ConvNeXt-T\b|ImageNet-1k|[Mm]acro-F1|\bF1\b|SHA-256|\bT4\b|float(?:16|32)|1k|ECE|NLL|Brier"),
    ("seed sets of the design", r"[Ss]eeds? (?:0–2|3–9|0–9)|\b(?:0–2|3–9|0–9)\b"),
    ("criterion text", r"at least 0\.25 points|at least 7 of 10|0\.5 points|0\.25 points|≥ (?:0\.25 points|7 of 10|−0\.5 points|0)(?!\d)|7 of 10|patience[- ]7|0\.5 points"),
    ("design counts", r"\bof (?:3|7|10|12|950|60)\b|\b(?:60|40|20) (?:new |training |reference |independent )?(?:runs|checks)|\ball (?:60|40|20)\b|\b(?:two|ten|six|one|three|four|seven|twelve)\b|\b10 \(seeds 0–9\)|\(20 reused, 40 new\)|\bten seeds|\bat least 30 of 60 runs|\bof 60 runs|\b60 runs"),
    ("statistics notation", r"t\(0\.975, n − 1\)|n − 1|95 %|\bn − 1\b"),
    ("equation label", r"^\s*\(\d\)$"),
    ("heading number", r"^\d{1,2}(?:\.\d)?  "),
    ("date", r"\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) 20\d\d\b"),
    ("equation notation", r"1 − lr|\(1 − η|s = 1 −|all 119 steps"),
    ("constant: reference configuration", r"seed \+ 200017|\b200017\b|α 1\.0, p 0\.5|α = 1\.0|α 1\.0"),
    ("design: protocol", r"before epoch 30|epoch 30|last three of 30 epochs|last three epochs|30 epochs|budget of 30|best in last 3|last 3|\b99 %|Epochs to 99 %|of the best macro-F1|ended early|seven epochs"),
    ("constant: data", r"\b950\b|\b896\b|\b9,500\b|\b12 classes|\btwelve|\bseven|950-image"),
    ("constant: image size", r"224 × 224"),
    ("constant: augmentation", r"scale 0\.6–1\.0|up to 180°|colour jitter 0\.1"),
    ("constant: optimisation", r"batch size 32|\b1e-[34]\b|cosine schedule over 30 epochs|over 30 epochs"),
    ("constant: bins", r"\b15 (?:equal-width )?(?:bins|confidence bins)|\b20 bins|15 bins|\(0, 1\]|0 label flips|\b15\b-bin"),
    ("constant: references", r"\b(?:Loshchilov|Krogh|van Laarhoven|Zhang|D.Angelo|Li|Kornblith|Tan|Liu|Yun|Guo|Wightman|Giselsson)\b[^.;)]*?\b(?:1991|2017|2018|2019|2020|2022|2024)\b|arXiv:\d{4}\.\d{4,5}|\b\d{4}\.\d{4,5}\b|\(\d{4}\)|\b(?:1991|2017|2018|2019|2020|2022|2024)\b|Systems 4, 950–957|950–957|\bImageNet\b"),
    ("constant: software versions", r"Python [\d.]+|torch [\w.+]+(?<!\.)|timm [\d.]+(?<!\.)|CUDA [\d.]+(?<!\.)"),
    ("constant: table cells of the design", r"\b\d\b(?= *$)"),
    ("constant: label-smoothing factors of Phase 4b", r"ε = 0\.05(?: and 0\.10)?|ε = 0\.10"),
    ("constant: tolerance wording", r"above 0\.5 points|more than 0\.5 points|tolerance 0\.5 points"),
    ("constant: figure reference ranges", r"figures? ?\d+[–-]\d+|`fig\d+`"),
    ("constant: multiples", r"\bTable [AB]\b|\b(?:1|2|3)\. \*\*"),
]


def docx_text_runs() -> list[str]:
    with zipfile.ZipFile(DOCX) as z:
        dom = minidom.parseString(z.read("word/document.xml"))
    out = []
    for para in dom.getElementsByTagName("w:p"):
        style = para.getElementsByTagName("w:pStyle")
        if style and str(style[0].getAttribute("w:val")).upper().startswith("TOC"):
            continue  # cached entries of the Word table-of-contents field
        for r in para.getElementsByTagName("w:r"):
            t = "".join(n.firstChild.data if n.firstChild else "" for n in r.getElementsByTagName("w:t"))
            if t:
                out.append(t)
    return out


def strip_claims(r: dict) -> str:
    t = r["text"]
    for c in sorted(r["claims"], key=lambda c: -c["start"]):
        t = t[:c["start"]] + "⁣" + t[c["end"]:]
    return t


# ------------------------------------------------------------------------------------------------ independent decision rule and wording
def independent_wording(o: Originals) -> dict:
    crit = yaml.safe_load((REPO / "configs/phase4_wd/selection_criteria.yaml").read_text())
    W = {"fail": {}, "qual": {}, "dir": {}, "conf": {}, "selected": {}, "fit": {}}
    gain, ok = {}, {}
    for a in NEW:
        d = o.diffs(a, "all_0-9", "val_macro_f1")
        acc = o.diffs(a, "all_0-9", "val_accuracy").mean()
        strict = o.diffs(a, "all_0-9", "strict_macro_f1").mean()
        tests = {"mean_gain": d.mean() >= crit["min_mean_gain"], "positive_seeds": int((d > 0).sum()) >= crit["min_positive_seeds"],
                 "accuracy_guard": acc >= -crit["max_accuracy_drop"], "strict_guard": strict >= crit["min_strict_gain"]}
        qual = all(tests.values())
        loo = min(np.delete(d, i).mean() for i in range(len(d)))
        fragile = qual and loo < crit["min_mean_gain"]
        gain[a], ok[a] = d.mean(), qual
        text = {"mean_gain": "mean macro-F1 gain of at least 0.25 points", "positive_seeds": "macro-F1 higher in at least 7 of 10 paired seeds",
                "accuracy_guard": "mean accuracy not more than 0.5 points lower", "strict_guard": "mean strict-subset macro-F1 not lower"}
        W["qual"][a] = ("meets all four thresholds but is flagged fragile" if fragile else "meets all four thresholds") if qual else "does not meet the rule"
        W["fail"][a] = "no criterion failed" if qual else "failed criteria: " + "; ".join(text[t] for t in tests if not tests[t])
        W["dir"][a] = {}
        for m in ("ece", "nll", "brier"):
            lo, hi = o.interval(o.diffs(a, "all_0-9", m))
            W["dir"][a][m] = "lower" if hi < 0 else "higher" if lo > 0 else "unclear"
        side = {}
        for m in ("val_loss_rise", "val_loss_min", "val_macro_f1_best"):
            lo, hi = o.interval(o.diffs(a, "all_0-9", m))
            side[m] = "lower" if hi < 0 else "higher" if lo > 0 else "unclear"
        W["fit"][a] = {"overfitting": {"lower": "less", "higher": "more"}.get(side["val_loss_rise"], "not distinguishable"),
                       "underfitting_signs": side["val_loss_min"] == "higher" and side["val_macro_f1_best"] == "lower"}
    for a in ARMS:
        g = o.vals(a, "all_0-9", "mean_confidence").mean() - o.vals(a, "all_0-9", "accuracy").mean()
        W["conf"][a] = "overconfident" if g > GAP_TOL else "underconfident" if g < -GAP_TOL else "close to calibrated on average"
    for m in MODELS:
        qual = [a for a in ARMS_OF[m] if ok[a]]
        pick = None
        if qual:  # rule of the criteria file: arms within min_mean_gain of the best mean -> higher Black-grass F1, then the smaller p
            best = max(gain[a] for a in qual)
            top = [a for a in qual if best - gain[a] < crit["min_mean_gain"]]
            pick = min(top, key=lambda a: (-round(o.vals(a, "all_0-9", "black_grass_f1").mean(), 12), float(WD[a])))
        W["selected"][m] = pick
    return W


def check_wording(o: Originals, rec: dict) -> None:
    g = "wording rules"
    W = independent_wording(o)
    R = rec["wording"]
    for part in ("fail", "qual", "dir", "conf", "selected", "fit"):
        same = all(R[part].get(k) == v for k, v in W[part].items())
        add(g, f"generated wording '{part}' equals the independently re-derived value for {len(W[part])} entries", same,
            [(k, R[part].get(k), v) for k, v in W[part].items() if R[part].get(k) != v][:5])
    dec = json.loads(Path(ARGS.verification).read_text())
    dj = dec.get("decisions", {})
    agree = all(dj[m]["verdicts"][a]["qualifies"] == (W["qual"][a] != "does not meet the rule") for m in dj for a in dj[m]["verdicts"]) if dj else False
    add(g, "decisions in the run verification file agree with the independent rule", agree)
    text = " ".join(docx_text_runs())
    for m, sel in W["selected"].items():
        label = "EfficientNet-B0" if m == "efficientnet_b0" else "ConvNeXt-Tiny"
        want = (f"For {label} the pre-defined rule selects {sel} (weight decay {WD[sel]}) over the reference {REFARM[m]}." if sel
                else f"For {label} no weight-decay arm satisfies the pre-defined rule; the reference {REFARM[m]} is kept.")
        add(g, f"decision sentence for {label} stands in the DOCX", want in text, want)
    for a in NEW:
        add(g, f"{a}: qualification and failed-criteria sentence stand in the DOCX", f"{a} {W['qual'][a]} ({W['fail'][a]})." in text)
    # fitting sentences, rebuilt from the independent fitting reading
    for a in NEW:
        f, ref = W["fit"][a], ref_of(a)
        over = (f"the validation loss rises less after its minimum than in {ref} (less overfitting by the pre-declared rule)" if f["overfitting"] == "less" else
                f"the validation loss rises more after its minimum than in {ref} (more overfitting by the pre-declared rule)" if f["overfitting"] == "more" else
                f"the rise of the validation loss after its minimum is not distinguishable from {ref}")
        under = ("it shows signs of underfitting (higher minimum validation loss and lower best macro-F1 than the reference, both intervals excluding zero)" if f["underfitting_signs"]
                 else "it shows no signs of underfitting by the pre-declared rule")
        sentence = f"For {a} {over}; {under}."
        add(g, f"{a}: fitting sentence (independent reading from history.csv) stands in the DOCX and in the paper summary", sentence in text and sentence in MDF.read_text(), sentence)
    if not ARGS.stand_in:
        add(g, "no selected arm contradicts the mean-gain threshold (selected => gain >= 0.25 points)",
            all(sel is None or o.diffs(sel, "all_0-9", "val_macro_f1").mean() >= 0.0025 for sel in W["selected"].values()))


def check_claims(o: Originals) -> dict:
    data = json.loads(CLAIMS.read_text())
    claims = {c["id"]: c for c in data["claims"]}
    bad = []
    for c in claims.values():
        try:
            want = FORMATS[c["fmt"]](o.value(c["key"]))
        except Exception as e:  # noqa: BLE001
            want = f"error {type(e).__name__}: {e}"
        if want != c["text"]:
            bad.append((c["key"], c["text"], want))
    add("data values", f"{len(claims)} data values recomputed from the original files equal the inserted text (DOCX and paper summary)", not bad, bad[:15])
    ledger = [r for r in data["runs"] if r["text"]]
    cc = pd.read_csv(ASSETS / "tables/table108_p4wd_confusion_counts.csv").set_index(["arm", "true", "predicted"])["count_10_seeds"]
    own = {(a, t, q): 0 for a in ARMS for t in o.names for q in o.names}
    for (a, _), pr in o.pred.items():
        for t, q in zip(pr.true, pr.pred):
            own[(a, t, q)] += 1
    add("data values", "confusion matrices (table 108) equal a count from the saved predictions, 6 x 9,500 predictions", cc.to_dict() == own and int(cc.sum()) == 57000, int(cc.sum()))
    actual = docx_text_runs()
    mism = next((i for i, (a, b) in enumerate(zip(actual, [r["text"] for r in ledger])) if a != b), None)
    add("data values", f"the {len(actual)} text runs of the DOCX are exactly the recorded runs, in order", len(actual) == len(ledger) and mism is None,
        f"{len(actual)} vs {len(ledger)}; first difference at {mism}: {actual[mism][:60] if mism is not None and mism < len(actual) else ''}")
    md = data["markdown"]
    add("data values", "paper summary file = recorded text", MDF.read_text() == md["text"])
    placed = [(r, c) for r in [*ledger, md] for c in r["claims"]]
    wrong = [c for r, c in placed if r["text"][c["start"]:c["end"]] != claims[c["id"]]["text"]]
    add("data values", f"all {len(placed)} placed values stand at their recorded positions; every verified value appears", not wrong and {c["id"] for _, c in placed} == set(claims), wrong[:5])
    # literature table cells are quoted from docs/literature_claims_phase4d_report.json (checked there against the original papers)
    litq = sorted({str(v) for c in json.loads(Path(ARGS.literature).read_text()) for k in ("claim", "source", "location") for v in [c[k]]}, key=len, reverse=True)
    for name, items in (("DOCX", [strip_claims(r) for r in ledger]), ("paper summary", strip_claims(md).split("\n"))):
        left = []
        for t0 in items:
            t = re.sub(r"^\d\. ", "", t0) if name == "paper summary" else t0
            for q in litq:
                t = t.replace(q, " ")
            for _, pat in ALLOWED:
                t = re.sub(pat, " ", t)
            if re.search(r"\d", t):
                left.append((t0[:110], re.findall(r"\d[\d.,]*", t)))
        add("literal numbers", f"{name}: no digit outside data values and listed identifiers / constants", not left, left[:25])
    return data


def check_literature(data: dict) -> None:
    g = "literature"
    lp = Path(ARGS.literature)
    add(g, "literature claims file exists", lp.is_file(), lp)
    if not lp.is_file():
        return
    lit = json.loads(lp.read_text())
    add(g, "schema: every entry has id, claim, source, location, status (verified | unverified)",
        all({"id", "claim", "source", "location", "status"} <= set(c) and c["status"] in ("verified", "unverified") for c in lit))
    ids = {c["id"] for c in lit}
    add(g, "ids are unique", len(ids) == len(lit))
    cited = data["literature_cited"]
    add(g, f"all {len(cited)} cited claim ids exist in the claims file", set(cited) <= ids, sorted(set(cited) - ids))
    unver = sorted(c["id"] for c in lit if c["id"] in cited and c["status"] != "verified")
    verified_bad = [c["id"] for c in lit if c["status"] == "verified" and (not c["location"] or "TBD" in c["location"].upper() or "not yet" in c["location"].lower())]
    if ARGS.stand_in:
        add(g, f"STAND-IN: {len(unver)} cited claims are unverified (allowed in a dry run, shown in the text with a marker)", True, unver)
    else:
        add(g, "every cited claim is marked verified (with real results no unverified claim may carry a statement)", not unver, unver)
        add(g, "every verified claim names its location in the original paper", not verified_bad, verified_bad)
    text = " ".join(docx_text_runs())
    marked = text.count("[not verified against the original]")
    add(g, "unverified claims are marked in the text, verified ones are not", (marked > 0) == bool(unver), f"{marked} markers, {len(unver)} unverified cited claims")
    refs = ["1711.05101", "1706.05350", "1810.12281", "2310.04415", "1802.01483", "2002.11770", "1805.08974", "2201.03545", "1905.11946", "1905.04899", "1706.04599"]
    add(g, "reference list contains the eleven arXiv references, Krogh and Hertz (1991) and the three source-code references",
        all(r in text for r in refs) and "A Simple Weight Decay Can Improve Generalization" in text and all(x in text for x in ("torch.optim.AdamW", "timm/optim/_param_groups.py", "optim_factory.py")))
    add(g, "the missing direct evidence is stated (no source tests AdamW weight decay for fine-tuning pretrained CNNs on a small data set)", "None of the checked sources tests AdamW weight decay" in text)
    add(g, "the deviation from the official ConvNeXt code and timm (decay on all parameters) is stated as a limitation", "unlike the official ConvNeXt code and timm's default" in text)


def png_info(p: Path):
    b = p.read_bytes()
    w, h = struct.unpack(">II", b[16:24])
    i = b.find(b"pHYs")
    dpi = round(struct.unpack(">I", b[i + 4:i + 8])[0] * 0.0254) if i > 0 else None
    return w, h, dpi


def check_files() -> None:
    g = "files"
    figs = sorted((ASSETS / "figures").glob("fig*_p4wd_*.png"))
    add(g, "13 Phase-4d figures (64-76), each as SVG, PDF, PNG and CSV data", len(figs) == 13 and [int(re.match(r"fig(\d+)", p.name)[1]) for p in figs] == list(range(64, 77)) and all(
        p.with_suffix(".svg").is_file() and p.with_suffix(".pdf").is_file() and p.with_name(p.stem + "_data.csv").is_file() for p in figs), len(figs))
    info = [png_info(p) for p in figs]
    add(g, "PNG resolution 300 dpi", all(i[2] == 300 for i in info), [i[2] for i in info])
    broken = []
    for p in figs:
        try:
            minidom.parseString(p.with_suffix(".svg").read_bytes())
            assert p.with_suffix(".pdf").read_bytes()[:5] == b"%PDF-"
            assert len(pd.read_csv(p.with_name(p.stem + "_data.csv"))) > 0
        except Exception as e:  # noqa: BLE001
            broken.append((p.name, str(e)))
    add(g, "SVG well-formed, PDF header, data CSV readable", not broken, broken)
    tabs = sorted((ASSETS / "tables").glob("table*_p4wd_*.csv"), key=lambda t: int(re.match(r"table(\d+)", t.name)[1]))
    add(g, "23 Phase-4d tables (86-108), readable and non-empty", len(tabs) == 23 and [int(re.match(r"table(\d+)", t.name)[1]) for t in tabs] == list(range(86, 109))
        and all(len(pd.read_csv(t)) or t.name.startswith("table101") for t in tabs), len(tabs))
    cap = ASSETS / "captions_phase4wd.md"
    add(g, "every table and figure has a caption naming its file", cap.is_file() and all(t.name in cap.read_text() for t in tabs) and all(p.stem in cap.read_text() for p in figs))
    with zipfile.ZipFile(DOCX) as z:
        add(g, "DOCX: zip integrity", z.testzip() is None)
        broken = []
        xml = [n for n in z.namelist() if n.endswith((".xml", ".rels"))]
        for n in xml:
            try:
                minidom.parseString(z.read(n))
            except Exception as e:  # noqa: BLE001
                broken.append((n, str(e)))
        add(g, f"DOCX: {len(xml)} XML parts well-formed", not broken, broken)
        media = {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.startswith("word/media/") and not n.endswith("/")}
        add(g, "DOCX: the 13 embedded images are byte-identical to the 13 Phase-4d PNGs", media == {sha(p) for p in figs}, len(media))
        tables = minidom.parseString(z.read("word/document.xml")).getElementsByTagName("w:tbl")
        add(g, "DOCX: 24 tables, every row has the column count of its header",
            len(tables) == 24 and all(len({len(r.getElementsByTagName("w:tc")) for r in t.getElementsByTagName("w:tr")}) == 1 for t in tables), len(tables))
    with tempfile.TemporaryDirectory() as tmp:
        txt = Path(tmp) / "docx.txt"
        p = subprocess.run(["textutil", "-convert", "txt", "-output", str(txt), str(DOCX)], capture_output=True, text=True)
        add(g, "DOCX: opens in an independent reader (macOS textutil)", p.returncode == 0 and txt.exists() and txt.stat().st_size > 20000, p.stderr)
        js = Path(tmp) / "pdf.js"
        js.write_text("ObjC.import('Quartz'); function run(a) { const d = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(a[0])); const t = [];"
                      " for (let i = 0; i < d.pageCount; i++) t.push(ObjC.unwrap(d.pageAtIndex(i).string)); return JSON.stringify(t); }")
        p = subprocess.run(["osascript", "-l", "JavaScript", str(js), str(PDF)], capture_output=True, text=True)
        pages = json.loads(p.stdout) if p.returncode == 0 else []
    add(g, "PDF: readable, 12-45 pages, no empty page", 12 <= len(pages) <= 45 and all(len(x) > 100 for x in pages), f"{len(pages)} pages")
    body = ""
    for i, page in enumerate(pages, 1):
        page = re.sub(r"(?:STAND-IN DRY RUN – numbers are meaningless – )?Plant Seedlings Classification – Phase 4d results: weight decay, ten seeds \(validation only\)", "", page)
        body += re.sub(rf"\b{i}\s*/\s*{len(pages)}\b", "", page, count=1)
    squash = lambda s: re.sub(r"[\s­‐\-_*]", "", unicodedata.normalize("NFKC", s))  # noqa: E731
    hay = squash(body)
    numbered = [r for r in docx_text_runs() if re.search(r"\d", r)]
    missing = [r for r in numbered if squash(re.sub(r"^\s*\((\d)\)$", r"(\1)", r)) not in hay and len(squash(r)) > 3]
    tokens = lambda s: re.findall(r"[^\W\d_]{3,}|\d+(?:[.,]\d+)*", unicodedata.normalize("NFKC", s))  # noqa: E731
    sheets = [squash(x) for x in pages]
    reordered = [m for m in missing if any(all(squash(t) in sheet for t in tokens(m)) for sheet in sheets)]
    missing = [m for m in missing if m not in reordered]
    add(g, f"PDF: every one of the {len(numbered)} DOCX text runs containing a number is present in the PDF text "
           f"({len(reordered)} matched word by word because the extraction reorders its lines)", not missing and len(reordered) <= max(60, len(numbered) // 15), [m[:90] for m in missing[:10]])
    snap_file = Path(ARGS.snapshot)
    if snap_file.is_file():
        snap = json.loads(snap_file.read_text())
        files = snap.get("files", snap)
        addendum = snap_file.with_name("files_after_report_additions_sha256.json")  # documented post-run changes of report/verifier code; the snapshot itself is not modified
        fix = json.loads(addendum.read_text())["files"] if addendum.is_file() else {}
        changed = [k for k, h in files.items() if not (REPO / k).is_file()
                   or sha(REPO / k) != (fix[k]["sha256_after_fix"] if k in fix else h if isinstance(h, str) else h.get("sha256"))]
        add("earlier artifacts", f"all {len(files)} files recorded before the Phase-4d runs are unchanged", not changed, changed[:10])
    else:
        add("earlier artifacts", "pre-execution snapshot of Phase 4d present", ARGS.stand_in, f"{snap_file}" + (" (stand-in dry run: not applicable)" if ARGS.stand_in else ""))
    do_snap = REPO / "results/phase4_do/preparation/files_before_the_runs_sha256.json"
    fix = json.loads(do_snap.with_name("files_after_report_additions_sha256.json").read_text())["files"]  # documented Phase-4c post-run additions
    fix.update(json.loads((REPO / "results/phase4_wd/preparation/changed_earlier_files.json").read_text())["files"])  # one historical test
    own = REPO / "results/phase4_wd/preparation/files_after_report_additions_sha256.json"  # documented post-run addendum of Phase 4d
    fix.update(json.loads(own.read_text())["files"] if own.is_file() else {})
    old = json.loads(do_snap.read_text())
    changed = [k for k, h in old.items() if not (REPO / k).is_file() or sha(REPO / k) != (fix[k]["sha256_after_fix"] if k in fix else h)]
    add("earlier artifacts", f"all {len(old)} files of the Phase-4c snapshot (with its addendum) are unchanged", not changed, changed[:10])


def main() -> int:
    o = Originals()
    data = check_claims(o)
    check_wording(o, data)
    check_literature(data)
    check_files()
    n_fail = sum(not r[2] for r in rows)
    out = Path(ARGS.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = []
    for g in dict.fromkeys(r[0] for r in rows):
        sel = [r for r in rows if r[0] == g]
        groups.append({"group": g, "total": len(sel), "passed": sum(r[2] for r in sel)})
    log = {"stand_in": ARGS.stand_in, "passed": len(rows) - n_fail, "total": len(rows), "groups": groups,
           "files": {str(p.name): sha(p) for p in (DOCX, PDF, MDF) if p.is_file()},
           "checks": [{"group": g, "check": w, "status": "PASS" if ok else "FAIL", "detail": d[:400]} for g, w, ok, d in rows]}
    (out / "report_verification_phase4wd.json").write_text(json.dumps(log, indent=1))
    md = [f"# Phase 4d – report verification: {'PASS' if not n_fail else 'FAIL'}" + (" (STAND-IN DRY RUN)" if ARGS.stand_in else ""), "",
          f"{len(rows) - n_fail}/{len(rows)} checks PASS (`scripts/verify_phase4wd_report.py`).", "", "| File | SHA-256 |", "|---|---|"]
    md += [f"| `{k}` | `{v}` |" for k, v in log["files"].items()]
    md += ["", "| Status | Group | Check | Detail |", "|---|---|---|---|"]
    md += [f"| {'PASS' if ok else 'FAIL'} | {g} | {w} | {d.replace('|', '/')[:200] if not ok else ''} |" for g, w, ok, d in rows]
    (out / "report_verification_phase4wd.md").write_text("\n".join(md) + "\n")
    print(f"{len(rows) - n_fail}/{len(rows)} checks PASS")
    for g, w, ok, d in rows:
        if not ok:
            print("FAIL", g, "|", w, "|", d[:2500])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
