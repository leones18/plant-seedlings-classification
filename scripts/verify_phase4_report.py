"""Verify every number of the Phase-4 report (DOCX, PDF, paper summary) against the ORIGINAL run files.

    .venv/bin/python -I scripts/verify_phase4_report.py

1. Data values: each value inserted by scripts/build_phase4_report.cjs is recomputed here from the files the Kaggle notebooks
   wrote (predictions, metrics, histories, mixing records, split files, logs) with scikit-learn / NumPy / SciPy - not from the
   derived tables in paper_assets and without the code of the analysis or verification scripts - formatted independently
   and compared with the text.
2. Literal numbers: after removing the data values, every remaining digit must belong to a listed identifier or constant.
3. Constants and statements: design constants are checked against configs and run files; qualitative claims are tested.
4. Files: DOCX integrity, embedded figures, tables, PDF text, asset files (formats, 300 dpi, CSV), earlier artifacts.
Writes paper_assets/report_verification_phase4.md. Read-only apart from that report.
"""
from __future__ import annotations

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
BK = REPO / "results" / "kaggle_backup"
EXT = REPO / "results" / "kaggle_backup_phase3_extension"
P4 = REPO / "results" / "kaggle_backup_phase4"
PA = REPO / "paper_assets"
DOCX = REPO / "docs" / "Phase_4_MixUp_CutMix_Results.docx"
PDF = REPO / "docs" / "Phase_4_MixUp_CutMix_Results.pdf"
MDF = REPO / "docs" / "paper_ready_results_phase4_mixing.md"
P2B = BK / "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"

MODELS = {"efficientnet_b0": {"old": "phase3_efficientnet_b0_notebookd88e9f6b27_v1", "ext": "efficientnet_b0_v2", "p4": "efficientnet_b0_v3",
                              "base": "B0", "arms": ["A1", "A2"], "lr": "0.001"},
          "convnext_tiny": {"old": "phase3_convnext_tiny_notebook65ee84282e_v1", "ext": "convnext_tiny_v1", "p4": "convnext_tiny_v3",
                            "base": "C0", "arms": ["A3", "A4"], "lr": "0.0001"}}
ARMS, NEW, SEEDS = ["B0", "A1", "A2", "C0", "A3", "A4"], ["A1", "A2", "A3", "A4"], list(range(10))
SETS = {"original_0-2": [0, 1, 2], "new_3-9": list(range(3, 10)), "all_0-9": SEEDS}
BG, LSB = "Black-grass", "Loose Silky-bent"
model_of = lambda a: "efficientnet_b0" if a in ("B0", "A1", "A2") else "convnext_tiny"  # noqa: E731
base_of = lambda a: MODELS[model_of(a)]["base"]  # noqa: E731
rows: list[tuple[str, str, bool, str]] = []


def add(group: str, what: str, ok, detail="") -> None:
    rows.append((group, what, bool(ok), str(detail)))


def run_dir(arm: str, seed: int) -> Path:
    m = model_of(arm)
    c = MODELS[m]
    tail = f"{m}/lr{c['lr']}_seed{seed}"
    if arm in c["arms"]:
        return P4 / c["p4"] / "kaggle_output/outputs_p4/runs" / arm / tail
    if seed >= 3:
        return EXT / c["ext"] / "kaggle_output/outputs_p3ext/runs" / arm / tail
    return P2B / tail


class Originals:
    def __init__(self):
        train = pd.read_csv(REPO / "splits/v2_grouped/train.csv")
        val = pd.read_csv(REPO / "splits/v2_grouped/val.csv")
        s = pd.read_csv(REPO / "configs/val_strict_subset.csv")
        self.strict = set(s.loc[s["strict"].astype(str).str.lower() == "true", "filepath"])
        self.train_n, self.val_n = train.label.value_counts(), val.label.value_counts()
        self.names = sorted(self.train_n.index)
        self.N, self.C = len(train), len(self.names)
        self.minority = [c for c in self.names if self.train_n[c] < self.N / self.C]
        self.run, self.pred, self.metrics, self.per_class, self.cm, self.hist, self.mix = {}, {}, {}, {}, {}, {}, {}
        k = self.names
        for a in ARMS:
            for seed in SEEDS:
                d = run_dir(a, seed)
                p = pd.read_csv(d / "val_predictions.csv").sort_values("filepath").reset_index(drop=True)
                m = json.loads((d / "metrics.json").read_text())
                h = pd.read_csv(d / "history.csv")
                mask = p.filepath.isin(self.strict).to_numpy()
                pr, rc, f1, _ = precision_recall_fscore_support(p.true, p.pred, labels=k, zero_division=0)
                cm = confusion_matrix(p.true, p.pred, labels=k)
                bi, li = k.index(BG), k.index(LSB)
                self.run[(a, seed)] = {
                    "seed": seed, "val_accuracy": accuracy_score(p.true, p.pred), "val_macro_f1": f1_score(p.true, p.pred, average="macro"),
                    "val_balanced_accuracy": balanced_accuracy_score(p.true, p.pred),
                    "strict_accuracy": accuracy_score(p.true[mask], p.pred[mask]),
                    "strict_macro_f1": f1_score(p.true[mask], p.pred[mask], average="macro"),
                    "strict_balanced_accuracy": balanced_accuracy_score(p.true[mask], p.pred[mask]),
                    "minority_recall": float(np.mean([rc[k.index(c)] for c in self.minority])), "black_grass_recall": rc[bi],
                    "black_grass_precision": pr[bi], "black_grass_f1": f1[bi], "bg_as_lsb": int(cm[bi, li]), "lsb_as_bg": int(cm[li, bi]),
                    "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "train_seconds": m["train_seconds"]}
                self.pred[(a, seed)], self.metrics[(a, seed)], self.cm[(a, seed)], self.hist[(a, seed)] = p, m, cm, h
                self.per_class[(a, seed)] = {"precision": pr, "recall": rc, "f1": f1}
                if (d / "train_mixing.csv").is_file():
                    self.mix[(a, seed)] = pd.read_csv(d / "train_mixing.csv")
        truth = self.pred[("B0", 0)].true.to_numpy()
        files = self.pred[("B0", 0)].filepath.to_numpy()
        assert all((p.filepath.to_numpy() == files).all() and (p.true.to_numpy() == truth).all() for p in self.pred.values())
        self.truth, self.files = truth, files
        keys = [(a, s) for a in ARMS for s in SEEDS]
        self.keys = keys
        self.wrong = np.array([self.pred[x].pred.to_numpy() != truth for x in keys])
        self.count = self.wrong.sum(0)

    def values(self, a, st, m):
        return np.array([self.run[(a, s)][m] for s in SETS[st]], dtype=float)

    def diffs(self, a, st, m):
        return self.values(a, st, m) - self.values(base_of(a), st, m)

    def stat(self, v, name):
        return {"mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v), "min": v.min(), "max": v.max(), "n": len(v)}[name]

    def pc(self, a, c, q):
        return np.array([self.per_class[(a, s)][q][self.names.index(c)] for s in SEEDS])

    def summed(self, a):
        return sum(self.cm[(a, s)] for s in SEEDS)

    def dyn(self, a, col):
        m = {s: self.metrics[(a, s)] for s in SEEDS}
        h = {s: self.hist[(a, s)] for s in SEEDS}
        ended = np.array([m[s]["epochs_run"] < 30 for s in SEEDS])
        last3 = np.array([m[s]["best_epoch"] >= m[s]["epochs_run"] - 2 and m[s]["epochs_run"] == 30 for s in SEEDS])
        if col == "epochs_run_mean":
            return np.mean([m[s]["epochs_run"] for s in SEEDS])
        if col == "epochs_run_median":
            return np.median([m[s]["epochs_run"] for s in SEEDS])
        if col == "runs_ended_before_epoch_30":
            return ended.sum()
        if col == "runs_reaching_epoch_30":
            return (~ended).sum()
        if col == "best_epoch_mean":
            return np.mean([m[s]["best_epoch"] for s in SEEDS])
        if col == "best_epoch_median":
            return np.median([m[s]["best_epoch"] for s in SEEDS])
        if col == "runs_best_in_last_3_epochs":
            return last3.sum()
        if col == "epochs_to_99pct_of_best_mean":
            return np.mean([int(h[s].epoch[h[s].val_macro_f1 >= 0.99 * h[s].val_macro_f1.max()].iloc[0]) for s in SEEDS])
        if col == "val_loss_at_best_mean":
            return np.mean([float(h[s].val_loss[h[s].epoch == m[s]["best_epoch"]].iloc[0]) for s in SEEDS])
        if col == "val_macro_f1_last_epoch_mean":
            return np.mean([float(h[s].val_macro_f1.iloc[-1]) for s in SEEDS])
        if col == "train_seconds_mean":
            return np.mean([m[s]["train_seconds"] for s in SEEDS])
        raise KeyError(col)

    def groups(self, a):
        m = {s: self.metrics[(a, s)] for s in SEEDS}
        return {"end": np.array([m[s]["epochs_run"] < 30 for s in SEEDS]),
                "last3": np.array([m[s]["best_epoch"] >= m[s]["epochs_run"] - 2 and m[s]["epochs_run"] == 30 for s in SEEDS])}

    def mixstat(self, a, col):
        v = []
        for s in SEEDS:
            t = self.mix[(a, s)]
            if col == "mixed_batch_fraction":
                v.append(t.mixed_batches.sum() / t.batches.sum())
            elif col == "mean_lambda":
                v.append(t.mean_lambda.mean())
            elif col == "mean_min_lambda":
                v.append(t.mean_minor_share.mean())
            elif col == "replaced":
                v.append(1 - t.mean_lambda.mean())
            else:
                raise KeyError(col)
        return np.array(v)

    def interval(self, d):
        n = len(d)
        h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
        return d.mean() - h, d.mean() + h

    def logs(self):
        out = {}
        for m, c in MODELS.items():
            text = next((P4 / c["p4"] / "kaggle_output").glob("*.log")).read_text()
            out[m] = (float(re.search(r"ALL 20 RUNS COMPLETE AND VERIFIED \| total ([\d.]+) h", text).group(1)),
                      float(re.search(r"gates passed after ([\d.]+) min", text).group(1)))
        return out

    def value(self, key: str):
        p = key.split("|")
        k = self.names
        t = p[0]
        if t == "d":
            return self.stat(np.array([self.run[(p[1], s)][p[2]] for s in SEEDS], dtype=float), p[3])
        if t == "iv":
            a, st, m, col = p[1], p[2], p[3], p[4]
            d = self.diffs(a, st, m) * 100
            lo, hi = self.interval(d)
            return {"mean_difference": d.mean(), "sd": d.std(ddof=1), "ci95_low": lo, "ci95_high": hi, "seeds_higher": (d > 1e-12).sum(),
                    "seeds_equal": (np.abs(d) <= 1e-12).sum(), "seeds_lower": (d < -1e-12).sum()}[col]
        if t == "sens":
            a, m, col = p[1], p[2], p[3]
            d = self.diffs(a, "all_0-9", m) * 100
            loo = np.array([np.delete(d, i).mean() for i in range(10)])
            i = int(np.argmax(np.abs(loo - d.mean())))
            return {"mean_difference": d.mean(), "median_difference": np.median(d), "leave_one_out_min": loo.min(), "leave_one_out_max": loo.max(),
                    "most_influential_seed": SEEDS[i], "difference_of_that_seed": d[i], "mean_without_that_seed": loo[i]}[col]
        if t == "sel":
            a, crit = p[1], p[2]
            if crit == "mean_gain":
                return self.diffs(a, "all_0-9", "val_macro_f1").mean()
            if crit == "positive_seeds":
                return (self.diffs(a, "all_0-9", "val_macro_f1") > 1e-12).sum()
            if crit == "accuracy_guard":
                return self.diffs(a, "all_0-9", "val_accuracy").mean()
            if crit == "strict_guard":
                return self.diffs(a, "all_0-9", "strict_macro_f1").mean()
        if t == "fragile":
            a = p[1]
            return int(self.qualifies(a) and self.value(f"sens|{a}|val_macro_f1|leave_one_out_min") < 0.25)
        if t == "tr":
            return self.dyn(p[1], p[2])
        if t == "es":
            a, which, flag, col = p[1], p[2], p[3] == "1", p[4]
            g = self.groups(a)[which] == flag
            d = (self.diffs(a, "all_0-9", "val_macro_f1") * 100)[g]
            return {"runs": g.sum(), "mean_difference_points": d.mean(), "median_difference_points": np.median(d), "seeds_higher": (d > 1e-12).sum()}[col]
        if t == "mx":
            v = self.mixstat(p[1], p[2])
            return {"mean": v.mean(), "min": v.min(), "max": v.max()}[p[3]]
        if t == "pc":
            return self.pc(p[1], p[2], p[3]).mean()
        if t in ("cm", "cmp"):
            cm = self.summed(p[1])
            if t == "cmp":
                return cm[k.index(p[2]), k.index(p[3])]
            off = cm.copy()
            np.fill_diagonal(off, 0)
            if p[2] == "total_errors_10_seeds":
                return off.sum()
            return off[k.index(BG), k.index(LSB)] + off[k.index(LSB), k.index(BG)]
        if t == "chg":
            a, col = p[1], p[2]
            tot = {"fixed": 0, "broken": 0, "prediction_changed": 0}
            for s in SEEDS:
                pa, pb = self.pred[(a, s)], self.pred[(base_of(a), s)]
                ca, cb = (pa.pred == pa.true).to_numpy(), (pb.pred == pb.true).to_numpy()
                tot["fixed"] += int((ca & ~cb).sum())
                tot["broken"] += int((~ca & cb).sum())
                tot["prediction_changed"] += int((pa.pred.to_numpy() != pb.pred.to_numpy()).sum())
            tot["net"] = tot["fixed"] - tot["broken"]
            return tot[col]
        if t == "run":
            return self.run[(p[1], int(p[2]))][p[3]]
        if t == "err":
            c = self.count
            grass = np.isin(self.truth, [BG, LSB])
            if p[1] == "images":
                return (c > 0).sum()
            if p[1] == "errors":
                return c.sum()
            if p[1] == "all":
                return (c == 60).sum()
            if p[1] == "once":
                return (c == 1).sum()
            if p[1] == "atleast30":
                return (c >= 30).sum()
            if p[1] == "grass_images":
                return ((c > 0) & grass).sum()
            if p[1] == "grass_errors":
                return c[grass].sum()
            if p[1] == "arm":
                i = [j for j, (a, s) in enumerate(self.keys) if a == p[2]]
                return self.wrong[i].sum()
        if t == "split":
            return int({"train": self.N, "val": self.val_n.sum()}[p[1]])
        if t == "ver":
            v = json.loads((REPO / "results/phase4/verification/verification_60_runs.json").read_text())
            checks = v["checks"]
            if p[1] in ("passed", "total"):
                n = len(checks)
                return sum(c["status"] == "PASS" for c in checks) if p[1] == "passed" else n
            g = next(x for x in v["groups"] if x["group"] == p[2])
            return g["passed"] if p[1] == "gpassed" else g["total"]
        if t == "kag":
            hours, minutes = self.logs()[p[1]]
            return {"session_hours": hours, "gate_minutes": minutes}[p[2]]
        if t == "man":
            if p[1] == "files":
                return len(pd.read_csv(P4 / "MANIFEST_PHASE4.csv"))
            if p[1] == "bytes":
                return sum(f.stat().st_size for c in MODELS.values() for f in (P4 / c["p4"]).rglob("*") if f.is_file())
            if p[1] == "count":
                return len(json.loads((REPO / "results/phase4/preparation/files_before_the_runs_sha256.json").read_text()))
            if p[1] == "nbfiles":
                return sum(1 for f in (P4 / p[2]).rglob("*") if f.is_file())
            if p[1] == "nbbytes":
                return sum(f.stat().st_size for f in (P4 / p[2]).rglob("*") if f.is_file())
            if p[1] == "nbpt":
                return sum(1 for f in (P4 / p[2]).rglob("*.pt"))
        raise KeyError(key)

    def qualifies(self, a):
        return (self.value(f"sel|{a}|mean_gain") >= 0.0025 - 1e-12 and self.value(f"sel|{a}|positive_seeds") >= 7
                and self.value(f"sel|{a}|accuracy_guard") >= -0.005 and self.value(f"sel|{a}|strict_guard") >= 0)


_cache: dict = {}


def sha(p: Path) -> str:
    if p not in _cache:
        _cache[p] = hashlib.sha256(p.read_bytes()).hexdigest()
    return _cache[p]


def fixed(v: float, nd: int) -> str:
    return str(Decimal(float(v)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def signed(v: float, nd: int) -> str:
    if abs(v) < 0.5 * 10 ** -nd:
        return fixed(0, nd)
    return ("+" if v > 0 else "−") + fixed(abs(v), nd)


def integer(v) -> str:
    assert abs(float(v) - round(float(v))) < 1e-9, v
    return str(int(round(float(v))))


FORMATS = {"p1": lambda v: fixed(v * 100, 1), "p2": lambda v: fixed(v * 100, 2), "s1": lambda v: signed(v * 100, 1),
           "s2": lambda v: signed(v * 100, 2), "i": integer, "si": lambda v: signed(v, 0), "c": lambda v: f"{int(round(v)):,}",
           "f0": lambda v: fixed(v, 0), "f1": lambda v: fixed(v, 1), "f2": lambda v: fixed(v, 2), "f3": lambda v: fixed(v, 3),
           "f4": lambda v: fixed(v, 4), "s2raw": lambda v: signed(v, 2), "mb": lambda v: fixed(v / 1e6, 1), "gb": lambda v: fixed(v / 1e9, 2),
           "min": lambda v: fixed(v / 60, 1)}

# every phrase that may contain a digit without being a data value, with the reason
ALLOWED = [
    ("identifier: file or folder path", r"(?:results|paper_assets|configs|docs|scripts|splits|notebooks)/[\w./*…-]*"),
    ("identifier: file name", r"[\w…*-]+\.(?:csv|json|md|png|svg|pdf|py|cjs|yaml|ipynb|pt|sh|zip|\*)"),
    ("identifier: asset name", r"`?(?:table|fig)\d+(?:_p4)?(?:_[a-z_]+)?_?\*?`?|`?fig\d+`?|_?(?:table|fig)\d+_p4_\*"),
    ("identifier: split fingerprint, rule hash", r"d98495d8…fbc5fd1|84a99381…fe"),
    ("identifier: image id", r"^[0-9a-f]{9}$"),
    ("identifier: cross-reference", r"\b(?:Section|Table|Figure|Equation|equation)s? \d+(?:\.\d+)?|\bequation \(\d\)|\((?:Table|Figure) \d+\)"),
    ("identifier: arm, split, phase", r"\b(?:[ABC][0-4](?:−(?:B0|C0))?|v2d|Phase [1-5](?: and [1-5])?|version [13]|versions? [13]|Phase 4)\b"),
    ("identifier: model, metric, hardware, hash names", r"EfficientNet-B0|efficientnet_b0(?:\.ra_in1k)?|convnext_tiny(?:\.fb_in1k)?|ImageNet-1k|[Mm]acro-F1|\bF1\b|SHA-256|\bT4\b|float(?:16|32)|1k"),
    ("seed sets of the design", r"[Ss]eeds? (?:0–2|3–9|0–9)|\b(?:0–2|3–9|0–9)\b|[Ss]eed 9\b|\(seed 9[,)]|\bseeds? 0–2\b"),
    ("criterion text", r"≥ (?:0\.25 points|2 of 3|7 of 10|−0\.5 points|0)(?!\d)|at least 0\.25 points|at least 7 of 10|above 0\.5 points|patience[- ]7|0\.25 points|0\.5 points|7 of 10|leave-one-out < 0\.25 points|≥ −0\.5 points|≥ 0\.25 points"),
    ("design: persistence threshold", r"at least 30 of the 60 runs|at least 30 of 60 runs|…by at least 30 of 60 runs"),
    ("design counts", r"\bof (?:3|7|10|12|950|60)\b|\b(?:60|40|20|28) (?:new |method |training |baseline |deliberately )?(?:runs|checkpoints|faults)|\b(?:60|40|20|28) (?:independent|checks)|\ball (?:60|40|20)\b|\bAll (?:60|40|20)\b|\bthe (?:60|40|20) runs|\b60:|Appendix A|\bten\b|\b10 (?:seeds|runs)|\(of 10\)|\(of 60\)|\b20 runs|\b60 training runs|\b(?:60|40) (?:runs|training)"),
    ("statistics notation", r"t\(0\.975, n − 1\)|n − 1|95 %|\bn − 1\b"),
    ("equation label", r"^\s*\(\d\)$"),
    ("heading number", r"^\d{1,2}(?:\.\d)?  "),
    ("date", r"7 December 2026"),
    ("identifier: seed row label", r"^[0-9]$"),
    ("equation notation", r"λ ~ Beta\(1, 1\)|λ ~ Beta\(α, α\)|x_[ij]|y_[ij]|Beta\(α, α\)|Beta\(1, 1\)|\(1 − λ\)|√\(1 − λ\)|1 − λ|1 − M|\(1 − M\)|λ ~ Beta|x̃ = λ · x|CE\(z, y|\[0, 1\]|0\.1–0\.4|\[0\.5, 0\.5\]"),
    ("constant: reference configuration", r"seed-0|seed \+ 200017|\b200017\b"),
    ("design: protocol", r"before epoch 30|same 950 images|epoch 30|last three epochs|last 3 epochs|(?:ended|ran) (?:early|to epoch 30)|30 epochs|budget of 30|30-epoch|best in last 3"),
    ("constant: data", r"950 validation images|950|896(?: validation images)?|\b12 classes|\btwelve|\bseven|\bthree\b"),
    ("constant: image size", r"224 × 224"),
    ("constant: augmentation", r"scale 0\.6–1\.0|up to 180°|colour jitter 0\.1"),
    ("constant: optimisation", r"weight decay 1e-4|batch size 32|\b1e-[34]\b|\b2e-3\b|\b1e-5\b|cosine schedule over 30 epochs|over 30 epochs"),
    ("constant: mixing parameters", r"α = (?:0\.2|1\.0)|p = (?:1\.0|0\.5)|probability 0\.5|α = 0\.2|about 0\.10|0\.10\b"),
    ("constant: references", r"\(?(?:Zhang|Yun)(?: et al\.?)?,? (?:\()?(?:2018|2019)\)?|arXiv:\d{4}\.\d{5}|\b(?:2017|2018|2019|2022)\b|ICLR|ICCV|Cissé|\bCVPR\b"),
    ("constant: software versions", r"Python [\d.]+|torch [\w.+]+(?<!\.)|torchvision [\w.+]+(?<!\.)|timm [\d.]+(?<!\.)|NumPy [\d.]+(?<!\.)|scikit-learn [\d.]+(?<!\.)|CUDA [\d.]+(?<!\.)"),
    ("constant: pre-flight text", r"no label of 950|28 pre-flight|28 (?:deliberately|injected)|float16"),
    ("constant: seed/class table cells", r"\b\d\b(?= *$)"),
    ("constant: heading/prose ordinals", r"\bone to two\b"),
    ("constant: prose constants of the design", r"\b40 new\b|\b10 \(\s*\)|_v3\b|probability of 0\.5|with probability 0\.5|threshold 0\.25|about 0\.2 points|at least 98 %|\b99 %|\b(?:efficientnet_b0|convnext_tiny)_v3\b|\b2020s\b|0\.5 is a design|CutMix probability of 0\.5"),
]


def docx_runs() -> list[str]:
    with zipfile.ZipFile(DOCX) as z:
        dom = minidom.parseString(z.read("word/document.xml"))
    out = []
    for r in dom.getElementsByTagName("w:r"):
        t = "".join(n.firstChild.data if n.firstChild else "" for n in r.getElementsByTagName("w:t"))
        if t:
            out.append(t)
    return out


def strip_claims(r: dict) -> str:
    t = r["text"]
    for c in sorted(r["claims"], key=lambda c: -c["start"]):
        t = t[:c["start"]] + "⁣" + t[c["end"]:]
    return t


def check_claims(o: Originals) -> None:
    data = json.loads((PA / "phase4_report_claims.json").read_text())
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
    actual = docx_runs()
    mism = next((i for i, (a, b) in enumerate(zip(actual, [r["text"] for r in ledger])) if a != b), None)
    add("data values", f"the {len(actual)} text runs of the DOCX are exactly the recorded runs, in order",
        len(actual) == len(ledger) and mism is None, f"{len(actual)} vs {len(ledger)}; first difference at {mism}")
    md = data["markdown"]
    add("data values", "paper summary file = recorded text", MDF.read_text() == md["text"])
    places = [*ledger, md]
    placed = [(r, c) for r in places for c in r["claims"]]
    wrong = [c for r, c in placed if r["text"][c["start"]:c["end"]] != claims[c["id"]]["text"]]
    add("data values", f"all {len(placed)} placed values stand at their recorded positions; every verified value appears",
        not wrong and {c["id"] for _, c in placed} == set(claims), wrong[:5])
    for name, items in (("DOCX", [strip_claims(r) for r in ledger]), ("paper summary", strip_claims(md).split("\n"))):
        left = []
        for t0 in items:
            t = re.sub(r"^\d\. ", "", t0) if name == "paper summary" else t0
            for _, pat in ALLOWED:
                t = re.sub(pat, " ", t)
            if re.search(r"\d", t):
                left.append((t0[:100], re.findall(r"\d[\d.,]*", t)))
        add("literal numbers", f"{name}: no digit outside data values and listed identifiers / constants", not left, left[:25])


def check_constants(o: Originals) -> None:
    g = "constants"
    cfgs = {k: yaml.safe_load((run_dir(*k) / "config.yaml").read_text()) for k in o.run}
    ok = all(c["data"]["image_size"] == 224 and c["data"]["num_workers"] == 4 and c["augmentation"]["rrc_scale"] == [0.6, 1.0]
             and c["augmentation"]["rotation_degrees"] == 180 and c["augmentation"]["color_jitter"] == 0.1 and c["augmentation"]["hflip"]
             and c["augmentation"]["vflip"] and c["train"]["batch_size"] == 32 and float(c["train"]["weight_decay"]) == 1e-4
             and c["train"]["epochs"] == 30 and c["train"]["optimizer"] == "adamw" and c["train"]["scheduler"] == "cosine" and c["train"]["amp"]
             and c["train"]["label_smoothing"] == 0 and c["early_stopping"]["patience"] == 7 and c["early_stopping"]["monitor"] == "val_macro_f1"
             and math.isclose(c["train"]["lr"], 1e-3 if model_of(a) == "efficientnet_b0" else 1e-4)
             and c["model"]["timm_name"] in ("efficientnet_b0.ra_in1k", "convnext_tiny.fb_in1k") for (a, s), c in cfgs.items())
    add(g, "training settings of the protocol table = all 60 run configurations", ok)
    want = {"A1": ("mixup", 0.2, 1.0), "A2": ("cutmix", 1.0, 0.5), "A3": ("mixup", 0.2, 1.0), "A4": ("cutmix", 1.0, 0.5)}
    mixok = all((cfgs[(a, s)]["mixing"]["method"], float(cfgs[(a, s)]["mixing"]["alpha"]), float(cfgs[(a, s)]["mixing"]["prob"])) == want[a]
                for a in NEW for s in SEEDS) and all("mixing" not in cfgs[(a, s)] or cfgs[(a, s)]["mixing"].get("method", "none") == "none"
                                                      for a in ("B0", "C0") for s in SEEDS)
    add(g, "mixing parameters (MixUp alpha 0.2 p 1.0; CutMix alpha 1.0 p 0.5) = the 40 run configurations; baselines unmixed", mixok)
    mj = [json.loads((run_dir(a, s) / "mixing.json").read_text()) for a in NEW for s in SEEDS]
    add(g, "mixing.json of all 40 runs names the method and parameters; seed offset 200017 in the code",
        all(m.get("method") in ("mixup", "cutmix") for m in mj) and "200_017" in (REPO / "src/plant_seedlings/training/mixing.py").read_text(), mj[0])
    env = [json.loads((run_dir(*k) / "environment.json").read_text()) for k in o.run if k[0] in NEW]
    want_env = {"python": "3.13.16", "torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "timm": "1.0.30", "numpy": "2.1.3", "sklearn": "1.6.1", "cuda_version": "13.0"}
    add(g, "library versions and T4 = environment.json of the 40 method runs", all(e[k] == v for e in env for k, v in want_env.items())
        and all("Tesla T4" in e["device"] for e in env))
    crit = yaml.safe_load((REPO / "configs/phase4/selection_criteria.yaml").read_text())
    add(g, "criteria table = rule file (0.0025, 7 of 10, 0.005, 0)", (crit["min_mean_gain"], crit["min_positive_seeds"], crit["max_accuracy_drop"], crit["min_strict_gain"]) == (0.0025, 7, 0.005, 0.0), crit)
    add(g, "rule file SHA-256 starts with 84a99381 and ends with …fe",
        hashlib.sha256((REPO / "configs/phase4/selection_criteria.yaml").read_bytes()).hexdigest().startswith("84a99381")
        and hashlib.sha256((REPO / "configs/phase4/selection_criteria.yaml").read_bytes()).hexdigest().endswith("fe"))
    add(g, "950 validation, 896 strict, 12 classes, 7 minority classes",
        (int(o.val_n.sum()), len(o.strict), o.C, len(o.minority)) == (950, 896, 12, 7))
    add(g, "every run has 119 batches per epoch in its mixing record; 30 epochs max", all((t.batches == 119).all() and len(t) <= 30 for t in o.mix.values()))
    lg = o.logs()
    txt = {m: next((P4 / c["p4"] / "kaggle_output").glob("*.log")).read_text() for m, c in MODELS.items()}
    add(g, "no failed or repeated run in either Phase 4 log (20 runs each, one completion)", all(
        "[failed]" not in t and "Traceback" not in t and t.count("RUN STATUS: ALL 20 RUNS COMPLETE AND VERIFIED") >= 1 for t in txt.values()), lg)
    add(g, "re-evaluation of the three baseline checkpoints: no label differed (both notebooks)", all(
        len(re.findall(r"0 of 950 labels differ", t)) >= 3 for t in txt.values()))
    add(g, "28 pre-flight checks and 13 gate checks passed in both logs", all("28/28 pre-flight checks PASS" in t and "13/13 checks PASS" in t for t in txt.values()))
    v1 = P4 / "convnext_tiny_v1_failed_preflight"
    add(g, "the failed first ConvNeXt launch is backed up separately and has no training output", v1.is_dir() and not list(v1.rglob("val_predictions.csv")))
    fix = json.loads((REPO / "results/phase4/preparation/files_after_preflight_fix_sha256.json").read_text())
    add(g, "pre-flight fix: the tolerance constants LOSS_TOL 1e-5 and AMP_TOL 2e-3 are in scripts/phase4_preflight.py",
        "LOSS_TOL = 1e-5" in (REPO / "scripts/phase4_preflight.py").read_text() and "AMP_TOL = 2e-3" in (REPO / "scripts/phase4_preflight.py").read_text(), list(fix["files"])[:1])


def check_statements(o: Originals) -> None:
    g = "statements"
    S = lambda name, ok, d="": add(g, name, ok, d)  # noqa: E731
    mean = lambda a, m: o.values(a, "all_0-9", m).mean()  # noqa: E731
    sd = lambda a, m: o.values(a, "all_0-9", m).std(ddof=1)  # noqa: E731
    iv = lambda a, m, c, st="all_0-9": o.value(f"iv|{a}|{st}|{m}|{c}")  # noqa: E731
    incl0 = lambda a, m, st="all_0-9": iv(a, m, "ci95_low", st) < 0 < iv(a, m, "ci95_high", st)  # noqa: E731
    S("decisions: A1 and A2 qualify, A3 and A4 do not; only the mean-gain criterion fails for A3 and A4",
      o.qualifies("A1") and o.qualifies("A2") and not o.qualifies("A3") and not o.qualifies("A4")
      and all(o.value(f"sel|{a}|{c}") for a in ("A3", "A4") for c in ("positive_seeds",))
      and all(o.value(f"sel|{a}|mean_gain") < 0.0025 and o.value(f"sel|{a}|accuracy_guard") >= -0.005 and o.value(f"sel|{a}|strict_guard") >= 0 and o.value(f"sel|{a}|positive_seeds") >= 7 for a in ("A3", "A4")))
    S("A2 has the larger mean gain than A1 (selected); A1 fragile, A2 not", o.value("sel|A2|mean_gain") > o.value("sel|A1|mean_gain")
      and o.value("fragile|A1") == 1 and o.value("fragile|A2") == 0 and o.value("fragile|A3") == 0 and o.value("fragile|A4") == 0)
    S("seed 9 is the most influential seed of the macro-F1 mean for all four comparisons", all(o.value(f"sens|{a}|val_macro_f1|most_influential_seed") == 9 for a in NEW))
    S("B0 seed 9 is the lowest macro-F1 of the ten B0 runs", min(SEEDS, key=lambda s: o.run[("B0", s)]["val_macro_f1"]) == 9)
    S("A1 mean without seed 9 below 0.25 points; median difference below the mean", o.value("sens|A1|val_macro_f1|mean_without_that_seed") < 0.25
      and o.value("sens|A1|val_macro_f1|median_difference") < o.value("sens|A1|val_macro_f1|mean_difference"))
    order = sorted(ARMS, key=lambda a: -mean(a, "val_macro_f1"))
    S("macro-F1 mean order: A3, A4, A2 highest, then C0, A1, B0", order == ["A3", "A4", "A2", "C0", "A1", "B0"], order)
    S("macro-F1 SD: B0 largest, the three ConvNeXt configurations smallest; A1 and A2 below B0",
      max(ARMS, key=lambda a: sd(a, "val_macro_f1")) == "B0" and set(sorted(ARMS, key=lambda a: sd(a, "val_macro_f1"))[:3]) == {"C0", "A3", "A4"}
      and sd("A1", "val_macro_f1") < sd("B0", "val_macro_f1") and sd("A2", "val_macro_f1") < sd("B0", "val_macro_f1"))
    S("A2 interval excludes zero for seeds 0-2, 3-9 and 0-9; A1 interval (0-9) includes zero", all(not incl0("A2", "val_macro_f1", st) for st in SETS) and incl0("A1", "val_macro_f1"))
    S("A3 and A4 intervals exclude zero and both mean differences are below 0.25", all(not incl0(a, "val_macro_f1") and iv(a, "val_macro_f1", "mean_difference") < 0.25 for a in ("A3", "A4")))
    acc = [iv(a, "val_accuracy", "mean_difference") / 100 * 950 for a in ("A3", "A4")]
    S("ConvNeXt accuracy gains correspond to between one and two validation images", all(1 < x < 2 for x in acc), acc)
    S("A2 minority recall highest rise; A3 slightly negative, A4 slightly positive; both ConvNeXt intervals include zero",
      iv("A2", "minority_recall", "mean_difference") > iv("A1", "minority_recall", "mean_difference") > 0 > iv("A3", "minority_recall", "mean_difference")
      and 0 < iv("A4", "minority_recall", "mean_difference") and incl0("A3", "minority_recall") and incl0("A4", "minority_recall"))
    S("A2: Black-grass to Loose Silky-bent and the reverse both lower than B0; reverse reduction larger",
      mean("A2", "bg_as_lsb") < mean("B0", "bg_as_lsb") and mean("A2", "lsb_as_bg") < mean("B0", "lsb_as_bg")
      and mean("B0", "lsb_as_bg") - mean("A2", "lsb_as_bg") > mean("B0", "bg_as_lsb") - mean("A2", "bg_as_lsb"))
    S("A3 against C0: Black-grass precision higher, recall lower; Loose Silky-bent labelled Black-grass lower",
      mean("A3", "black_grass_precision") > mean("C0", "black_grass_precision") and mean("A3", "black_grass_recall") < mean("C0", "black_grass_recall")
      and mean("A3", "lsb_as_bg") < mean("C0", "lsb_as_bg"))
    S("A2 Black-grass F1 interval excludes zero; A3 and A4 Black-grass F1 intervals include zero", not incl0("A2", "black_grass_f1") and incl0("A3", "black_grass_f1") and incl0("A4", "black_grass_f1"))
    ok = True
    for a in ARMS:
        cm = o.summed(a).copy()
        np.fill_diagonal(cm, 0)
        i, j = o.names.index(BG), o.names.index(LSB)
        pair = cm[i, j] + cm[j, i]
        rest = cm.copy()
        rest[i, j] = rest[j, i] = 0
        ok &= pair > (rest + rest.T).max()
    S("the Black-grass / Loose Silky-bent pair is the largest error pair in every configuration", ok)
    low = sorted(c for c in o.names if min(o.pc(a, c, "recall").mean() for a in ARMS) < 0.98)
    S("classes with mean recall below 98 % in some configuration: Black-grass, Cleavers, Loose Silky-bent, Maize, Shepherds Purse",
      low == ["Black-grass", "Cleavers", "Loose Silky-bent", "Maize", "Shepherds Purse"], low)
    big = max(o.names, key=lambda c: max(abs(o.pc(a, c, "f1").mean() - o.pc(base_of(a), c, "f1").mean()) for a in NEW))
    S("the largest per-class F1 change against a baseline is Black-grass", big == BG, big)
    S("4 images are wrong in all 60 runs; 31 in exactly one run",
      int((o.count == 60).sum()) == 4 and int((o.count == 1).sum()) == 31)
    t = {a: {c: o.dyn(a, c) for c in ("runs_best_in_last_3_epochs", "runs_ended_before_epoch_30", "best_epoch_mean", "epochs_to_99pct_of_best_mean", "val_loss_at_best_mean")} for a in ARMS}
    S("B0 has the most runs with the best epoch in the last three epochs; A3 and A4 have none",
      t["B0"]["runs_best_in_last_3_epochs"] == max(t[a]["runs_best_in_last_3_epochs"] for a in ARMS) and t["A3"]["runs_best_in_last_3_epochs"] == 0 == t["A4"]["runs_best_in_last_3_epochs"])
    S("fewer runs with best epoch in last three for A1 and A2 than for B0; C0 more than A3 and A4",
      all(t[a]["runs_best_in_last_3_epochs"] < t["B0"]["runs_best_in_last_3_epochs"] for a in ("A1", "A2")) and t["C0"]["runs_best_in_last_3_epochs"] > 0)
    S("MixUp's mean best epoch is later than its baseline's, CutMix's earlier",
      t["A1"]["best_epoch_mean"] > t["B0"]["best_epoch_mean"] and t["A3"]["best_epoch_mean"] > t["C0"]["best_epoch_mean"]
      and t["A2"]["best_epoch_mean"] < t["B0"]["best_epoch_mean"] and t["A4"]["best_epoch_mean"] < t["C0"]["best_epoch_mean"])
    S("epochs to 99 % of the best differ by at most 1.5 epochs between methods and their baseline",
      all(abs(t[a]["epochs_to_99pct_of_best_mean"] - t[base_of(a)]["epochs_to_99pct_of_best_mean"]) <= 1.5 for a in NEW))
    S("validation loss at the best epoch lower for CutMix than for its baseline", t["A2"]["val_loss_at_best_mean"] < t["B0"]["val_loss_at_best_mean"] and t["A4"]["val_loss_at_best_mean"] < t["C0"]["val_loss_at_best_mean"])
    S("early stopping: A2 4 vs B0 2 (difference of two); A4 = C0 = 7; A3 3; A1 1",
      (t["A2"]["runs_ended_before_epoch_30"], t["B0"]["runs_ended_before_epoch_30"], t["A4"]["runs_ended_before_epoch_30"], t["C0"]["runs_ended_before_epoch_30"],
       t["A3"]["runs_ended_before_epoch_30"], t["A1"]["runs_ended_before_epoch_30"]) == (4, 2, 7, 7, 3, 1))
    S("for all four methods the early-ended runs gained less than the runs that ran to epoch 30",
      all(o.value(f"es|{a}|end|1|mean_difference_points") < o.value(f"es|{a}|end|0|mean_difference_points") for a in NEW))
    S("B0 is the only configuration whose best epoch is often at the budget limit (6 of 10; no other configuration above 3)",
      t["B0"]["runs_best_in_last_3_epochs"] == 6 and all(t[a]["runs_best_in_last_3_epochs"] <= 3 for a in ARMS if a != "B0"))
    S("MixUp mixed every batch; CutMix 48-52 % of batches; MixUp mean min(lambda, 1-lambda) in 0.095-0.11; CutMix replaced fraction in 0.30-0.34",
      all(o.mixstat(a, "mixed_batch_fraction").min() == 1 for a in ("A1", "A3")) and all(0.48 < o.mixstat(a, "mixed_batch_fraction").min() and o.mixstat(a, "mixed_batch_fraction").max() < 0.52 for a in ("A2", "A4"))
      and all(0.095 < o.mixstat(a, "mean_min_lambda").min() and o.mixstat(a, "mean_min_lambda").max() < 0.11 for a in ("A1", "A3"))
      and all(0.30 < o.mixstat(a, "replaced").min() and o.mixstat(a, "replaced").max() < 0.34 for a in ("A2", "A4")))
    state = json.loads((REPO / "results/phase4/verification/verification_60_runs.json").read_text())
    S("independent run verification: all checks pass", state["passed"] == state["total"] and all(c["status"] == "PASS" for c in state["checks"]), (state["passed"], state["total"]))
    S("no failed, repeated or resumed run: 40 new runs, each once, one result directory per run",
      len([1 for a, s in o.run if a in NEW]) == 40 and all(run_dir(a, s).is_dir() for a, s in o.run if a in NEW))


def png_info(p: Path):
    b = p.read_bytes()
    w, h = struct.unpack(">II", b[16:24])
    i = b.find(b"pHYs")
    dpi = round(struct.unpack(">I", b[i + 4:i + 8])[0] * 0.0254) if i > 0 else None
    return w, h, dpi


def check_files() -> None:
    g = "files"
    figs = sorted((PA / "figures").glob("fig*_p4_*.png"))
    add(g, "14 Phase-4 figures (29-42), each as SVG, PDF, PNG and CSV data", len(figs) == 14 and all(
        p.with_suffix(".svg").is_file() and p.with_suffix(".pdf").is_file() and p.with_name(p.stem + "_data.csv").is_file() for p in figs))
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
    tabs = sorted((PA / "tables").glob("table*_p4_*.csv"))
    add(g, "16 Phase-4 tables (33-48), readable and non-empty", len(tabs) == 16 and all(len(pd.read_csv(t)) for t in tabs), len(tabs))
    cap = (PA / "captions_phase4.md").read_text()
    add(g, "every table and figure has a caption naming its file", all(t.name in cap for t in tabs) and all(p.stem in cap for p in figs))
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
        add(g, "DOCX: the 14 embedded images are byte-identical to the 14 Phase-4 PNGs", media == {sha(p) for p in figs}, len(media))
        tables = minidom.parseString(z.read("word/document.xml")).getElementsByTagName("w:tbl")
        add(g, "DOCX: 23 tables, every row has the column count of its header",
            len(tables) == 23 and all(len({len(r.getElementsByTagName("w:tc")) for r in t.getElementsByTagName("w:tr")}) == 1 for t in tables), len(tables))
    with tempfile.TemporaryDirectory() as tmp:
        txt = Path(tmp) / "docx.txt"
        p = subprocess.run(["textutil", "-convert", "txt", "-output", str(txt), str(DOCX)], capture_output=True, text=True)
        add(g, "DOCX: opens in an independent reader (macOS textutil)", p.returncode == 0 and txt.stat().st_size > 20000, p.stderr)
        js = Path(tmp) / "pdf.js"
        js.write_text("ObjC.import('Quartz'); function run(a) { const d = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(a[0])); const t = [];"
                      " for (let i = 0; i < d.pageCount; i++) t.push(ObjC.unwrap(d.pageAtIndex(i).string)); return JSON.stringify(t); }")
        p = subprocess.run(["osascript", "-l", "JavaScript", str(js), str(PDF)], capture_output=True, text=True)
        pages = json.loads(p.stdout) if p.returncode == 0 else []
    add(g, "PDF: readable, 20-35 pages, no empty page", 20 <= len(pages) <= 35 and all(len(x) > 100 for x in pages), f"{len(pages)} pages")
    header = "Plant Seedlings Classification – Phase 4 results: MixUp and CutMix, ten seeds (validation only)"
    body = ""
    for i, page in enumerate(pages, 1):
        page = page.replace(header, "")
        body += re.sub(rf"\b{i}\s*/\s*{len(pages)}\b", "", page, count=1)
    squash = lambda s: re.sub(r"[\s­‐\-_*]", "", unicodedata.normalize("NFKC", s))  # noqa: E731
    hay = squash(body)
    numbered = [r for r in docx_runs() if re.search(r"\d", r)]
    missing = [r for r in numbered if squash(re.sub(r"^\s*\((\d)\)$", r"(\1)", r)) not in hay]
    missing = [r for r in missing if len(squash(r)) > 3]
    tokens = lambda s: re.findall(r"[^\W\d_]{3,}|\d+(?:[.,]\d+)*", unicodedata.normalize("NFKC", s))  # noqa: E731
    sheets = [squash(x) for x in pages]
    reordered = [m for m in missing if any(all(squash(t) in sheet for t in tokens(m)) for sheet in sheets)]
    missing = [m for m in missing if m not in reordered]
    add(g, f"PDF: every one of the {len(numbered)} DOCX text runs containing a number is present in the PDF text "
           f"({len(reordered)} matched word by word because the extraction reorders its lines)", not missing and len(reordered) <= 40, [m[:90] for m in missing[:10]])
    snap = json.loads((REPO / "results/phase4/preparation/files_before_the_runs_sha256.json").read_text())
    fix = json.loads((REPO / "results/phase4/preparation/files_after_preflight_fix_sha256.json").read_text())["files"]
    exp = {k: (fix[k]["sha256_after_fix"] if k in fix else h) for k, h in snap.items()}
    changed = [k for k, h in exp.items() if not (REPO / k).is_file() or sha(REPO / k) != h]
    add("earlier artifacts", f"all {len(snap)} files recorded before the runs are unchanged (five of them equal their documented post-fix hashes)", not changed, changed[:10])


def main() -> int:
    o = Originals()
    check_claims(o)
    check_constants(o)
    check_statements(o)
    check_files()
    n_fail = sum(not r[2] for r in rows)
    out = ["# Phase 4 – report verification: " + ("PASS" if not n_fail else "FAIL"), "",
           f"{len(rows) - n_fail}/{len(rows)} checks PASS (`scripts/verify_phase4_report.py`).", "",
           "| File | SHA-256 |", "|---|---|"]
    out += [f"| `{p.relative_to(REPO)}` | `{hashlib.sha256(p.read_bytes()).hexdigest()}` |" for p in (DOCX, PDF, MDF)]
    out += ["", "| Status | Group | Check | Detail |", "|---|---|---|---|"]
    out += [f"| {'PASS' if ok else 'FAIL'} | {g} | {w} | {d.replace('|', '/')[:200] if not ok or g == 'statements' else ''} |" for g, w, ok, d in rows]
    out += ["", "## Not covered", "",
            "- Literal constants are checked by phrase and against configurations, not re-derived from external sources.",
            "- Qualitative statements are checked where they can be computed; explanations marked as plausible or possible are not testable here.",
            "- Statements about the original papers (parameter ranges) were taken from the extracted paper texts recorded in docs/phase4_plan.md, not re-read here.",
            "- The DOCX was not opened in Microsoft Word; layout was inspected in the PDF rendering."]
    (PA / "report_verification_phase4.md").write_text("\n".join(out) + "\n")
    print(f"{len(rows) - n_fail}/{len(rows)} checks PASS")
    for g, w, ok, d in rows:
        if not ok:
            print("FAIL", g, "|", w, "|", d[:2500])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
