"""Verify every number of the extended report (DOCX, PDF, paper summary) against the ORIGINAL run files.

    .venv/bin/python -I scripts/verify_phase3_ext_report.py

1. Data values: each value inserted by scripts/build_phase3_ext_report.cjs is recomputed here from the files the Kaggle
   notebooks wrote (predictions, metrics, split files, logs) with scikit-learn / NumPy / SciPy - not from the derived
   tables in paper_assets and without the code of the analysis or verification scripts - formatted independently and
   compared with the text.
2. Literal numbers: after removing the data values, every remaining digit must belong to a listed identifier or constant.
3. Constants and statements: design constants are checked against configs and run files; qualitative claims are tested.
4. Files: DOCX integrity, embedded figures, tables, PDF text, asset files (formats, 300 dpi, CSV), earlier artifacts.
Writes paper_assets/report_verification_phase3_extended.md. Read-only apart from that report.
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
PA = REPO / "paper_assets"
DOCX = REPO / "docs" / "Phase_3_Extended_10_Seed_Results.docx"
PDF = REPO / "docs" / "Phase_3_Extended_10_Seed_Results.pdf"
MDF = REPO / "docs" / "paper_ready_results_phase3_extended.md"
P2B = BK / "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
ARCH = {"efficientnet_b0": ("phase3_efficientnet_b0_notebookd88e9f6b27_v1", "efficientnet_b0_v2", "psc-p3ext-efficientnet-b0-seeds-3-9",
                            "B0", ["B1", "B2"], "0.001"),
        "convnext_tiny": ("phase3_convnext_tiny_notebook65ee84282e_v1", "convnext_tiny_v1", "psc-p3ext-convnext-tiny-seeds-3-9",
                          "C0", ["B3", "B4"], "0.0001")}
ARMS, NEW, SEEDS = ["B0", "B1", "B2", "C0", "B3", "B4"], ["B1", "B2", "B3", "B4"], list(range(10))
SETS = {"original_0-2": [0, 1, 2], "new_3-9": list(range(3, 10)), "all_0-9": SEEDS}
BG, LSB = "Black-grass", "Loose Silky-bent"
MEAN_MINORITY = "mean over the 7 minority classes"
model_of = lambda a: "efficientnet_b0" if a in ("B0", "B1", "B2") else "convnext_tiny"  # noqa: E731
base_of = lambda a: ARCH[model_of(a)][3]  # noqa: E731
rows: list[tuple[str, str, bool, str]] = []


def add(group: str, what: str, ok, detail="") -> None:
    rows.append((group, what, bool(ok), str(detail)))


def run_dir(arm: str, seed: int) -> Path:
    m = model_of(arm)
    old, new, _, base, _, lr = ARCH[m]
    tail = f"{m}/lr{lr}_seed{seed}"
    if seed >= 3:
        return EXT / new / "kaggle_output/outputs_p3ext/runs" / arm / tail
    return P2B / tail if arm == base else BK / old / "kaggle_output/outputs_p3/runs" / arm / tail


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
        self.run, self.pred, self.metrics, self.per_class, self.cm = {}, {}, {}, {}, {}
        k = self.names
        for a in ARMS:
            for seed in SEEDS:
                d = run_dir(a, seed)
                p = pd.read_csv(d / "val_predictions.csv").sort_values("filepath").reset_index(drop=True)
                m = json.loads((d / "metrics.json").read_text())
                mask = p.filepath.isin(self.strict).to_numpy()
                pr, rc, f1, _ = precision_recall_fscore_support(p.true, p.pred, labels=k, zero_division=0)
                cm = confusion_matrix(p.true, p.pred, labels=k)
                bi, li = k.index(BG), k.index(LSB)
                self.run[(a, seed)] = {
                    "val_accuracy": accuracy_score(p.true, p.pred), "val_macro_f1": f1_score(p.true, p.pred, average="macro"),
                    "val_balanced_accuracy": balanced_accuracy_score(p.true, p.pred),
                    "strict_accuracy": accuracy_score(p.true[mask], p.pred[mask]),
                    "strict_macro_f1": f1_score(p.true[mask], p.pred[mask], average="macro"),
                    "strict_balanced_accuracy": balanced_accuracy_score(p.true[mask], p.pred[mask]),
                    "minority_recall": float(np.mean([rc[k.index(c)] for c in self.minority])), "black_grass_recall": rc[bi],
                    "black_grass_precision": pr[bi], "black_grass_f1": f1[bi], "bg_as_lsb": int(cm[bi, li]), "lsb_as_bg": int(cm[li, bi]),
                    "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "train_seconds": m["train_seconds"]}
                self.pred[(a, seed)], self.metrics[(a, seed)], self.cm[(a, seed)] = p, m, cm
                self.per_class[(a, seed)] = {"precision": pr, "recall": rc, "f1": f1}
        truth = self.pred[("B0", 0)].true.to_numpy()
        files = self.pred[("B0", 0)].filepath.to_numpy()
        assert all((p.filepath.to_numpy() == files).all() and (p.true.to_numpy() == truth).all() for p in self.pred.values())
        self.truth, self.files = truth, files
        keys = [(a, s) for a in ARMS for s in SEEDS]
        wrong = np.array([self.pred[x].pred.to_numpy() != truth for x in keys])
        self.wrong, self.keys = wrong, keys
        self.count = wrong.sum(0)
        self.count_old = wrong[[s < 3 for _, s in keys]].sum(0)
        self.count_new = wrong[[s >= 3 for _, s in keys]].sum(0)
        probs = np.array([self.pred[x].prob_max.to_numpy() for x in keys])
        self.prob_wrong = [probs[:, i][wrong[:, i]].mean() if self.count[i] else np.nan for i in range(len(files))]

    def values(self, a, st, m):
        return np.array([self.run[(a, s)][m] for s in SETS[st]], dtype=float)

    def diffs(self, a, st, m):
        return self.values(a, st, m) - self.values(base_of(a), st, m)

    def stat(self, v, name):
        return {"mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v), "min": v.min(), "max": v.max(), "n": len(v)}[name]

    def pc(self, a, st, c, q):
        return np.array([self.per_class[(a, s)][q][self.names.index(c)] for s in SETS[st]])

    def summed(self, a):
        return sum(self.cm[(a, s)] for s in SEEDS)

    def errors_at_least(self, n):
        return self.count >= n

    def value(self, key: str):
        p = key.split("|")
        k = self.names
        if p[0] == "d":
            return self.stat(self.values(p[1], p[2], p[3]), p[4])
        if p[0] == "iv":
            d = self.diffs(p[1], p[2], p[3])
            f = 1 if p[3] in ("bg_as_lsb", "lsb_as_bg") else 100
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
            return {"mean_difference": d.mean() * f, "ci95_low": (d.mean() - half) * f, "ci95_high": (d.mean() + half) * f,
                    "seeds_higher": int((d > 1e-12).sum()), "seeds_lower": int((d < -1e-12).sum()),
                    "seeds_equal": int((np.abs(d) <= 1e-12).sum()), "sd": d.std(ddof=1) * f}[p[4]]
        if p[0] == "pd":
            f = 1 if p[3] in ("bg_as_lsb", "lsb_as_bg") else 100
            return self.diffs(p[1], "all_0-9", p[3])[int(p[2])] * f
        if p[0] == "run":
            return self.run[(p[1], int(p[2]))][p[3]]
        if p[0] == "pc":
            return self.stat(self.pc(p[1], p[2], p[3], p[4]), p[5])
        if p[0] == "mr":
            v = self.values(p[1], "all_0-9", "minority_recall") if p[2] == MEAN_MINORITY else self.pc(p[1], "all_0-9", p[2], "recall")
            return self.stat(v, p[3])
        if p[0] == "cm":
            return int(self.summed(p[1])[k.index(p[2]), k.index(p[3])])
        if p[0] == "cmt":
            cm = self.summed(p[1])
            total = int(cm.sum() - np.trace(cm))
            pair = int(cm[k.index(BG), k.index(LSB)] + cm[k.index(LSB), k.index(BG)])
            return {"total_errors_10_seeds": total, "bg_lsb_pair_errors": pair, "bg_lsb_pair_share": pair / total}[p[2]]
        if p[0] == "chg":
            total = 0
            for s in SEEDS:
                ca = self.pred[(p[1], s)].pred.to_numpy() == self.truth
                cb = self.pred[(base_of(p[1]), s)].pred.to_numpy() == self.truth
                pair = np.isin(self.truth, [BG, LSB])
                total += {"fixed": (ca & ~cb).sum(), "broken": (cb & ~ca).sum(), "net": int(ca.sum()) - int(cb.sum()),
                          "fixed_bg_or_lsb": (ca & ~cb & pair).sum(), "broken_bg_or_lsb": (cb & ~ca & pair).sum()}[p[2]]
            return int(total)
        if p[0] == "sens":
            d = self.diffs(p[1], "all_0-9", p[2]) * 100
            loo = np.array([np.delete(d, i).mean() for i in range(10)])
            i = int(np.argmax(np.abs(loo - d.mean())))
            return {"mean_difference": d.mean(), "median_difference": np.median(d), "leave_one_out_min": loo.min(),
                    "leave_one_out_max": loo.max(), "most_influential_seed": i, "mean_without_that_seed": loo[i]}[p[3]]
        if p[0] == "tr":
            seeds = SETS[p[2]]
            ep = np.array([self.run[(p[1], s)]["epochs_run"] for s in seeds])
            if p[3] == "runs_with_early_stop":
                return int(sum(self.run[(p[1], s)]["epochs_run"] < 30 and self.metrics[(p[1], s)]["early_stopped"] for s in seeds))
            if p[3] == "seconds_per_epoch":
                return self.stat(np.array([self.run[(p[1], s)]["train_seconds"] for s in seeds]) / ep, p[4])
            return self.stat(self.values(p[1], p[2], p[3]), p[4])
        if p[0] == "sel":
            a, c = p[2], p[3]
            st = "all_0-9" if p[1] == "extended" else "original_0-2"
            d = self.diffs(a, st, "val_macro_f1")
            return {"mean_gain": d.mean(), "positive_seeds": int((d > 1e-12).sum()),
                    "accuracy_guard": self.diffs(a, st, "val_accuracy").mean(), "strict_guard": self.diffs(a, st, "strict_macro_f1").mean()}[c]
        if p[0] == "cls":
            n = int(self.train_n[p[1]])
            return {"train_images": n, "val_images": int(self.val_n[p[1]]), "class_weight": self.N / (self.C * n)}[p[2]]
        if p[0] == "split":
            return {"mean": self.N / self.C, "minority": len(self.minority), "max": int(self.train_n.max()), "min": int(self.train_n.min()),
                    "train": self.N, "val": int(self.val_n.sum())}[p[1]]
        if p[0] == "err":
            c = self.count
            grass = np.isin(self.truth, [BG, LSB])
            if p[1] == "images":
                return int((c > 0).sum())
            if p[1] == "errors":
                return int(c.sum())
            if p[1] == "once":
                return int((c == 1).sum())
            if p[1] == "grass_images":
                return int(((c > 0) & grass).sum())
            if p[1] == "grass_errors":
                return int(c[grass].sum())
            if p[1] == "all_old":
                return int((self.count_old == 18).sum())
            if p[1] == "all_new":
                return int((self.count_new == 42).sum())
            if p[1] == "k":
                i = int(np.flatnonzero(self.files == p[2])[0])
                return {"wrong_of_60_runs": int(c[i]), "mean_top_probability_when_wrong": self.prob_wrong[i]}[p[3]]
            m = c >= int(p[2])
            strict = np.isin(self.files, list(self.strict))
            return int({"atleast_images": m.sum(), "atleast_errors": c[m].sum(), "atleast_strict": (m & strict).sum(),
                        "atleast_grass": (m & grass).sum()}[p[1]])
        if p[0] == "ver":
            v = json.loads((REPO / "results/phase3_extension/verification/verification_60_runs.json").read_text())["checks"]
            if p[1] == "passed":
                return sum(x["status"] == "PASS" for x in v)
            if p[1] == "total":
                return len(v)
            return sum(x["group"] == p[2] and (p[1] == "gtotal" or x["status"] == "PASS") for x in v)
        if p[0] == "kag":
            _, new, slug = ARCH[p[1]][:3]
            log = "".join(r["data"] for r in json.loads((EXT / new / "kaggle_output" / f"{slug}.log").read_text()))
            return float(re.search(r"ALL 21 RUNS COMPLETE AND VERIFIED \| total ([\d.]+) h", log)[1])
        if p[0] == "man":
            files = [f for f in EXT.rglob("*") if f.is_file() and not f.name.startswith("MANIFEST")]
            if p[1] in ("files", "readable"):
                if p[1] == "readable":
                    with open(EXT / "MANIFEST_PHASE3_EXT.csv") as fh:
                        t = pd.read_csv(fh)
                    return int(t.check.str.startswith(("ok", "not opened")).sum())
                return len(files)
            if p[1] == "bytes":
                return sum(f.stat().st_size for f in files)
            if p[1] == "failures":
                with open(EXT / "MANIFEST_PHASE3_EXT.csv") as fh:
                    t = pd.read_csv(fh)
                bad = sum(sha(EXT / r.relative_path) != r.sha256 for r in t.itertuples())
                return bad + len(set(str(f.relative_to(EXT)) for f in files) ^ set(t.relative_path))
            if p[1] == "count":
                name, i = p[2], int(p[3])
                if "pre-existing" in name:
                    snap = json.loads((REPO / "results/phase3_extension/overnight/preexisting_files_sha256.json").read_text())
                    return sum((REPO / k_).is_file() and sha(REPO / k_) == h for k_, h in snap.items()) if i == 0 else len(snap)
                manifest = BK / ("MANIFEST.csv" if "MANIFEST.csv" in name else "MANIFEST_PHASE3.csv")
                t = pd.read_csv(manifest)
                return sum(sha(BK / r.relative_path) == r.sha256 for r in t.itertuples()) if i == 0 else len(t)
            sub = [f for f in files if f.relative_to(EXT).parts[0] == p[2]]
            if p[1] == "nbfiles":
                return len(sub)
            if p[1] == "nbbytes":
                return sum(f.stat().st_size for f in sub)
            if p[1] == "nbpt":
                return sum(f.suffix == ".pt" for f in sub)
            if p[1] == "nbout":
                return sum(1 for f in sub if "kaggle_output" in f.parts and f.suffix != ".log")
        raise KeyError(key)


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
           "f0": lambda v: fixed(v, 0), "f1": lambda v: fixed(v, 1), "f2": lambda v: fixed(v, 2), "f4": lambda v: fixed(v, 4),
           "s2raw": lambda v: signed(v, 2), "mb": lambda v: fixed(v / 1e6, 1), "gb": lambda v: fixed(v / 1e9, 2),
           "min": lambda v: fixed(v / 60, 1)}

# every phrase that may contain a digit without being a data value, with the reason
ALLOWED = [
    ("identifier: file or folder path", r"(?:results|paper_assets|configs|docs|scripts|splits|notebooks)/[\w./*…-]*"),
    ("identifier: file name", r"[\w…*-]+\.(?:csv|json|md|png|svg|pdf|py|cjs|yaml|ipynb|pt|sh|zip|\*)"),
    ("identifier: asset name", r"`?(?:table|fig)\d+(?:_p3x?)?(?:_[a-z_]+)?_?\*?`?|_?(?:table|fig)\d+_p3x_\*"),
    ("identifier: backup folder", r"\b(?:convnext_tiny_v1|efficientnet_b0_v[12](?:_cancelled)?)\b"),
    ("identifier: split fingerprint", r"d98495d8…fbc5fd1"),
    ("identifier: image id", r"^[0-9a-f]{9}$"),
    ("identifier: cross-reference", r"\b(?:Section|Table|Figure|Equation|equation)s? \d+(?:\.\d+)?"),
    ("identifier: arm, split, phase", r"\b(?:[BC][0-4](?:−(?:B0|C0))?|v2d|Phase [1-4](?: and [1-4])?)\b"),
    ("identifier: model, metric, hardware, hash names", r"EfficientNet-B0|efficientnet_b0(?:\.ra_in1k)?|convnext_tiny(?:\.fb_in1k)?|ImageNet-1k|DINOv2|[Mm]acro-F1|\bF1\b|SHA-256|\bT4\b"),
    ("seed sets of the design", r"[Ss]eeds? (?:0–2|3–9|0–9)|\b(?:0–2|3–9|0–9)\b|[Ss]eed 9\b|\(seed 9[,)]"),
    ("criterion text", r"≥ (?:0\.25 points|2 of 3|7 of 10|−0\.5 points|0)(?!\d)|at least 0\.25 points|at least 7 of 10|above 0\.5 points|patience[- ]7"),
    ("design: persistence threshold", r"at least 30 of the 60 runs"),
    ("design counts", r"\bof (?:3|7|10)\b|\b(?:60|42) (?:new )?(?:training )?runs|\b18 (?:from|runs)|\bAll (?:60|42)|\bthe 60 runs|\b42 from|\b60 checkpoints|\b60 runs|n ≤ 10|\b60:|Appendix A: all 60"),
    ("statistics notation", r"t\(0\.975, n − 1\)|n − 1|95 %"),
    ("equation label", r"^\s*\(\d\)$"),
    ("heading number", r"^\d{1,2}(?:\.\d)?  "),
    ("date", r"29 November 2026"),
    ("identifier: seed row label", r"^[0-9]$"),
    ("equation notation", r"1 / \(C · n"),
    ("constant: reference configuration", r"seed-0"),
    ("design: protocol", r"before epoch 30|same 950 images"),
    ("constant: data", r"950 validation images|896(?: validation images)?|\b12 classes|cosine similarity of at least 0\.95|53 Black-grass and 131 Loose Silky-bent"),
    ("constant: image size", r"224 × 224"),
    ("constant: augmentation", r"scale 0\.6–1\.0|up to 180°|colour jitter 0\.1"),
    ("constant: optimisation", r"weight decay 1e-4|batch size 32|\b4 workers|\b1e-[34]\b|over 30 epochs"),
    ("constant: software versions", r"Python [\d.]+|torch [\w.+]+(?<!\.)|torchvision [\w.+]+(?<!\.)|timm [\d.]+(?<!\.)|NumPy [\d.]+(?<!\.)|scikit-learn [\d.]+(?<!\.)|CUDA [\d.]+(?<!\.)"),
    ("constant: recall floor", r"at least 95 %"),
    ("constant: pre-flight text", r"no label of 950"),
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
    data = json.loads((PA / "phase3_extended_report_claims.json").read_text())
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
             and c["train"]["label_smoothing"] == 0 and c["train"]["grad_clip_norm"] is None and not c["train"]["deterministic"]
             and c["early_stopping"]["patience"] == 7 and c["early_stopping"]["monitor"] == "val_macro_f1"
             and math.isclose(c["train"]["lr"], 1e-3 if model_of(a) == "efficientnet_b0" else 1e-4)
             and c["model"]["timm_name"] in ("efficientnet_b0.ra_in1k", "convnext_tiny.fb_in1k") for (a, s), c in cfgs.items())
    add(g, "training settings of the protocol table = all 60 run configurations", ok)
    env = [json.loads((run_dir(*k) / "environment.json").read_text()) for k in o.run]
    want = {"python": "3.13.16", "torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "timm": "1.0.30", "numpy": "2.1.3", "sklearn": "1.6.1", "cuda_version": "13.0"}
    add(g, "library versions and T4 = environment.json of all 60 runs", all(e[k] == v for e in env for k, v in want.items())
        and all("Tesla T4" in e["device"] for e in env))
    new = yaml.safe_load((REPO / "configs/phase3/selection_criteria_extension.yaml").read_text())
    old = yaml.safe_load((REPO / "configs/phase3/selection_criteria.yaml").read_text())
    f = lambda c: (c["min_mean_gain"], c["min_positive_seeds"], c["max_accuracy_drop"], c["min_strict_gain"], len(c["seeds"]))  # noqa: E731
    add(g, "criteria table = both rule files", f(old) == (0.0025, 2, 0.005, 0.0, 3) and f(new) == (0.0025, 7, 0.005, 0.0, 10))
    add(g, "950 validation, 896 strict, 12 classes, 53 / 131 grass images",
        (int(o.val_n.sum()), len(o.strict), o.C, int(o.val_n[BG]), int(o.val_n[LSB])) == (950, 896, 12, 53, 131))


def check_statements(o: Originals) -> None:
    g = "statements"
    S = lambda name, ok, d="": add(g, name, ok, d)  # noqa: E731
    mean = lambda a, m, st="all_0-9": o.values(a, st, m).mean()  # noqa: E731
    sd = lambda a, m, st="all_0-9": o.values(a, st, m).std(ddof=1)  # noqa: E731
    iv = lambda a, m, c, st="all_0-9": o.value(f"iv|{a}|{st}|{m}|{c}")  # noqa: E731
    incl0 = lambda a, m: iv(a, m, "ci95_low") < 0 < iv(a, m, "ci95_high")  # noqa: E731
    overall = ["val_accuracy", "val_macro_f1", "val_balanced_accuracy", "strict_accuracy", "strict_macro_f1", "strict_balanced_accuracy"]
    for st, need in (("original_0-2", 2), ("all_0-9", 7)):
        for a in NEW:
            d = o.diffs(a, st, "val_macro_f1")
            q = (d.mean() >= 0.0025 and (d > 1e-12).sum() >= need and o.diffs(a, st, "val_accuracy").mean() >= -0.005
                 and o.diffs(a, st, "strict_macro_f1").mean() >= 0)
            S(f"{a} does not qualify ({st})", not q)
    S("C0 highest ten-seed mean on all six overall metrics", all(max(ARMS, key=lambda a: mean(a, m)) == "C0" for m in overall))
    S("C0 smallest SD of macro-F1; B0 largest", min(ARMS, key=lambda a: sd(a, "val_macro_f1")) == "C0"
      and max(ARMS, key=lambda a: sd(a, "val_macro_f1")) == "B0")
    low = min(o.run, key=lambda k: o.run[k]["val_macro_f1"])
    S("lowest macro-F1 of all 60 runs is B0 seed 9", low == ("B0", 9), low)
    S("C0 balanced variants lower on average for every overall metric", all(mean(a, m) < mean("C0", m) for a in ("B3", "B4") for m in overall))
    S("B1, B2 mean macro-F1 differences positive, intervals include zero, 5 of 10 seeds each",
      all(iv(a, "val_macro_f1", "mean_difference") > 0 and incl0(a, "val_macro_f1") and iv(a, "val_macro_f1", "seeds_higher") == 5 for a in ("B1", "B2")))
    S("without seed 9 the B1 and B2 mean differences are negative; seed 9 is the most influential seed",
      all(o.value(f"sens|{a}|val_macro_f1|mean_without_that_seed") < 0 and o.value(f"sens|{a}|val_macro_f1|most_influential_seed") == 9 for a in ("B1", "B2")))
    S("B3, B4 leave-one-out ranges below zero", all(o.value(f"sens|{a}|val_macro_f1|leave_one_out_max") < 0 for a in ("B3", "B4")))
    bigger = [a for a in ARMS if sd(a, "val_macro_f1") > sd(a, "val_macro_f1", "original_0-2")]
    S("ten-seed SD of macro-F1 larger than three-seed SD for all arms except B2", bigger == ["B0", "B1", "C0", "B3", "B4"], bigger)
    S("B3 accuracy and macro-F1 intervals below zero; B3 lower in 9 of 10",
      iv("B3", "val_accuracy", "ci95_high") < 0 and iv("B3", "val_macro_f1", "ci95_high") < 0 and iv("B3", "val_macro_f1", "seeds_lower") == 9)
    S("B4 macro-F1 interval includes zero", incl0("B4", "val_macro_f1"))
    S("B1, B2: all overall-metric intervals include zero", all(incl0(a, m) for a in ("B1", "B2") for m in overall))
    S("B1 BG->LSB: interval below zero, never higher; LSB->BG mean higher with interval including zero",
      iv("B1", "bg_as_lsb", "ci95_high") < 0 and iv("B1", "bg_as_lsb", "seeds_higher") == 0
      and iv("B1", "lsb_as_bg", "mean_difference") > 0 and incl0("B1", "lsb_as_bg"))
    others = [(a, m) for a in ("B1", "B2") for m in [*overall, "minority_recall", "black_grass_recall", "black_grass_precision",
              "black_grass_f1", "bg_as_lsb", "lsb_as_bg"] if not incl0(a, m)]
    S("the only EfficientNet interval excluding zero is B1 BG->LSB", others == [("B1", "bg_as_lsb")], others)
    S("three-seed: only B1 has a positive macro-F1 gain", [a for a in NEW if iv(a, "val_macro_f1", "mean_difference", "original_0-2") > 0] == ["B1"])
    S("B1 minority recall higher in all three original seeds", iv("B1", "minority_recall", "seeds_higher", "original_0-2") == 3)
    S("B2 changed sign; B3 negative in both seed sets; B4 more negative with ten seeds",
      iv("B2", "val_macro_f1", "mean_difference", "original_0-2") < 0 < iv("B2", "val_macro_f1", "mean_difference")
      and iv("B3", "val_macro_f1", "mean_difference", "original_0-2") < 0 and iv("B3", "val_macro_f1", "mean_difference", "new_3-9") < 0
      and iv("B4", "val_macro_f1", "mean_difference") < iv("B4", "val_macro_f1", "mean_difference", "original_0-2"))
    metrics = ["val_accuracy", "val_macro_f1", "strict_macro_f1", "minority_recall", "black_grass_f1"]
    width = lambda a, m, st: iv(a, m, "ci95_high", st) - iv(a, m, "ci95_low", st)  # noqa: E731
    narrower = sum(width(a, m, "all_0-9") < width(a, m, "original_0-2") for a in NEW for m in metrics)
    S("intervals narrower with ten seeds for most comparisons", narrower > 10, f"{narrower}/20")
    S("early-stopped B0 seed 9: fewer epochs than every other B0 run",
      all(o.run[("B0", 9)]["epochs_run"] < o.run[("B0", s)]["epochs_run"] for s in range(9)))
    floor = min(o.pc(a, "all_0-9", c, "recall").mean() for a in ARMS for c in o.minority if c != BG)
    S("every minority class except Black-grass: mean recall at least 95 %", floor >= 0.95, floor)
    S("all minority-recall difference intervals include zero", all(incl0(a, "minority_recall") for a in NEW))
    ok = True
    for a in ARMS:
        cm = o.summed(a).copy()
        np.fill_diagonal(cm, 0)
        i, j = o.names.index(BG), o.names.index(LSB)
        pair = cm[i, j] + cm[j, i]
        rest = cm.copy()
        rest[i, j] = rest[j, i] = 0
        sym = rest + rest.T
        ok &= pair > sym.max()
    S("the grass confusion is the largest group of errors in every configuration", ok)
    S("ConvNeXt: both balanced arms have lower mean Black-grass F1 than C0", all(mean(a, "black_grass_f1") < mean("C0", "black_grass_f1") for a in ("B3", "B4")))
    top = np.flatnonzero(o.count == 60)
    S("images wrong in all 60 runs = images wrong in all 18 original runs", set(top) <= set(np.flatnonzero(o.count_old == 18)) and len(top) == int((o.count_old == 18).sum()))
    S("persistent errors with high probability (all-60 images: at least two above 0.9)", sum(o.prob_wrong[i] > 0.9 for i in top) >= 2)
    state = json.loads((REPO / "results/phase3_extension/verification/verification_60_runs.json").read_text())
    S("no label differed in any re-evaluation gate", all("0 of 950 labels differ" in x for k, v in state["kaggle"].items() if k.endswith("_reeval") for x in v))
    S("no failed, repeated or resumed run: 21 + 21 new runs, each once", all(state["kaggle"][m] for m in ARCH)
      and len([1 for a, s in o.run if s >= 3]) == 42)


def png_info(p: Path):
    b = p.read_bytes()
    w, h = struct.unpack(">II", b[16:24])
    i = b.find(b"pHYs")
    dpi = round(struct.unpack(">I", b[i + 4:i + 8])[0] * 0.0254) if i > 0 else None
    return w, h, dpi


def check_files() -> None:
    g = "files"
    figs = sorted((PA / "figures").glob("fig*_p3x_*.png"))
    add(g, "13 extension figures, each as SVG, PDF, PNG and CSV data", len(figs) == 13 and all(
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
    tabs = sorted((PA / "tables").glob("table*_p3x_*.csv"))
    add(g, "14 extension tables (19-32), readable and non-empty", len(tabs) == 14 and all(len(pd.read_csv(t)) for t in tabs), len(tabs))
    cap = (PA / "captions_phase3_extended.md").read_text()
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
        add(g, "DOCX: the 13 embedded images are byte-identical to the 13 extension PNGs", media == {sha(p) for p in figs}, len(media))
        tables = minidom.parseString(z.read("word/document.xml")).getElementsByTagName("w:tbl")
        add(g, "DOCX: 24 tables, every row has the column count of its header",
            len(tables) == 24 and all(len({len(r.getElementsByTagName("w:tc")) for r in t.getElementsByTagName("w:tr")}) == 1 for t in tables), len(tables))
    with tempfile.TemporaryDirectory() as tmp:
        txt = Path(tmp) / "docx.txt"
        p = subprocess.run(["textutil", "-convert", "txt", "-output", str(txt), str(DOCX)], capture_output=True, text=True)
        add(g, "DOCX: opens in an independent reader (macOS textutil)", p.returncode == 0 and txt.stat().st_size > 20000, p.stderr)
        js = Path(tmp) / "pdf.js"
        js.write_text("ObjC.import('Quartz'); function run(a) { const d = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(a[0])); const t = [];"
                      " for (let i = 0; i < d.pageCount; i++) t.push(ObjC.unwrap(d.pageAtIndex(i).string)); return JSON.stringify(t); }")
        p = subprocess.run(["osascript", "-l", "JavaScript", str(js), str(PDF)], capture_output=True, text=True)
        pages = json.loads(p.stdout) if p.returncode == 0 else []
    add(g, "PDF: readable, 20-30 pages, no empty page", 20 <= len(pages) <= 30 and all(len(x) > 100 for x in pages), f"{len(pages)} pages")
    header = "Plant Seedlings Classification – Phase 3 extended results, ten seeds (validation only)"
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
           f"({len(reordered)} matched word by word because the extraction reorders its lines)", not missing and len(reordered) <= 5, [m[:90] for m in missing[:10]])
    snap = json.loads((REPO / "results/phase3_extension/overnight/preexisting_files_sha256.json").read_text())
    changed = [k for k, h in snap.items() if not (REPO / k).is_file() or sha(REPO / k) != h]
    add("earlier artifacts", f"all {len(snap)} files recorded before the extension work are unchanged", not changed, changed[:10])


def main() -> int:
    o = Originals()
    check_claims(o)
    check_constants(o)
    check_statements(o)
    check_files()
    n_fail = sum(not r[2] for r in rows)
    out = ["# Phase 3 extension – report verification: " + ("PASS" if not n_fail else "FAIL"), "",
           f"{len(rows) - n_fail}/{len(rows)} checks PASS (`scripts/verify_phase3_ext_report.py`).", "",
           "| File | SHA-256 |", "|---|---|"]
    out += [f"| `{p.relative_to(REPO)}` | `{hashlib.sha256(p.read_bytes()).hexdigest()}` |" for p in (DOCX, PDF, MDF)]
    out += ["", "| Status | Group | Check | Detail |", "|---|---|---|---|"]
    out += [f"| {'PASS' if ok else 'FAIL'} | {g} | {w} | {d.replace('|', '/')[:200] if not ok or g == 'statements' else ''} |" for g, w, ok, d in rows]
    out += ["", "## Not covered", "",
            "- Literal constants are checked by phrase and against configurations, not re-derived from external sources.",
            "- Qualitative statements are checked where they can be computed; explanations marked as possible are not testable here.",
            "- The DOCX was not opened in Microsoft Word; layout was inspected in the PDF rendering."]
    (PA / "report_verification_phase3_extended.md").write_text("\n".join(out) + "\n")
    print(f"{len(rows) - n_fail}/{len(rows)} checks PASS")
    for g, w, ok, d in rows:
        if not ok:
            print("FAIL", g, "|", w, "|", d[:2500])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
