"""Verify every number of the Phase-3 report (DOCX and PDF) against the ORIGINAL Kaggle files, and validate both files.

    .venv/bin/python -I scripts/verify_phase3_report.py

1. Data values: each value inserted by scripts/build_phase3_report.cjs is recomputed here from the files the Kaggle
   notebooks wrote (comparison/*.csv, per-run predictions/metrics/histories, logs) and from the split files - not from
   the derived tables in paper_assets - formatted independently and compared with the document text.
2. Literal numbers: after removing the data values, every remaining digit must belong to an explicitly listed phrase
   (identifiers, headings, equations, design constants); the constants are checked against configs and run files.
3. Statements: qualitative claims ("only", "all", "lower", "most frequent" ...) are tested against the same originals.
4. Files: DOCX package integrity and XML well-formedness, embedded figures identical to paper_assets/figures,
   independent reading with macOS textutil, PDF text (macOS PDFKit) contains every text run that carries a number.
Writes paper_assets/report_verification_phase3.md. Read-only apart from that report.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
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

REPO = Path(__file__).resolve().parents[1]
BK = REPO / "results" / "kaggle_backup"
PA = REPO / "paper_assets"
DOCX = REPO / "docs" / "Phase_3_Experimental_Results.docx"
PDF = REPO / "docs" / "Phase_3_Experimental_Results.pdf"
P1 = BK / "phase1_final_notebookaaee266647_v2/kaggle_output"
P2B = BK / "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
FULL = {"efficientnet_b0": ("phase3_efficientnet_b0_notebookd88e9f6b27_v1", "notebookd88e9f6b27", "B0", ["B1", "B2"], "0.001"),
        "convnext_tiny": ("phase3_convnext_tiny_notebook65ee84282e_v1", "notebook65ee84282e", "C0", ["B3", "B4"], "0.0001")}
ARMS, NEW, SEEDS = ["B0", "B1", "B2", "C0", "B3", "B4"], ["B1", "B2", "B3", "B4"], [0, 1, 2]
BG, LSB = "Black-grass", "Loose Silky-bent"
model_of = lambda a: "efficientnet_b0" if a in ("B0", "B1", "B2") else "convnext_tiny"  # noqa: E731
base_of = lambda a: FULL[model_of(a)][2]  # noqa: E731
rows: list[tuple[str, str, bool, str]] = []


def add(group: str, what: str, ok, detail="") -> None:
    rows.append((group, what, bool(ok), str(detail)))


def run_dir(arm: str, seed) -> Path:
    m = model_of(arm)
    folder, _, base, _, lr = FULL[m]
    tail = f"{m}/lr{lr}_seed{seed}"
    return P2B / tail if arm == base else BK / folder / "kaggle_output/outputs_p3/runs" / arm / tail


class Originals:
    def __init__(self):
        self.train = pd.read_csv(P1 / "splits/v2_grouped/train.csv")
        self.val = pd.read_csv(P1 / "splits/v2_grouped/val.csv")
        self.counts = self.train.label.value_counts().sort_index()
        self.vcounts = self.val.label.value_counts()
        self.classes = list(self.counts.index)
        comp = lambda m: BK / FULL[m][0] / "kaggle_output/outputs_p3/comparison"  # noqa: E731
        self.summary = pd.concat([pd.read_csv(comp(m) / "summary_by_arm.csv") for m in FULL]).set_index("arm")
        self.deltas = pd.concat([pd.read_csv(comp(m) / f"paired_deltas_vs_{FULL[m][2].lower()}.csv") for m in FULL]).set_index(["arm", "seed"])
        self.runs = pd.concat([pd.read_csv(comp(m) / "runs.csv") for m in FULL]).set_index(["arm", "seed"])
        self.perclass = pd.concat([pd.read_csv(comp(m) / "per_class.csv") for m in FULL]).set_index(["arm", "class"])
        self.cm = {a: pd.read_csv(comp(model_of(a)) / f"confusion_{a}_sum_over_seeds.csv", index_col=0) for a in ARMS}
        self.metrics = {(a, s): json.loads((run_dir(a, s) / "metrics.json").read_text()) for a in ARMS for s in SEEDS}
        self.pred = {(a, s): pd.read_csv(run_dir(a, s) / "val_predictions.csv").set_index("filepath") for a in ARMS for s in SEEDS}
        self.order = self.pred[("B0", 0)].index
        self.wrong = pd.DataFrame({a: sum((self.pred[(a, s)].loc[self.order, "pred"] != self.pred[(a, s)].loc[self.order, "true"]).astype(int)
                                          for s in SEEDS) for a in ARMS})
        self.wrong["all"] = self.wrong[ARMS].sum(axis=1)
        sd = pd.read_csv(REPO / "configs/val_strict_subset.csv")
        self.strict = set(sd.loc[sd["strict"].astype(str).str.lower() == "true", "filepath"])
        self.strict_table = sd
        self.balancing = {a: json.loads((run_dir(a, 0) / "balancing.json").read_text()) for a in NEW}
        self.draws = {a: pd.concat([pd.read_csv(run_dir(a, s) / "train_class_counts.csv") for s in SEEDS]) for a in NEW}
        self.manifest = json.loads((BK / "MANIFEST_PHASE3.json").read_text())
        self.cross = json.loads((PA / "crosscheck_phase3.json").read_text())

    def delta(self, arm, metric) -> np.ndarray:
        return np.array([self.deltas.loc[(arm, s), metric] for s in SEEDS], dtype=float)

    def changes(self, arm, seed) -> dict:
        a, b = self.pred[(arm, seed)].loc[self.order], self.pred[(base_of(arm), seed)].loc[self.order]
        ca, cb = (a.true == a.pred).to_numpy(), (b.true == b.pred).to_numpy()
        pair = a.true.isin([BG, LSB]).to_numpy()
        return {"correct_baseline": cb.sum(), "correct_arm": ca.sum(), "fixed": (ca & ~cb).sum(), "broken": (cb & ~ca).sum(),
                "net": int(ca.sum()) - int(cb.sum()), "prediction_changed": (a.pred != b.pred).sum(),
                "fixed_bg_or_lsb": (ca & ~cb & pair).sum(), "broken_bg_or_lsb": (cb & ~ca & pair).sum()}

    def offdiag(self, arm) -> list[tuple[int, str, str]]:
        c = self.cm[arm]
        return [(int(c.loc[t, p]), t, p) for t in c.index for p in c.columns if t != p and c.loc[t, p]]

    def value(self, key: str):
        p = key.split("|")
        k = p[0]
        n = len(self.train)
        if k == "sum":
            return self.summary.loc[p[1], f"{p[2]}_{'std' if p[3] == 'sd' else 'mean'}"]
        if k == "delta":
            d = self.delta(p[1], p[2])
            if p[3] == "mean":
                return math.fsum(d) / 3
            if p[3] == "seeds_up":
                return int((d > 1e-12).sum())
            return d[int(p[3][-1])]
        if k == "run":
            return self.runs.loc[(p[1], int(p[2])), p[3]]
        if k == "pc":
            return self.perclass.loc[(p[1], p[2]), f"{p[3]}_{'std' if p[4] == 'sd' else 'mean'}"]
        if k == "pcdelta":
            return self.value(f"pc|{p[1]}|{p[2]}|{p[3]}|mean") - self.value(f"pc|{base_of(p[1])}|{p[2]}|{p[3]}|mean")
        if k == "cls":
            c, col = p[1], p[2]
            nc = int(self.counts[c])
            if col == "train_images":
                return nc
            if col == "val_images":
                return int(self.vcounts[c])
            if col == "class_weight":
                return self.balancing["B1"]["class_weights"][c]
            if col == "expected_unique_fraction":
                return self.balancing["B2"]["expected_unique_fraction"][c]
            if col.startswith("mean_draws_per_epoch_"):
                return self.draws[col[-2:]][c].mean()
            arm, q, _ = col.split("_")
            return self.value(f"pc|{arm}|{c}|{q}|mean")
        if k == "split":
            return {"train": n, "val": len(self.val), "ratio": self.counts.max() / self.counts.min(), "mean": n / len(self.classes),
                    "minority": int((self.counts < n / len(self.classes)).sum()), "classes": len(self.classes), "max": self.counts.max(),
                    "min": self.counts.min()}[p[1]]
        if k == "strictn":
            return len(self.strict)
        if k == "cm":
            return int(self.cm[p[1]].loc[p[2], p[3]])
        if k == "errtotal":
            return sum(c for c, _, _ in self.offdiag(p[1]))
        if k == "pairerr":
            return int(self.cm[p[1]].loc[BG, LSB] + self.cm[p[1]].loc[LSB, BG])
        if k == "pairshare":
            return self.value(f"pairerr|{p[1]}") / self.value(f"errtotal|{p[1]}")
        if k == "maxother":
            return max(c for a in ARMS for c, t, q in self.offdiag(a) if {t, q} != {BG, LSB})
        if k == "onepoint":
            return 1 / (len(self.val) if p[1] == "val" else self.vcounts[BG])
        if k == "nruns":
            return len(self.metrics) if p[1] == "all" else sum(model_of(a) == p[1] for a, _ in self.metrics if a in NEW)
        if k == "chg":
            return self.changes(p[1], int(p[2]))[p[3]]
        if k == "chgsum":
            return sum(self.changes(p[1], s)[p[2]] for s in SEEDS)
        if k in ("chgmin", "chgmax"):
            v = [self.changes(a, s)[p[1]] for a in NEW for s in SEEDS]
            return min(v) if k == "chgmin" else max(v)
        if k == "img":
            w = self.wrong[self.wrong["all"] > 0]
            if p[1] == "k":
                return w.loc[p[2], "all" if p[3] == "wrong_of_18_runs" else p[3].removeprefix("wrong_")]
            if p[1] == "images":
                return len(w)
            if p[1] == "errors":
                return w["all"].sum()
            true = self.pred[("B0", 0)].loc[w.index, "true"]
            if p[1] == "pair_images":
                return true.isin([BG, LSB]).sum()
            if p[1] == "pair_errors":
                return w.loc[true.isin([BG, LSB]), "all"].sum()
            top = w[w["all"] >= int(p[2])]
            return {"atleast_images": len(top), "atleast_errors": top["all"].sum(),
                    "atleast_strict": sum(f in self.strict for f in top.index)}[p[1]]
        if k == "loss":
            return math.fsum(self.metrics[(p[1], s)]["val_loss"] for s in SEEDS) / 3
        if k == "epochsec":
            return math.fsum(self.metrics[(p[1], s)]["mean_epoch_seconds"] for s in SEEDS) / 3
        if k == "params":
            return self.metrics[(FULL[p[1]][2], 0)]["num_parameters"]
        if k == "log":
            folder, slug = FULL[p[1]][0], FULL[p[1]][1]
            text = "".join(r["data"] for r in json.loads((BK / folder / "kaggle_output" / f"{slug}.log").read_text()))
            return float(re.search(r"total ([\d.]+) min", text)[1])
        if k == "reload":
            f = next((BK / "phase3_smoke_notebookfb0a8015fb_v6_passed").rglob(f"reload_check/{p[1]}/logits_and_probabilities.npz"))
            z = np.load(f, allow_pickle=False)
            return float(np.abs(z["logits_original"].astype(np.float64) - z["logits_reloaded"]).max())
        if k == "v2loss":
            j = json.loads(next((BK / "phase3_smoke_notebookfb0a8015fb_v2_failed").rglob("outputs_p3/preflight.json")).read_text())
            nums = re.findall(r"\d+\.\d+", next(c["detail"] for c in j["checks"] if c["status"] == "FAIL"))
            return float(nums[0 if p[1] == "amp" else 1])
        if k == "cross":
            checks = self.cross["checks"]
            if p[1] in ("passed", "total"):
                return len(checks) if p[1] == "total" else sum(c["status"] == "PASS" for c in checks)
            g = [c for c in checks if c["group"] == p[2]]
            return len(g) if p[1] == "gtotal" else sum(c["status"] == "PASS" for c in g)
        if k == "man":
            dirs = sorted(BK.glob("phase3_*"))
            files = [f for d in dirs for f in d.rglob("*") if f.is_file()]
            m = self.manifest
            if p[1] == "files":
                return len(files)
            if p[1] == "bytes":
                return sum(f.stat().st_size for f in files)
            if p[1] == "readable":
                return sum(f["check"].startswith(("ok", "not opened")) for f in m["files"])
            if p[1] == "failures":
                return len(m["failures"])
            if p[1] == "newckpt":
                return len([f for d in dirs[:] for f in d.rglob("best.pt") if "runs" in f.parts and d.name.startswith(("phase3_efficientnet", "phase3_convnext"))])
            if p[1] == "ckpt":
                return len([f for f in files if f.name == "best.pt"])
            if p[1] == "old":
                return len(pd.read_csv(BK / "MANIFEST.csv"))
            if p[1] == "hashes":
                got = {hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.name == "best.pt" and "v6_passed" in str(f)}
                want = [json.loads(f.read_text())["checkpoint_sha256"] for f in files if f.name == "original.json"]
                return sum(w in got for w in want)
            if p[1] in ("copies", "copyckpt"):
                same = []
                for f in files:
                    d = next((x for x in ("baseline_runs", "b0_runs") if x in f.parts), None)
                    if d:
                        orig = P2B / Path(*f.parts[f.parts.index(d) + 1:])
                        if orig.is_file() and orig.read_bytes() == f.read_bytes():
                            same.append(f)
                return len(same) if p[1] == "copies" else sum(f.name == "best.pt" for f in same)
            d = BK / p[2]
            inside = [f for f in d.rglob("*") if f.is_file()]
            if p[1] == "nbfiles":
                return len(inside)
            if p[1] == "nbbytes":
                return sum(f.stat().st_size for f in inside)
            if p[1] == "nbpt":
                return sum(f.suffix == ".pt" for f in inside)
            if p[1] == "nbout":
                return len(json.loads((d / "remote_file_list.json").read_text()))
            if p[1] == "nbzip":
                z = next((d / "kaggle_output").glob("*.zip"))
                with zipfile.ZipFile(z) as zf:
                    names = [x for x in zf.namelist() if not x.endswith("/")]
                    assert all(zf.read(x) == (d / "kaggle_output/outputs_p3" / x).read_bytes() for x in names)
                return len(names)
        raise KeyError(key)


def fixed(v: float, nd: int) -> str:
    """Same rounding as JavaScript toFixed (exact binary value, halves away from zero)."""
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
           "f6": lambda v: fixed(v, 6), "s2raw": lambda v: signed(v, 2), "mb": lambda v: fixed(v / 1e6, 1), "gb": lambda v: fixed(v / 1e9, 2),
           "min": lambda v: fixed(v / 60, 1)}

# ---------------------------------------------------------------------------------------------- literal numbers
# every phrase that may contain a digit without being a data value, with the reason
ALLOWED = [
    ("identifier: file or folder path", r"(?:results|paper_assets|configs|docs|scripts|splits)/[\w./*…-]*"),
    ("identifier: file name", r"[\w…*-]+\.(?:csv|json|md|png|svg|pdf|py|cjs|yaml|ipynb|pt|sh|zip)\b"),
    ("identifier: Kaggle notebook / backup folder", r"(?:phase\w*)?(?:notebook|…)[0-9a-f]{10}(?:_v\d(?:_[a-z]+)?)?"),
    ("identifier: asset prefix", r"_?(?:table|fig)\d+_p3_\*|phase3_\*/"),
    ("identifier: split fingerprint", r"d98495d8…fbc5fd1"),
    ("identifier: cross-reference", r"\b(?:Section|Table|Figure|Equation|equation|section)s? \d+(?:\.\d+)?"),
    ("identifier: arm, smoke version, split, phase", r"\b(?:[BC][0-4](?:[–-]B[0-4])?|V[1-6]|v2d|Phase [1-4](?: and [1-4])?|Version [2-6])\b"),
    ("identifier: model, metric, hardware, hash names", r"EfficientNet-B0|efficientnet_b0\.ra_in1k|convnext_tiny\.fb_in1k|ImageNet-1k|ResNet18|DINOv2|ViT-S/14|[Mm]acro-F1|\bF1\b|SHA-256|float(?:16|32)|\bT4(?: x2)?"),
    ("seeds of the design", r"[Ss]eeds? 0–2|0, 1, 2|^[012]$|Seed [012]\b|\(seed 2,|seeds 0, 1"),
    ("number of seeds / criterion counts", r"(?<=\d)/3\b|/3\b|\bof 3 seeds|higher in at least 2 of 3 seeds|of 3\b|\(maximum 3\)"),
    ("statistics notation", r"±1 SD|n − 1"),
    ("equation notation", r"(?:= )?1 − \(1 − |\(1 / (?:C|N|n|\|B\|)\)?|1 / \(C · n|1 / C\b|= 1\b|1 / n|1 / C"),
    ("equation label", r"^\s*\(\d\)$"),
    ("heading number", r"^\d{1,2}(?:\.\d)?  "),
    ("date", r"29 November 2026"),
    ("constant: image size", r"224 × 224|224 px"),
    ("constant: augmentation", r"scale 0\.6–1\.0|±180°|colour jitter 0\.1"),
    ("constant: optimisation", r"weight decay 1e-4|batch size 32|\b4 data-loader workers|\b1e-[34]\b|dropout 0\.0|30 epochs|max\. 30 epochs|patience 7"),
    ("constant: software versions", r"Python [\d.]+|PyTorch [\w.+]+|torchvision [\w.+]+|timm [\d.]+|NumPy [\d.]+|scikit-learn [\d.]+|CUDA [\d.]+"),
    ("constant: strict-subset threshold", r"cosine ≥ 0\.95"),
    ("constant: selection criteria", r"\+0\.25(?: percentage)? points|0\.25 points|0\.5 percentage points"),
    ("constant: check tolerances", r"tolerance (?:of )?(?:1e-4|1e-5|0\.002)"),
    ("choice: persistence threshold", r"at least 15 runs"),
    ("proposal: resolution range", r"320–384 px"),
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


def check_claims(o: Originals) -> None:
    data = json.loads((PA / "phase3_report_claims.json").read_text())
    claims = {c["id"]: c for c in data["claims"]}
    bad = []
    for c in claims.values():
        try:
            want = FORMATS[c["fmt"]](o.value(c["key"]))
        except Exception as e:  # noqa: BLE001
            want = f"error {type(e).__name__}: {e}"
        if want != c["text"]:
            bad.append((c["key"], c["text"], want))
    add("data values", f"{len(claims)} data values recomputed from the original files equal the text inserted into the report", not bad, bad[:8])
    ledger = [r for r in data["runs"] if r["text"]]
    actual = docx_runs()
    mism = next((i for i, (a, b) in enumerate(zip(actual, [r["text"] for r in ledger])) if a != b), None)
    add("data values", f"the {len(actual)} text runs of the DOCX are exactly the recorded runs, in order",
        len(actual) == len(ledger) and mism is None, f"{len(actual)} vs {len(ledger)}; first difference at {mism}")
    placed = [(r, c) for r in ledger for c in r["claims"]]
    wrong = [c for r, c in placed if r["text"][c["start"]:c["end"]] != claims[c["id"]]["text"]]
    add("data values", f"all {len(placed)} placed values stand at their recorded positions; each verified value appears in the document",
        not wrong and {c["id"] for _, c in placed} == set(claims), wrong[:5])
    left, used = [], set()
    for r in ledger:
        t = r["text"]
        for c in sorted(r["claims"], key=lambda c: -c["start"]):
            t = t[:c["start"]] + "⁣" + t[c["end"]:]
        for why, pat in ALLOWED:
            t, n = re.subn(pat, " ", t)
            if n:
                used.add(why)
        if re.search(r"\d", t):
            left.append((r["text"][:90], re.findall(r"\d[\d.,]*", t)))
    add("literal numbers", "no digit outside data values and listed identifiers / constants", not left, left[:12])


def check_constants(o: Originals) -> None:
    g = "constants"
    cfgs = {(a, s): yaml.safe_load((run_dir(a, s) / "config.yaml").read_text()) for a in ARMS for s in SEEDS}
    ok = all(c["data"]["image_size"] == 224 and c["data"]["num_workers"] == 4 and c["augmentation"]["rrc_scale"] == [0.6, 1.0]
             and c["augmentation"]["rotation_degrees"] == 180 and c["augmentation"]["color_jitter"] == 0.1 and c["augmentation"]["hflip"]
             and c["augmentation"]["vflip"] and c["train"]["batch_size"] == 32 and float(c["train"]["weight_decay"]) == 1e-4
             and c["train"]["epochs"] == 30 and c["train"]["optimizer"] == "adamw" and c["train"]["scheduler"] == "cosine" and c["train"]["amp"]
             and c["early_stopping"]["patience"] == 7 and c["model"]["dropout"] == 0.0
             and math.isclose(c["train"]["lr"], 1e-3 if model_of(a) == "efficientnet_b0" else 1e-4)
             and c["model"]["timm_name"] in ("efficientnet_b0.ra_in1k", "convnext_tiny.fb_in1k") for (a, s), c in cfgs.items())
    add(g, "image size, augmentation, optimiser, schedule, patience, learning rates, weights = all 18 run configs", ok)
    env = [json.loads((run_dir(a, s) / "environment.json").read_text()) for a in ARMS for s in SEEDS]
    want = {"python": "3.13.16", "torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "timm": "1.0.30", "numpy": "2.1.3", "sklearn": "1.6.1", "cuda_version": "13.0"}
    text = " ".join(docx_runs())
    add(g, "software versions in the text = environment.json of all 18 runs", all(e[k] == v for e in env for k, v in want.items())
        and all(v in text for v in want.values()))
    c = yaml.safe_load((REPO / "configs/phase3/selection_criteria.yaml").read_text())
    add(g, "criteria +0.25 points, 2 of 3 seeds, 0.5 points, strict >= 0 = selection_criteria.yaml",
        (c["min_mean_gain"], c["min_positive_seeds"], c["max_accuracy_drop"], c["min_strict_gain"], c["seeds"]) == (0.0025, 2, 0.005, 0.0, SEEDS))
    src = (REPO / "scripts/phase3_preflight.py").read_text()
    add(g, "tolerances 1e-5 and 0.002 = scripts/phase3_preflight.py", "FLOAT32_TOL = 1e-5" in src and "AMP_TOL = 2e-3" in src)
    s = o.strict_table
    add(g, "strict subset = validation images with nearest-training cosine < 0.95",
        ((s.nn_train_cos < 0.95) == (s["strict"].astype(str).str.lower() == "true")).all())


def check_statements(o: Originals) -> None:
    g = "statements"
    text = " ".join(docx_runs())
    text = re.sub(r"\s+", " ", text)
    S = o.summary
    d = lambda a, m: math.fsum(o.delta(a, m)) / 3  # noqa: E731
    scores = ["val_macro_f1", "val_accuracy", "val_balanced_accuracy", "strict_macro_f1", "strict_accuracy", "strict_balanced_accuracy",
              "minority_recall", "black_grass_recall", "black_grass_precision", "black_grass_f1"]
    qualifies = {a: d(a, "val_macro_f1") >= 0.0025 and (o.delta(a, "val_macro_f1") > 1e-12).sum() >= 2 and d(a, "val_accuracy") >= -0.005
                 and d(a, "strict_macro_f1") >= -1e-12 for a in NEW}
    pcm = lambda a, c, q: o.perclass.loc[(a, c), f"{q}_mean"]  # noqa: E731
    top2 = {a: sorted(o.offdiag(a), reverse=True)[:2] for a in ARMS}
    persistent = o.wrong[o.wrong["all"] >= 15]
    cases = [
        ("None of the four balanced arms met the pre-defined criteria", not any(qualifies.values())),
        ("all four arms already fail the mean-gain criterion", all(d(a, "val_macro_f1") < 0.0025 for a in NEW)),
        ("two baselines level: none qualifies also under the three-of-three draft", not any(qualifies.values())),
        ("C0 has the highest mean macro-F1 of the six arms", S.val_macro_f1_mean.idxmax() == "C0"),
        ("Only B1 raised mean minority-class recall", [a for a in NEW if d(a, "minority_recall") > 0] == ["B1"] and (o.delta("B1", "minority_recall") > 0).all()),
        ("Both balanced arms were lower than C0 on average in all ten scores", all(d(a, m) < 0 for a in ("B3", "B4") for m in scores)),
        ("lower on average in macro-F1", all(d("B2", m) < 0 for m in ("val_macro_f1", "val_accuracy", "minority_recall"))
         and S.loc["B2", "val_macro_f1_std"] > max(S.loc["B0", "val_macro_f1_std"], S.loc["B1", "val_macro_f1_std"])),
        ("highest single-run macro-F1 of the study", o.runs.val_macro_f1.idxmax() == ("B4", 2)),
        ("its other two seeds were below C0", all(o.delta("B4", "val_macro_f1")[[0, 1]] < 0)),
        ("far more stable across seeds", S.loc["C0", "val_macro_f1_std"] < min(S.loc["B3", "val_macro_f1_std"], S.loc["B4", "val_macro_f1_std"]) / 3),
        ("larger macro-F1 spread than the weighted loss", S.loc["B2", "val_macro_f1_std"] > S.loc["B1", "val_macro_f1_std"] and S.loc["B4", "val_macro_f1_std"] > S.loc["B3", "val_macro_f1_std"]),
        ("reached its best epoch earlier on average", all(S.loc[s_, "best_epoch_mean"] < S.loc[x, "best_epoch_mean"] for s_, x in (("B2", "B0"), ("B2", "B1"), ("B4", "C0"), ("B4", "B3")))),
        ("lower total training time of B4 follows from fewer epochs", S.loc["B4", "train_seconds_mean"] < min(S.loc["C0", "train_seconds_mean"], S.loc["B3", "train_seconds_mean"])
         and S.loc["B4", "epochs_run_mean"] < min(S.loc["C0", "epochs_run_mean"], S.loc["B3", "epochs_run_mean"])
         and o.value("epochsec|B4") > o.value("epochsec|C0")),
        ("flattens at a similar level within each architecture", all(max(o.value(f"loss|{a}") for a in arms) - min(o.value(f"loss|{a}") for a in arms) < 0.015 for arms in (ARMS[:3], ARMS[3:]))),
        ("Charlock and Small-flowered Cranesbill show no change in mean recall", all(pcm(a, c, "recall") == pcm(base_of(a), c, "recall") for a in NEW for c in ("Charlock", "Small-flowered Cranesbill"))),
        ("largest change of mean recall is that of Common wheat under B2", max(((abs(pcm(a, c, "recall") - pcm(base_of(a), c, "recall")), a, c) for a in NEW for c in o.classes if c != BG))[1:] == ("B2", "Common wheat")),
        ("is the largest group of errors in every arm", all(o.value(f"pairerr|{a}") > max(c for c, t, p in o.offdiag(a) if {t, p} != {BG, LSB}) for a in ARMS)),
        ("two largest pairs are the two directions", all({(t, p) for _, t, p in top2[a]} == {(BG, LSB), (LSB, BG)} for a in ARMS)
         and [a for a in ARMS if top2[a][0][1] == LSB] == ["B1"]),
        ("B1 moved errors from one direction to the other", o.cm["B1"].loc[BG, LSB] < o.cm["B0"].loc[BG, LSB] and o.cm["B1"].loc[LSB, BG] > o.cm["B0"].loc[LSB, BG]
         and d("B1", "black_grass_recall") > 0 > d("B1", "black_grass_precision")),
        ("Black-grass F1 fell in both arms", d("B3", "black_grass_f1") < 0 and d("B4", "black_grass_f1") < 0
         and min(o.cm["B3"].loc[LSB, BG], o.cm["B4"].loc[LSB, BG]) > o.cm["C0"].loc[LSB, BG]),
        ("so none of those has a training neighbour", all(f in o.strict for f in persistent.index)),
        ("that almost every run misses, with or without balancing", (persistent["all"] >= 15).all() and (persistent[["B0", "C0"]] >= 2).all().all()),
        ("mainly through Black-grass recall", (pcm("B1", BG, "recall") - pcm("B0", BG, "recall")) / 7 > 0.5 * d("B1", "minority_recall")),
        ("On ConvNeXt-Tiny both strategies were lower on average in every reported score", all(d(a, m) < 0 for a in ("B3", "B4") for m in scores)),
        ("it is rare but not the rarest class", o.counts[BG] < len(o.train) / 12 and o.counts[BG] > o.counts.min()),
        ("class frequency alone does not predict difficulty", min(pcm(a, c, "recall") for a in ("B0", "C0") for c in ("Common wheat", "Maize")) > max(pcm("B0", BG, "recall"), pcm("C0", BG, "recall"))),
        ("recognised almost completely by the baselines", min(pcm(a, c, "recall") for a in ("B0", "C0") for c in ("Common wheat", "Maize", "Shepherds Purse")) >= 0.977),
        ("more than half of the Loose Silky-bent images are not seen", o.balancing["B2"]["expected_unique_fraction"][LSB] < 0.5),
        ("observed means per class lie close to it", all(abs(o.draws[a][c].mean() - len(o.train) / 12) < 0.03 * len(o.train) / 12 for a in ("B2", "B4") for c in o.classes)),
        ("raised minority-class recall in every seed", (o.delta("B1", "minority_recall") > 0).all()),
        ("about a seventh of the parameters", 6 < o.value("params|convnext_tiny") / o.value("params|efficientnet_b0") < 7.5),
        ("without a failed run or a missing artefact", all(json.loads((BK / FULL[m][0] / "kaggle_output/outputs_p3/run_status.json").read_text())["failed_runs"] == [] for m in FULL)),
        ("Both full notebooks embed identical code", o.cross["provenance"] and all(not o.cross["provenance"][FULL[m][0]]["differ_from_repository"] for m in FULL)),
    ]
    for fragment, ok in cases:
        present = fragment.startswith("two baselines level") or fragment in text
        add(g, f"“{fragment}”", present and bool(ok), "" if present else "phrase not found in the document")
    v2 = "".join(docx_runs())
    add(g, "no claim of statistical significance or test performance (only explicit negations)",
        all(re.search(r"(?:no|not|nor)[^.]{0,80}$", v2[max(0, m.start() - 100):m.start()], re.I) for m in re.finditer(r"statistically (?:significant|established)", v2))
        and "test accuracy" not in v2.lower())


def check_files() -> None:
    g = "files"
    with zipfile.ZipFile(DOCX) as z:
        add(g, "DOCX: zip integrity", z.testzip() is None)
        xml = [n for n in z.namelist() if n.endswith((".xml", ".rels"))]
        broken = []
        for n in xml:
            try:
                minidom.parseString(z.read(n))
            except Exception as e:  # noqa: BLE001
                broken.append((n, str(e)))
        add(g, f"DOCX: {len(xml)} XML parts well-formed, required parts present", not broken
            and {"[Content_Types].xml", "word/document.xml", "word/styles.xml"} <= set(z.namelist()), broken)
        media = {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.startswith("word/media/") and not n.endswith("/")}
        figs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((PA / "figures").glob("fig*_p3_*.png"))}
        add(g, f"DOCX: the {len(media)} embedded images are byte-identical to the {len(figs)} Phase-3 figure PNGs", media == set(figs.values()))
        tables = minidom.parseString(z.read("word/document.xml")).getElementsByTagName("w:tbl")
        add(g, "DOCX: 22 tables, every row has the column count of its header",
            len(tables) == 22 and all(len({len(r.getElementsByTagName("w:tc")) for r in t.getElementsByTagName("w:tr")}) == 1 for t in tables), len(tables))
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
    header = "Plant Seedlings Classification – Phase 3 results (validation only)"
    body = ""
    for i, page in enumerate(pages, 1):
        page = page.replace(header, "")
        page = re.sub(rf"\b{i}\s*/\s*{len(pages)}\b", "", page, count=1)
        body += page
    # NFKC resolves ligatures; line-break hyphens are dropped; PDFKit reorders underscores and asterisks, so they are ignored
    squash = lambda s: re.sub(r"[\s\u00ad\u2010\-_*]", "", unicodedata.normalize("NFKC", s))  # noqa: E731
    hay = squash(body)
    numbered = [r for r in docx_runs() if re.search(r"\d", r)]
    missing = [r for r in numbered if squash(re.sub(r"^\s*\((\d)\)$", r"(\1)", r)) not in hay]
    # sub/superscripts of the equations are typeset on their own baseline and extracted separately
    missing = [r for r in missing if len(squash(r)) > 3]
    # PDFKit can return the lines of a justified paragraph out of order: such a run passes only if every one of its
    # words and numbers occurs on one and the same page
    tokens = lambda s: re.findall(r"[^\W\d_]{3,}|\d+(?:[.,]\d+)*", unicodedata.normalize("NFKC", s))  # noqa: E731
    sheets = [squash(x) for x in pages]
    reordered = [m for m in missing if any(all(squash(t) in sheet for t in tokens(m)) for sheet in sheets)]
    missing = [m for m in missing if m not in reordered]
    add(g, f"PDF: every one of the {len(numbered)} DOCX text runs containing a number is present in the PDF text "
           f"({len(reordered)} matched word by word because the extraction reorders its lines)", not missing and len(reordered) <= 3, [m[:80] for m in missing[:10]])


def main() -> int:
    o = Originals()
    check_claims(o)
    check_constants(o)
    check_statements(o)
    check_files()
    n_ok = sum(r[2] for r in rows)
    lines = [f"# Phase 3 report verification: {'PASS' if n_ok == len(rows) else 'FAIL'}", "",
             f"{n_ok}/{len(rows)} checks PASS for `docs/Phase_3_Experimental_Results.docx` "
             f"(SHA-256 {hashlib.sha256(DOCX.read_bytes()).hexdigest()[:16]}) and `.pdf` ({hashlib.sha256(PDF.read_bytes()).hexdigest()[:16]}).",
             "", "| Status | Group | Check | Detail |", "|---|---|---|---|"]
    lines += [f"| {'PASS' if ok else 'FAIL'} | {g} | {w.replace('|', '/')} | {d.replace('|', '/')[:200] if not ok or d else ''} |" for g, w, ok, d in rows]
    lines += ["", "Phrases allowed to contain literal digits:", ""] + [f"- {why}" for why, _ in ALLOWED]
    (PA / "report_verification_phase3.md").write_text("\n".join(lines) + "\n")
    for g, w, ok, d in rows:
        if not ok:
            print("FAIL", g, "|", w, "|", d[:900])
    print(f"{n_ok}/{len(rows)} report checks PASS")
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
