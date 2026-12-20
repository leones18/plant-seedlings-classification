"""Evaluation of a finished run on a subset of the validation set (e.g. the pre-registered strict subset)
and a metric re-computation that is independent of scikit-learn.

Everything works on `val_predictions.csv` (filepath, true, pred, prob_max) written by `fit()`, so no model
and no GPU are needed and nothing is trained again.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import compute_metrics

STRICT_METRICS = "strict_metrics.json"


def load_subset(path: str | Path) -> set[str]:
    """Image paths of a subset CSV. With a boolean `strict` column only the rows flagged True are used
    (configs/val_strict_subset.csv lists every val image with its `strict` flag)."""
    df = pd.read_csv(path)
    if "strict" in df.columns:
        df = df[df["strict"].astype(str).str.lower() == "true"]
    return set(df["filepath"])


def class_names_of(run_dir: str | Path) -> list[str]:
    manifest = json.loads((Path(run_dir) / "split_manifest.json").read_text())
    return [c for c, _ in sorted(manifest["class_to_idx"].items(), key=lambda kv: kv[1])]


def evaluate_subset(pred: pd.DataFrame, subset: set[str], class_names: list[str]) -> dict:
    """Accuracy, macro-F1 (over all classes) and per-class recall on the rows of `pred` inside `subset`."""
    missing = subset - set(pred["filepath"])
    if missing:
        raise ValueError(f"{len(missing)} subset images are not in the predictions, e.g. {sorted(missing)[:3]}")
    sub = pred[pred["filepath"].isin(subset)]
    idx = {c: i for i, c in enumerate(class_names)}
    y_true, y_pred = sub["true"].map(idx).to_numpy(), sub["pred"].map(idx).to_numpy()
    m = compute_metrics(y_true, y_pred, len(class_names))
    recall = {c: (float((y_pred[y_true == i] == i).mean()) if (y_true == i).any() else None)
              for c, i in idx.items()}
    return {"n": int(len(sub)), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "recall_per_class": recall,
            "n_per_class": {c: int((y_true == i).sum()) for c, i in idx.items()}}


def evaluate_run(run_dir: str | Path, subset_csv: str | Path, write: bool = True) -> dict:
    """Full-val and subset metrics of one run; writes `strict_metrics.json` next to the other artifacts."""
    run_dir = Path(run_dir)
    pred = pd.read_csv(run_dir / "val_predictions.csv")
    names = class_names_of(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    res = {"subset_file": str(subset_csv), "split_fingerprint": metrics["split_fingerprint"],
           "full": evaluate_subset(pred, set(pred["filepath"]), names),
           "strict": evaluate_subset(pred, load_subset(subset_csv), names)}
    res["gap_accuracy"] = res["full"]["accuracy"] - res["strict"]["accuracy"]
    res["gap_macro_f1"] = res["full"]["macro_f1"] - res["strict"]["macro_f1"]
    if write:
        (run_dir / STRICT_METRICS).write_text(json.dumps(res, indent=2))
    return res


def manual_metrics(y_true, y_pred, num_classes: int) -> dict:
    """Accuracy and macro-F1 from a hand-built confusion matrix (no scikit-learn): cross-check of compute_metrics."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(num_classes), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(num_classes), where=cm.sum(axis=1) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(num_classes), where=denom > 0)
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()), "confusion": cm}
