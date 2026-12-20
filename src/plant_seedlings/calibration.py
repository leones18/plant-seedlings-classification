"""Calibration metrics of Phase 4b (label smoothing). Secondary analysis; they never enter the selection rule.

Everything is computed from the unmodified float32 validation logits of the best checkpoint (converted to float64) and the
ORIGINAL hard validation labels; no temperature, no smoothing, no recalibration. Definitions fixed before any Phase-4b run:

* probabilities  p = softmax(logits), the top-label confidence is max_k p_k, the prediction argmax_k p_k;
* ECE            Guo et al. (2017): 15 equal-width bins of the top-label confidence on (0, 1] (a confidence of exactly 0
                 cannot occur; bin b covers (b/15, (b+1)/15]), ECE = sum_b |B_b|/n * |accuracy(B_b) - mean confidence(B_b)|;
* NLL            mean over images of -log p[true class] (float64, from log-softmax), natural logarithm;
* Brier          multiclass Brier score: mean over images of sum_k (p_k - 1[k = true])^2, range [0, 2];
* confidence     mean top-label confidence of the correctly and of the wrongly classified images (NaN if a group is empty).
"""
from __future__ import annotations

import numpy as np

N_BINS = 15
FIELDS = ["ece", "nll", "brier", "accuracy", "mean_confidence", "confidence_correct", "confidence_wrong", "n", "n_wrong"]


def softmax64(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax64(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def _check(logits, labels) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = np.asarray(logits), np.asarray(labels)
    if logits.ndim != 2 or labels.shape != (logits.shape[0],) or logits.shape[0] == 0:
        raise ValueError(f"logits must be [n, K] and labels [n]; got {logits.shape} and {labels.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("logits contain non-finite values")
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("labels must be integers in [0, K)")
    return logits, labels


def reliability_bins(logits, labels, n_bins: int = N_BINS) -> list[dict]:
    """Per bin: count, mean confidence, accuracy (NaN for an empty bin) of the top-label confidence."""
    logits, labels = _check(logits, labels)
    p = softmax64(logits)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    # bin b covers (b/n, (b+1)/n]; ceil(conf * n) - 1 keeps a confidence of exactly 1.0 in the last bin
    index = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = index == b
        out.append({"bin": b, "lower": b / n_bins, "upper": (b + 1) / n_bins, "count": int(m.sum()),
                    "mean_confidence": float(conf[m].mean()) if m.any() else float("nan"),
                    "accuracy": float(correct[m].mean()) if m.any() else float("nan")})
    return out


def expected_calibration_error(logits, labels, n_bins: int = N_BINS) -> float:
    bins = reliability_bins(logits, labels, n_bins)
    n = sum(b["count"] for b in bins)
    return float(sum(b["count"] / n * abs(b["accuracy"] - b["mean_confidence"]) for b in bins if b["count"]))


def negative_log_likelihood(logits, labels) -> float:
    logits, labels = _check(logits, labels)
    return float(-log_softmax64(logits)[np.arange(len(labels)), labels].mean())


def brier_score(logits, labels) -> float:
    logits, labels = _check(logits, labels)
    p = softmax64(logits)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def calibration_metrics(logits, labels) -> dict:
    logits, labels = _check(logits, labels)
    p = softmax64(logits)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    ok = pred == labels
    return {"ece": expected_calibration_error(logits, labels), "nll": negative_log_likelihood(logits, labels),
            "brier": brier_score(logits, labels), "accuracy": float(ok.mean()), "mean_confidence": float(conf.mean()),
            "confidence_correct": float(conf[ok].mean()) if ok.any() else float("nan"),
            "confidence_wrong": float(conf[~ok].mean()) if (~ok).any() else float("nan"),
            "n": int(len(labels)), "n_wrong": int((~ok).sum())}
