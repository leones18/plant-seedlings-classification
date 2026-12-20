"""Verification of a saved checkpoint in the smoke tests: is `best.pt` exactly the model that was evaluated, and does a
fresh process reproduce that evaluation? Nothing here changes training; `capturing()` only observes `fit()`.

A run passes only if all of the following hold:

1. Integrity, bitwise and without any tolerance: every parameter and buffer in memory when `best.pt` was written equals
   the file, the model after `fit()` reloaded it, and the model loaded in a fresh process; the file is unchanged.
2. The recorded original logits explain the saved `val_predictions.csv`.
3. Both evaluations ran under identical conditions (cuDNN flags, precision, batch size, transform, order, eval mode).
4. All logits agree within LOGIT_TOL.
5. A differing prediction is a numerical near-tie: if two evaluations differ by at most eps in every logit of an image,
   its prediction can only change when the two classes are within 2*eps of each other in both of them; with eps <=
   LOGIT_TOL (check 4) that bounds the logit gap. As further safeguards the top-two probability margin must be below
   MAX_MARGIN in both evaluations and at most MAX_MISMATCHES images may differ. The safeguards alone prove nothing:
   without 1-4 a differing prediction is a failure.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .phase3 import _scores
from .training import trainer
from .training.engine import autocast_ctx

# float16 values between 8 and 16 are spaced 2^-7 = 0.0078 apart, so 0.05 is about six such steps at the largest logit
# magnitudes of these 12-class heads; a different checkpoint moves logits by far more (tests/test_reload_check.py).
LOGIT_TOL = 0.05
MAX_MARGIN = 0.01
MAX_MISMATCHES = 2
PROB_TOL = 1e-5  # saved prob_max (text) against the recorded logits


def model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A copy of all parameters and persistent buffers."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_differences(a: dict, b: dict) -> list[str]:
    """Keys whose tensors are not bit-for-bit identical (or exist only once, or differ in dtype or shape)."""
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(f"{k}: present in only one state")
            continue
        x, y = a[k].detach().cpu(), b[k].detach().cpu()
        if x.dtype != y.dtype or x.shape != y.shape:
            out.append(f"{k}: {x.dtype} {tuple(x.shape)} vs {y.dtype} {tuple(y.shape)}")
        elif x.contiguous().numpy().tobytes() != y.contiguous().numpy().tobytes():
            out.append(f"{k}: values differ")
    return out


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_conditions(model, loader, device: torch.device, amp: bool) -> dict:
    """Everything that is set (not measured) and could change the numbers of an evaluation."""
    ds = loader.dataset
    order = "\n".join(f"{p}\t{t}" for p, t in zip(ds.df["filepath"], ds.targets))
    cudnn = torch.backends.cudnn
    return {
        "torch": torch.__version__, "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn_enabled": cudnn.enabled, "cudnn_benchmark": cudnn.benchmark, "cudnn_deterministic": cudnn.deterministic,
        "cudnn_allow_tf32": cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "amp": bool(amp and device.type == "cuda"),
        "autocast_dtype": "float16" if amp and device.type == "cuda" else "float32",
        "batch_size": loader.batch_size, "num_workers": loader.num_workers, "drop_last": loader.drop_last,
        "sampler": type(loader.sampler).__name__, "transform": repr(ds.transform), "n_images": len(ds),
        "order_and_labels_sha256": hashlib.sha256(order.encode()).hexdigest(), "model_training_mode": model.training,
    }


def evaluate_logits(predict, model, loader, device, amp) -> tuple[tuple, np.ndarray]:
    """Call `predict` (the evaluation function of training) and record the model's raw outputs with a forward hook,
    which only reads them. Returns (predict's result, logits as float32)."""
    seen: list[torch.Tensor] = []
    hook = model.register_forward_hook(lambda _m, _i, out: seen.append(out.detach().float().cpu()))
    try:
        result = predict(model, loader, device, None, amp)
    finally:
        hook.remove()
    return result, torch.cat(seen).numpy()


@contextlib.contextmanager
def capturing():
    """Observe one `fit()` call: the state written to best.pt, the state after fit() reloaded it, and the logits and
    conditions of the final evaluation. The training functions are called unchanged and restored afterwards."""
    record: dict = {}
    save, load, predict = trainer.save_checkpoint, trainer.load_checkpoint, trainer.predict

    def saving(path, model, *args, **kwargs):
        save(path, model, *args, **kwargs)
        if Path(path).name == "best.pt":
            record["at_save"] = model_state(model)
            record["sha256"] = file_sha256(path)

    def loading(path, model, *args, **kwargs):
        state = load(path, model, *args, **kwargs)
        record["after_reload"] = model_state(model)
        return state

    def predicting(model, loader, device, criterion=None, amp=False):
        if "after_reload" not in record:  # validation passes during training
            return predict(model, loader, device, criterion, amp)
        result, logits = evaluate_logits(lambda *_: predict(model, loader, device, criterion, amp), model, loader, device, amp)
        record.update(logits=logits, conditions=eval_conditions(model, loader, device, amp),
                      filepaths=loader.dataset.df["filepath"].tolist(), labels=list(loader.dataset.targets))
        return result

    trainer.save_checkpoint, trainer.load_checkpoint, trainer.predict = saving, loading, predicting
    try:
        yield record
    finally:
        trainer.save_checkpoint, trainer.load_checkpoint, trainer.predict = save, load, predict


def write_capture(record: dict, out: str | Path) -> None:
    missing = {"at_save", "after_reload", "logits", "conditions"} - set(record)
    if missing:
        raise RuntimeError(f"capture incomplete, missing {sorted(missing)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(record["at_save"], out / "state_at_save.pt")
    np.savez_compressed(out / "original.npz", logits=record["logits"], labels=np.asarray(record["labels"]),
                        filepaths=np.asarray(record["filepaths"], dtype=str))
    (out / "original.json").write_text(json.dumps({
        "checkpoint_sha256": record["sha256"], "conditions": record["conditions"],
        "differences_after_reload_in_fit": state_differences(record["at_save"], record["after_reload"])}, indent=2))


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _margins(p: np.ndarray) -> np.ndarray:
    top = np.sort(p, axis=1)
    return top[:, -1] - top[:, -2]


def _check(name: str, ok, detail="") -> dict:
    return {"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)}


def compare_evaluations(original: np.ndarray, reloaded: np.ndarray, labels, filepaths, class_names: list[str],
                        strict_files: set[str], tol: float = LOGIT_TOL, max_margin: float = MAX_MARGIN,
                        max_mismatches: int = MAX_MISMATCHES) -> dict:
    """Compare two evaluations of the same images (logits, N x C): differences, every differing prediction, the effect
    on the validation metrics, and the checks 4 and 5 of the module description."""
    z0, z1 = np.asarray(original, dtype=np.float64), np.asarray(reloaded, dtype=np.float64)
    if z0.shape != z1.shape or len(z0) != len(labels) or len(labels) != len(filepaths):
        raise ValueError(f"evaluations do not cover the same images: {z0.shape} vs {z1.shape}, {len(labels)} labels")
    labels = np.asarray(labels)
    p0, p1 = softmax(z0), softmax(z1)
    pred0, pred1 = z0.argmax(1), z1.argmax(1)
    diff = np.abs(z0 - z1)
    finite = bool(np.isfinite(z0).all() and np.isfinite(z1).all())
    max_diff = float(diff.max()) if finite else float("nan")
    m0, m1 = _margins(p0), _margins(p1)
    mismatches = []
    for i in np.flatnonzero(pred0 != pred1):
        a, b = pred0[i], pred1[i]
        row = {"filepath": str(filepaths[i]), "true": class_names[labels[i]], "pred_original": class_names[a],
               "pred_reloaded": class_names[b], "margin_original": float(m0[i]), "margin_reloaded": float(m1[i]),
               "prob_original_class": [float(p0[i, a]), float(p1[i, a])],
               "prob_reloaded_class": [float(p0[i, b]), float(p1[i, b])],
               "logit_gap_original": float(z0[i, a] - z0[i, b]), "logit_gap_reloaded": float(z1[i, b] - z1[i, a]),
               "max_logit_difference": float(diff[i].max())}
        row["near_tie"] = bool(finite and row["max_logit_difference"] <= tol
                               and max(row["logit_gap_original"], row["logit_gap_reloaded"]) <= 2 * tol
                               and max(row["margin_original"], row["margin_reloaded"]) < max_margin)
        mismatches.append(row)
    strict = np.isin(np.asarray(filepaths, dtype=str), list(strict_files))
    metrics = {}
    for key, pred in (("original", pred0), ("reloaded", pred1)):
        full, st = _scores(labels, pred, len(class_names)), _scores(labels[strict], pred[strict], len(class_names))
        metrics[key] = {"accuracy": full["accuracy"], "macro_f1": full["macro_f1"],
                        "balanced_accuracy": full["balanced_accuracy"], "strict_accuracy": st["accuracy"],
                        "strict_macro_f1": st["macro_f1"]}
    metrics["reloaded_minus_original"] = {k: metrics["reloaded"][k] - v for k, v in metrics["original"].items()}
    n = len(mismatches)
    checks = [
        _check(f"all logits agree within {tol:g}", finite and max_diff <= tol,
               f"largest difference {max_diff:.6f}, mean {float(diff.mean()):.2e}"),
        _check(f"every differing prediction is a near-tie (logit gap <= {2 * tol:g} and margin < {max_margin:g} in both)",
               all(r["near_tie"] for r in mismatches), f"{sum(not r['near_tie'] for r in mismatches)} of {n} are not"),
        _check(f"safeguard: at most {max_mismatches} differing predictions", n <= max_mismatches, f"{n} of {len(z0)} differ"),
    ]
    return {"n_images": len(z0), "n_strict": int(strict.sum()), "max_abs_logit_difference": max_diff,
            "mean_abs_logit_difference": float(diff.mean()), "mismatches": mismatches, "metrics": metrics,
            "checks": checks}


def integrity_checks(capture: str | Path, run: str | Path, model: torch.nn.Module) -> list[dict]:
    """Check 1. `model` is a freshly built model into which best.pt has just been loaded."""
    capture, run = Path(capture), Path(run)
    info = json.loads((capture / "original.json").read_text())
    at_save = torch.load(capture / "state_at_save.pt", map_location="cpu", weights_only=True)
    stored = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    n_buffers = sum(k in dict(model.named_buffers()) for k in at_save)
    kinds = f"{len(at_save)} tensors: {len(at_save) - n_buffers} parameters, {n_buffers} buffers"

    def same(name, diff):
        return _check(name, not diff, kinds if not diff else f"{len(diff)} differ, e.g. {diff[:3]}")

    sha = file_sha256(run / "best.pt")
    return [
        _check("best.pt unchanged since it was written (SHA-256)", sha == info["checkpoint_sha256"], sha[:16]),
        same("memory at save time == best.pt (bitwise)", state_differences(at_save, stored["model_state"])),
        same("memory at save time == model after the reload inside fit()", info["differences_after_reload_in_fit"]),
        same("memory at save time == model loaded in this fresh process", state_differences(at_save, model_state(model))),
        _check("best.pt belongs to the best epoch of the run",
               stored["epoch"] == json.loads((run / "metrics.json").read_text())["best_epoch"], stored["epoch"]),
    ]


def record_checks(capture: str | Path, run: str | Path, class_names: list[str]) -> list[dict]:
    """Check 2: the recorded logits are the ones behind val_predictions.csv and metrics.json."""
    orig = np.load(Path(capture) / "original.npz", allow_pickle=False)
    saved = pd.read_csv(Path(run) / "val_predictions.csv")
    p = softmax(orig["logits"])
    same_images = saved["filepath"].tolist() == orig["filepaths"].tolist() \
        and saved["true"].tolist() == [class_names[i] for i in orig["labels"]]
    same_pred = same_images and saved["pred"].tolist() == [class_names[i] for i in orig["logits"].argmax(1)]
    worst = float(np.abs(saved["prob_max"].to_numpy() - p.max(1)).max()) if same_images else float("nan")
    accuracy = float((orig["logits"].argmax(1) == orig["labels"]).mean())
    stored = json.loads((Path(run) / "metrics.json").read_text())["val_accuracy"]
    return [
        _check("recorded original logits: same images, order and labels as val_predictions.csv", same_images, len(saved)),
        _check("recorded original logits give the saved predictions and probabilities",
               same_pred and worst <= PROB_TOL, f"largest probability difference {worst:.1e}"),
        _check("recorded original logits give the accuracy in metrics.json", abs(accuracy - stored) < 1e-12,
               f"{accuracy:.6f} vs {stored:.6f}"),
    ]


def condition_checks(original: dict, reloaded: dict) -> list[dict]:
    """Check 3."""
    diff = {k: (original.get(k), reloaded.get(k)) for k in sorted(set(original) | set(reloaded))
            if original.get(k) != reloaded.get(k)}
    return [_check("evaluation conditions identical to the original evaluation", not diff,
                   diff or f"{len(original)} settings equal"),
            _check("evaluation mode (model not in training mode)", reloaded.get("model_training_mode") is False)]


def passed(checks: list[dict]) -> bool:
    return bool(checks) and all(c["status"] == "PASS" for c in checks)
