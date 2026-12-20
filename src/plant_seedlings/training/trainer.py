"""End-to-end training run: data -> model -> epochs -> best checkpoint -> final evaluation.

Every run writes into its own directory:

    config.yaml            resolved configuration
    environment.json       library versions / hardware
    split_manifest.json    copy of the split manifest (fingerprint!)
    history.csv            per-epoch metrics
    best.pt                best checkpoint (by early-stopping monitor)
    metrics.json           final validation metrics of the best checkpoint + timing
    per_class_report.csv   precision / recall / F1 per class
    confusion_matrix.csv   raw counts, rows = true, cols = predicted
    confusion_matrix.png   row-normalised
    val_predictions.csv    filepath, true and predicted label, max probability
    curves.png             loss / accuracy / macro-F1 curves
    balancing.json         only with balancing: strategy, training class counts, weights / sampling expectation
    train_class_counts.csv only with balancing: images per class actually drawn in every epoch
    mixing.json            only with MixUp / CutMix: method, alpha, probability, rules
    train_mixing.csv       only with MixUp / CutMix: per epoch the batches, the mixed batches and the mean lambda
"""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import save_config
from ..data.balancing import inverse_frequency_weights
from ..data.dataloaders import build_dataloaders
from ..device import describe_device, get_device
from ..models import build_model, count_parameters
from ..seed import set_seed
from ..utils.env import environment_info
from ..utils.plotting import plot_confusion_matrix, plot_history
from .callbacks import EarlyStopping, load_checkpoint, save_checkpoint
from .engine import make_grad_scaler, predict, train_one_epoch
from .metrics import compute_metrics, confusion, per_class_report
from .mixing import MIXING_SEED_OFFSET, STATS_FIELDS, BatchMixer, get_label_smoothing, get_mixing

HISTORY_FIELDS = [
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1",
    "lr", "epoch_seconds",
]


def build_optimizer(model: nn.Module, train_cfg: dict) -> torch.optim.Optimizer:
    name = train_cfg.get("optimizer", "adamw").lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=train_cfg["lr"], weight_decay=train_cfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(params, lr=train_cfg["lr"], momentum=0.9, nesterov=True,
                               weight_decay=train_cfg.get("weight_decay", 0.0))
    raise ValueError(f"Unknown optimizer {name!r}")


def build_scheduler(optimizer, train_cfg: dict):
    name = (train_cfg.get("scheduler") or "none").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, train_cfg["epochs"]))
    if name == "none":
        return None
    raise ValueError(f"Unknown scheduler {name!r}")


def build_criterion(train_cfg: dict, class_weights=None) -> nn.Module:
    """Training loss. `class_weights` (only for balancing "weighted_loss") is a sequence with one weight per class."""
    weight = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=get_label_smoothing({"train": train_cfg}))


def make_run_dir(cfg: dict) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg["output"]["root"]) / cfg["experiment_name"] / f"{stamp}_seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def fit(cfg: dict, run_dir: str | Path | None = None, verbose: bool = True) -> Path:
    set_seed(cfg["seed"], deterministic=cfg["train"].get("deterministic", False))
    device = get_device(cfg.get("device", "auto"))
    run_dir = Path(run_dir) if run_dir is not None else make_run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    data = build_dataloaders(cfg, device)
    num_classes = len(data.class_names)
    model = build_model(cfg["model"], num_classes).to(device)
    strategy = data.balancing["strategy"]
    class_weights = None
    if strategy == "weighted_loss":
        counts = [data.balancing["class_counts"][c] for c in data.class_names]
        class_weights = inverse_frequency_weights(counts)
    criterion = build_criterion(cfg["train"], class_weights).to(device)
    mixing = get_mixing(cfg)
    mixer = None if mixing["method"] == "none" else BatchMixer(
        mixing["method"], mixing["alpha"], mixing["prob"], num_classes, cfg["seed"], get_label_smoothing(cfg))
    eval_criterion = nn.CrossEntropyLoss()  # val loss always unsmoothed -> comparable across runs
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
    scaler = make_grad_scaler(amp)

    save_config(cfg, run_dir / "config.yaml")
    env = environment_info() | {"device": describe_device(device), "train_dir": str(data.train_dir)}
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2))
    (run_dir / "split_manifest.json").write_text(json.dumps(data.split_manifest, indent=2, ensure_ascii=False))

    log(f"[run] {run_dir}")
    log(f"[run] device={describe_device(device)} amp={amp} model={cfg['model']['name']} "
        f"params={count_parameters(model):,}")
    log(f"[run] train={len(data.train_df)} val={len(data.val_df)} classes={num_classes} "
        f"split={data.split_manifest['fingerprint_sha256'][:12]}")
    if strategy != "none":
        (run_dir / "balancing.json").write_text(json.dumps(data.balancing, indent=2, ensure_ascii=False))
        with (run_dir / "train_class_counts.csv").open("w", newline="") as f:
            csv.writer(f).writerow(["epoch", *data.class_names])
        detail = {n: round(w, 4) for n, w in data.balancing.get("class_weights", {}).items()}
        log(f"[run] balancing={strategy} (from the {data.balancing['n_train']} training images) {detail or ''}")

    if mixer is not None:
        (run_dir / "mixing.json").write_text(json.dumps({
            **mixing, "unit": "one decision, one lambda and one random partner order per batch", "loss": "soft-target cross-entropy",
            "seed_offset": MIXING_SEED_OFFSET, "validation": "unmixed",
            **({"label_smoothing": get_label_smoothing(cfg)} if get_label_smoothing(cfg) else {})}, indent=2))
        with (run_dir / "train_mixing.csv").open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=STATS_FIELDS).writeheader()
        log(f"[run] mixing={mixing['method']} alpha={mixing['alpha']:g} prob={mixing['prob']:g}")

    es_cfg = cfg["early_stopping"]
    stopper = EarlyStopping(patience=es_cfg["patience"], mode=es_cfg["mode"],
                            min_delta=es_cfg.get("min_delta", 0.0), enabled=es_cfg.get("enabled", True))
    monitor = es_cfg["monitor"]
    best_path = run_dir / "best.pt"

    history_path = run_dir / "history.csv"
    with history_path.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=HISTORY_FIELDS).writeheader()

    _sync(device)
    t_start = time.perf_counter()
    epochs_run = 0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(model, data.train_loader, criterion, optimizer, device, scaler, amp,
                             cfg["train"].get("grad_clip_norm"), mixer)
        val_loss, y_true, y_pred, _ = predict(model, data.val_loader, device, eval_criterion, amp)
        vm = compute_metrics(y_true, y_pred, num_classes)
        if scheduler is not None:
            scheduler.step()
        _sync(device)
        row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_accuracy": tr["accuracy"],
            "val_loss": val_loss,
            "val_accuracy": vm["accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "lr": lr,
            "epoch_seconds": time.perf_counter() - t0,
        }
        with history_path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=HISTORY_FIELDS).writerow(row)
        if strategy != "none":
            drawn = tr["class_counts"] + [0] * (num_classes - len(tr["class_counts"]))
            with (run_dir / "train_class_counts.csv").open("a", newline="") as f:
                csv.writer(f).writerow([epoch, *drawn])
        if mixer is not None:
            with (run_dir / "train_mixing.csv").open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=STATS_FIELDS).writerow({"epoch": epoch, **mixer.epoch_stats()})
        epochs_run = epoch

        improved = stopper.step(row[monitor], epoch)
        if improved:
            save_checkpoint(best_path, model, epoch, row, cfg, data.class_names)
        if cfg["output"].get("save_last_checkpoint"):
            save_checkpoint(run_dir / "last.pt", model, epoch, row, cfg, data.class_names, optimizer)
        log(f"[ep {epoch:3d}] train_loss={row['train_loss']:.4f} acc={row['train_accuracy']:.4f} | "
            f"val_loss={row['val_loss']:.4f} acc={row['val_accuracy']:.4f} f1={row['val_macro_f1']:.4f} "
            f"| {row['epoch_seconds']:.1f}s{' *' if improved else ''}")
        if stopper.should_stop:
            log(f"[run] early stopping at epoch {epoch} (best epoch {stopper.best_epoch})")
            break
    _sync(device)
    train_seconds = time.perf_counter() - t_start

    # final evaluation with the best checkpoint
    load_checkpoint(best_path, model, map_location=device)
    t_eval = time.perf_counter()
    save_logits = bool(cfg["output"].get("save_val_logits", False))
    # the keyword is passed only when logits are wanted: the call is then identical to the one of all earlier phases (tests wrap predict)
    val_loss, y_true, y_pred, probs, *logits = predict(model, data.val_loader, device, eval_criterion, amp, **({"return_logits": True} if save_logits else {}))
    eval_seconds = time.perf_counter() - t_eval
    final = compute_metrics(y_true, y_pred, num_classes)
    history = pd.read_csv(history_path)

    metrics = {
        "experiment_name": cfg["experiment_name"],
        "model": cfg["model"]["name"],
        "seed": cfg["seed"],
        "split_fingerprint": data.split_manifest["fingerprint_sha256"],
        "n_train": len(data.train_df),
        "n_val": len(data.val_df),
        "best_epoch": stopper.best_epoch,
        "epochs_run": epochs_run,
        "early_stopped": stopper.should_stop,
        "monitor": monitor,
        "val_loss": val_loss,
        "val_accuracy": final["accuracy"],
        "val_macro_f1": final["macro_f1"],
        "val_micro_f1": final["micro_f1"],
        "train_seconds": train_seconds,
        "mean_epoch_seconds": float(history["epoch_seconds"].mean()),
        "val_inference_seconds": eval_seconds,
        "num_parameters": count_parameters(model),
        "device": describe_device(device),
        "lr": cfg["train"]["lr"],
        "pretrained": bool(cfg["model"].get("pretrained", False)),
        "pretrained_source": (getattr(model, "pretrained_cfg", None) or {}).get("hf_hub_id")
        if cfg["model"].get("pretrained", False) else None,
    }
    if strategy != "none":
        metrics["balancing"] = strategy
    if mixer is not None:
        metrics["mixing"] = mixing["method"]
    if get_label_smoothing(cfg):
        metrics["label_smoothing"] = get_label_smoothing(cfg)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    cm = confusion(y_true, y_pred, num_classes)
    pd.DataFrame(cm, index=data.class_names, columns=data.class_names).to_csv(run_dir / "confusion_matrix.csv")
    plot_confusion_matrix(cm, data.class_names, run_dir / "confusion_matrix.png",
                          title=f"{cfg['experiment_name']} (best epoch {stopper.best_epoch})")
    report = per_class_report(y_true, y_pred, data.class_names)
    pd.DataFrame(report).T.to_csv(run_dir / "per_class_report.csv")
    pd.DataFrame({
        "filepath": data.val_df["filepath"].to_numpy(),
        "true": [data.class_names[i] for i in y_true],
        "pred": [data.class_names[i] for i in y_pred],
        "prob_max": probs.max(axis=1),
    }).to_csv(run_dir / "val_predictions.csv", index=False)
    if save_logits:  # unmodified float32 logits of the best checkpoint, row order of val_predictions.csv (calibration analysis)
        np.save(run_dir / "val_logits.npy", logits[0].astype(np.float32))
    plot_history(history, run_dir / "curves.png", title=cfg["experiment_name"])

    log(f"[done] best epoch {stopper.best_epoch}: val_acc={final['accuracy']:.4f} "
        f"val_macro_f1={final['macro_f1']:.4f} train_time={train_seconds:.1f}s -> {run_dir}")
    return run_dir
