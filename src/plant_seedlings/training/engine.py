"""One-epoch training and evaluation loops."""
from __future__ import annotations

import contextlib

import numpy as np
import torch
from torch import nn


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler=None,
    amp: bool = False,
    grad_clip_norm: float | None = None,
    mixer=None,
) -> dict:
    """One training epoch. `mixer` (Phase 4, MixUp / CutMix) is optional; without it the step is the baseline step."""
    model.train()
    if mixer is not None:
        mixer.start_epoch()
    total_loss, correct, n = 0.0, 0.0, 0
    seen: list[torch.Tensor] = []
    use_amp = amp and device.type == "cuda"
    for images, targets in loader:
        seen.append(targets)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        mix = None
        if mixer is not None:
            images, mix = mixer(images, targets)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets) if mix is None else mixer.loss(logits, targets, *mix)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        bs = targets.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == targets).sum().item() if mix is None else mixer.correct(logits, targets, *mix)
        n += bs
    # class counts of the images actually drawn this epoch (shows what a weighted sampler did)
    drawn = torch.bincount(torch.cat(seen)).tolist() if seen else []
    return {"loss": total_loss / max(n, 1), "accuracy": correct / max(n, 1), "class_counts": drawn}


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device, criterion: nn.Module | None = None, amp: bool = False,
            return_logits: bool = False):
    """Run the model in eval mode. Returns (mean loss or None, y_true, y_pred, probabilities); with `return_logits` the
    float32 logits (before softmax, in loader order) are appended as a fifth element."""
    model.eval()
    total_loss, n = 0.0, 0
    ys, preds, probs, raw = [], [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets_dev = targets.to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            logits = model(images)
        logits = logits.float()
        if criterion is not None:
            total_loss += criterion(logits, targets_dev).item() * targets.size(0)
        n += targets.size(0)
        if return_logits:
            raw.append(logits.cpu().numpy())
        p = torch.softmax(logits, dim=1)
        probs.append(p.cpu().numpy())
        preds.append(p.argmax(1).cpu().numpy())
        ys.append(targets.cpu().numpy())
    loss = total_loss / max(n, 1) if criterion is not None else None
    out = (loss, np.concatenate(ys), np.concatenate(preds), np.concatenate(probs))
    return out + (np.concatenate(raw),) if return_logits else out
