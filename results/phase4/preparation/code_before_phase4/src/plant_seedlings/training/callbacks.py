"""Early stopping and best-checkpoint saving."""
from __future__ import annotations

import math
from pathlib import Path

import torch


class EarlyStopping:
    """Tracks a monitored metric; `step` returns True when an improvement occurred."""

    def __init__(self, patience: int = 7, mode: str = "max", min_delta: float = 0.0, enabled: bool = True):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.enabled = enabled
        self.best = -math.inf if mode == "max" else math.inf
        self.best_epoch = -1
        self.bad_epochs = 0
        self.should_stop = False

    def is_improvement(self, value: float) -> bool:
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        if self.is_improvement(value):
            self.best = value
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        if self.enabled and self.bad_epochs >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(path: str | Path, model, epoch: int, metrics: dict, cfg: dict, class_names: list[str],
                    optimizer=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "config": cfg,
        "class_names": class_names,
    }
    if optimizer is not None:
        state["optimizer_state"] = optimizer.state_dict()
    torch.save(state, path)


def load_checkpoint(path: str | Path, model, map_location="cpu") -> dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model_state"])
    return state
