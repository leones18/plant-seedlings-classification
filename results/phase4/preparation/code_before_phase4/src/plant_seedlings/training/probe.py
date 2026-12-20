"""Memory / speed probe of a model on random data (no dataset, no checkpoint, nothing is written).

Used before the expensive Kaggle runs: does one training step at the configured batch size fit into GPU memory and
how long does an epoch of 3,800 images take at that speed? The real runtime is measured by the 1-epoch smoke runs.
"""
from __future__ import annotations

import time

import torch
from torch import nn

from ..models import build_model, count_parameters


def probe_model(cfg: dict, steps: int = 6, warmup: int = 2, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    size, bs = int(cfg["data"]["image_size"]), int(cfg["train"]["batch_size"])
    model = build_model({**cfg["model"], "pretrained": False}, 12).to(device).train()  # random weights: no download
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=float(cfg["train"]["weight_decay"]))
    amp = bool(cfg["train"].get("amp", False)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=amp)
    x, y = torch.randn(bs, 3, size, size, device=device), torch.randint(0, 12, (bs,), device=device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(steps):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            loss = nn.functional.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.time() - t0)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite loss in the probe")
    step_s = sum(times) / len(times)
    n_train = int(cfg["data"].get("probe_n_train", 3800))
    return {"model": cfg["model"]["name"], "device": device, "batch_size": bs, "image_size": size, "amp": amp,
            "parameters": count_parameters(model), "step_seconds": step_s,
            "est_epoch_seconds_gpu_only": step_s * (n_train / bs),
            "peak_memory_gb": (torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else None,
            "gpu_total_gb": (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.startswith("cuda") else None}
