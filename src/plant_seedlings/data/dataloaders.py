"""Build train/val DataLoaders from a config and a verified split."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..seed import make_generator, seed_worker
from .balancing import balancing_info, get_strategy, make_weighted_sampler
from .dataset import PlantSeedlingsDataset
from .discovery import index_image_folder, resolve_train_dir
from .splits import ensure_split, limit_per_class
from .transforms import build_transforms


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    class_names: list[str]
    train_dir: Path
    split_manifest: dict
    balancing: dict = field(default_factory=lambda: {"strategy": "none"})


def build_dataloaders(cfg: dict, device: torch.device | None = None) -> DataBundle:
    d = cfg["data"]
    train_dir = resolve_train_dir(d.get("train_dir"))
    index_df = index_image_folder(train_dir)
    train_df, val_df, manifest = ensure_split(
        index_df,
        d["split_dir"],
        seed=d["split_seed"],
        val_size=d["val_size"],
        train_dir=train_dir,
        expected_fingerprint=d.get("expected_split_fingerprint"),
        require_existing=bool(d.get("require_existing_split", False)),
    )
    # optional cap for smoke tests - applied to each side separately, so no
    # sample ever moves between train and val
    cap = d.get("max_samples_per_class")
    train_df = limit_per_class(train_df, cap, seed=cfg["seed"])
    val_df = limit_per_class(val_df, cap, seed=cfg["seed"])

    class_names = [c for c, _ in sorted(manifest["class_to_idx"].items(), key=lambda kv: kv[1])]
    train_tf, eval_tf = build_transforms(cfg)
    train_ds = PlantSeedlingsDataset(train_df, train_dir, transform=train_tf)
    val_ds = PlantSeedlingsDataset(val_df, train_dir, transform=eval_tf)

    nw = int(d.get("num_workers", 0))
    pin = bool(d.get("pin_memory", False)) and device is not None and device.type == "cuda"
    common = dict(num_workers=nw, pin_memory=pin, worker_init_fn=seed_worker, persistent_workers=nw > 0)
    # balancing acts on the training side only; computed from train_df (after the optional smoke cap)
    strategy = get_strategy(cfg)
    balancing = {"strategy": strategy}
    if strategy != "none":
        balancing = balancing_info(strategy, train_df["label_idx"], class_names)
    sampler = None
    if strategy == "weighted_sampler":
        sampler = make_weighted_sampler(train_df["label_idx"], len(class_names), cfg["seed"])
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=False,
        generator=make_generator(cfg["seed"]),
        **common,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, **common)
    return DataBundle(train_loader, val_loader, train_df, val_df, class_names, Path(train_dir), manifest, balancing)
