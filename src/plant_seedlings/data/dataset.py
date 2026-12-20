"""PyTorch datasets for the labelled split files and the unlabelled test folder."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from .discovery import is_image_file


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image and convert to RGB (some PNGs carry an alpha channel)."""
    with Image.open(path) as img:
        return img.convert("RGB")


class PlantSeedlingsDataset(Dataset):
    """Labelled images described by a split DataFrame (filepath, label, label_idx)."""

    def __init__(self, df: pd.DataFrame, root: str | Path, transform: Callable | None = None):
        required = {"filepath", "label", "label_idx"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame is missing columns {sorted(missing)}")
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.targets = self.df["label_idx"].astype(int).tolist()
        self.paths = [self.root / p for p in self.df["filepath"]]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        img = load_rgb(self.paths[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


class UnlabeledImageDataset(Dataset):
    """Flat folder of images (Kaggle `test/`). Returns (image, filename)."""

    def __init__(self, root: str | Path, transform: Callable | None = None):
        self.root = Path(root)
        self.files = sorted(p for p in self.root.iterdir() if is_image_file(p))
        if not self.files:
            raise FileNotFoundError(f"No images found in {self.root}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        img = load_rgb(self.files[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.files[idx].name
