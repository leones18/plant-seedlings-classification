"""Synthetic stand-in dataset with the real folder layout, for tests and local smoke runs.

The images are coloured shapes, NOT plants - they only exercise the pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .discovery import EXPECTED_CLASSES


def make_synthetic_dataset(
    root: str | Path,
    images_per_class: int | list[int] = 6,
    n_test: int = 4,
    size: int = 48,
    seed: int = 0,
    class_names=EXPECTED_CLASSES,
    with_alpha_every: int = 5,
) -> Path:
    """Create root/train/<class>/*.png and root/test/*.png. Returns root.

    Each class gets a distinctive hue and shape position, so a model can learn
    it. Every `with_alpha_every`-th image is saved as RGBA to exercise the
    RGB conversion, and sizes vary slightly like in the real data.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    counts = images_per_class if isinstance(images_per_class, list) else [images_per_class] * len(class_names)
    k = 0
    for ci, (name, n) in enumerate(zip(class_names, counts)):
        cdir = root / "train" / name
        cdir.mkdir(parents=True, exist_ok=True)
        hue = int(255 * ci / len(class_names))
        for i in range(n):
            s = size + int(rng.integers(0, 8))
            img = Image.new("RGB", (s, s), (110, 80, 50))  # "soil"
            draw = ImageDraw.Draw(img)
            jitter = rng.integers(-3, 4, size=2)
            cx = s // 4 + (ci % 4) * s // 8 + int(jitter[0])
            cy = s // 4 + (ci // 4) * s // 8 + int(jitter[1])
            r = s // 5
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(hue, 255 - hue // 2, (hue * 7) % 256))
            noise = rng.integers(-10, 11, size=(s, s, 3))
            arr = np.clip(np.asarray(img, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
            out = Image.fromarray(arr)
            if with_alpha_every and k % with_alpha_every == 0:
                out = out.convert("RGBA")
            out.save(cdir / f"img_{i:04d}.png")
            k += 1
    tdir = root / "test"
    tdir.mkdir(parents=True, exist_ok=True)
    for i in range(n_test):
        arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        Image.fromarray(arr).save(tdir / f"test_{i:04d}.png")
    return root
