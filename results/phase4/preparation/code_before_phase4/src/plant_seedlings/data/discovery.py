"""Locate the training data and index it as a table of (relative path, label).

Nothing about the dataset layout is hard-coded except the *expected* class
names, which are only used for a warning: the actual classes are always taken
from the sub-folders that exist on disk.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import pandas as pd

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Expected class folders of the Kaggle competition. Used only for a sanity
# warning in `index_image_folder` and `scripts/check_environment.py`.
EXPECTED_CLASSES = (
    "Black-grass",
    "Charlock",
    "Cleavers",
    "Common Chickweed",
    "Common wheat",
    "Fat Hen",
    "Loose Silky-bent",
    "Maize",
    "Scentless Mayweed",
    "Shepherds Purse",
    "Small-flowered Cranesbill",
    "Sugar beet",
)

ENV_VAR = "PLANT_SEEDLINGS_DATA"
KAGGLE_INPUT = Path("/kaggle/input")


def kaggle_candidates(input_root: Path | None = None) -> tuple[Path, ...]:
    """Known Kaggle mount points of the competition data (evaluated at call time,
    so tests can redirect `KAGGLE_INPUT`)."""
    root = KAGGLE_INPUT if input_root is None else input_root
    return (
        root / "competitions" / "plant-seedlings-classification" / "train",
        root / "plant-seedlings-classification" / "train",
    )


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def looks_like_class_folder_root(path: Path, min_classes: int = 2) -> bool:
    """True if `path` has >= `min_classes` sub-folders that each contain images."""
    if not path.is_dir():
        return False
    n = 0
    for sub in path.iterdir():
        if sub.is_dir() and any(is_image_file(p) for p in sub.iterdir()):
            n += 1
            if n >= min_classes:
                return True
    return False


def search_train_dir(root: Path, max_depth: int = 4) -> Path | None:
    """Breadth-first search below `root` for a folder named `train` with class sub-folders."""
    if not root.is_dir():
        return None
    frontier = [(root, 0)]
    while frontier:
        current, depth = frontier.pop(0)
        if current.name == "train" and looks_like_class_folder_root(current):
            return current
        if depth >= max_depth:
            continue
        try:
            children = sorted(p for p in current.iterdir() if p.is_dir())
        except PermissionError:
            continue
        frontier.extend((c, depth + 1) for c in children)
    return None


def resolve_train_dir(configured: str | os.PathLike | None = None) -> Path:
    """Find the folder that holds the class sub-folders.

    Order: explicit config value -> $PLANT_SEEDLINGS_DATA -> known Kaggle paths
    -> breadth-first search below /kaggle/input.
    """
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    if os.environ.get(ENV_VAR):
        candidates.append(Path(os.environ[ENV_VAR]))
    candidates.extend(kaggle_candidates())

    for cand in candidates:
        if looks_like_class_folder_root(cand):
            return cand.resolve()
        # allow pointing at the competition root instead of train/
        if looks_like_class_folder_root(cand / "train"):
            return (cand / "train").resolve()

    found = search_train_dir(KAGGLE_INPUT)
    if found is not None:
        return found.resolve()

    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not locate the training images. Tried:\n  "
        f"{tried}\n  and a search below {KAGGLE_INPUT}.\n"
        f"Set data.train_dir in the config or the {ENV_VAR} environment variable."
    )


def index_image_folder(train_dir: str | os.PathLike, warn_unexpected: bool = True) -> pd.DataFrame:
    """Return a DataFrame with columns `filepath` (relative to train_dir, POSIX) and `label`.

    Rows are sorted by (label, filepath), so the result is independent of the
    file-system listing order - a prerequisite for reproducible splits.
    """
    train_dir = Path(train_dir)
    class_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    rows = []
    for class_dir in class_dirs:
        for img in class_dir.iterdir():
            if is_image_file(img) and not img.name.startswith("."):
                rows.append({"filepath": img.relative_to(train_dir).as_posix(), "label": class_dir.name})
    if not rows:
        raise FileNotFoundError(f"No images found below {train_dir}")
    df = pd.DataFrame(rows).sort_values(["label", "filepath"]).reset_index(drop=True)

    if warn_unexpected:
        found = set(df["label"].unique())
        expected = set(EXPECTED_CLASSES)
        if found != expected:
            warnings.warn(
                "Class folders differ from the expected Kaggle classes. "
                f"Missing: {sorted(expected - found)}; unexpected: {sorted(found - expected)}",
                stacklevel=2,
            )
    return df


def build_class_mapping(labels) -> dict[str, int]:
    """Alphabetically sorted class -> index mapping (same as torchvision ImageFolder)."""
    return {name: i for i, name in enumerate(sorted(set(labels)))}


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["label"].value_counts().sort_index()
    out = counts.rename("count").to_frame()
    out["fraction"] = out["count"] / out["count"].sum()
    out.index.name = "label"
    return out.reset_index()
