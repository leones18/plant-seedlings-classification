"""Reproducible, stratified train/validation splits with integrity checks.

The split is a pure function of (sorted file index, val_size, seed[, groups]).
Every split is saved together with a manifest that contains a SHA-256
fingerprint, so a regenerated split (e.g. after a Kaggle restart) can be
verified to be identical, and every training run logs which split it used.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .discovery import build_class_mapping

TRAIN_CSV = "train.csv"
VAL_CSV = "val.csv"
MANIFEST = "split_manifest.json"


class SplitIntegrityError(RuntimeError):
    pass


def make_split(
    df: pd.DataFrame,
    val_size: float = 0.2,
    seed: int = 42,
    groups: pd.Series | np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split of `df` (columns filepath, label).

    Without `groups`: sklearn `train_test_split(stratify=label)`.
    With `groups` (e.g. near-duplicate clusters): `StratifiedGroupKFold`, first
    fold is validation - all members of a group end up on the same side, the
    validation fraction is then only approximately `val_size`.
    """
    if not 0.0 < val_size < 1.0:
        raise ValueError(f"val_size must be in (0, 1), got {val_size}")
    df = df.sort_values(["label", "filepath"]).reset_index(drop=True)
    class_to_idx = build_class_mapping(df["label"])

    if groups is None:
        train_df, val_df = train_test_split(
            df, test_size=val_size, stratify=df["label"], random_state=seed, shuffle=True
        )
    else:
        groups = np.asarray(groups)
        if len(groups) != len(df):
            raise ValueError("groups must have one entry per row of df")
        n_splits = max(2, int(round(1.0 / val_size)))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = next(sgkf.split(df, df["label"], groups))
        train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]

    out = []
    for part, name in ((train_df, "train"), (val_df, "val")):
        part = part.sort_values(["label", "filepath"]).reset_index(drop=True).copy()
        part["label_idx"] = part["label"].map(class_to_idx).astype(int)
        part["split"] = name
        out.append(part[["filepath", "label", "label_idx", "split"]])
    check_disjoint(out[0], out[1])
    return out[0], out[1]


def check_disjoint(train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    overlap = set(train_df["filepath"]) & set(val_df["filepath"])
    if overlap:
        raise SplitIntegrityError(f"{len(overlap)} files are in train AND val, e.g. {sorted(overlap)[:3]}")


def split_fingerprint(train_df: pd.DataFrame, val_df: pd.DataFrame) -> str:
    """SHA-256 over the sorted (split, filepath, label) triples."""
    lines = sorted(
        f"{s}\t{p}\t{l}"
        for d in (train_df, val_df)
        for s, p, l in zip(d["split"], d["filepath"], d["label"])
    )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def split_summary(train_df: pd.DataFrame, val_df: pd.DataFrame) -> pd.DataFrame:
    tr = train_df["label"].value_counts().rename("train")
    va = val_df["label"].value_counts().rename("val")
    summary = pd.concat([tr, va], axis=1).fillna(0).astype(int).sort_index()
    summary["total"] = summary["train"] + summary["val"]
    summary["val_fraction"] = (summary["val"] / summary["total"]).round(4)
    summary.index.name = "label"
    return summary.reset_index()


def save_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    split_dir: str | Path,
    *,
    seed: int,
    val_size: float,
    train_dir: str | Path | None = None,
    grouped: bool = False,
    extra: dict | None = None,
) -> dict:
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(split_dir / TRAIN_CSV, index=False)
    val_df.to_csv(split_dir / VAL_CSV, index=False)
    class_to_idx = build_class_mapping(pd.concat([train_df["label"], val_df["label"]]))
    manifest = {
        "fingerprint_sha256": split_fingerprint(train_df, val_df),
        "seed": seed,
        "val_size": val_size,
        "grouped_by_duplicates": grouped,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "class_to_idx": class_to_idx,
        "per_class": split_summary(train_df, val_df).to_dict(orient="records"),
        "train_dir": str(train_dir) if train_dir is not None else None,
        "sklearn_version": sklearn.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        manifest.update(extra)
    with (split_dir / MANIFEST).open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def load_split(
    split_dir: str | Path,
    train_dir: str | Path | None = None,
    verify_files: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load train/val CSVs and verify disjointness, fingerprint and (optionally) file existence."""
    split_dir = Path(split_dir)
    train_df = pd.read_csv(split_dir / TRAIN_CSV)
    val_df = pd.read_csv(split_dir / VAL_CSV)
    with (split_dir / MANIFEST).open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    check_disjoint(train_df, val_df)
    fp = split_fingerprint(train_df, val_df)
    if fp != manifest["fingerprint_sha256"]:
        raise SplitIntegrityError(
            f"Split CSVs in {split_dir} were modified: fingerprint {fp[:12]} != manifest "
            f"{manifest['fingerprint_sha256'][:12]}"
        )
    mapping = build_class_mapping(pd.concat([train_df["label"], val_df["label"]]))
    for d in (train_df, val_df):
        if not (d["label"].map(mapping) == d["label_idx"]).all():
            raise SplitIntegrityError("label_idx column is inconsistent with the class mapping")

    if verify_files and train_dir is not None:
        root = Path(train_dir)
        missing = [p for p in pd.concat([train_df["filepath"], val_df["filepath"]]) if not (root / p).is_file()]
        if missing:
            raise SplitIntegrityError(f"{len(missing)} split files missing below {root}, e.g. {missing[:3]}")
    return train_df, val_df, manifest


def ensure_split(
    index_df: pd.DataFrame,
    split_dir: str | Path,
    *,
    seed: int,
    val_size: float,
    train_dir: str | Path | None = None,
    expected_fingerprint: str | None = None,
    require_existing: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Create the split if absent, otherwise load it; in both cases verify it.

    An existing split must cover exactly the files in `index_df`, otherwise the
    data changed and comparisons would be unfair -> error instead of silent reuse.
    With `require_existing=True` a missing split is an error (prevents silently
    falling back to an ungrouped split when the grouped one was not created).
    """
    split_dir = Path(split_dir)
    if require_existing and not (split_dir / MANIFEST).exists():
        raise SplitIntegrityError(
            f"No split found in {split_dir}. Create it first (make_splits.py + make_group_split.py)."
        )
    if (split_dir / MANIFEST).exists():
        train_df, val_df, manifest = load_split(split_dir, train_dir=train_dir)
        on_disk = set(index_df["filepath"])
        in_split = set(train_df["filepath"]) | set(val_df["filepath"])
        if on_disk != in_split:
            raise SplitIntegrityError(
                f"Existing split in {split_dir} does not match the data: "
                f"{len(on_disk - in_split)} new files, {len(in_split - on_disk)} missing files"
            )
        if manifest["seed"] != seed or abs(manifest["val_size"] - val_size) > 1e-9:
            raise SplitIntegrityError(
                f"Existing split uses seed={manifest['seed']}, val_size={manifest['val_size']} "
                f"but config requests seed={seed}, val_size={val_size}"
            )
    else:
        train_df, val_df = make_split(index_df, val_size=val_size, seed=seed)
        manifest = save_split(train_df, val_df, split_dir, seed=seed, val_size=val_size, train_dir=train_dir)

    if expected_fingerprint and manifest["fingerprint_sha256"] != expected_fingerprint:
        raise SplitIntegrityError(
            f"Split fingerprint {manifest['fingerprint_sha256']} != expected {expected_fingerprint}"
        )
    return train_df, val_df, manifest


def limit_per_class(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Deterministic subsample of at most `n` rows per class (smoke tests only)."""
    if n is None:
        return df
    parts = [
        g.sample(n=min(n, len(g)), random_state=seed) if len(g) > n else g
        for _, g in df.groupby("label", sort=True)
    ]
    return pd.concat(parts).sort_values(["label", "filepath"]).reset_index(drop=True)
