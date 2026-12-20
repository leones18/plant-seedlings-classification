"""Further leakage / shortcut diagnostics that need no model training.

* `filename_patterns` - do file names carry plant/box/time information that
  could be used for grouping (or that a model could exploit)?
* `png_metadata`      - are there text chunks / EXIF (timestamps, camera IDs)?
* `size_shortcut`     - can the original image size alone predict the class?
  If yes, resolution artefacts that survive resizing are a possible shortcut
  (not a leak in the strict sense, but a confound for the model comparison).
  The tree is fitted on train only and evaluated on val.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier


def filename_patterns(filepaths) -> dict:
    stems = [Path(p).stem for p in filepaths]
    lengths = Counter(len(s) for s in stems)
    hex_like = sum(bool(re.fullmatch(r"[0-9a-f]+", s)) for s in stems)
    has_sep = sum(bool(re.search(r"[_\-\s.]", s)) for s in stems)
    digits_only = sum(s.isdigit() for s in stems)
    prefixes = Counter(s[:3] for s in stems)
    return {
        "n_files": len(stems),
        "stem_length_counts": {int(k): int(v) for k, v in sorted(lengths.items())},
        "lowercase_hex_stems": int(hex_like),
        "stems_with_separators": int(has_sep),
        "digit_only_stems": int(digits_only),
        "most_common_3char_prefixes": prefixes.most_common(5),
        "examples": stems[:5],
    }


def png_metadata(paths, max_files: int | None = None) -> dict:
    keys, modes, n_with_info = Counter(), Counter(), 0
    paths = list(paths)[:max_files] if max_files else list(paths)
    for p in paths:
        with Image.open(p) as im:
            info_keys = [k for k in im.info.keys() if k not in ("dpi",)]
            exif = im.getexif()
            modes[im.mode] += 1
            if info_keys or len(exif):
                n_with_info += 1
            keys.update(info_keys)
            if len(exif):
                keys.update(["exif"])
    return {"n_checked": len(paths), "files_with_metadata": n_with_info,
            "metadata_keys": dict(keys), "modes": dict(modes)}


def size_shortcut(train: pd.DataFrame, val: pd.DataFrame, seed: int = 0) -> dict:
    """train/val need columns width, height, label."""
    def feats(d):
        w, h = d["width"].to_numpy(float), d["height"].to_numpy(float)
        return np.stack([w, h, w / h, np.log(w * h)], axis=1)

    clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=seed)
    clf.fit(feats(train), train["label"])
    pred = clf.predict(feats(val))
    majority = train["label"].value_counts().idxmax()
    labels = sorted(train["label"].unique())
    per_class = (pd.concat([train, val]).groupby("label")[["width", "height"]]
                 .agg(["min", "median", "max"]).round(0))
    per_class.columns = [f"{a}_{b}" for a, b in per_class.columns]
    return {
        "val_accuracy_from_size_only": float(accuracy_score(val["label"], pred)),
        "val_macro_f1_from_size_only": float(f1_score(val["label"], pred, labels=labels, average="macro",
                                                      zero_division=0)),
        "val_accuracy_majority_baseline": float((val["label"] == majority).mean()),
        "per_class_size": per_class.reset_index().to_dict(orient="records"),
    }
