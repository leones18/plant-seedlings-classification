"""Second-stage review of duplicate candidates found by `duplicates.py`.

The dHash stage only looks at a 9x8 thumbnail and therefore produces false
positives (e.g. two different plants on similar soil). Every candidate pair
(= edge of the duplicate graph) is re-checked here with an independent,
higher-resolution pixel comparison after aligning the best of the 8
rotations/mirrors:

* `ncc`  - Pearson correlation of 64x64 grayscale images (1 = identical structure)
* `mae`  - mean absolute RGB difference at 64x64, scaled to [0, 1]

The resulting `auto_verdict` is only an *indication* (thresholds are not
calibrated on this dataset). The human decision goes into `manual_verdict`
(see MANUAL_VERDICTS; only `not_duplicate` removes an edge from the grouping).
Labels are never changed and no image is ever removed by this module.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .dataset import load_rgb
from .duplicates import exact_duplicate_pairs, hamming_matrix, near_duplicate_pairs

COMPARE_SIZE = 64
# duplicate     - same photo / re-crop / same plant
# same_scene    - different plants, but same box or a possible repeat recording (stays grouped)
# unsure        - stays grouped (conservative)
# not_duplicate - unrelated images; the edge is ignored for grouping
MANUAL_VERDICTS = ("duplicate", "same_scene", "unsure", "not_duplicate")
NCC_IDENTICAL = 0.95
MAE_IDENTICAL = 0.05
NCC_DIFFERENT = 0.60
EDGE_COLUMNS = ["filepath_a", "label_a", "split_a", "filepath_b", "label_b", "split_b", "method", "hamming"]


def dihedral_variants(img: Image.Image) -> list[Image.Image]:
    """Same order as `duplicates.dihedral_dhashes`: mirror in {no, yes} x rotation in {0, 90, 180, 270}."""
    out = []
    for mirrored in (False, True):
        base = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if mirrored else img
        for k in range(4):
            out.append(base.rotate(90 * k, expand=True) if k else base)
    return out


def align_to(reference: Image.Image, other: Image.Image) -> Image.Image:
    """Return the dihedral variant of `other` whose content best matches `reference`."""
    size = (COMPARE_SIZE, COMPARE_SIZE)
    ref = np.asarray(reference.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    best, best_err = other, np.inf
    for v in dihedral_variants(other):
        arr = np.asarray(v.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        err = float(np.mean(np.abs(arr - ref)))
        if err < best_err:
            best, best_err = v, err
    return best


def pixel_similarity(img_a: Image.Image, img_b: Image.Image) -> dict:
    b_aligned = align_to(img_a, img_b)
    size = (COMPARE_SIZE, COMPARE_SIZE)
    a = np.asarray(img_a.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    b = np.asarray(b_aligned.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    ga, gb = a.mean(axis=2).ravel(), b.mean(axis=2).ravel()
    if ga.std() < 1e-6 or gb.std() < 1e-6:
        ncc = 1.0 if np.allclose(ga, gb) else 0.0
    else:
        ncc = float(np.corrcoef(ga, gb)[0, 1])
    return {
        "ncc": ncc,
        "mae": float(np.mean(np.abs(a - b))),
        "size_a": f"{img_a.width}x{img_a.height}",
        "size_b": f"{img_b.width}x{img_b.height}",
    }


def auto_verdict(ncc: float, mae: float, method: str) -> str:
    if method in ("file_md5", "pixel_md5"):
        return "identical"
    if ncc >= NCC_IDENTICAL and mae <= MAE_IDENTICAL:
        return "likely_duplicate"
    if ncc < NCC_DIFFERENT:
        return "likely_false_positive"
    return "uncertain"


def candidate_edges(hashed: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """All candidate duplicate pairs over the whole labelled set (train+val), each unordered pair once."""
    meta = hashed.set_index("filepath")[["label", "split"]]
    rows = []
    for key in ("file_md5", "pixel_md5"):
        ex = exact_duplicate_pairs(hashed, hashed, key)
        for a, b in zip(ex["filepath_a"], ex["filepath_b"]):
            if a < b:
                rows.append((a, b, key, 0))
    near = near_duplicate_pairs(hashed, hashed, threshold=threshold, same_set=True)
    for a, b, h in zip(near["query_filepath"], near["ref_filepath"], near["hamming"]):
        a, b = sorted((a, b))
        rows.append((a, b, "dhash", int(h)))
    edges = pd.DataFrame(rows, columns=["filepath_a", "filepath_b", "method", "hamming"])
    if edges.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    # one row per pair; keep the strongest evidence (exact before dhash)
    order = {"file_md5": 0, "pixel_md5": 1, "dhash": 2}
    edges = (edges.assign(_o=edges["method"].map(order)).sort_values(["filepath_a", "filepath_b", "_o"])
             .drop_duplicates(["filepath_a", "filepath_b"]).drop(columns="_o"))
    for side in ("a", "b"):
        edges[f"label_{side}"] = meta.loc[edges[f"filepath_{side}"], "label"].to_numpy()
        edges[f"split_{side}"] = meta.loc[edges[f"filepath_{side}"], "split"].to_numpy()
    return edges[EDGE_COLUMNS].sort_values(["filepath_a", "filepath_b"]).reset_index(drop=True)


def review_edges(edges: pd.DataFrame, root: str | Path) -> pd.DataFrame:
    root = Path(root)
    out = edges.copy()
    sims = [pixel_similarity(load_rgb(root / a), load_rgb(root / b))
            for a, b in zip(edges["filepath_a"], edges["filepath_b"])]
    for key in ("ncc", "mae", "size_a", "size_b"):
        out[key] = [s[key] for s in sims]
    out["cross_split"] = out["split_a"] != out["split_b"]
    out["label_conflict"] = out["label_a"] != out["label_b"]
    out["auto_verdict"] = [auto_verdict(n, m, meth) for n, m, meth in zip(out["ncc"], out["mae"], out["method"])]
    out["manual_verdict"] = ""
    out["notes"] = ""
    return out


def threshold_sensitivity(hashed: pd.DataFrame, max_threshold: int = 12) -> pd.DataFrame:
    """Number of train-val candidate pairs for each Hamming threshold.

    Symmetric like the detection itself: the distance of a pair is the minimum
    over the dihedral variants of *either* image, so the row at the detection
    threshold matches the train/val pair count of the duplicate check.
    """
    tr = hashed[hashed["split"] == "train"]
    va = hashed[hashed["split"] == "val"]
    tr_all = np.stack(list(tr["dhash"])).astype(np.uint64)  # (n_train, 8)
    va_all = np.stack(list(va["dhash"])).astype(np.uint64)  # (n_val, 8)
    mins = np.empty(len(va_all), dtype=np.int64)
    pair_dists = []
    for start in range(0, len(va_all), 128):
        block = va_all[start:start + 128]
        d_val = hamming_matrix(block.reshape(-1), tr_all[:, 0]).reshape(len(block), 8, len(tr_all)).min(axis=1)
        d_tr = hamming_matrix(tr_all.reshape(-1), block[:, 0]).reshape(len(tr_all), 8, len(block)).min(axis=1).T
        d = np.minimum(d_val, d_tr)
        mins[start:start + len(block)] = d.min(axis=1)
        pair_dists.append(d[d <= max_threshold])
    pair_dists = np.concatenate(pair_dists) if pair_dists else np.array([], dtype=np.int64)
    return pd.DataFrame({
        "threshold": range(max_threshold + 1),
        "train_val_pairs": [int((pair_dists <= t).sum()) for t in range(max_threshold + 1)],
        "val_images_affected": [int((mins <= t).sum()) for t in range(max_threshold + 1)],
    })


def edges_digest(edges: pd.DataFrame, exclude_verdicts=("not_duplicate",)) -> str:
    """SHA-256 of the edge set that is actually used for grouping."""
    used = active_edges(edges, exclude_verdicts)
    lines = sorted(f"{a}\t{b}" for a, b in zip(used["filepath_a"], used["filepath_b"]))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def active_edges(edges: pd.DataFrame, exclude_verdicts=("not_duplicate",)) -> pd.DataFrame:
    """Conservative policy: every candidate is grouped unless a human marked it `not_duplicate`.

    Grouping a false positive only moves a few images between train and val
    (harmless); missing a real duplicate leaks it (harmful).
    """
    if "manual_verdict" not in edges.columns:
        return edges
    verdict = edges["manual_verdict"].fillna("").astype(str).str.strip().str.lower()
    return edges[~verdict.isin(exclude_verdicts)]
