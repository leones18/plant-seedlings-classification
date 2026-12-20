"""Exact- and near-duplicate detection (leakage check between train and val).

Methods
-------
1. `file_md5`   - identical file bytes.
2. `pixel_md5`  - identical decoded RGB pixels (catches re-encoded copies).
3. `dhash`      - 64-bit difference hash on an 8x9 grayscale thumbnail.
                  Computed for all 8 dihedral variants (4 rotations x mirror)
                  of every image, so rotated/flipped copies are matched too.
                  Two images are "near duplicates" if the minimum Hamming
                  distance over the variants is <= threshold.

Limitations (to be stated in the report)
----------------------------------------
* dHash only sees an 8x9 thumbnail; crops, strong zoom, translation or
  different backgrounds are generally NOT detected.
* Photos of the *same plant* taken at a different time/angle are not
  duplicates in pixel space and cannot be found by this method; without
  plant IDs this possible source of optimistic validation scores cannot be
  ruled out.
* A small threshold can still yield false positives for very uniform images
  (e.g. mostly soil); flagged pairs should be inspected visually.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HASH_SIZE = 8
_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _dhash_array(gray: Image.Image, hash_size: int = HASH_SIZE) -> np.uint64:
    small = np.asarray(gray.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return np.uint64(value)


def dihedral_dhashes(img: Image.Image) -> np.ndarray:
    """dHash of the 8 dihedral variants (rotations 0/90/180/270, each also mirrored)."""
    gray = img.convert("L")
    hashes = []
    for mirrored in (False, True):
        base = gray.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if mirrored else gray
        for k in range(4):
            rotated = base.rotate(90 * k, expand=True) if k else base
            hashes.append(_dhash_array(rotated))
    return np.array(hashes, dtype=np.uint64)


def hash_image(path: str | Path) -> dict:
    path = Path(path)
    raw = path.read_bytes()
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    pixels = np.asarray(rgb)
    return {
        "file_md5": hashlib.md5(raw).hexdigest(),
        "pixel_md5": hashlib.md5(pixels.tobytes() + str(pixels.shape).encode()).hexdigest(),
        "width": rgb.width,
        "height": rgb.height,
        "dhash": dihedral_dhashes(rgb),
    }


def compute_hashes(df: pd.DataFrame, root: str | Path, num_workers: int = 0) -> pd.DataFrame:
    """Hash every image in `df` (columns filepath, label, split). Returns df + hash columns."""
    root = Path(root)
    paths = [root / p for p in df["filepath"]]
    if num_workers and num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            results = list(ex.map(hash_image, paths, chunksize=16))
    else:
        results = [hash_image(p) for p in paths]
    out = df.reset_index(drop=True).copy()
    for key in ("file_md5", "pixel_md5", "width", "height"):
        out[key] = [r[key] for r in results]
    out["dhash"] = [r["dhash"] for r in results]
    return out


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between uint64 vectors a (n,) and b (m,) -> (n, m)."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    return _POPCOUNT8[x.view(np.uint8).reshape(*x.shape, 8)].sum(axis=-1, dtype=np.uint8)


def near_duplicate_pairs(
    query: pd.DataFrame,
    ref: pd.DataFrame,
    threshold: int = 4,
    same_set: bool = False,
    chunk: int = 256,
) -> pd.DataFrame:
    """Pairs (query_i, ref_j) whose min dihedral dHash distance is <= threshold.

    The reference uses only its canonical (unrotated) hash; the query uses all 8
    variants, which covers any rotation/mirror relation between the two.
    """
    ref_hash = np.stack([h[0] for h in ref["dhash"]]).astype(np.uint64)
    q_hash = np.stack(list(query["dhash"])).astype(np.uint64)  # (n, 8)
    rows = []
    for start in range(0, len(q_hash), chunk):
        block = q_hash[start : start + chunk]  # (c, 8)
        dist = hamming_matrix(block.reshape(-1), ref_hash).reshape(len(block), 8, len(ref_hash)).min(axis=1)
        qi, rj = np.nonzero(dist <= threshold)
        for i, j in zip(qi, rj):
            gi = start + i
            if same_set and j == gi:
                continue  # no self-pairs
            rows.append((gi, j, int(dist[i, j])))
    cols = ["query_idx", "ref_idx", "hamming"]
    pairs = pd.DataFrame(rows, columns=cols)
    if same_set and not pairs.empty:
        # the dihedral distance is not exactly symmetric (rotating a thumbnail
        # is not a bit permutation of its hash): keep each unordered pair once,
        # found in either direction, with the smaller distance
        lo = pairs[["query_idx", "ref_idx"]].min(axis=1)
        hi = pairs[["query_idx", "ref_idx"]].max(axis=1)
        pairs = (pd.DataFrame({"query_idx": lo, "ref_idx": hi, "hamming": pairs["hamming"]})
                 .sort_values("hamming").drop_duplicates(["query_idx", "ref_idx"]))
    if pairs.empty:
        return pd.DataFrame(columns=["query_filepath", "query_label", "ref_filepath", "ref_label", "hamming"])
    return pd.DataFrame(
        {
            "query_filepath": query["filepath"].to_numpy()[pairs["query_idx"]],
            "query_label": query["label"].to_numpy()[pairs["query_idx"]],
            "ref_filepath": ref["filepath"].to_numpy()[pairs["ref_idx"]],
            "ref_label": ref["label"].to_numpy()[pairs["ref_idx"]],
            "hamming": pairs["hamming"].to_numpy(),
        }
    ).sort_values(["hamming", "query_filepath"]).reset_index(drop=True)


def exact_duplicate_pairs(a: pd.DataFrame, b: pd.DataFrame, key: str) -> pd.DataFrame:
    """Rows of a and b that share the same hash in column `key`."""
    merged = a[["filepath", "label", key]].merge(b[["filepath", "label", key]], on=key, suffixes=("_a", "_b"))
    return merged[merged["filepath_a"] != merged["filepath_b"]].reset_index(drop=True)


def duplicate_groups(hashed: pd.DataFrame, threshold: int = 4) -> np.ndarray:
    """Connected components of the near/exact-duplicate graph over all rows.

    Returns one integer group id per row - usable as `groups` for a
    duplicate-aware split (`splits.make_split(..., groups=...)`).
    """
    n = len(hashed)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    pos = {fp: i for i, fp in enumerate(hashed["filepath"])}
    for key in ("file_md5", "pixel_md5"):
        for _, grp in hashed.groupby(key):
            idx = grp.index.to_list()
            for k in idx[1:]:
                union(idx[0], k)
    pairs = near_duplicate_pairs(hashed, hashed, threshold=threshold, same_set=True)
    for qf, rf in zip(pairs["query_filepath"], pairs["ref_filepath"]):
        union(pos[qf], pos[rf])
    return np.array([find(i) for i in range(n)])


def leakage_report(train_h: pd.DataFrame, val_h: pd.DataFrame, threshold: int = 4) -> dict:
    """Compare hashed train and val sets. Returns summary dict + detail tables."""
    exact_file = exact_duplicate_pairs(train_h, val_h, "file_md5")
    exact_pixel = exact_duplicate_pairs(train_h, val_h, "pixel_md5")
    # both directions (val->train and train->val), see note in near_duplicate_pairs
    near_vt = near_duplicate_pairs(val_h, train_h, threshold=threshold)
    near_tv = near_duplicate_pairs(train_h, val_h, threshold=threshold).rename(columns={
        "query_filepath": "ref_filepath", "query_label": "ref_label",
        "ref_filepath": "query_filepath", "ref_label": "query_label"})
    near = (pd.concat([near_vt, near_tv[near_vt.columns]], ignore_index=True)
            .sort_values(["hamming", "query_filepath", "ref_filepath"])
            .drop_duplicates(["query_filepath", "ref_filepath"]).reset_index(drop=True))
    near["hamming"] = near["hamming"].astype(int)
    within_train = near_duplicate_pairs(train_h, train_h, threshold=threshold, same_set=True)
    within_val = near_duplicate_pairs(val_h, val_h, threshold=threshold, same_set=True)

    def n_conflict(df, a="query_label", b="ref_label"):
        return int((df[a] != df[b]).sum()) if len(df) else 0

    summary = {
        "threshold_hamming": threshold,
        "n_train": int(len(train_h)),
        "n_val": int(len(val_h)),
        "train_val_exact_file_pairs": int(len(exact_file)),
        "train_val_exact_pixel_pairs": int(len(exact_pixel)),
        "train_val_near_pairs": int(len(near)),
        "val_images_with_near_duplicate_in_train": int(near["query_filepath"].nunique()) if len(near) else 0,
        "train_val_near_pairs_with_different_label": n_conflict(near),
        "within_train_near_pairs": int(len(within_train)),
        "within_val_near_pairs": int(len(within_val)),
    }
    return {
        "summary": summary,
        "train_val_exact_file": exact_file,
        "train_val_exact_pixel": exact_pixel,
        "train_val_near": near,
        "within_train_near": within_train,
        "within_val_near": within_val,
    }
