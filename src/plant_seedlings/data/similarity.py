"""Embedding-based neighbour analysis between train and val (diagnostic only).

Purpose: find candidate *repeated recordings of the same plant* - images that
are not pixel duplicates (other day, plant grew, slightly moved) and are
therefore invisible to dHash. A pretrained, frozen backbone (default: DINOv2
ViT-S/14, trained for instance-level similarity without labels) embeds every
image; cosine similarities between val and train images are analysed.

What this can and cannot show:
* High similarity is *consistent with* the same plant/box, but is not proof:
  young seedlings of one species on the same soil look alike.
* Low similarity does not exclude the same plant (strong growth between
  recordings changes appearance a lot).
* Without plant/box IDs the leakage cannot be quantified exactly; the
  outputs are meant for visual inspection and for an honest limitation
  statement in the report. The split is NOT changed automatically.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import PlantSeedlingsDataset


@torch.no_grad()
def compute_embeddings(model, df: pd.DataFrame, root: str | Path, transform, device: torch.device,
                       batch_size: int = 64, num_workers: int = 2) -> np.ndarray:
    ds = PlantSeedlingsDataset(df, root, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval().to(device)
    feats = []
    for x, _ in loader:
        f = model(x.to(device)).float()
        feats.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(feats).numpy()


def topk_neighbors(query: np.ndarray, ref: np.ndarray, k: int = 5, exclude_self: bool = False,
                   chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Cosine top-k (embeddings must be L2-normalised). Returns (sims, indices), each (n_query, k)."""
    r = torch.from_numpy(ref)
    sims, idx = [], []
    for start in range(0, len(query), chunk):
        s = torch.from_numpy(query[start:start + chunk]) @ r.T
        if exclude_self:
            rows = torch.arange(s.shape[0])
            s[rows, rows + start] = -2.0
        v, i = s.topk(min(k, r.shape[0]), dim=1)
        sims.append(v.numpy())
        idx.append(i.numpy())
    return np.concatenate(sims), np.concatenate(idx)


def high_similarity_images(emb: np.ndarray, filepaths, labels, threshold: float = 0.95) -> pd.DataFrame:
    """Images whose nearest *other* image (any split, any class) has cosine >= threshold.

    Split-independent by construction, so the list can be pinned once and reused
    as swap exclusions for repair_split (a re-photographed plant must not be
    moved next to its partner by the rebalancing step).
    """
    filepaths, labels = np.asarray(filepaths), np.asarray(labels)
    sims, idx = topk_neighbors(emb, emb, k=1, exclude_self=True)
    s, j = sims[:, 0], idx[:, 0]
    keep = s >= threshold
    out = pd.DataFrame({"filepath": filepaths[keep], "label": labels[keep], "max_cos": s[keep].round(4),
                        "nn_filepath": filepaths[j[keep]], "nn_label": labels[j[keep]]})
    return out.sort_values("filepath").reset_index(drop=True)


def exclusions_digest(filepaths) -> str:
    """SHA-256 of the sorted exclusion list (pinned next to the split fingerprint)."""
    return hashlib.sha256("\n".join(sorted(map(str, filepaths))).encode("utf-8")).hexdigest()


def strict_val_subset(emb: np.ndarray, filepaths, train_df: pd.DataFrame, val_df: pd.DataFrame,
                      threshold: float = 0.95) -> pd.DataFrame:
    """Every val image with its nearest train image; `strict` = nearest train cosine < threshold.

    `emb` rows correspond to `filepaths` (L2-normalised). The strict subset is a
    pre-registered, more conservative evaluation set: it drops val images that
    have a very similar train image (possible repeat recording of the same plant).
    """
    pos = {f: i for i, f in enumerate(map(str, filepaths))}
    tr = emb[[pos[f] for f in train_df["filepath"]]]
    va = emb[[pos[f] for f in val_df["filepath"]]]
    sims, idx = topk_neighbors(va, tr, k=1)
    out = val_df[["filepath", "label"]].reset_index(drop=True).copy()
    out["nn_train_cos"] = sims[:, 0].round(4)
    out["nn_train_filepath"] = train_df["filepath"].to_numpy()[idx[:, 0]]
    out["strict"] = out["nn_train_cos"] < threshold
    return out


def neighbor_table(val_df: pd.DataFrame, train_df: pd.DataFrame, sims: np.ndarray, idx: np.ndarray) -> pd.DataFrame:
    rows = []
    tr_fp, tr_lbl = train_df["filepath"].to_numpy(), train_df["label"].to_numpy()
    for i, (fp, lbl) in enumerate(zip(val_df["filepath"], val_df["label"])):
        for rank in range(sims.shape[1]):
            j = idx[i, rank]
            rows.append({"val_filepath": fp, "val_label": lbl, "rank": rank + 1,
                         "train_filepath": tr_fp[j], "train_label": tr_lbl[j], "cosine": float(sims[i, rank])})
    return pd.DataFrame(rows)


def threshold_table(nn1: pd.DataFrame, reference_max: np.ndarray, thresholds) -> pd.DataFrame:
    """Per threshold: how many val images have a train neighbour above it, and label agreement among them.

    `reference_max` = nearest-neighbour similarity of train images to *other*
    train images - the same statistic inside one side of the split, as a reference.
    """
    rows = []
    for t in thresholds:
        sel = nn1[nn1["cosine"] >= t]
        rows.append({
            "threshold": t,
            "val_images_with_train_nn_above": int(len(sel)),
            "fraction_of_val": float(len(sel) / max(len(nn1), 1)),
            "nn_same_label_fraction": float((sel["val_label"] == sel["train_label"]).mean()) if len(sel) else None,
            "train_images_with_other_train_nn_above_fraction": float((reference_max >= t).mean()),
        })
    return pd.DataFrame(rows)


def components_above(emb: np.ndarray, filepaths, threshold: float, k: int = 10) -> np.ndarray:
    """Connected components of the k-NN graph restricted to cosine >= threshold. Returns a component id per row."""
    sims, idx = topk_neighbors(emb, emb, k=k, exclude_self=True)
    n = len(emb)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for s, j in zip(sims[i], idx[i]):
            if s >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])


def component_stats(comp: np.ndarray, split: np.ndarray, labels: np.ndarray) -> dict:
    df = pd.DataFrame({"c": comp, "split": split, "label": labels})
    g = df.groupby("c")
    size = g.size()
    crossing = g["split"].nunique() > 1
    mixed = g["label"].nunique() > 1
    multi = size > 1
    return {
        "n_components_size_gt1": int(multi.sum()),
        "images_in_components_size_gt1": int(size[multi].sum()),
        "largest_component": int(size.max()),
        "components_crossing_split": int((crossing & multi).sum()),
        "val_images_in_crossing_components": int(df[df["c"].isin(size[crossing].index) & (df["split"] == "val")].shape[0]),
        "components_with_mixed_labels": int((mixed & multi).sum()),
    }
