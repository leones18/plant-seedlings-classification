"""Duplicate-aware split by *minimal repair* of the stratified base split.

Instead of re-drawing the whole split (which would make it incomparable to
the base split), only the duplicate groups that cross train/val are fixed:

1. Every group that has members on both sides is moved completely to the side
   that already holds the majority of its members (tie -> train).
2. For every image that changed side, one *singleton* image (member of no
   duplicate group) of the **same class** is moved in the opposite direction,
   chosen with a seeded RNG from the sorted candidate list. Images listed in
   `swap_exclusions` (e.g. images with a very similar partner elsewhere in
   the data set) are never used for this swap, so the rebalancing cannot
   create new suspicious train/val pairs.

Result: no group crosses the split, train/val sizes and the per-class counts
are exactly those of the base split, and the number of changed images is
minimal and fully listed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .splits import SplitIntegrityError, check_disjoint


def groups_from_edges(filepaths, edges: pd.DataFrame) -> dict[str, str]:
    """Connected components of the edge graph. Group key = smallest filepath of the component.

    Files without edges are their own group (key = own filepath).
    """
    parent = {fp: fp for fp in filepaths}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(edges["filepath_a"], edges["filepath_b"]):
        if a not in parent or b not in parent:
            raise SplitIntegrityError(f"edge references unknown file: {a} / {b}")
        ra, rb = find(a), find(b)
        if ra != rb:
            # keep the lexicographically smaller root -> key independent of edge order
            parent[max(ra, rb)] = min(ra, rb)
    return {fp: find(fp) for fp in parent}


def crossing_groups(train_df: pd.DataFrame, val_df: pd.DataFrame, group_of: dict[str, str]) -> list[str]:
    tg = {group_of[p] for p in train_df["filepath"]}
    vg = {group_of[p] for p in val_df["filepath"]}
    return sorted(tg & vg)


def repair_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    group_of: dict[str, str],
    seed: int = 42,
    swap_exclusions=frozenset(),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (new_train, new_val, changes). See module docstring."""
    swap_exclusions = frozenset(swap_exclusions)
    all_df = pd.concat([train_df, val_df], ignore_index=True)
    side = dict(zip(all_df["filepath"], all_df["split"]))
    label = dict(zip(all_df["filepath"], all_df["label"]))
    members: dict[str, list[str]] = {}
    for fp in sorted(all_df["filepath"]):
        members.setdefault(group_of[fp], []).append(fp)

    changes = []
    net = {}  # class -> (#moved val->train) - (#moved train->val)
    for g in crossing_groups(train_df, val_df, group_of):
        ms = members[g]
        n_train = sum(side[m] == "train" for m in ms)
        target = "train" if n_train >= len(ms) - n_train else "val"
        for m in ms:
            if side[m] != target:
                changes.append({"filepath": m, "label": label[m], "old_split": side[m], "new_split": target,
                                "reason": "duplicate_group", "group": g, "group_size": len(ms)})
                net[label[m]] = net.get(label[m], 0) + (1 if target == "train" else -1)
                side[m] = target

    rng = np.random.default_rng(seed)
    for cls in sorted(net):
        need = net[cls]
        if need == 0:
            continue
        source = "train" if need > 0 else "val"  # need > 0: val lost images of cls -> refill from train
        target = "val" if need > 0 else "train"
        cands = sorted(fp for fp, s in side.items()
                       if s == source and label[fp] == cls and len(members[group_of[fp]]) == 1
                       and fp not in swap_exclusions)
        if len(cands) < abs(need):
            raise SplitIntegrityError(f"not enough singleton images of class {cls!r} to rebalance")
        for fp in rng.choice(cands, size=abs(need), replace=False):
            fp = str(fp)
            changes.append({"filepath": fp, "label": cls, "old_split": source, "new_split": target,
                            "reason": "rebalance", "group": fp, "group_size": 1})
            side[fp] = target

    out = all_df.copy()
    out["split"] = out["filepath"].map(side)
    new_train = out[out["split"] == "train"].sort_values(["label", "filepath"]).reset_index(drop=True)
    new_val = out[out["split"] == "val"].sort_values(["label", "filepath"]).reset_index(drop=True)
    changes_df = pd.DataFrame(changes, columns=["filepath", "label", "old_split", "new_split", "reason",
                                                "group", "group_size"])

    check_disjoint(new_train, new_val)
    if crossing_groups(new_train, new_val, group_of):
        raise SplitIntegrityError("duplicate groups still cross the split after repair")
    for old, new in ((train_df, new_train), (val_df, new_val)):
        if not old["label"].value_counts().sort_index().equals(new["label"].value_counts().sort_index()):
            raise SplitIntegrityError("per-class counts changed during repair")
    return new_train, new_val, changes_df


def compare_splits(old_train, old_val, new_train, new_val) -> pd.DataFrame:
    """Per-class comparison of two splits (counts and number of images that changed side)."""
    old_side = dict(zip(pd.concat([old_train, old_val])["filepath"], pd.concat([old_train, old_val])["split"]))
    rows = []
    for cls in sorted(set(old_train["label"]) | set(old_val["label"])):
        nv = new_val[new_val["label"] == cls]
        nt = new_train[new_train["label"] == cls]
        rows.append({
            "label": cls,
            "old_train": int((old_train["label"] == cls).sum()),
            "old_val": int((old_val["label"] == cls).sum()),
            "new_train": len(nt),
            "new_val": len(nv),
            "moved_to_val": int(sum(old_side[p] == "train" for p in nv["filepath"])),
            "moved_to_train": int(sum(old_side[p] == "val" for p in nt["filepath"])),
        })
    return pd.DataFrame(rows)
