"""List images with a near-identical partner (embedding cosine) as swap exclusions.

    python scripts/build_swap_exclusions.py --embeddings outputs/leakage/embeddings.npy \
        --index outputs/leakage/embeddings_index.csv --threshold 0.95 --out configs/swap_exclusions.csv

Input are the frozen embeddings written by check_leakage.py (loaded with
allow_pickle=False). An image is listed if its nearest other image - in any
split and any class - has cosine >= threshold. High similarity is NOT proof
that two photos show the same plant; the list only keeps make_group_split.py
from moving such images next to their partner while rebalancing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from plant_seedlings.data.similarity import exclusions_digest, high_similarity_images


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--index", required=True, help="CSV with filepath,label in the row order of the embeddings")
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--out", default="configs/swap_exclusions.csv")
    args = ap.parse_args()

    emb = np.load(args.embeddings, allow_pickle=False).astype(np.float32)
    index = pd.read_csv(args.index)
    if len(index) != len(emb):
        print(f"[ERROR] {len(index)} index rows but {len(emb)} embeddings")
        return 1
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
    table = high_similarity_images(emb, index["filepath"], index["label"], args.threshold)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    meta = {"threshold": args.threshold, "n_images": int(len(index)), "n_excluded": int(len(table)),
            "digest_sha256": exclusions_digest(table["filepath"]),
            "embeddings_file": Path(args.embeddings).name,
            "per_class": table["label"].value_counts().sort_index().to_dict()}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[saved] {out}: {len(table)} of {len(index)} images with a partner at cos >= {args.threshold}")
    print(f"digest : {meta['digest_sha256']}")
    print(pd.Series(meta["per_class"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
