"""Pre-registered strict validation subset: val images without a very similar train image.

    python scripts/build_strict_val_subset.py --split-dir splits/v2_grouped \
        --embeddings outputs/leakage/embeddings.npy --index outputs/leakage/embeddings_index.csv \
        --threshold 0.95 [--out <split-dir>/val_strict.csv]

Writes every val image with its nearest train cosine and a `strict` flag
(nearest train cosine < threshold) plus a small JSON with counts and digest.
The threshold is fixed BEFORE any model is evaluated; models are reported on
the full val set and on the strict subset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from plant_seedlings.data.similarity import exclusions_digest, strict_val_subset
from plant_seedlings.data.splits import load_split


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    train_df, val_df, manifest = load_split(args.split_dir)
    emb = np.load(args.embeddings, allow_pickle=False).astype(np.float32)
    index = pd.read_csv(args.index)
    if len(index) != len(emb):
        print(f"[ERROR] {len(index)} index rows but {len(emb)} embeddings")
        return 1
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
    table = strict_val_subset(emb, index["filepath"], train_df, val_df, args.threshold)

    out = Path(args.out) if args.out else Path(args.split_dir) / "val_strict.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    strict = table[table["strict"]]
    meta = {"split_fingerprint": manifest["fingerprint_sha256"], "threshold": args.threshold,
            "n_val": int(len(table)), "n_strict": int(len(strict)),
            "strict_digest_sha256": exclusions_digest(strict["filepath"]),
            "per_class": {c: {"val": int((table["label"] == c).sum()), "strict": int((strict["label"] == c).sum())}
                          for c in sorted(table["label"].unique())}}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[saved] {out}: {len(strict)} of {len(table)} val images have no train neighbour "
          f"with cos >= {args.threshold}")
    print(pd.DataFrame(meta["per_class"]).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
