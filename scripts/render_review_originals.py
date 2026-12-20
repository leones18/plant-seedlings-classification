"""Export the pinned review pairs as ORIGINAL files for the manual review (run on Kaggle).

    python scripts/render_review_originals.py --review-pairs configs/review_pairs.csv \
        --out outputs/review_originals \
        [--embeddings outputs/leakage/embeddings.npy --index outputs/leakage/embeddings_index.csv]

`configs/review_pairs.csv` pins every pair (image A and B). Each source PNG is copied
byte-for-byte (no resizing, no re-encoding) to <out>/images/<review_id>_<A|B>__<class>__<file>.
Also written: manifest_images.csv (SHA-256, bytes, width, height per image), manifest_pairs.csv
(ncc/mae of duplicate candidates and, with --embeddings, the DINOv2 cosine recomputed in this run)
and summary.json. Exit code 2 if any source file is missing. Labels and data are never modified.
Verify and view locally with scripts/build_review_page.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from plant_seedlings.data.discovery import resolve_train_dir
from plant_seedlings.data.review_export import export_review_originals, load_review_pairs, sha256_file


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--review-pairs", default="configs/review_pairs.csv")
    ap.add_argument("--embeddings", default=None, help="embeddings.npy of this run (optional cross-check)")
    ap.add_argument("--index", default=None, help="embeddings_index.csv belonging to --embeddings")
    ap.add_argument("--out", default="outputs/review_originals")
    args = ap.parse_args()

    root = resolve_train_dir(args.train_dir)
    pairs = load_review_pairs(args.review_pairs)
    emb = files = None
    if args.embeddings and Path(args.embeddings).exists():
        emb = np.load(args.embeddings, allow_pickle=False).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
        files = pd.read_csv(args.index)["filepath"].tolist()
    summary = export_review_originals(pairs, root, args.out, sha256_file(args.review_pairs), emb, files)
    print(json.dumps(summary, indent=2))
    print(pd.read_csv(Path(args.out) / "manifest_pairs.csv").to_string(index=False))
    if summary["missing"]:
        print(f"[ERROR] {len(summary['missing'])} source files missing")
        return 2
    print(f"[saved] {summary['n_images_written']} original files for {summary['n_pairs']} pairs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
