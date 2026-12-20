"""Create a tiny synthetic dataset (coloured shapes, NOT plants) with the Kaggle
folder layout, so the pipeline can be smoke-tested locally without downloading
the real data.

    python scripts/make_synthetic_data.py --out data/synthetic --per-class 10
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from plant_seedlings.data.synthetic import make_synthetic_dataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = make_synthetic_dataset(args.out, images_per_class=args.per_class, size=args.size, seed=args.seed)
    print(f"[saved] {root / 'train'}  ({args.per_class} images x 12 classes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
