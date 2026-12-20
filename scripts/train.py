"""Train one configuration.

    python scripts/train.py --config configs/base.yaml
    python scripts/train.py --config configs/smoke.yaml --set data.train_dir=/path/to/train
    python scripts/train.py --config configs/base.yaml --set train.epochs=5 --set seed=1
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.training import fit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, dotted keys, repeatable")
    ap.add_argument("--run-dir", default=None, help="explicit output directory (default: timestamped)")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    fit(cfg, run_dir=args.run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
