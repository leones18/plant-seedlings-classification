"""GPU memory and speed probe for one or more configs (random data, random weights, nothing is saved).

    python scripts/probe_model.py configs/phase2/e3_efficientnet_b0.yaml configs/phase2/e4_convnext_tiny.yaml [--out probe.json]

Exit code 1 if a model does not fit into memory (out-of-memory is reported, not hidden).
"""
from __future__ import annotations

import argparse
import json
import sys

import _bootstrap  # noqa: F401

from plant_seedlings.config import load_config
from plant_seedlings.training.probe import probe_model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results, rc = [], 0
    for path in args.configs:
        try:
            r = probe_model(load_config(path), steps=args.steps, device=args.device)
        except RuntimeError as e:  # includes CUDA out of memory
            r, rc = {"config": path, "error": str(e).splitlines()[0]}, 1
        results.append(r)
        print(json.dumps(r))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    return rc


if __name__ == "__main__":
    sys.exit(main())
