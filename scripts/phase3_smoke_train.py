"""`train.py` for the smoke tests: the same `fit()` call, additionally recording what the reload check compares against
(state written to best.pt, logits and conditions of the final evaluation) into --capture.

    python scripts/phase3_smoke_train.py --config <config> --run-dir <dir> --capture <dir> [--set key=value ...]
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.reload_check import capturing, write_capture
from plant_seedlings.training import fit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--capture", required=True)
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    with capturing() as record:
        fit(cfg, run_dir=args.run_dir)
    write_capture(record, args.capture)
    print(f"[capture] original evaluation recorded in {args.capture}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
