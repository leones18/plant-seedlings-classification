"""Verify the checkpoint of a smoke run in a fresh process (see plant_seedlings/reload_check.py for the rules).

    python scripts/phase3_reload_check.py --run <run dir> --capture <capture dir> --out <dir>

Evaluates best.pt under the conditions of the original evaluation, records original and reloaded logits and
probabilities, lists every differing prediction and its effect on the metrics. Two further evaluations are only
reported, not judged: a repetition in the same process, and one with cudnn.benchmark = False (the setting under which
the earlier smoke test reloaded). Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
import yaml

from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.device import get_device
from plant_seedlings.models import build_model
from plant_seedlings.reload_check import (compare_evaluations, condition_checks, eval_conditions, evaluate_logits,
                                          integrity_checks, passed, record_checks, softmax)
from plant_seedlings.seed import set_seed
from plant_seedlings.training.callbacks import load_checkpoint
from plant_seedlings.training.engine import predict
from plant_seedlings.training.subset_eval import load_subset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default=str(_bootstrap.REPO_ROOT / "configs" / "val_strict_subset.csv"))
    args = ap.parse_args()
    run, capture, out = Path(args.run), Path(args.capture), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # the same steps fit() takes before its final evaluation
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if not Path(cfg["data"]["split_dir"]).is_absolute():
        cfg["data"]["split_dir"] = str(_bootstrap.REPO_ROOT / cfg["data"]["split_dir"])
    set_seed(cfg["seed"], deterministic=cfg["train"].get("deterministic", False))
    device = get_device(cfg.get("device", "auto"))
    amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
    data = build_dataloaders(cfg, device)
    model = build_model({**cfg["model"], "pretrained": False}, len(data.class_names)).to(device)
    load_checkpoint(run / "best.pt", model, map_location=device)

    checks = integrity_checks(capture, run, model) + record_checks(capture, run, data.class_names)
    info = json.loads((capture / "original.json").read_text())
    orig = np.load(capture / "original.npz", allow_pickle=False)
    _, reloaded = evaluate_logits(predict, model, data.val_loader, device, amp)
    conditions = eval_conditions(model, data.val_loader, device, amp)
    checks += condition_checks(info["conditions"], conditions)
    strict = load_subset(args.subset)
    filepaths = data.val_df["filepath"].tolist()
    labels = data.val_df["label_idx"].tolist()
    result = compare_evaluations(orig["logits"], reloaded, labels, filepaths, data.class_names, strict)
    checks += result.pop("checks")

    # reported only: repeatability within this process, and the setting of the earlier reload
    diagnostics = {}
    for name, benchmark in (("same process, repeated", torch.backends.cudnn.benchmark), ("cudnn.benchmark=False", False)):
        torch.backends.cudnn.benchmark = benchmark
        _, other = evaluate_logits(predict, model, data.val_loader, device, amp)
        reference = reloaded if name.startswith("same") else orig["logits"]
        diagnostics[name] = {"compared_with": "reloaded" if name.startswith("same") else "original",
                             "max_abs_logit_difference": float(np.abs(other - reference).max()),
                             "differing_predictions": int((other.argmax(1) != reference.argmax(1)).sum())}

    p0, p1 = softmax(orig["logits"]), softmax(reloaded)
    names = np.asarray(data.class_names)
    top = lambda p: np.sort(p, axis=1)
    pd.DataFrame({"filepath": filepaths, "true": names[labels], "pred_original": names[p0.argmax(1)],
                  "pred_reloaded": names[p1.argmax(1)], "prob_max_original": p0.max(1), "prob_max_reloaded": p1.max(1),
                  "margin_original": top(p0)[:, -1] - top(p0)[:, -2], "margin_reloaded": top(p1)[:, -1] - top(p1)[:, -2],
                  "max_logit_difference": np.abs(orig["logits"] - reloaded).max(1)}).to_csv(out / "evaluations.csv", index=False)
    np.savez_compressed(out / "logits_and_probabilities.npz", logits_original=orig["logits"], logits_reloaded=reloaded,
                        probabilities_original=p0.astype(np.float32), probabilities_reloaded=p1.astype(np.float32),
                        filepaths=np.asarray(filepaths, dtype=str), labels=np.asarray(labels),
                        class_names=np.asarray(data.class_names, dtype=str))
    status = "PASS" if passed(checks) else "FAIL"
    report = {"overall": status, "run": str(run), "checks": checks, **result, "diagnostics": diagnostics,
              "conditions": {"original": info["conditions"], "reloaded": conditions}}
    (out / "reload_check.json").write_text(json.dumps(report, indent=2))

    for c in checks:
        print(f"[{c['status']}] {c['check']}: {c['detail']}")
    print(f"conditions: cudnn benchmark={conditions['cudnn_benchmark']} deterministic={conditions['cudnn_deterministic']} "
          f"| {conditions['autocast_dtype']} | batch {conditions['batch_size']} | {conditions['n_images']} images")
    print(f"differing predictions: {len(result['mismatches'])}")
    for m in result["mismatches"]:
        print("  " + json.dumps(m))
    for key, fmt in (("original", "{:.6f}"), ("reloaded", "{:.6f}"), ("reloaded_minus_original", "{:+.6f}")):
        print(f"metrics {key:24s} " + " | ".join(f"{k} {fmt.format(v)}" for k, v in result["metrics"][key].items()))
    for name, d in diagnostics.items():
        print(f"diagnostic (not judged) {name}: largest logit difference {d['max_abs_logit_difference']:.6f}, "
              f"{d['differing_predictions']} differing predictions vs. {d['compared_with']}")
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} reload checks PASS -> {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
