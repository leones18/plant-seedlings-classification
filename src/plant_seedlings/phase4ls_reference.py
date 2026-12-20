"""Phase 4b: the 20 REFERENCE runs (A2 for EfficientNet-B0, C0 for ConvNeXt-Tiny, seeds 0-9) are not retrained. They are located in the
attached outputs of the earlier notebooks, their checkpoints are recorded by SHA-256, and their unmodified validation logits (which
the earlier runs did not store) are recovered by deterministic inference of the saved best.pt with the code path of the training
final evaluation. Nothing of a reference run is modified; the logits go into a NEW folder:

    <out>/reference_logits/<ref_arm>/<model>/seed<N>/val_logits.npy      float32 [950, 12], row order of the run's val_predictions.csv
    <out>/reference_logits_manifest.json                                 per seed: checkpoint / predictions / logits SHA-256, flips, probability difference
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import extension as ext
from . import phase4 as p4
from . import phase4ls as p4ls
from .config import apply_overrides
from .phase3 import ARCHITECTURES

SEEDS = p4.SEEDS
ORIGINAL = ext.ORIGINAL_SEEDS  # seeds 0-2 of the baselines are the Phase-2 runs (layout runs/<model>/lr<lr>_seed<N>, no marker)
IGNORED = {"device"}
FILES = ("best.pt", "val_predictions.csv", "metrics.json", "config.yaml")


def reference_dir(out, model: str, seed: int) -> Path:
    return Path(out) / "reference_logits" / p4ls.reference_of(model) / model / f"seed{seed}"


def find_reference_runs(roots, baseline_runs, model: str, seeds=SEEDS) -> dict[int, list[Path]]:
    """seed -> candidate directories of the reference run (marker-verified; A2 and C0 seeds 3-9 carry a marker, C0 seeds 0-2 are the
    Phase-2 runs found through `baseline_runs`)."""
    arm, lr = p4ls.reference_of(model), ARCHITECTURES[model]["lr"]
    out = {}
    for seed in seeds:
        if arm == "C0" and seed in ORIGINAL:
            d = Path(baseline_runs) / model / f"lr{lr:g}_seed{seed}"
            out[seed] = [d] if (d / "metrics.json").is_file() else []
        else:
            out[seed] = [c for c in ext.find_candidates(roots, model, arm, seed) if not ext.verify_marker(c, model, arm, seed)]
    return out


def unique_runs(found: dict[int, list[Path]]) -> dict[int, Path]:
    """One directory per seed; several copies (an output attached twice) must have identical checkpoints and predictions."""
    out = {}
    for seed, dirs in found.items():
        if dirs:
            if len({ext.sha256(d / "best.pt") + ext.sha256(d / "val_predictions.csv") for d in dirs}) > 1:
                raise ValueError(f"seed {seed}: several different reference runs")
            out[seed] = dirs[0]
    return out


def reference_gate(repo, model: str, roots, baseline_runs, device: str = "cuda", extra=(), seeds=SEEDS, fingerprint: str = ext.FINGERPRINT) -> list[dict]:
    """The reference runs exist (seeds 0-9), carry the expected configuration and the split, and have the files the recovery needs."""
    arm, checks = p4ls.reference_of(model), []
    try:
        runs = unique_runs(find_reference_runs(roots, baseline_runs, model, seeds))
    except ValueError as e:
        return [ext.check(f"reference {arm}: unique runs", False, str(e))]
    missing = [s for s in seeds if s not in runs]
    checks.append(ext.check(f"reference {arm} ({model}): runs of all seeds present in the attached inputs", not missing, f"missing seeds {missing}" if missing else f"{len(runs)} runs"))
    for seed, d in runs.items():
        problems = [f for f in FILES if not (d / f).is_file()]
        if not problems:
            m = json.loads((d / "metrics.json").read_text())
            cfg = yaml.safe_load((d / "config.yaml").read_text())
            want = p4.resolved_config(repo, model, arm, seed, device, extra) if arm == "A2" else ext.resolved_config(repo, model, arm, seed, device, extra)
            # machine-dependent keys (paths, device) are not part of the comparison
            diff = {k: v for k, v in ext.differences(cfg, want).items()
                    if k not in IGNORED and not k.startswith(("data.train_dir", "data.split_dir", "output.root"))}
            if (m["model"], m["seed"], m["split_fingerprint"]) != (model, seed, fingerprint):
                problems.append("identity/split")
            if diff:
                problems.append(f"configuration differs: {diff}")
        checks.append(ext.check(f"reference {arm} seed {seed}: files, identity, split and configuration",
                                not problems, problems or f"best.pt sha256 {ext.sha256(d / 'best.pt')[:16]}"))
    return checks


def recover_logits(repo, model: str, roots, baseline_runs, out, device: str = "cuda", extra=(), seeds=SEEDS) -> dict:
    """Deterministic inference of each reference checkpoint; returns (and writes) the manifest."""
    import torch

    from .data.dataloaders import build_dataloaders
    from .device import get_device
    from .models import build_model
    from .seed import set_seed
    from .training.callbacks import load_checkpoint
    from .training.engine import predict

    arm, dev = p4ls.reference_of(model), get_device(device)
    runs = unique_runs(find_reference_runs(roots, baseline_runs, model, seeds))
    entries, checks = [], []
    absent = [s for s in seeds if s not in runs]
    if absent:
        raise FileNotFoundError(f"no verified reference run {arm} ({model}) for seeds {absent} in the searched folders")
    for seed in seeds:
        run = runs[seed]
        cfg = apply_overrides(yaml.safe_load((run / "config.yaml").read_text()), [f"device={device}", *extra])
        if not Path(cfg["data"]["split_dir"]).is_absolute():
            cfg["data"]["split_dir"] = str(Path(repo) / cfg["data"]["split_dir"])
        set_seed(cfg["seed"], deterministic=cfg["train"].get("deterministic", False))  # as at the start of the original run
        data = build_dataloaders(cfg, dev)
        net = build_model({**cfg["model"], "pretrained": False}, len(data.class_names)).to(dev)
        load_checkpoint(run / "best.pt", net, map_location=dev)
        amp = bool(cfg["train"].get("amp", False)) and dev.type == "cuda"
        _, y_true, y_pred, probs, logits = predict(net, data.val_loader, dev, None, amp, return_logits=True)
        saved = pd.read_csv(run / "val_predictions.csv")
        same_files = saved["filepath"].tolist() == data.val_df["filepath"].tolist()
        flips = sum(a != b for a, b in zip(saved["pred"], [data.class_names[i] for i in y_pred])) if same_files else len(saved)
        pdiff = float(np.abs(saved["prob_max"].to_numpy() - probs.max(1)).max()) if same_files else float("inf")
        target = reference_dir(out, model, seed)
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "val_logits.npy", logits.astype(np.float32))
        ok = same_files and flips <= ext.REEVAL_MAX_FLIPS and pdiff <= ext.REEVAL_MAX_PROB_DIFF
        entries.append({"arm": arm, "model": model, "seed": seed, "run_dir": str(run), "checkpoint_sha256": ext.sha256(run / "best.pt"),
                        "saved_predictions_sha256": ext.sha256(run / "val_predictions.csv"), "logits_file": str((target / "val_logits.npy").relative_to(out)),
                        "logits_sha256": ext.sha256(target / "val_logits.npy"), "label_flips": int(flips), "n_val": len(saved),
                        "max_prob_max_difference": pdiff, "same_validation_files": bool(same_files), "ok": bool(ok),
                        "true_labels_ok": [data.class_names[i] for i in y_true] == saved["true"].tolist()})
        checks.append(ext.check(f"reference {arm} seed {seed}: recovered logits reproduce the saved predictions "
                                f"(at most {ext.REEVAL_MAX_FLIPS} different labels, top probability within {ext.REEVAL_MAX_PROB_DIFF})", ok,
                                f"{flips} of {len(saved)} labels differ, largest probability difference {pdiff:.2e}"))
        del net, data
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    manifest = {"model": model, "reference_arm": arm, "inference": "engine.predict(return_logits=True), amp as in the run config, batch order of the "
                "pinned validation set; no retraining", "all_ok": all(e["ok"] and e["true_labels_ok"] for e in entries), "runs": entries}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "reference_logits_manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"manifest": manifest, "checks": checks}
