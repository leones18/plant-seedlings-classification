"""PIPELINE TEST ONLY: stand-in for the Phase-4b backup, built from the verified Phase-3 balanced runs (B1-B4 -> L1-L4) with consistent
label-smoothing records, fake validation logits (derived from the saved predictions) and fake recovered reference logits for the real
reference runs (A2, C0). The results are NOT Phase-4b results and never leave the scratch folder.
Usage: python fake_tree_for_ls_pipeline_test.py <repo> <scratch dir>"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
spec = importlib.util.spec_from_file_location("v4", repo / "scripts/verify_phase4_results.py"); V4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V4)
from plant_seedlings import ext_stats, extension as ext, phase4ls as ls

backup = repo / "results/kaggle_backup"
ext_dirs = [repo / "results/kaggle_backup_phase3_extension" / f"{n}_{v}" / "kaggle_output" for n, v in (("efficientnet_b0", "v2"), ("convnext_tiny", "v1"))]
shutil.rmtree(S, ignore_errors=True)
SOURCE = {"L1": "B1", "L2": "B2", "L3": "B3", "L4": "B4"}
TAG = {"efficientnet_b0": "efficientnet_b0_ls_v1", "convnext_tiny": "convnext_tiny_ls_v1"}


def fake_logits(pred_idx: np.ndarray, prob_max: np.ndarray, rng) -> np.ndarray:
    """float32 logits whose argmax is the saved prediction and whose top probability is the saved prob_max."""
    n, k = len(pred_idx), 12
    p = np.zeros((n, k))
    for i in range(n):
        pm = min(float(prob_max[i]), 1 - 1e-6)
        rest = rng.dirichlet(np.ones(k - 1) * 0.5) * (1 - pm)
        if rest.max() >= pm:  # keep the saved prediction the arg max
            rest = np.full(k - 1, (1 - pm) / (k - 1))
        others = [j for j in range(k) if j != pred_idx[i]]
        p[i, pred_idx[i]] = pm
        p[i, others] = rest
    return np.log(p).astype(np.float32)


def nll(z: np.ndarray, y: np.ndarray) -> float:
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean())


rng = np.random.default_rng(0)
manifest_entries = {m: [] for m in TAG}
for model in TAG:
    old, new = ext_stats.original_dirs(backup, model), ext_stats.extension_dirs(ext_dirs, model)
    out = S / TAG[model] / "kaggle_output/outputs_p4ls"
    for arm in ls.arms_of(model):
        for seed in range(10):
            src = (old[SOURCE[arm]] if seed < 3 else new[SOURCE[arm]])[seed]
            dst = out / "runs" / arm / model / src.name
            shutil.copytree(src, dst, copy_function=shutil.copyfile, ignore=shutil.ignore_patterns("run_complete.json", "balancing.json", "train_class_counts.csv"))
            cfg = yaml.safe_load((dst / "config.yaml").read_text())
            cfg.pop("balancing", None); cfg["experiment_name"] = Path(ls.ARMS[arm][1]).stem
            cfg["train"]["label_smoothing"] = ls.EPSILONS[arm]; cfg["output"]["save_val_logits"] = True
            mixing = ls.REFERENCE_MIXING[model]
            cfg.pop("mixing", None)
            if mixing:
                cfg["mixing"] = dict(mixing)
            (dst / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            m = json.loads((dst / "metrics.json").read_text()); m.pop("balancing", None); m["label_smoothing"] = ls.EPSILONS[arm]
            man = json.loads((dst / "split_manifest.json").read_text()); idx = man["class_to_idx"]
            pred = pd.read_csv(dst / "val_predictions.csv")
            z = fake_logits(pred["pred"].map(idx).to_numpy(), pred["prob_max"].to_numpy(), rng)
            np.save(dst / "val_logits.npy", z)
            m["val_loss"] = nll(z, pred["true"].map(idx).to_numpy())
            h = pd.read_csv(dst / "history.csv"); h.loc[h.epoch == m["best_epoch"], "val_loss"] = m["val_loss"]; h.to_csv(dst / "history.csv", index=False)
            if mixing:
                m["mixing"] = mixing["method"]
                (dst / "mixing.json").write_text(json.dumps({**mixing, "label_smoothing": ls.EPSILONS[arm]}))
                rows = V4.replay(seed, mixing["method"], m["epochs_run"])
                pd.DataFrame([{"epoch": i + 1, **r} for i, r in enumerate(rows)]).to_csv(dst / "train_mixing.csv", index=False)
            (dst / "metrics.json").write_text(json.dumps(m))
            import torch  # the checkpoint embeds the configuration of its run
            ck = torch.load(dst / "best.pt", map_location="cpu", weights_only=True); ck["config"] = cfg; torch.save(ck, dst / "best.pt")
            ext.write_marker(dst, {"model": model, "arm": arm, "seed": seed, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    # recovered logits of the REAL reference runs (fake values, consistent with the saved predictions)
    import importlib
    ref_arm = ls.reference_of(model)
    if model == "efficientnet_b0":
        ref_dirs = {s: repo / "results/kaggle_backup_phase4/efficientnet_b0_v3/kaggle_output/outputs_p4/runs/A2/efficientnet_b0" / f"lr0.001_seed{s}" for s in range(10)}
    else:
        ref_dirs = {**old["C0"], **new["C0"]}
    for seed, d in ref_dirs.items():
        pred = pd.read_csv(d / "val_predictions.csv"); idx = json.loads((d / "split_manifest.json").read_text())["class_to_idx"]
        z = fake_logits(pred["pred"].map(idx).to_numpy(), pred["prob_max"].to_numpy(), rng)
        t = out / "reference_logits" / ref_arm / model / f"seed{seed}"; t.mkdir(parents=True)
        np.save(t / "val_logits.npy", z)
        manifest_entries[model].append({"arm": ref_arm, "model": model, "seed": seed, "run_dir": str(d), "checkpoint_sha256": ext.sha256(d / "best.pt"),
                                        "saved_predictions_sha256": ext.sha256(d / "val_predictions.csv"), "logits_file": str((t / "val_logits.npy").relative_to(out)),
                                        "logits_sha256": ext.sha256(t / "val_logits.npy"), "label_flips": 0, "n_val": 950, "max_prob_max_difference": float(np.abs(np.exp(z.astype(np.float64)).max(1) / np.exp(z.astype(np.float64)).sum(1) - pred["prob_max"].to_numpy()).max()),
                                        "same_validation_files": True, "ok": True, "true_labels_ok": True})
    (out / "reference_logits_manifest.json").write_text(json.dumps({"model": model, "reference_arm": ref_arm, "inference": "FAKE (pipeline test)", "all_ok": True,
                                                                     "runs": manifest_entries[model]}, indent=2))
print("fake tree written to", S)
