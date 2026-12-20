"""Synthetic training smoke test of the four Phase-4b configurations with the unchanged scripts/train.py (CPU, synthetic images, 64 px,
4 epochs, 4 data-loader workers as in every notebook). Every run is checked with the run checks of the notebooks (incl. the label-smoothing
records and the validation logits); the output files are listed. Usage: python smoke_script.py <repo> <scratch>"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from plant_seedlings import extension as ext, phase4ls as p4ls
from plant_seedlings.calibration import calibration_metrics
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.training.subset_eval import evaluate_run
from plant_seedlings.utils.env import environment_info
shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True)
data = make_synthetic_dataset(S / "data", images_per_class=[16, 20, 18, 28, 14, 24, 30, 14, 24, 15, 22, 20], size=72) / "train"
splits = S / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
subset = S / "strict.csv"
pd.read_csv(splits / "val.csv").assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
extra = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
         "data.require_existing_split=true", "data.image_size=64", "model.pretrained=false", "train.epochs=4", "data.num_workers=4"]
env = environment_info()
rows = []
for model in ("efficientnet_b0", "convnext_tiny"):
    for arm in p4ls.arms_of(model):
        out = ext.run_dir(S / "runs", model, arm, 0)
        subprocess.run(p4ls.train_command(model, arm, 0, out, "cpu", extra), cwd=repo, check=True, capture_output=True, text=True)
        cfg = p4ls.resolved_config(repo, model, arm, 0, "cpu", extra)
        evaluate_run(out, subset)
        problems = p4ls.run_problems(out, model, arm, 0, cfg, env, man["fingerprint_sha256"], man["n_train"], man["n_val"])
        h = pd.read_csv(out / "history.csv"); m = json.loads((out / "metrics.json").read_text()); z = np.load(out / "val_logits.npy")
        pred = pd.read_csv(out / "val_predictions.csv")
        files = sorted(p.name for p in out.iterdir())
        row = {"arm": arm, "model": model, "epsilon": p4ls.EPSILONS[arm], "mixing": "cutmix" if p4ls.REFERENCE_MIXING[model] else "none",
               "epochs_run": m["epochs_run"], "run_checks": "PASS" if not problems else problems, "label_smoothing_in_metrics": m.get("label_smoothing"),
               "val_logits": {"shape": list(z.shape), "dtype": str(z.dtype), "finite": bool(np.isfinite(z).all())},
               "val_loss_is_unsmoothed_hard_nll": abs(m["val_loss"] - calibration_metrics(z, np.array([sorted(pred["true"].unique()).index(t) for t in pred["true"]]))["nll"]) < 1e-4,
               "train_loss_finite": bool(h.train_loss.map(float).apply(lambda v: v == v and abs(v) < 1e6).all()),
               "val_macro_f1": m["val_macro_f1"], "history_columns_as_baseline": list(h.columns) == ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1", "lr", "epoch_seconds"],
               "no_balancing_file": not (out / "balancing.json").exists(), "mixing_files_present": [f for f in ("mixing.json", "train_mixing.csv") if f in files],
               "output_files": files}
        rows.append(row); print({k: v for k, v in row.items() if k != "output_files"}, flush=True)
ok = all(r["run_checks"] == "PASS" and r["train_loss_finite"] and r["history_columns_as_baseline"] and r["no_balancing_file"] and r["val_logits"]["dtype"] == "float32"
         and r["val_logits"]["finite"] and r["label_smoothing_in_metrics"] == r["epsilon"] and (r["mixing_files_present"] == ["mixing.json", "train_mixing.csv"]) == (r["mixing"] == "cutmix")
         for r in rows)
(S / "smoke.json").write_text(json.dumps({"runs": rows, "overall": "PASS" if ok else "FAIL"}, indent=1))
print("SMOKE:", "PASS" if ok else "FAIL")
