"""Synthetic training smoke test of the four Phase-4 configurations with the unchanged scripts/train.py (CPU, synthetic
images, 64 px, 4 epochs, 4 data-loader workers as in every notebook). Every run is checked with the run checks of the
notebooks; the mixing records and the validation outputs are inspected. Usage: python smoke_script.py <repo> <scratch>"""
import json, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from plant_seedlings import extension as ext, phase4 as p4
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.utils.env import environment_info
shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True)
data = make_synthetic_dataset(S / "data", images_per_class=[16, 20, 18, 28, 14, 24, 30, 14, 24, 15, 22, 20], size=72) / "train"
splits = S / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
extra = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
         "data.require_existing_split=true", "data.image_size=64", "model.pretrained=false", "train.epochs=4", "data.num_workers=4"]
env = environment_info()
rows = []
for model in ("efficientnet_b0", "convnext_tiny"):
    for arm in p4.arms_of(model):
        out = ext.run_dir(S / "runs", model, arm, 0)
        subprocess.run(p4.train_command(model, arm, 0, out, "cpu", extra), cwd=repo, check=True, capture_output=True, text=True)
        cfg = p4.resolved_config(repo, model, arm, 0, "cpu", extra)
        # strict metrics are written by the notebook runner's follow-up evaluation
        from plant_seedlings.training.subset_eval import evaluate_run
        subset = S / "strict.csv"
        pd.read_csv(splits / "val.csv").assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
        evaluate_run(out, subset)
        problems = p4.run_problems(out, model, arm, 0, cfg, env, man["fingerprint_sha256"], man["n_train"], man["n_val"])
        t = pd.read_csv(out / "train_mixing.csv"); h = pd.read_csv(out / "history.csv"); m = json.loads((out / "metrics.json").read_text())
        rows.append({"arm": arm, "model": model, "method": p4.method_of(arm), "epochs_run": m["epochs_run"], "run_checks": "PASS" if not problems else problems,
                     "batches_per_epoch": int(t.batches.iloc[0]), "mixed_batches_total": int(t.mixed_batches.sum()), "batches_total": int(t.batches.sum()),
                     "mean_lambda": float(t.mean_lambda.mean()), "train_loss_finite": bool(h.train_loss.map(float).apply(lambda v: v == v and abs(v) < 1e6).all()),
                     "val_macro_f1": m["val_macro_f1"], "history_columns_as_baseline": list(h.columns) == ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1", "lr", "epoch_seconds"],
                     "no_balancing_file": not (out / "balancing.json").exists()})
        print(rows[-1], flush=True)
ok = all(r["run_checks"] == "PASS" and r["train_loss_finite"] and r["history_columns_as_baseline"] and r["no_balancing_file"] for r in rows)
(S / "smoke.json").write_text(json.dumps({"runs": rows, "overall": "PASS" if ok else "FAIL"}, indent=1))
print("SMOKE:", "PASS" if ok else "FAIL")
