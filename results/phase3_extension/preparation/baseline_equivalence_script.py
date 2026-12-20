"""Baseline equivalence: the Phase-2 training code and today's code give bit-identical results for strategy 'none'."""
import hashlib, json, subprocess, sys
from pathlib import Path
import pandas as pd
repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
import torch
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
data = make_synthetic_dataset(S / "data", images_per_class=[16, 20, 18, 28, 14, 24, 30, 14, 24, 15, 22, 20], size=72) / "train"
splits = S / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
common = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
          "data.require_existing_split=true", "data.image_size=64", "model.pretrained=false", "train.epochs=3", "train.deterministic=true",
          "data.num_workers=4", "device=cpu"]
def run(code, config, lr, seed, out):
    cmd = [sys.executable, "scripts/train.py", "--config", config]
    for x in [f"seed={seed}", f"train.lr={lr}", *common]:
        cmd += ["--set", x]
    subprocess.run([*cmd, "--run-dir", str(out)], cwd=code, check=True, capture_output=True, text=True)
    h = pd.read_csv(out / "history.csv").drop(columns=["epoch_seconds"])
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    return h, pd.read_csv(out / "val_predictions.csv"), ck
results = {"n_train": man["n_train"], "n_val": man["n_val"], "cases": []}
for model, config, lr in (("efficientnet_b0", "configs/phase2/e3_efficientnet_b0.yaml", 0.001), ("convnext_tiny", "configs/phase2/e4_convnext_tiny.yaml", 0.0001)):
    for seed in (0, 3):
        old = run(S / "phase2_code", config, lr, seed, S / "runs" / f"old_{model}_{seed}")
        new = run(repo, config, lr, seed, S / "runs" / f"new_{model}_{seed}")
        same_w = old[2].keys() == new[2].keys() and all(torch.equal(old[2][k], new[2][k]) for k in old[2])
        case = {"model": model, "seed": seed, "history_identical": bool(old[0].equals(new[0])), "predictions_identical": bool(old[1].equals(new[1])),
                "weights_bit_identical": bool(same_w), "tensors": len(old[2]), "val_macro_f1": float(new[0].val_macro_f1.max())}
        results["cases"].append(case); print(case, flush=True)
    a = torch.load(S / "runs" / f"new_{model}_0" / "best.pt", weights_only=True)["model_state"]
    b = torch.load(S / "runs" / f"new_{model}_3" / "best.pt", weights_only=True)["model_state"]
    results[f"{model}_negative_control_other_seed_differs"] = any(not torch.equal(a[k], b[k]) for k in a)
    print("negative control differs:", results[f"{model}_negative_control_other_seed_differs"], flush=True)
src = {str(f.relative_to(S / "phase2_code")): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((S / "phase2_code/src").rglob("*.py"))}
results["phase2_code_sha256_of_src"] = hashlib.sha256(json.dumps(src, sort_keys=True).encode()).hexdigest()
(S / "equivalence.json").write_text(json.dumps(results, indent=2))
ok = all(c["history_identical"] and c["predictions_identical"] and c["weights_bit_identical"] for c in results["cases"])
print("EQUIVALENCE:", "PASS" if ok else "FAIL")
