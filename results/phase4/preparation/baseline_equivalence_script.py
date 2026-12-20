"""Baseline equivalence for Phase 4: the training code of Phase 3 (archived before the change) and today's code give
bit-identical results for the baselines, with the mixing section absent AND with `mixing.method=none` (CPU, deterministic).
Usage: python baseline_equivalence_script.py <repo> <scratch dir>"""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
import torch
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
before = S / "code_before_phase4"
shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True)
shutil.copytree(repo / "results/phase4/preparation/code_before_phase4/src", before / "src", ignore=shutil.ignore_patterns("__pycache__"))
for d in ("scripts", "configs"):
    shutil.copytree(repo / d, before / d, ignore=shutil.ignore_patterns("__pycache__"))
data = make_synthetic_dataset(S / "data", images_per_class=[16, 20, 18, 28, 14, 24, 30, 14, 24, 15, 22, 20], size=72) / "train"
splits = S / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
common = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
          "data.require_existing_split=true", "data.image_size=64", "model.pretrained=false", "train.epochs=3", "train.deterministic=true",
          "data.num_workers=4", "device=cpu"]
def run(code, config, lr, seed, out, extra=()):
    cmd = [sys.executable, "scripts/train.py", "--config", config]
    for x in [f"seed={seed}", f"train.lr={lr}", *common, *extra]:
        cmd += ["--set", x]
    subprocess.run([*cmd, "--run-dir", str(out)], cwd=code, check=True, capture_output=True, text=True)
    h = pd.read_csv(out / "history.csv").drop(columns=["epoch_seconds"])
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    return h, pd.read_csv(out / "val_predictions.csv"), ck, sorted(p.name for p in out.iterdir())
results = {"n_train": man["n_train"], "n_val": man["n_val"], "cases": []}
for model, config, lr in (("efficientnet_b0", "configs/phase2/e3_efficientnet_b0.yaml", 0.001), ("convnext_tiny", "configs/phase2/e4_convnext_tiny.yaml", 0.0001)):
    for seed in (0, 3):
        old = run(before, config, lr, seed, S / "runs" / f"old_{model}_{seed}")
        for variant, extra in (("mixing section absent", ()), ("mixing.method=none", ("mixing.method=none",))):
            new = run(repo, config, lr, seed, S / "runs" / f"new_{model}_{seed}_{variant.split()[0]}", extra)
            same_w = old[2].keys() == new[2].keys() and all(torch.equal(old[2][k], new[2][k]) for k in old[2])
            case = {"model": model, "seed": seed, "new code": variant, "history_identical": bool(old[0].equals(new[0])),
                    "predictions_identical": bool(old[1].equals(new[1])), "weights_bit_identical": bool(same_w), "tensors": len(old[2]),
                    "same_files": old[3] == new[3], "val_macro_f1": float(new[0].val_macro_f1.max())}
            results["cases"].append(case); print(case, flush=True)
    a = torch.load(S / "runs" / f"new_{model}_0_mixing/best.pt", weights_only=True)["model_state"]
    b = torch.load(S / "runs" / f"new_{model}_3_mixing/best.pt", weights_only=True)["model_state"]
    results[f"{model}_negative_control_other_seed_differs"] = any(not torch.equal(a[k], b[k]) for k in a)
    # negative control 2: switching MixUp on must change the result
    mix = run(repo, config, lr, 0, S / "runs" / f"new_{model}_0_mixup", ("mixing.method=mixup", "mixing.alpha=0.2", "mixing.prob=1.0"))
    results[f"{model}_negative_control_mixup_changes_the_weights"] = any(not torch.equal(a[k], mix[2][k]) for k in a)
    print(model, "negative controls:", results[f"{model}_negative_control_other_seed_differs"], results[f"{model}_negative_control_mixup_changes_the_weights"], flush=True)
archived = {str(f.relative_to(before)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((before / "src").rglob("*.py"))}
results["archived_src_sha256"] = hashlib.sha256(json.dumps(archived, sort_keys=True).encode()).hexdigest()
now = {str(f.relative_to(repo)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((repo / "src").rglob("*.py"))}
results["files_changed_by_phase4"] = sorted(k for k in set(archived) | set(now) if archived.get(k) != now.get(k))
results["train_script_unchanged"] = hashlib.sha256((before / "scripts/train.py").read_bytes()).hexdigest() == hashlib.sha256((repo / "scripts/train.py").read_bytes()).hexdigest()
(S / "equivalence.json").write_text(json.dumps(results, indent=2))
ok = all(c["history_identical"] and c["predictions_identical"] and c["weights_bit_identical"] and c["same_files"] for c in results["cases"])
ok = ok and all(v for k, v in results.items() if k.endswith(("other_seed_differs", "changes_the_weights")))
print("EQUIVALENCE:", "PASS" if ok else "FAIL")
