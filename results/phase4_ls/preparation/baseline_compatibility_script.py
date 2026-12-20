"""Baseline compatibility for Phase 4b: the training code of Phase 4a (training/{mixing,engine,trainer}.py archived before the change, the
rest of the repository unchanged) and today's code give bit-identical results (history, predictions, every weight) for the three
reference configurations B0 (EfficientNet-B0 baseline), A2 (EfficientNet-B0 + CutMix) and C0 (ConvNeXt-Tiny baseline), with the new
settings absent, with train.label_smoothing=0.0 and with label_smoothing=0.0 plus output.save_val_logits=true (CPU, deterministic).
Negative controls: another seed differs; label smoothing 0.1 changes the weights.  Usage: python baseline_compatibility_script.py <repo> <scratch dir>"""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
import torch
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
before = S / "code_before_phase4b"
shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True)
shutil.copytree(repo / "src", before / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
archived_dir = repo / "results/phase4_ls/preparation/code_before_phase4b/training"
for f in ("mixing.py", "engine.py", "trainer.py"):
    shutil.copy(archived_dir / f, before / "src/plant_seedlings/training" / f)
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
    env = {**__import__("os").environ, "PYTHONPATH": str(code / "src")}
    subprocess.run([*cmd, "--run-dir", str(out)], cwd=code, check=True, capture_output=True, text=True, env=env)
    h = pd.read_csv(out / "history.csv").drop(columns=["epoch_seconds"])
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    return h, pd.read_csv(out / "val_predictions.csv"), ck, sorted(p.name for p in out.iterdir())
CASES = (("B0", "efficientnet_b0", "configs/phase2/e3_efficientnet_b0.yaml", 0.001),
         ("A2", "efficientnet_b0", "configs/phase4/a2_efficientnet_b0_cutmix.yaml", 0.001),
         ("C0", "convnext_tiny", "configs/phase2/e4_convnext_tiny.yaml", 0.0001))
results = {"n_train": man["n_train"], "n_val": man["n_val"], "cases": []}
for arm, model, config, lr in CASES:
    for seed in (0, 3):
        old = run(before, config, lr, seed, S / "runs" / f"old_{arm}_{seed}")
        for variant, extra in (("settings absent", ()), ("label_smoothing=0.0", ("train.label_smoothing=0.0",)),
                               ("label_smoothing=0.0 + save_val_logits", ("train.label_smoothing=0.0", "output.save_val_logits=true"))):
            new = run(repo, config, lr, seed, S / "runs" / f"new_{arm}_{seed}_{variant.split()[0].replace('=', '')}_{len(extra)}", extra)
            same_w = old[2].keys() == new[2].keys() and all(torch.equal(old[2][k], new[2][k]) for k in old[2])
            extra_files = sorted(set(new[3]) - set(old[3]))
            case = {"arm": arm, "model": model, "seed": seed, "new code": variant, "history_identical": bool(old[0].equals(new[0])),
                    "predictions_identical": bool(old[1].equals(new[1])), "weights_bit_identical": bool(same_w), "tensors": len(old[2]),
                    "same_files": old[3] == new[3] if not extra else old[3] == new[3] or extra_files == ["val_logits.npy"],
                    "additional_files": extra_files, "val_macro_f1": float(new[0].val_macro_f1.max())}
            results["cases"].append(case); print(case, flush=True)
    a = torch.load(S / "runs" / f"new_{arm}_0_settings_0/best.pt", weights_only=True)["model_state"]
    b = torch.load(S / "runs" / f"new_{arm}_3_settings_0/best.pt", weights_only=True)["model_state"]
    results[f"{arm}_negative_control_other_seed_differs"] = any(not torch.equal(a[k], b[k]) for k in a)
    ls = run(repo, config, lr, 0, S / "runs" / f"new_{arm}_0_ls", ("train.label_smoothing=0.1",))
    results[f"{arm}_negative_control_label_smoothing_changes_the_weights"] = any(not torch.equal(a[k], ls[2][k]) for k in a)
    print(arm, "negative controls:", results[f"{arm}_negative_control_other_seed_differs"], results[f"{arm}_negative_control_label_smoothing_changes_the_weights"], flush=True)
archived = {str(f.relative_to(before)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((before / "src").rglob("*.py"))}
now = {str(f.relative_to(repo)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((repo / "src").rglob("*.py"))}
results["files_differing_between_archived_and_current_src"] = sorted(k for k in set(archived) | set(now) if archived.get(k) != now.get(k))
results["archived_training_files_sha256"] = {f: hashlib.sha256((archived_dir / f).read_bytes()).hexdigest() for f in ("mixing.py", "engine.py", "trainer.py")}
results["train_script_unchanged"] = hashlib.sha256((before / "scripts/train.py").read_bytes()).hexdigest() == hashlib.sha256((repo / "scripts/train.py").read_bytes()).hexdigest()
(S / "compatibility.json").write_text(json.dumps(results, indent=2))
ok = all(c["history_identical"] and c["predictions_identical"] and c["weights_bit_identical"] and c["same_files"] for c in results["cases"])
ok = ok and all(v for k, v in results.items() if k.endswith(("other_seed_differs", "changes_the_weights")))
results["overall"] = "PASS" if ok else "FAIL"
(S / "compatibility.json").write_text(json.dumps(results, indent=2))
print("COMPATIBILITY:", results["overall"])
