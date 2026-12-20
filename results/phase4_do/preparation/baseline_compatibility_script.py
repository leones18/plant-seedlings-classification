"""Baseline compatibility for Phase 4c: the code before the change (src/ with models/factory.py replaced by the archived pre-Phase-4c copy,
the rest unchanged) and today's code give bit-identical results (history, predictions, every weight, the set of output files) for the
two reference configurations A2 (EfficientNet-B0 + CutMix) and C0 (ConvNeXt-Tiny baseline), seeds 0 and 3, with
  (a) model.dropout ABSENT from the model section (a flattened config without the key: the factory default applies),
  (b) model.dropout = 0.0 (the configurations as they are),
  (c) model.dropout = 0.0 plus output.save_val_logits = true (as in every Phase-4c run; only val_logits.npy may be added).
Negative controls: another seed differs; classifier dropout 0.2 changes the weights.  CPU, deterministic, synthetic data.
Usage: python baseline_compatibility_script.py <repo> <scratch dir> <out.json>"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd, yaml
repo, S, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo / "src"))
import torch
from plant_seedlings.config import load_config
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
ARCH = repo / "results/phase4_do/preparation/code_before_phase4c/src/plant_seedlings/models/factory.py"
before = S / "code_before_phase4c"
shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True)
shutil.copytree(repo / "src", before / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
shutil.copy(ARCH, before / "src/plant_seedlings/models/factory.py")
for d in ("scripts", "configs"):
    shutil.copytree(repo / d, before / d, ignore=shutil.ignore_patterns("__pycache__"))
data = make_synthetic_dataset(S / "data", images_per_class=[16, 20, 18, 28, 14, 24, 30, 14, 24, 15, 22, 20], size=72) / "train"
splits = S / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
common = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
          "data.require_existing_split=true", "data.image_size=64", "model.pretrained=false", "train.epochs=3", "train.deterministic=true",
          "data.num_workers=4", "device=cpu"]
def run(code, config, lr, seed, out, extra=()):
    cmd = [sys.executable, "scripts/train.py", "--config", str(config)]
    for x in [f"seed={seed}", f"train.lr={lr}", *common, *extra]:
        cmd += ["--set", x]
    subprocess.run([*cmd, "--run-dir", str(out)], cwd=code, check=True, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(code / "src")})
    h = pd.read_csv(out / "history.csv").drop(columns=["epoch_seconds"])
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    return h, pd.read_csv(out / "val_predictions.csv"), ck, sorted(p.name for p in out.iterdir()), yaml.safe_load((out / "config.yaml").read_text())
CASES = (("A2", "configs/phase4/a2_efficientnet_b0_cutmix.yaml", 0.001), ("C0", "configs/phase2/e4_convnext_tiny.yaml", 0.0001))
results = {"n_train": man["n_train"], "n_val": man["n_val"], "cases": []}
same_w = lambda a, b: a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
for arm, config, lr in CASES:
    flat = load_config(repo / config); flat.pop("_base_", None); del flat["model"]["dropout"]
    absent = S / f"{arm}_without_dropout_key.yaml"; absent.write_text(yaml.safe_dump(flat, sort_keys=False))
    for seed in (0, 3):
        old = run(before, config, lr, seed, S / "runs" / f"old_{arm}_{seed}")
        old_absent = run(before, absent, lr, seed, S / "runs" / f"old_{arm}_{seed}_absent")
        for variant, cfg_path, extra, ref in (("dropout absent", absent, (), old_absent), ("dropout=0.0", config, ("model.dropout=0.0",), old),
                                              ("dropout=0.0 + save_val_logits", config, ("model.dropout=0.0", "output.save_val_logits=true"), old)):
            new = run(repo, cfg_path, lr, seed, S / "runs" / f"new_{arm}_{seed}_{variant.split()[0].replace('=', '')}_{len(extra)}", extra)
            extra_files = sorted(set(new[3]) - set(ref[3]))
            case = {"arm": arm, "seed": seed, "new code": variant, "history_identical": bool(ref[0].equals(new[0])),
                    "predictions_identical": bool(ref[1].equals(new[1])), "weights_bit_identical": bool(same_w(ref[2], new[2])), "tensors": len(ref[2]),
                    "same_files": ref[3] == new[3] or extra_files == ["val_logits.npy"] and "output.save_val_logits=true" in extra,
                    "additional_files": extra_files, "dropout_key_in_saved_config": "dropout" in new[4]["model"], "val_macro_f1": float(new[0].val_macro_f1.max())}
            results["cases"].append(case); print(case, flush=True)
        results["cases"].append({"arm": arm, "seed": seed, "new code": "(old code) absent vs 0.0", "history_identical": bool(old[0].equals(old_absent[0])),
                                 "predictions_identical": bool(old[1].equals(old_absent[1])), "weights_bit_identical": bool(same_w(old[2], old_absent[2])),
                                 "same_files": old[3] == old_absent[3]})
    a = torch.load(S / "runs" / f"new_{arm}_0_dropout0.0_1/best.pt", weights_only=True)["model_state"]
    b = torch.load(S / "runs" / f"new_{arm}_3_dropout0.0_1/best.pt", weights_only=True)["model_state"]
    results[f"{arm}_negative_control_other_seed_differs"] = any(not torch.equal(a[k], b[k]) for k in a)
    do = run(repo, config, lr, 0, S / "runs" / f"new_{arm}_0_do020", ("model.dropout=0.2",))
    results[f"{arm}_negative_control_dropout_0.2_changes_the_weights"] = any(not torch.equal(a[k], do[2][k]) for k in a)
    print(arm, "negative controls:", results[f"{arm}_negative_control_other_seed_differs"], results[f"{arm}_negative_control_dropout_0.2_changes_the_weights"], flush=True)
digest = lambda root: {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((root / "src").rglob("*.py"))}
archived, now = digest(before), digest(repo)
results["files_differing_between_archived_and_current_src"] = sorted(k for k in set(archived) | set(now) if archived.get(k) != now.get(k))
snap = json.loads((repo / "results/phase4_ls/preparation/files_before_the_runs_sha256.json").read_text())
results["archived_factory_sha256"] = hashlib.sha256(ARCH.read_bytes()).hexdigest()
results["archived_factory_equals_phase4b_snapshot"] = results["archived_factory_sha256"] == snap["src/plant_seedlings/models/factory.py"]
results["train_script_unchanged_since_phase4b"] = hashlib.sha256((repo / "scripts/train.py").read_bytes()).hexdigest() == snap["scripts/train.py"]
ok = all(c["history_identical"] and c["predictions_identical"] and c["weights_bit_identical"] and c["same_files"] for c in results["cases"])
ok = ok and all(v for k, v in results.items() if k.endswith(("other_seed_differs", "changes_the_weights")))
ok = ok and results["files_differing_between_archived_and_current_src"] == ["src/plant_seedlings/models/factory.py"]
ok = ok and results["archived_factory_equals_phase4b_snapshot"] and results["train_script_unchanged_since_phase4b"]
results["overall"] = "PASS" if ok else "FAIL"
out_json.write_text(json.dumps(results, indent=2))
print("COMPATIBILITY:", results["overall"])
