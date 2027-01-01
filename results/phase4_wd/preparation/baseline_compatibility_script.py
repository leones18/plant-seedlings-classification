"""Reference compatibility for Phase 4d. No existing code was changed for this phase, so the question is whether the reused reference runs were
produced by code that is equivalent to the code of the new runs. Two parts:
 1. every file of the Phase-4c pre-run snapshot under src/, scripts/, configs/ is unchanged (documented Phase-4c addendum included); new
    files of Phase 4d are listed;
 2. the code that REALLY trained the references (dataset copy + overlay embedded in the executed Kaggle notebooks: Phase 4 for A2,
    Phase-3 extension for C0) and today's code give bit-identical results (history, predictions, every weight, set of files) for seeds 0
    and 3 with (a) the reference configuration as it is, (b) train.weight_decay=0.0001 given explicitly plus output.save_val_logits=true (as in
    every Phase-4d run; only val_logits.npy may be added).
Negative controls: another seed differs; the two Phase-4d values of the architecture change the weights.  CPU, deterministic, synthetic.
Usage: python baseline_compatibility_script.py <repo> <scratch dir> <out.json>"""
import base64, hashlib, io, json, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd, yaml
repo, S, out_json = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
sys.path.insert(0, str(repo / "src"))
import torch
from plant_seedlings import phase4wd as p4wd
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.data.synthetic import make_synthetic_dataset
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True)
BASE = repo / "results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project"
EXECUTED = {"A2": repo / "results/kaggle_backup_phase4/efficientnet_b0_v3/notebook_source", "C0": repo / "results/kaggle_backup_phase3_extension/convnext_tiny_v1/notebook_source"}
def executed_code(arm):
    """Dataset copy plus the SHA-256-checked overlay of the executed notebook (own backup, our own code)."""
    dst = S / f"code_that_trained_{arm}"
    shutil.copytree(BASE, dst, ignore=shutil.ignore_patterns("__pycache__")); subprocess.run(["chmod", "-R", "u+w", str(dst)], check=True)
    nb = json.loads(next(EXECUTED[arm].glob("*.ipynb")).read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    raw = base64.b64decode(re.search(r'PATCH_B64\s*=\s*"([A-Za-z0-9+/=]+)"', src)[1])
    assert hashlib.sha256(raw).hexdigest() == re.search(r'PATCH_SHA256\s*=\s*"([0-9a-f]{64})"', src)[1]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        z.extractall(dst)
    return dst
data = make_synthetic_dataset(S / "data", images_per_class=[16, 20, 18, 28, 14, 24, 30, 14, 24, 15, 22, 20], size=72) / "train"
splits = S / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
common = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
          "data.require_existing_split=true", "data.image_size=64", "model.pretrained=false", "train.epochs=3", "train.deterministic=true",
          "data.num_workers=2", "device=cpu"]
def run(code, config, lr, seed, name, extra=()):
    out = S / "runs" / name
    cmd = [sys.executable, "scripts/train.py", "--config", config]
    for x in [f"seed={seed}", f"train.lr={lr}", *common, *extra]:
        cmd += ["--set", x]
    subprocess.run([*cmd, "--run-dir", str(out)], cwd=code, check=True, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(code / "src")})
    h = pd.read_csv(out / "history.csv").drop(columns=["epoch_seconds"])
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    return h, pd.read_csv(out / "val_predictions.csv"), ck, sorted(p.name for p in out.iterdir()), yaml.safe_load((out / "config.yaml").read_text())
same_w = lambda a, b: a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
results = {"n_train": man["n_train"], "n_val": man["n_val"], "cases": []}
for arm, model, config, lr in (("A2", "efficientnet_b0", "configs/phase4/a2_efficientnet_b0_cutmix.yaml", 0.001), ("C0", "convnext_tiny", "configs/phase2/e4_convnext_tiny.yaml", 0.0001)):
    code, first = executed_code(arm), {}
    results[f"{arm}_source_files_differing_from_today"] = sorted(str(f.relative_to(code)) for f in (code / "src").rglob("*.py") if not (repo / f.relative_to(code)).is_file() or sha(f) != sha(repo / f.relative_to(code)))
    for seed in (0, 3):
        old = run(code, config, lr, seed, f"old_{arm}_{seed}")
        for variant, extra in (("as it is", ()), ("explicit weight decay 0.0001 + save_val_logits", ("train.weight_decay=0.0001", "output.save_val_logits=true"))):
            new = run(repo, config, lr, seed, f"new_{arm}_{seed}_{len(extra)}", extra)
            added = sorted(set(new[3]) - set(old[3]))
            case = {"arm": arm, "seed": seed, "new code": variant, "history_identical": bool(old[0].equals(new[0])), "predictions_identical": bool(old[1].equals(new[1])),
                    "weights_bit_identical": bool(same_w(old[2], new[2])), "tensors": len(old[2]), "same_files": set(old[3]) <= set(new[3]) and added == (["val_logits.npy"] if extra else []),
                    "additional_files": added, "weight_decay_old_and_new": [old[4]["train"]["weight_decay"], new[4]["train"]["weight_decay"]], "val_macro_f1": float(new[0].val_macro_f1.max())}
            results["cases"].append(case); print(case, flush=True)
            first.setdefault(seed, new)
    results[f"{arm}_negative_control_other_seed_differs"] = not same_w(first[0][2], first[3][2])
    for a in p4wd.arms_of(model):
        t = run(repo, config, lr, 0, f"new_{arm}_0_{a}", (f"train.weight_decay={p4wd.WEIGHT_DECAY[a]}",))
        results[f"{arm}_negative_control_{a}_changes_the_weights"] = not same_w(first[0][2], t[2])
    print(arm, {k: v for k, v in results.items() if "negative" in k and k.startswith(arm)}, flush=True)
snap = json.loads((repo / "results/phase4_do/preparation/files_before_the_runs_sha256.json").read_text())
fix = json.loads((repo / "results/phase4_do/preparation/files_after_report_additions_sha256.json").read_text())["files"]
code_files = {k: (fix[k]["sha256_after_fix"] if k in fix else h) for k, h in snap.items() if k.split("/")[0] in ("src", "scripts", "configs")}
results["phase4c_snapshot_code_files"] = len(code_files)
results["phase4c_snapshot_code_files_changed"] = sorted(k for k, h in code_files.items() if not (repo / k).is_file() or sha(repo / k) != h)
results["new_source_files"] = sorted(str(p.relative_to(repo)) for p in (repo / "src").rglob("*.py") if str(p.relative_to(repo)) not in snap)
ok = all(c["history_identical"] and c["predictions_identical"] and c["weights_bit_identical"] and c["same_files"] and c["weight_decay_old_and_new"] == [1e-4, 1e-4] for c in results["cases"])
ok = ok and len(results["cases"]) == 8 and all(v for k, v in results.items() if "negative_control" in k)
ok = ok and results["phase4c_snapshot_code_files_changed"] == [] and results["new_source_files"] == ["src/plant_seedlings/phase4wd.py"]
results["overall"] = "PASS" if ok else "FAIL"
out_json.write_text(json.dumps(results, indent=2))
print("COMPATIBILITY:", results["overall"], {k: v for k, v in results.items() if "changed" in k or "differing" in k or "new_source" in k})
