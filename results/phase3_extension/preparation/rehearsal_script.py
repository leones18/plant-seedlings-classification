"""Execute the cells of an extension notebook locally (CPU, synthetic data) in two passes: pass 1 trains seeds 3-5
with one injected failure, pass 2 gets the output of pass 1 as input and must resume it and finish all 21 runs.
Replaced for the rehearsal only: Kaggle paths, device, data overrides, GPU / environment / pinned-split / baseline-F1 checks, and
the gates run in report-only mode (their logic is unit-tested)."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
REPO, S, MODEL = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(REPO / "src"))
os.environ["PATH"] = f"{REPO}/.venv/bin:" + os.environ["PATH"]
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings import extension as ext
from plant_seedlings.phase3 import ARCHITECTURES
root = S / MODEL; shutil.rmtree(root, ignore_errors=True); inp = root / "input"
base = REPO / "results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project"
shutil.copytree(base, inp / "code" / "plant-seedlings-ml-project")
subprocess.run(["chmod", "-R", "u+w", str(inp)], check=True)
data = make_synthetic_dataset(root / "data", images_per_class=[12,16,14,24,10,20,26,10,20,11,18,16], size=40) / "train"
splits = root / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
import pandas as pd
subset = root / "strict.csv"
pd.read_csv(splits / "val.csv").assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
extra = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
         "data.require_existing_split=true", "data.image_size=32", "model.pretrained=false", "train.epochs=1", "data.num_workers=0"]
sets = " ".join(f"--set {x}" for x in extra)
lr = ARCHITECTURES[MODEL]["lr"]; base_arm = ARCHITECTURES[MODEL]["baseline"]
for seed in (0, 1, 2):  # stand-ins for the original Phase-2 runs, made by the unchanged train.py
    d = inp / "prior/outputs_e3_e4/runs" / MODEL / f"lr{lr:g}_seed{seed}"
    subprocess.run(ext.train_command(MODEL, base_arm, seed, d, "cpu", extra), cwd=REPO, check=True, capture_output=True)
nb_path = REPO / "notebooks/phase3/extension" / f"kaggle_phase3_ext_{MODEL}_seeds3-9.ipynb"
nb = json.loads(nb_path.read_text())
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

def sub(src, old, new):
    assert old in src, f"rehearsal substitution not found: {old[:70]!r}"
    return src.replace(old, new)

def adapt(i, src, work, seeds):
    if i == 0:  # configuration
        src = sub(src, '"/kaggle/working"', f'"{work}"'); src = sub(src, '"/kaggle/tmp/plant-seedlings-ml-project"', f'"{work}_tmp/plant-seedlings-ml-project"')
        src = sub(src, 'DEVICE = "cuda"', 'DEVICE = "cpu"')
        src = sub(src, f'SEEDS = {list(range(3, 10))}', f'SEEDS = {seeds}')
        src = src.replace(src.split('EXPECTED_V2_FINGERPRINT = "')[1].split('"')[0], man["fingerprint_sha256"])
    src = src.replace('"/kaggle/input"', f'"{inp}"').replace("--resume-search /kaggle/input", f"--resume-search {inp}")
    if "sh(\"nvidia-smi\")" in src:
        src = sub(src, 'sh("nvidia-smi")', "")
        src = sub(src, 'sh(f"python scripts/check_environment.py --out {OUT}/environment_check.json")', "")  # needs the Kaggle data folder
        src = sub(src, 'sh(f"python scripts/check_pinned_split.py --expected-fingerprint {EXPECTED_V2_FINGERPRINT}")', "")
        src = sub(src, 'assert abs(m["val_macro_f1"] - EXPECTED_BASELINE_F1[seed]) < 1e-9, f"seed {seed}: not the verified Phase-2 run"', "")
    if "phase3_ext.py gates" in src:
        src = sub(src, "--out {OUT}/gates --device {DEVICE}\")", f"--out {{OUT}}/gates --device {{DEVICE}} --report-only {sets}\")")
        src = sub(src, 'f"--device {DEVICE} --set data.num_workers=4")', f'f"--device {{DEVICE}} --set data.num_workers=4 {sets}", check=False)')
    tail = f" --fingerprint {man['fingerprint_sha256']} --n-train {man['n_train']} --n-val {man['n_val']} --subset {subset} {sets}"
    if "phase3_ext.py run" in src:
        src = sub(src, "f\"--seeds {' '.join(map(str, SEEDS))}\", check=False)", "f\"--seeds {' '.join(map(str, SEEDS))}" + tail + "\", check=False)")
    if "phase3_ext.py verify" in src:
        src = sub(src, "f\"--seeds {' '.join(map(str, SEEDS))}\", check=False)", "f\"--seeds {' '.join(map(str, SEEDS))}" + tail + f" --split-dir {splits}\", check=False)")
    return src

def one_pass(name, seeds, fail=None, tests=True):
    work = root / name / "working"; work.mkdir(parents=True)
    ns = {}
    for i, src in enumerate(cells):
        src = adapt(i, src, work, seeds)
        if not tests:
            src = src.replace('sh("python -m pytest', 'print("(unit tests run in pass 1 only)") #("python -m pytest')
        print(f"########## {name} cell {i}", flush=True)
        exec(compile(src, f"cell{i}", "exec"), ns)
        if i == 2 and fail:  # after the overlay: make one run crash, inside the throw-away project copy only
            scripts = Path(ns["PROJECT"]) / "scripts"
            (scripts / "train.py").rename(scripts / "train_real.py")
            (scripts / "train.py").write_text(
                "import sys, runpy\nfrom pathlib import Path\n"
                f"if '/{fail[0]}/' in sys.argv[-1] and sys.argv[-1].endswith('seed{fail[1]}'):\n    print('injected failure'); sys.exit(3)\n"
                "sys.path.insert(0, str(Path(__file__).parent))\nrunpy.run_path(str(Path(__file__).with_name('train_real.py')), run_name='__main__')\n")
    return work

t = time.time()
loss_arm = ARCHITECTURES[MODEL]["arms"][0]
w1 = one_pass("pass1", [3, 4, 5], fail=(loss_arm, 4))
s1 = json.loads((w1 / "outputs_p3ext/status.json").read_text()); v1 = json.loads((w1 / "outputs_p3ext/verification.json").read_text())
assert s1["summary"] == {"completed": 8, "failed": 1}, s1["summary"]
assert not v1["complete"] and v1["missing"] == [f"{loss_arm} seed 4"] and v1["overall"] == "PASS", (v1["overall"], v1["missing"], [c for c in v1["checks"] if c["status"] != "PASS"])
before = {str(f.relative_to(w1)): ext.sha256(f) for f in w1.rglob("*") if f.is_file()}
shutil.copytree(w1 / "outputs_p3ext", inp / "previous_version/outputs_p3ext")   # attach pass 1 as input
w2 = one_pass("pass2", list(range(3, 10)), tests=False)
s2 = json.loads((w2 / "outputs_p3ext/status.json").read_text()); v2 = json.loads((w2 / "outputs_p3ext/verification.json").read_text())
assert s2["summary"] == {"completed": 13, "resumed": 8} and s2["complete"], s2["summary"]
assert v2["complete"] and v2["paired_seeds"] == list(range(3, 10)), (v2["overall"], v2["missing"], [c for c in v2["checks"] if c["status"] != "PASS"])
assert before == {str(f.relative_to(w1)): ext.sha256(f) for f in w1.rglob("*") if f.is_file()}, "pass 1 output changed"
out_files = [f for f in w2.rglob("*") if f.is_file()]
assert not (Path(f"{w2}_tmp") / "plant-seedlings-ml-project").exists() and (w2 / f"phase3ext_{MODEL}_results.zip").is_file()
gates = json.loads((w2 / "outputs_p3ext/gates/gates.json").read_text())
print("gates in rehearsal (report-only):", [(c["status"], c["check"][:60]) for c in gates["checks"]])
reeval = [c for c in gates["checks"] if "re-evaluated" in c["check"]]
assert len(reeval) == 3 and all(c["status"] == "PASS" for c in reeval), reeval
summary = {"model": MODEL, "notebook_sha256": ext.sha256(nb_path), "pass1": s1["summary"], "pass2": s2["summary"], "output_files_after_pass2": len(out_files),
           "minutes": round((time.time() - t) / 60, 1), "result": "PASS"}
(root / "rehearsal.json").write_text(json.dumps(summary, indent=2)); print("REHEARSAL", json.dumps(summary))
