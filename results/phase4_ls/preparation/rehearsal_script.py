"""Phase 4b: execute the cells of a label-smoothing notebook locally (CPU, synthetic data) in two passes on a STAND-IN input tree.
Stand-ins: the reference runs (A2 for EfficientNet-B0, C0 for ConvNeXt-Tiny; seeds 0-9) are copies of one real short run (pass 1 of the
real training code), laid out like the attached Kaggle outputs, with markers.
Pass 1 (seeds 0-2): one injected failure (run exits with code 3) and one KILL of the orchestrating process in the middle of a run
(SIGKILL), so the session ends abnormally; pass 2 gets the output of pass 1 as an additional input and must resume it and finish all
20 runs. Pass 1 also runs the notebook's unit tests; the reference logits of pass 1 and pass 2 must be byte-identical.
Replaced for the rehearsal only: Kaggle paths, device, data overrides, GPU / environment / pinned-split / baseline-F1 checks, and
the gates run in report-only mode (their logic is unit-tested).  Usage: rehearsal_script.py <repo> <scratch> <model>"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
REPO, S, MODEL = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(REPO / "src"))
os.environ["PATH"] = f"{REPO}/.venv/bin:" + os.environ["PATH"]
import pandas as pd, yaml
from plant_seedlings.data.synthetic import make_synthetic_dataset
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings import extension as ext
from plant_seedlings import phase4 as p4
from plant_seedlings import phase4ls as p4ls
from plant_seedlings.phase3 import ARCHITECTURES
root = S / MODEL; shutil.rmtree(root, ignore_errors=True); inp = root / "input"
base = REPO / "results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project"
shutil.copytree(base, inp / "code" / "plant-seedlings-ml-project")
subprocess.run(["chmod", "-R", "u+w", str(inp)], check=True)
data = make_synthetic_dataset(root / "data", images_per_class=[12,16,14,24,10,20,26,10,20,11,18,16], size=40) / "train"
splits = root / "splits"
_, _, man = ensure_split(index_image_folder(data), splits, seed=42, val_size=0.2, train_dir=data)
subset = root / "strict.csv"
pd.read_csv(splits / "val.csv").assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
extra = [f"data.train_dir={data}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
         "data.require_existing_split=true", "data.image_size=32", "model.pretrained=false", "train.epochs=1", "data.num_workers=0"]
sets = " ".join(f"--set {x}" for x in extra)
lr = ARCHITECTURES[MODEL]["lr"]; base_arm = ARCHITECTURES[MODEL]["baseline"]; ref_arm = p4ls.reference_of(MODEL)
# --- stand-ins -------------------------------------------------------------------------------------------------------
for seed in (0, 1, 2):  # the original Phase-2 baselines, made by the unchanged train.py (B0 / C0)
    d = inp / "prior/outputs_e3_e4/runs" / MODEL / f"lr{lr:g}_seed{seed}"
    subprocess.run(ext.train_command(MODEL, base_arm, seed, d, "cpu", extra), cwd=REPO, check=True, capture_output=True)
src = inp / "prior/outputs_e3_e4/runs" / MODEL / f"lr{lr:g}_seed0"
if ref_arm != base_arm:  # EfficientNet-B0: the reference A2 (CutMix) is a different run, trained by the same train.py
    src = root / "a2_template"
    subprocess.run(p4.train_command(MODEL, "A2", 0, src, "cpu", extra), cwd=REPO, check=True, capture_output=True)
top = inp / ("prior_p4/outputs_p4" if MODEL == "efficientnet_b0" else "prior_p3ext/outputs_p3ext")
for seed in range(10):
    if ref_arm == base_arm and seed < 3:
        continue  # seeds 0-2 of C0 are the Phase-2 runs themselves
    dst = ext.run_dir(top, MODEL, ref_arm, seed)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(ext.MARKER, "train.log"))
    m = json.loads((dst / "metrics.json").read_text()); m["seed"] = seed; (dst / "metrics.json").write_text(json.dumps(m))
    cfg = yaml.safe_load((dst / "config.yaml").read_text()); cfg["seed"] = seed; (dst / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    ext.write_marker(dst, {"model": MODEL, "arm": ref_arm, "seed": seed, "started_at": 0, "wall_seconds": 1, "libraries": {}})
nb_path = REPO / "notebooks/phase4_ls" / ("kaggle_phase4ls_efficientnet_b0_cutmix_ls.ipynb" if MODEL == "efficientnet_b0" else "kaggle_phase4ls_convnext_tiny_ls.ipynb")
nb = json.loads(nb_path.read_text())
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

def sub(src_, old, new):
    assert old in src_, f"rehearsal substitution not found: {old[:70]!r}"
    return src_.replace(old, new)

def adapt(i, src_, work, seeds):
    if i == 0:  # configuration
        src_ = sub(src_, '"/kaggle/working"', f'"{work}"'); src_ = sub(src_, '"/kaggle/tmp/plant-seedlings-ml-project"', f'"{work}_tmp/plant-seedlings-ml-project"')
        src_ = sub(src_, 'DEVICE = "cuda"', 'DEVICE = "cpu"')
        src_ = sub(src_, f'SEEDS = {list(range(10))}', f'SEEDS = {seeds}')
        src_ = src_.replace(src_.split('EXPECTED_V2_FINGERPRINT = "')[1].split('"')[0], man["fingerprint_sha256"])
    src_ = src_.replace('"/kaggle/input"', f'"{inp}"').replace("--resume-search /kaggle/input", f"--resume-search {inp}")
    if 'sh("nvidia-smi")' in src_:
        src_ = sub(src_, 'sh("nvidia-smi")', "")
        src_ = sub(src_, 'sh(f"python scripts/check_environment.py --out {OUT}/environment_check.json")', "")
        src_ = sub(src_, 'sh(f"python scripts/check_pinned_split.py --expected-fingerprint {EXPECTED_V2_FINGERPRINT}")', "")
        src_ = sub(src_, 'assert abs(m["val_macro_f1"] - EXPECTED_BASELINE_F1[seed]) < 1e-9, f"seed {seed}: not the verified Phase-2 run"', "")
    if "phase4ls_run.py gates" in src_:
        src_ = sub(src_, '--out {OUT}/gates --device {DEVICE} "', '--out {OUT}/gates --device {DEVICE} --report-only "')
        src_ = src_.replace('f"--reference-search /kaggle/input")', f'f"--reference-search {inp} --fingerprint {man["fingerprint_sha256"]} {sets}")', 1)
        src_ = src_.replace('f"--reference-search /kaggle/input")', f'f"--reference-search {inp} {sets}")')
        src_ = sub(src_, 'f"--device {DEVICE} --set data.num_workers=4")', f'f"--device {{DEVICE}} --set data.num_workers=4 {sets}", check=False)')
    tail = f" --fingerprint {man['fingerprint_sha256']} --n-train {man['n_train']} --n-val {man['n_val']} --subset {subset} {sets}"
    if "phase4ls_run.py run" in src_:
        src_ = sub(src_, "f\"--seeds {' '.join(map(str, SEEDS))}\", check=False)", "f\"--seeds {' '.join(map(str, SEEDS))}" + tail + "\", check=False)")
    if "phase4ls_run.py verify" in src_:
        src_ = sub(src_, "f\"--seeds {' '.join(map(str, SEEDS))}\", check=False)", "f\"--seeds {' '.join(map(str, SEEDS))}" + tail + f" --split-dir {splits}\", check=False)")
    return src_

def one_pass(name, seeds, fail=None, kill=None, tests=True):
    work = root / name / "working"; work.mkdir(parents=True)
    ns = {}
    for i, src_ in enumerate(cells):
        src_ = adapt(i, src_, work, seeds)
        if not tests:
            src_ = src_.replace('sh("python -m pytest', 'print("(unit tests run in pass 1 only)") if True else sh("python -m pytest')
        print(f"########## {name} cell {i}", flush=True)
        exec(compile(src_, f"cell{i}", "exec"), ns)
        if i == 2 and (fail or kill):  # after the overlay: make one run crash and one run kill the orchestrator, inside the throw-away copy only
            scripts = Path(ns["PROJECT"]) / "scripts"
            (scripts / "train.py").rename(scripts / "train_real.py")
            (scripts / "train.py").write_text(
                "import sys, os, signal, runpy\nfrom pathlib import Path\n"
                f"if '/{fail[0]}/' in sys.argv[-1] and sys.argv[-1].endswith('seed{fail[1]}'):\n    print('injected failure'); sys.exit(3)\n"
                f"if '/{kill[0]}/' in sys.argv[-1] and sys.argv[-1].endswith('seed{kill[1]}'):\n    print('injected kill of the orchestrator'); sys.stdout.flush(); os.kill(os.getppid(), signal.SIGKILL); sys.exit(9)\n"
                "sys.path.insert(0, str(Path(__file__).parent))\nrunpy.run_path(str(Path(__file__).with_name('train_real.py')), run_name='__main__')\n")
    return work

t = time.time()
arms = p4ls.arms_of(MODEL)
w1 = one_pass("pass1", [0, 1, 2], fail=(arms[0], 1), kill=(arms[1], 2))
s1 = json.loads((w1 / "outputs_p4ls/status.json").read_text())
from collections import Counter
s1["summary"] = dict(Counter(j["state"] for j in s1["jobs"].values()))  # the orchestrator was killed: status.json has no final summary
v1 = json.loads((w1 / "outputs_p4ls/verification.json").read_text())
print("pass 1 status summary:", s1["summary"])
assert s1["summary"] == {"completed": 4, "failed": 1}, s1["summary"]
assert not v1["complete"] and sorted(v1["missing"]) == sorted([f"{arms[0]} seed 1", f"{arms[1]} seed 2"]) and v1["overall"] == "PASS", (v1["overall"], v1["missing"], [c for c in v1["checks"] if c["status"] != "PASS"])
pre1 = json.loads((w1 / "outputs_p4ls/preflight.json").read_text())
assert pre1["overall"] == "PASS", [c for c in pre1["checks"] if c["status"] != "PASS"]
man1 = json.loads((w1 / "outputs_p4ls/reference_logits_manifest.json").read_text()); assert man1["all_ok"] and len(man1["runs"]) == 10
before = {str(f.relative_to(w1)): ext.sha256(f) for f in w1.rglob("*") if f.is_file()}
shutil.copytree(w1 / "outputs_p4ls", inp / "previous_version/outputs_p4ls")   # attach pass 1 as input
w2 = one_pass("pass2", list(range(10)), tests=False)
s2 = json.loads((w2 / "outputs_p4ls/status.json").read_text()); v2 = json.loads((w2 / "outputs_p4ls/verification.json").read_text())
print("pass 2 status summary:", s2["summary"])
assert s2["summary"] == {"completed": 16, "resumed": 4} and s2["complete"], s2["summary"]
assert v2["complete"], (v2["overall"], v2["missing"], [c for c in v2["checks"] if c["status"] != "PASS"])
assert before == {str(f.relative_to(w1)): ext.sha256(f) for f in w1.rglob("*") if f.is_file()}, "pass 1 output changed"
man2 = json.loads((w2 / "outputs_p4ls/reference_logits_manifest.json").read_text())
same = [a["logits_sha256"] == b["logits_sha256"] for a, b in zip(man1["runs"], man2["runs"])]
assert all(same) and man2["all_ok"], "recovered reference logits are not reproducible"
pre2 = json.loads((w2 / "outputs_p4ls/preflight.json").read_text()); assert pre2["overall"] == "PASS"
out_files = [f for f in w2.rglob("*") if f.is_file()]
assert not (Path(f"{w2}_tmp") / "plant-seedlings-ml-project").exists() and (w2 / f"phase4ls_{MODEL}_results.zip").is_file()
assert not list(w2.rglob("*.pt")) or all(p.suffix == ".pt" for p in w2.rglob("*.pt"))
gates = json.loads((w2 / "outputs_p4ls/gates/gates.json").read_text())
print("gates in rehearsal (report-only):", [(c["status"], c["check"][:60]) for c in gates["checks"]])
reeval = [c for c in gates["checks"] if "re-evaluated" in c["check"]]
assert len(reeval) == 3 and all(c["status"] == "PASS" for c in reeval), reeval
refg = [c for c in gates["checks"] if c["check"].startswith("reference")]
assert refg and all(c["status"] == "PASS" for c in refg), refg
summary = {"model": MODEL, "notebook_sha256": ext.sha256(nb_path), "pass1": s1["summary"], "pass1_failed_run": f"{arms[0]} seed 1 (exit code 3)",
           "pass1_killed_run": f"{arms[1]} seed 2 (orchestrator SIGKILLed mid-run)", "pass2": s2["summary"],
           "preflight_checks_pass1": f"{sum(c['status'] == 'PASS' for c in pre1['checks'])}/{len(pre1['checks'])}",
           "reference_logits_reproduced_byte_identical_in_pass2": all(same), "reference_runs_recovered": len(man2["runs"]),
           "gates_in_report_only_mode": {"PASS": sum(c['status'] == 'PASS' for c in gates['checks']), "FAIL": [c['check'][:70] for c in gates['checks'] if c['status'] != 'PASS']},
           "output_files_after_pass2": len(out_files), "minutes": round((time.time() - t) / 60, 1), "result": "PASS"}
(root / "rehearsal.json").write_text(json.dumps(summary, indent=2)); print("REHEARSAL", json.dumps(summary))
