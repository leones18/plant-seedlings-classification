"""Generate the Phase-3 Kaggle notebooks (ConvNeXt-Tiny smoke test, one full-training notebook per architecture) with an
embedded, SHA-256-checked code overlay.

    python scripts/build_phase3_notebook.py --base results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project

`--base` is a copy of the code in the Kaggle dataset `plant-seedlings-code` (version 4); the overlay contains every
file the Phase-3 run needs that is new or different there.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OVERLAY_GLOBS = ["src/plant_seedlings/**/*.py", "configs/phase2/*.yaml", "configs/phase3/*.yaml", "scripts/aggregate_runs.py",
                 "scripts/check_pinned_split.py", "scripts/evaluate_subset.py", "scripts/verify_phase2.py",
                 "scripts/phase3_preflight.py", "scripts/phase3_report.py", "scripts/phase3_smoke_train.py",
                 "scripts/phase3_reload_check.py", "tests/test_phase3.py", "tests/test_reload_check.py"]
FINGERPRINT = "d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1"
# one notebook per architecture. Earlier files stay untouched: kaggle_phase3_smoke(_r2).ipynb and
# kaggle_phase3_convnext_tiny_smoke.ipynb were executed on Kaggle, kaggle_phase3_full.ipynb is superseded.
NOTEBOOKS = {("convnext_tiny", "smoke"): "kaggle_phase3_convnext_tiny_smoke_r2.ipynb",
             ("efficientnet_b0", "full"): "kaggle_phase3_efficientnet_b0_full.ipynb",
             ("convnext_tiny", "full"): "kaggle_phase3_convnext_tiny_full.ipynb"}
BASELINE_RUNS = REPO / "results/kaggle_backup/phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
sys.path.insert(0, str(REPO / "src"))
from plant_seedlings.phase3 import ARCHITECTURES  # noqa: E402

sha = lambda b: hashlib.sha256(b).hexdigest()


def overlay(base: Path):
    files, base_sha = [], {}
    for pattern in OVERLAY_GLOBS:
        for f in sorted(REPO.glob(pattern)):
            rel = f.relative_to(REPO).as_posix()
            ref = base / rel
            if "__pycache__" in rel or (ref.is_file() and ref.read_bytes() == f.read_bytes()):
                continue
            files.append(rel)
            if ref.is_file():
                base_sha[rel] = sha(ref.read_bytes())
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))  # reproducible archive
            z.writestr(info, (REPO / rel).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return files, base_sha, buf.getvalue()


HEADER = """# Plant Seedlings Classification - Phase 3: class balancing, {label} ({kind})

Question: how do class-balancing strategies affect overall performance and minority-class recognition?
**{base}** = existing Phase-2 {label} runs (lr {lr:g}, seeds 0-2; read from the earlier notebook output, **not retrained**),
**{loss}** = inverse-frequency weighted cross-entropy, **{sampler}** = inverse-frequency WeightedRandomSampler (never combined).
Everything else equals Phase 2: pinned split v2d (3,800 / 950, `d98495d8...5fd1`), 224 px, same augmentation, AdamW + cosine,
batch 32, AMP, 30 epochs, early stopping on val macro-F1 (patience 7), best checkpoint. Weights come from the training split only.
The other architecture is evaluated in its own notebook, against its own baseline.

{what}

**Settings:** Accelerator *GPU T4 x2* (one GPU per run), **Internet ON** (ImageNet weights). **Inputs:** competition
`plant-seedlings-classification`, dataset `plant-seedlings-code` (version 4, unchanged), **output of notebook `notebook428cc7fd3f`**
(version 1, contains the baseline). No test image is read, no predictions are submitted. Validation results only; the validation set is reused."""
WHAT = {
    "smoke": "**SMOKE ONLY (revision 2, checkpoint verification):** checks, unit tests, pre-flight of this architecture and of "
             "EfficientNet-B0, 1 epoch for {loss} and {sampler} with the final evaluation recorded, run verification, bitwise "
             "checkpoint integrity and reload comparison in a fresh process, runtime estimate - then STOP. "
             "The 1-epoch numbers are **not results**.",
    "full": "**FULL RUN:** checks and pre-flight, then {loss} and {sampler} for seeds 0, 1, 2 (6 runs), verification, comparison with {base} "
            "and the pre-defined selection rule (`configs/phase3/selection_criteria.yaml`). No hyperparameter is changed during the run."}

CONFIG = '''# --- configuration -----------------------------------------------------------
EXPECTED_V2_FINGERPRINT = "{fp}"  # pinned split v2d
MODEL, BASELINE, LR = "{model}", "{base}", {lr}
ARMS = {arms}
SEEDS = [0, 1, 2]
EXPECTED_BASELINE_F1 = {f1}   # val macro-F1 of the Phase-2 runs (local backup)
NUM_WORKERS = 4          # as in the baseline runs (the augmentation seeds depend on it)
MAX_HOURS = 8.0          # no new run is started after this much time

WORK = "/kaggle/working"
PROJECT = f"{{WORK}}/plant-seedlings-ml-project"
OUT = f"{{WORK}}/outputs_p3"
BASE_RUNS = f"{{OUT}}/baseline_runs"       # copy of the earlier baseline runs (originals stay read-only)
SMOKE_RUNS, RUNS = f"{{OUT}}/smoke_runs", f"{{OUT}}/runs"      # <root>/<arm>/<model>/lr<lr>_seed<seed>/'''

OVERLAY = '''# --- locate the code dataset, copy it to a writable location and apply the overlay -------------------------
import os, shutil, subprocess, sys, json, time, base64, hashlib, io, zipfile
from pathlib import Path
T0 = time.time()

folder = next((m.parents[2] for m in Path("/kaggle/input").rglob("src/plant_seedlings/__init__.py")), None)
if folder is None:
    raise FileNotFoundError("code not found: attach the 'plant-seedlings-code' dataset")
if Path(PROJECT).exists():
    shutil.rmtree(PROJECT)
shutil.copytree(folder, PROJECT)
os.makedirs(OUT, exist_ok=True)

sha = lambda b: hashlib.sha256(b).hexdigest()
raw = base64.b64decode(PATCH_B64)
assert sha(raw) == PATCH_SHA256, "overlay corrupted"
patch = zipfile.ZipFile(io.BytesIO(raw))
for name in patch.namelist():
    data, target = patch.read(name), Path(PROJECT) / name
    current = sha(target.read_bytes()) if target.exists() else None
    if current == sha(data):
        state = "already part of the dataset"
    elif current == BASE_SHA256.get(name):      # unchanged dataset-v4 file, or a new file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        state = "written"
    else:
        raise RuntimeError(f"{name}: unexpected version in the attached dataset ({current}) - attach version 4 of plant-seedlings-code")
    print(f"  overlay {name}: {state}")

os.chdir(PROJECT)
sys.path.insert(0, f"{PROJECT}/src")
import plant_seedlings
print("code from:", folder, "| version", plant_seedlings.__version__)

def sh(cmd, check=True):
    # run a command, stream its output into the cell, fail loudly on a non-zero exit code
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"command failed with exit code {rc}: {cmd}")
    return rc'''

CHECKS = '''# --- 1. GPU, libraries, pinned split, baseline runs (read only), unit tests --------------------------------
sh("nvidia-smi")
sh(f"python scripts/check_environment.py --out {OUT}/environment_check.json")
import torch
assert torch.cuda.is_available(), "no GPU: set Accelerator to GPU T4 x2"
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
sh(f"python scripts/check_pinned_split.py --expected-fingerprint {EXPECTED_V2_FINGERPRINT}")

SOURCE = next((p.parent for p in sorted(Path("/kaggle/input").rglob(MODEL))
               if p.parent.name == "runs" and (p / f"lr{LR:g}_seed0" / "metrics.json").is_file()), None)
if SOURCE is None:
    raise FileNotFoundError("baseline not found: add the output of notebook428cc7fd3f (E3/E4) as an input")
print("baseline runs found at:", SOURCE)
for seed in SEEDS:
    run = Path(BASE_RUNS) / MODEL / f"lr{LR:g}_seed{seed}"
    shutil.copytree(SOURCE / MODEL / f"lr{LR:g}_seed{seed}", run, dirs_exist_ok=True)
    m = json.loads((run / "metrics.json").read_text())
    assert m["model"] == MODEL and m["lr"] == LR and m["seed"] == seed and m["split_fingerprint"] == EXPECTED_V2_FINGERPRINT
    assert abs(m["val_macro_f1"] - EXPECTED_BASELINE_F1[seed]) < 1e-9, f"seed {seed}: not the verified Phase-2 run"
    print(f"  {BASELINE} seed {seed}: lr {m['lr']:g} | val_macro_f1 {m['val_macro_f1']:.6f} | accuracy {m['val_accuracy']:.6f} "
          f"| mean epoch {m['mean_epoch_seconds']:.1f} s | train {m['train_seconds']:.0f} s")
sh(f"python scripts/verify_phase2.py --runs {BASE_RUNS} --out {OUT}/verify_{BASELINE} --models {MODEL} --seeds 0 1 2 "
   f"--expected-fingerprint {EXPECTED_V2_FINGERPRINT}")

# the comparison with the baseline is only clean if the libraries are those of the baseline runs
from plant_seedlings.utils.env import environment_info
ref = json.loads((Path(BASE_RUNS) / MODEL / f"lr{LR:g}_seed0" / "environment.json").read_text())
cur = environment_info()
keys = ["python", "torch", "torchvision", "timm", "numpy", "sklearn", "cuda_version", "cudnn_version"]
diff = {k: {"baseline": ref.get(k), "now": cur.get(k)} for k in keys if ref.get(k) != cur.get(k)}
Path(OUT, "environment_vs_baseline.json").write_text(json.dumps({"match": not diff, "differences": diff,
    "now": {k: cur.get(k) for k in keys}}, indent=2))
print("LIBRARY VERSIONS IDENTICAL TO THE BASELINE:", "YES" if not diff else f"NO -> {diff}", "|", {k: cur.get(k) for k in keys})
assert not diff, "library versions differ from the baseline runs - stopping before any training"

import timm
from plant_seedlings.config import load_config
mc = load_config(next(iter(ARMS.values())))["model"]
m = timm.create_model(mc["timm_name"], pretrained=True, num_classes=12)
print(f"ImageNet weights {mc['timm_name']} loaded from {m.pretrained_cfg.get('hf_hub_id')}"); del m
sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py")'''

PREFLIGHT = '''# --- 2. pre-flight: configs vs. baseline, weights, sampler, validation isolation, forward/backward ----------
sh(f"python scripts/phase3_preflight.py --model {MODEL} --baseline-runs {BASE_RUNS} --out {OUT}/preflight.json "
   f"--device cuda --set data.num_workers={NUM_WORKERS}")

def run_one(root, arm, seed, epochs=None):
    d = Path(root) / arm / MODEL / f"lr{LR:g}_seed{seed}"
    if (d / "metrics.json").exists():
        print(f"[skip] {arm} seed {seed} is already finished")
        return d
    if (time.time() - T0) / 3600 > MAX_HOURS:
        raise RuntimeError(f"time budget of {MAX_HOURS} h used up before {arm} seed {seed}")
    if d.exists():
        shutil.rmtree(d)
    extra = f" --set train.epochs={epochs}" if epochs else ""
    print(f"\\n===== {arm}  {MODEL}  lr={LR:g}  seed={seed} =====")
    sh(f"python scripts/train.py --config {ARMS[arm]} --set seed={seed} --set train.lr={LR} "
       f"--set data.num_workers={NUM_WORKERS} --set device=cuda{extra} --run-dir {d}")
    return d

def verify_arm(root, arm, seeds, check=True):
    return sh(f"python scripts/verify_phase2.py --runs {root}/{arm} --out {OUT}/verify_{arm}{'_smoke' if root == SMOKE_RUNS else ''} "
              f"--models {MODEL} --seeds {' '.join(map(str, seeds))} --expected-fingerprint {EXPECTED_V2_FINGERPRINT}", check=check) == 0'''

SMOKE = '''# --- 3. smoke: 1 epoch per strategy on the full split, verification, conditions against the baseline ----------
import pandas as pd
from plant_seedlings.phase3 import missing_artifacts
smoke_dirs = {}
for arm in ARMS:
    d = Path(SMOKE_RUNS) / arm / MODEL / f"lr{LR:g}_seed0"
    print(f"\\n===== {arm}  {MODEL}  smoke: 1 epoch, final evaluation recorded =====")
    # the same fit() call as scripts/train.py; it additionally records what the reload check compares against
    sh(f"python scripts/phase3_smoke_train.py --config {ARMS[arm]} --capture {OUT}/capture/{arm} --set seed=0 --set train.lr={LR} "
       f"--set data.num_workers={NUM_WORKERS} --set device=cuda --set train.epochs=1 --run-dir {d}")
    smoke_dirs[arm] = d
for arm, d in smoke_dirs.items():
    verify_arm(SMOKE_RUNS, arm, [0])
    print(f"--- {arm}: balancing.json"); print((d / "balancing.json").read_text())
    print(f"--- {arm}: images per class drawn in epoch 1"); print(pd.read_csv(d / "train_class_counts.csv").T.to_string(header=False))
    h = pd.read_csv(d / "history.csv"); print(h.to_string(index=False))
    assert len(h) == 1 and h[["train_loss", "val_loss", "val_accuracy", "val_macro_f1"]].notna().all().all()
    print(f"{arm}: missing artifacts: {missing_artifacts(d) or 'none'} | files: {sorted(p.name for p in d.iterdir())}")
    assert not missing_artifacts(d)
    print(f"{arm}: strict metrics {json.loads((d / 'strict_metrics.json').read_text())['strict']['n']} images | "
          f"train {json.loads((d / 'metrics.json').read_text())['train_seconds']:.1f} s")
sh(f"python scripts/phase3_report.py --smoke --seeds 0 --model {MODEL} --baseline {BASE_RUNS} --runs {SMOKE_RUNS} --out {OUT}/comparison_smoke")
print("smoke comparison files:", sorted(p.name for p in Path(OUT, "comparison_smoke").iterdir()))'''

OTHER_PREFLIGHT = '''# --- 2b. the extended pre-flight for EfficientNet-B0 on this GPU (checks only, no training) --------------------
OTHER, OTHER_BASE, OTHER_LR = "{other}", "{other_base}", {other_lr}
OTHER_F1 = {other_f1}
OTHER_RUNS = f"{{OUT}}/baseline_runs_{{OTHER}}"
for seed in SEEDS:
    run = Path(OTHER_RUNS) / OTHER / f"lr{{OTHER_LR:g}}_seed{{seed}}"
    shutil.copytree(SOURCE / OTHER / f"lr{{OTHER_LR:g}}_seed{{seed}}", run, dirs_exist_ok=True)
    m = json.loads((run / "metrics.json").read_text())
    assert m["model"] == OTHER and m["lr"] == OTHER_LR and m["split_fingerprint"] == EXPECTED_V2_FINGERPRINT
    assert abs(m["val_macro_f1"] - OTHER_F1[seed]) < 1e-9, f"seed {{seed}}: not the verified Phase-2 run"
sh(f"python scripts/verify_phase2.py --runs {{OTHER_RUNS}} --out {{OUT}}/verify_{{OTHER_BASE}} --models {{OTHER}} --seeds 0 1 2 "
   f"--expected-fingerprint {{EXPECTED_V2_FINGERPRINT}}")
for p in Path(OTHER_RUNS).rglob("best.pt"):
    p.unlink()          # copies only
other_ok = sh(f"python scripts/phase3_preflight.py --model {{OTHER}} --baseline-runs {{OTHER_RUNS}} --out {{OUT}}/preflight_{{OTHER}}.json "
              f"--device cuda --set data.num_workers={{NUM_WORKERS}}", check=False) == 0
print(f"{{OTHER}} pre-flight:", "PASS" if other_ok else "FAIL")'''

RELOAD = '''# --- 4. checkpoint integrity and reload in a fresh process; runtime estimate ----------------------------------
reload_ok = {}
for arm, d in smoke_dirs.items():
    print(f"\\n===== {arm}: checkpoint integrity, evaluation conditions, logits, predictions =====")
    reload_ok[arm] = sh(f"python scripts/phase3_reload_check.py --run {d} --capture {OUT}/capture/{arm} "
                        f"--out {OUT}/reload_check/{arm}", check=False) == 0
base = [json.loads((Path(BASE_RUNS) / MODEL / f"lr{LR:g}_seed{s}" / "metrics.json").read_text()) for s in SEEDS]
base_epoch = sum(m["mean_epoch_seconds"] for m in base) / len(base)
smoke_epoch = {a: float(pd.read_csv(d / "history.csv")["epoch_seconds"].iloc[0]) for a, d in smoke_dirs.items()}
n_runs = len(ARMS) * len(SEEDS)
est = {"model": MODEL, "baseline_mean_epoch_seconds": base_epoch, "smoke_first_epoch_seconds": smoke_epoch, "full_runs": n_runs,
       "expected_hours": round(n_runs * (30 * base_epoch + 60) / 3600, 2),
       "upper_bound_hours": round(n_runs * (30 * max(smoke_epoch.values()) + 60) / 3600, 2),
       "smoke_notebook_hours_so_far": round((time.time() - T0) / 3600, 3)}
Path(OUT, "runtime_estimate.json").write_text(json.dumps(est, indent=2)); print(json.dumps(est, indent=2))'''

FINAL = '''# --- 6. verdict ------------------------------------------------------------------------------------------------
results = {"efficientnet_b0_preflight": other_ok, **{f"reload_check_{a}": ok for a, ok in reload_ok.items()}}
print("SMOKE RESULT:", "ALL PASS" if all(results.values()) else "FAILED", json.dumps(results))
assert all(results.values()), results'''

FULL = '''# --- 3. full runs: both strategies, seeds 0-2 (interleaved by seed so that partial results stay paired) -------
# a failed run is recorded and the remaining runs continue, so that finished results are never lost
failed = []
for seed in SEEDS:
    for arm in ARMS:
        try:
            d = run_one(RUNS, arm, seed)
            m = json.loads((d / "metrics.json").read_text())
            print(f"[finished] {arm} seed {seed}: best epoch {m['best_epoch']}/{m['epochs_run']} | train {m['train_seconds']:.0f} s "
                  f"| elapsed {(time.time() - T0) / 3600:.2f} h")
        except Exception as e:  # noqa: BLE001 - reported below
            failed.append(f"{arm} seed {seed}: {e}")
            print("[RUN FAILED]", failed[-1])'''

VERIFY = '''# --- 4. verification of every run, comparison with the baseline, selection rule, artifact completeness ---------
from plant_seedlings.phase3 import missing_artifacts
status = {"all_runs_finished": not failed}
for arm in ARMS:
    status[f"run_verification_{arm}"] = verify_arm(RUNS, arm, SEEDS, check=False)
status["comparison_conditions_and_selection"] = sh(f"python scripts/phase3_report.py --model {MODEL} --baseline {BASE_RUNS} "
                                                   f"--runs {RUNS} --out {OUT}/comparison", check=False) == 0
incomplete = {f"{arm} seed {s}": missing_artifacts(Path(RUNS) / arm / MODEL / f"lr{LR:g}_seed{s}") for arm in ARMS for s in SEEDS}
incomplete = {k: v for k, v in incomplete.items() if v}
status["all_run_artifacts_present"] = not incomplete
for name in ("comparison/runs.csv", "comparison/paired_deltas_vs_" + BASELINE.lower() + ".csv", "comparison/selection.json"):
    if Path(OUT, name).is_file():
        print(f"--- {name}"); print(Path(OUT, name).read_text())
Path(OUT, "run_status.json").write_text(json.dumps({"status": status, "failed_runs": failed, "missing_artifacts": incomplete}, indent=2))
print("failed runs:", failed or "none", "| missing artifacts:", incomplete or "none")
print("RUN STATUS:", "ALL PASS" if all(status.values()) else "ATTENTION - NOT ALL CHECKS PASSED", json.dumps(status))'''

FINISH = '''# --- {n}. archive (small files only; checkpoints stay in the notebook output) ---------------------------------
zip_path = Path(WORK) / "{zipname}"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(Path(OUT).rglob("*")):
        if p.is_file() and p.suffix != ".pt":
            z.write(p, p.relative_to(OUT))
for p in Path(BASE_RUNS).rglob("best.pt"):
    p.unlink()          # copies only; the original baseline checkpoints stay in the earlier notebook
print("{message}", zip_path, f"| total {{(time.time() - T0) / 60:.1f}} min")
os.chdir(WORK)
shutil.rmtree(PROJECT, ignore_errors=True)'''


def notebook(cells, template: dict) -> dict:
    out = []
    for i, (kind, src) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"p3-{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        out.append(cell)
    return {**template, "cells": out}


def baseline_f1(model: str) -> dict[int, float]:
    spec = ARCHITECTURES[model]
    return {seed: json.loads((BASELINE_RUNS / model / f"lr{spec['lr']:g}_seed{seed}" / "metrics.json").read_text())["val_macro_f1"]
            for seed in (0, 1, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    files, base_sha, raw = overlay(Path(args.base))
    patch = (f"# --- code overlay (generated by scripts/build_phase3_notebook.py; do not edit) ----------------------------\n"
             f"# Phase-2 and Phase-3 code on top of the UNCHANGED dataset `plant-seedlings-code` version 4; every file is checked\n"
             f"# by SHA-256 before it is written. Files: {', '.join(files)}\n"
             f'PATCH_SHA256 = "{sha(raw)}"\nBASE_SHA256 = {json.dumps(base_sha)}\n'
             f'PATCH_B64 = "{base64.b64encode(raw).decode()}"\n')
    template = json.loads((REPO / "notebooks/phase2/kaggle_phase2b_e3_e4_smoke.ipynb").read_text())
    template.pop("cells")
    for (model, kind), filename in NOTEBOOKS.items():
        spec = ARCHITECTURES[model]
        loss, sampler = spec["arms"]
        names = {"base": spec["baseline"], "loss": loss, "sampler": sampler}
        header = HEADER.format(label=spec["label"], kind="smoke test" if kind == "smoke" else "full run", lr=spec["lr"],
                               what=WHAT[kind].format(**names), **names)
        config = CONFIG.format(fp=FINGERPRINT, model=model, base=spec["baseline"], lr=spec["lr"], f1=baseline_f1(model),
                               arms=json.dumps({a: spec["configs"][a] for a in spec["arms"]}))
        cells = [("markdown", header), ("code", config), ("code", patch), ("code", OVERLAY), ("code", CHECKS), ("code", PREFLIGHT)]
        if kind == "smoke":
            other = next(m for m in ARCHITECTURES if m != model)
            cells.append(("code", OTHER_PREFLIGHT.format(other=other, other_base=ARCHITECTURES[other]["baseline"],
                                                         other_lr=ARCHITECTURES[other]["lr"], other_f1=baseline_f1(other))))
            cells += [("code", SMOKE), ("code", RELOAD), ("code", FINISH.format(
                n=5, zipname=f"phase3_{model}_smoke_results.zip",
                message="[SMOKE ONLY] finished; no full training was started. Archive:")), ("code", FINAL)]
        else:
            cells += [("code", FULL), ("code", VERIFY), ("code", FINISH.format(
                n=5, zipname=f"phase3_{model}_results.zip", message="[full run finished - see RUN STATUS above] Archive:"))]
        for k, src in cells:
            if k == "code":
                compile(src, kind, "exec")
        path = REPO / "notebooks" / "phase3" / filename
        if path.exists() and not os.access(path, os.W_OK):
            print(f"[kept] {path.relative_to(REPO)} is read-only (already executed or superseded) - not rewritten")
            continue
        path.write_text(json.dumps(notebook(cells, template), indent=1, ensure_ascii=False) + "\n")
        print(f"[saved] {path.relative_to(REPO)} ({path.stat().st_size / 1024:.0f} KiB)")
    print(f"overlay: {len(files)} files, {len(base_sha)} replace dataset files: {sorted(base_sha)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
