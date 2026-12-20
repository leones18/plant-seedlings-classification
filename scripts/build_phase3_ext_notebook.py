"""Generate the two Kaggle notebooks of the Phase-3 extension (seeds 3-9), one per architecture, with the same
SHA-256-checked code overlay mechanism as the earlier Phase-3 notebooks.

    python scripts/build_phase3_ext_notebook.py --base results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project

The earlier notebooks and their generator are not changed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import io
import json
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p3builder", REPO / "scripts" / "build_phase3_notebook.py")
P3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P3)
from plant_seedlings.extension import CRITERIA, EXT_SEEDS, sha256  # noqa: E402  (src is on the path after loading P3)
from plant_seedlings.phase3 import ARCHITECTURES  # noqa: E402

OVERLAY_GLOBS = [*P3.OVERLAY_GLOBS, "scripts/phase3_ext.py", "configs/phase3/reference/*.yaml",
                 "configs/phase3/selection_criteria_extension.sha256", "tests/test_phase3_extension.py"]
OUT_DIR = REPO / "notebooks" / "phase3" / "extension"
NOTEBOOKS = {m: f"kaggle_phase3_ext_{m}_seeds3-9.ipynb" for m in ARCHITECTURES}
BUDGET_HOURS, ESTIMATE_MINUTES, TIMEOUT_MINUTES = 11.0, 25, 45

HEADER = """# Plant Seedlings Classification - Phase 3 extension: {label}, seeds 3-9 (21 runs)

**Supplementary analysis**, decided after the three-seed results (seeds 0-2) were observed: not preregistered, not
confirmatory. It trains only the additional seeds **3, 4, 5, 6, 7, 8, 9** of **{base}** (baseline), **{loss}**
(inverse-frequency weighted cross-entropy) and **{sampler}** (inverse-frequency weighted sampling). Seeds 0-2 are not
retrained. Same training code, configurations, learning rate {lr:g}, split v2d, preprocessing, augmentation, pretrained
weights and library versions as before; **no tuning**. The extended selection rule
(`configs/phase3/selection_criteria_extension.yaml`, at least 7 of 10 seeds) was fixed before this run; it is applied
only locally, after both notebooks have finished.

**Settings:** Accelerator **GPU T4 x2** (one GPU per run), **Internet ON**. **Inputs:** competition
`plant-seedlings-classification`, dataset `plant-seedlings-code` (version 4), output of notebook `notebook428cc7fd3f`
(version 1; original baselines, only read). No test image is read, nothing is submitted.

**Order of work:** checks and gates (any failure stops before training) → 21 runs, interleaved by seed → verification.
Every finished run is stored at once with a SHA-256 marker (`run_complete.json`). A failed run is set aside and the others
continue; after three failures in a row, or when a further run might not fit into {budget} h, no new run is started.
The notebook then still ends normally, so that its output is saved: **read the final RUN STATUS.**

**To resume** an incomplete session: attach the output of the earlier version as an additional input and run again;
verified finished runs are copied, only the missing ones are trained."""

CONFIG = '''# --- configuration -----------------------------------------------------------
import time
T0 = time.time()                       # start of the session: the time budget counts from here
EXPECTED_V2_FINGERPRINT = "{fp}"  # pinned split v2d
MODEL, BASELINE, LR = "{model}", "{base}", {lr}
SEEDS = {seeds}      # additional seeds only
EXPECTED_BASELINE_F1 = {f1}   # val macro-F1 of the original Phase-2 runs, seeds 0-2
CRITERIA_SHA256 = "{criteria}"
BUDGET_HOURS, ESTIMATE_MINUTES, TIMEOUT_MINUTES = {budget}, {estimate}, {timeout}   # Kaggle stops a session at 12 h
DEVICE = "cuda"

WORK = "/kaggle/working"
PROJECT = "/kaggle/tmp/plant-seedlings-ml-project"   # code copy outside the saved output
OUT = f"{{WORK}}/outputs_p3ext"'''

OVERLAY = P3.OVERLAY.replace('T0 = time.time()\n', '').replace(
    'shutil.copytree(folder, PROJECT)', 'os.makedirs(Path(PROJECT).parent, exist_ok=True)\nshutil.copytree(folder, PROJECT)')

CHECKS = '''# --- 1. GPU, pinned split, original baseline runs (read only), unit tests ----------------------------------
sh("nvidia-smi")
sh(f"python scripts/check_environment.py --out {OUT}/environment_check.json")
sh(f"python scripts/check_pinned_split.py --expected-fingerprint {EXPECTED_V2_FINGERPRINT}")
assert hashlib.sha256(Path("configs/phase3/selection_criteria_extension.yaml").read_bytes()).hexdigest() == CRITERIA_SHA256
SOURCE = next((p.parent for p in sorted(Path("/kaggle/input").rglob(MODEL))
               if p.parent.name == "runs" and (p / f"lr{LR:g}_seed0" / "metrics.json").is_file()
               and not (p.parent.parent / "status.json").is_file()), None)
if SOURCE is None:
    raise FileNotFoundError("original baseline not found: add the output of notebook428cc7fd3f (E3/E4) as an input")
print("original baseline runs found at:", SOURCE)
for seed in (0, 1, 2):
    m = json.loads((SOURCE / MODEL / f"lr{LR:g}_seed{seed}" / "metrics.json").read_text())
    assert m["model"] == MODEL and m["lr"] == LR and m["seed"] == seed and m["split_fingerprint"] == EXPECTED_V2_FINGERPRINT
    assert abs(m["val_macro_f1"] - EXPECTED_BASELINE_F1[seed]) < 1e-9, f"seed {seed}: not the verified Phase-2 run"
    print(f"  {BASELINE} seed {seed}: val_macro_f1 {m['val_macro_f1']:.6f}")
sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py tests/test_phase3_extension.py")'''

GATES = '''# --- 2. gates (before any training): GPU, library versions, criteria, configurations, pretrained weights, ------
#     re-evaluation of the three original baseline checkpoints; then the Phase-3 pre-flight on the real data
sh(f"python scripts/phase3_ext.py gates --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/gates --device {DEVICE}")
sh(f"python scripts/phase3_preflight.py --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/preflight.json "
   f"--device {DEVICE} --set data.num_workers=4")
print(f"[gates passed after {(time.time() - T0) / 60:.1f} min] training starts now")'''

RUN = '''# --- 3. the 21 runs (resumes verified runs from attached earlier outputs) ---------------------------------------
# never raises: whatever happens here, the session must end normally so that finished runs are saved
rc_run = sh(f"python scripts/phase3_ext.py run --model {MODEL} --baseline-runs {SOURCE} --out {OUT} --device {DEVICE} "
            f"--resume-search /kaggle/input --budget-hours {BUDGET_HOURS} --started-at {T0} "
            f"--estimate-minutes {ESTIMATE_MINUTES} --timeout-minutes {TIMEOUT_MINUTES} "
            f"--seeds {' '.join(map(str, SEEDS))}", check=False)
print(f"run stage exit code {rc_run} (0 = all complete, 3 = incomplete) after {(time.time() - T0) / 3600:.2f} h")'''

VERIFY = '''# --- 4. verification of every finished run ----------------------------------------------------------------------
rc_verify = sh(f"python scripts/phase3_ext.py verify --model {MODEL} --baseline-runs {SOURCE} --out {OUT} --device {DEVICE} "
               f"--seeds {' '.join(map(str, SEEDS))}", check=False)'''

FINISH = '''# --- 5. archive of the small files, output size, final status ---------------------------------------------------
zip_path = Path(WORK) / f"phase3ext_{MODEL}_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(Path(OUT).rglob("*")):
        if p.is_file() and p.suffix != ".pt":
            z.write(p, p.relative_to(OUT))
files = [p for p in Path(WORK).rglob("*") if p.is_file()]
print(f"saved output: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB (limit 20 GB)")
os.chdir(WORK)
shutil.rmtree(PROJECT, ignore_errors=True)
state = json.loads(Path(OUT, "status.json").read_text()) if Path(OUT, "status.json").is_file() else {}
ver = json.loads(Path(OUT, "verification.json").read_text()) if Path(OUT, "verification.json").is_file() else {}
done = bool(ver.get("complete")) and rc_run == 0 and rc_verify == 0
print("job states:", state.get("summary"), "| missing:", ver.get("missing"))
print("RUN STATUS:", "ALL 21 RUNS COMPLETE AND VERIFIED" if done else "INCOMPLETE - resume or investigate (see status.json)",
      f"| total {(time.time() - T0) / 3600:.2f} h")'''


def overlay(base: Path):
    files, base_sha = [], {}
    for pattern in OVERLAY_GLOBS:
        for f in sorted(REPO.glob(pattern)):
            rel = f.relative_to(REPO).as_posix()
            ref = base / rel
            if "__pycache__" in rel or rel in files or (ref.is_file() and ref.read_bytes() == f.read_bytes()):
                continue
            files.append(rel)
            if ref.is_file():
                base_sha[rel] = hashlib.sha256(ref.read_bytes()).hexdigest()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            z.writestr(info, (REPO / rel).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return files, base_sha, buf.getvalue()


def cells_for(model: str, patch: str) -> list[tuple[str, str]]:
    spec_ = ARCHITECTURES[model]
    loss, sampler = spec_["arms"]
    header = HEADER.format(label=spec_["label"], base=spec_["baseline"], loss=loss, sampler=sampler, lr=spec_["lr"], budget=BUDGET_HOURS)
    config = CONFIG.format(fp=P3.FINGERPRINT, model=model, base=spec_["baseline"], lr=spec_["lr"], seeds=list(EXT_SEEDS),
                           f1=P3.baseline_f1(model), criteria=sha256(REPO / CRITERIA), budget=BUDGET_HOURS,
                           estimate=ESTIMATE_MINUTES, timeout=TIMEOUT_MINUTES)
    return [("markdown", header), ("code", config), ("code", patch), ("code", OVERLAY), ("code", CHECKS), ("code", GATES),
            ("code", RUN), ("code", VERIFY), ("code", FINISH)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    files, base_sha, raw = overlay(Path(args.base))
    patch = ("# --- code overlay (generated by scripts/build_phase3_ext_notebook.py; do not edit) ------------------------\n"
             "# applied on top of the UNCHANGED dataset `plant-seedlings-code` version 4; every file is checked by SHA-256\n"
             f"# Files: {', '.join(files)}\n"
             f'PATCH_SHA256 = "{hashlib.sha256(raw).hexdigest()}"\nBASE_SHA256 = {json.dumps(base_sha)}\n'
             f'PATCH_B64 = "{base64.b64encode(raw).decode()}"\n')
    template = json.loads((REPO / "notebooks/phase2/kaggle_phase2b_e3_e4_smoke.ipynb").read_text())
    template.pop("cells")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model, filename in NOTEBOOKS.items():
        cells = cells_for(model, patch)
        for kind, src in cells:
            if kind == "code":
                compile(src, kind, "exec")
        nb = P3.notebook(cells, template)
        for i, cell in enumerate(nb["cells"]):
            cell["id"] = f"p3x-{i:02d}"
        path = out_dir / filename
        if path.exists() and not os.access(path, os.W_OK):
            print(f"[kept] {path} is read-only (already executed) - not rewritten")
            continue
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print(f"[saved] {path} ({path.stat().st_size / 1024:.0f} KiB, SHA-256 {sha256(path)[:16]})")
    print(f"overlay: {len(files)} files, {len(base_sha)} replace dataset files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
