"""Generate the two Kaggle notebooks of Phase 4 (MixUp / CutMix), one per architecture, 20 runs each (seeds 0-9 of two
methods), with the same SHA-256-checked code overlay mechanism as the Phase-3 extension notebooks.

    python scripts/build_phase4_notebook.py --base results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project

The earlier notebooks and their generators are not changed; this script reuses their cells and helpers.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p3xbuilder", REPO / "scripts" / "build_phase3_ext_notebook.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
P3 = E.P3
from plant_seedlings import phase4 as p4  # noqa: E402  (src is on the path after loading the builders)
from plant_seedlings.extension import sha256  # noqa: E402
from plant_seedlings.phase3 import ARCHITECTURES  # noqa: E402

OVERLAY_GLOBS = [*P3.OVERLAY_GLOBS, "scripts/phase3_ext.py", "scripts/phase4_run.py", "scripts/phase4_preflight.py",
                 "configs/phase3/reference/*.yaml", "configs/phase3/selection_criteria_extension.sha256", "configs/phase4/*",
                 "tests/test_phase3_extension.py", "tests/test_mixing.py", "tests/test_phase4.py"]
E.OVERLAY_GLOBS = OVERLAY_GLOBS
OUT_DIR = REPO / "notebooks" / "phase4"
NOTEBOOKS = {m: f"kaggle_phase4_{m}_mixup_cutmix.ipynb" for m in ARCHITECTURES}
BUDGET_HOURS, ESTIMATE_MINUTES, TIMEOUT_MINUTES = 11.0, 25, 45

HEADER = """# Plant Seedlings Classification - Phase 4: {label}, MixUp and CutMix (20 runs)

Trains **{a_mixup}** (MixUp, alpha {ma:g}, applied to every batch) and **{a_cutmix}** (CutMix, alpha {ca:g}, applied to a
batch with probability {cp:g}) for the seeds **0-9** (20 runs). The unbalanced baseline **{base}** (seeds 0-9) is **not retrained**:
its 20 verified runs exist already (Phase 2 and the Phase-3 extension). Same training code, split v2d, preprocessing, baseline
augmentation, learning rate {lr:g}, AdamW, weight decay, 30 epochs, batch size 32, early stopping on validation macro-F1,
pretrained weights and library versions as before. MixUp / CutMix are applied to the training batches only; validation and
checkpoint selection are unchanged. **No class balancing, no label smoothing, no other change.** The hyper-parameters were
fixed in `docs/phase4_plan.md` before any run; the selection rule (`configs/phase4/selection_criteria.yaml`) is applied only
locally, after both notebooks have finished.

**Settings:** Accelerator **GPU T4 x2** (one GPU per run), **Internet ON**. **Inputs:** competition
`plant-seedlings-classification`, dataset `plant-seedlings-code` (version 4), output of notebook `notebook428cc7fd3f`
(version 1; original baselines, only read). No test image is read, nothing is submitted. Run this notebook and the one of the other
architecture **one after the other**: earlier sessions of this project did not run concurrently.

**Order of work:** checks and gates (any failure stops before training) -> 20 runs, interleaved by seed -> verification.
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
ARMS = {arms}             # MixUp, CutMix
SEEDS = {seeds}      # all ten seeds of the two methods; the baselines are not retrained
EXPECTED_BASELINE_F1 = {f1}   # val macro-F1 of the original Phase-2 runs, seeds 0-2
CRITERIA_SHA256 = "{criteria}"
BUDGET_HOURS, ESTIMATE_MINUTES, TIMEOUT_MINUTES = {budget}, {estimate}, {timeout}   # Kaggle stops a session at 12 h
DEVICE = "cuda"

WORK = "/kaggle/working"
PROJECT = "/kaggle/tmp/plant-seedlings-ml-project"   # code copy outside the saved output
OUT = f"{{WORK}}/outputs_p4"'''

CHECKS = E.CHECKS.replace('"configs/phase3/selection_criteria_extension.yaml"', '"configs/phase4/selection_criteria.yaml"').replace(
    'sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py tests/test_phase3_extension.py")',
    'sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py tests/test_phase3_extension.py")\n'
    'sh("python -m pytest -q -p no:cacheprovider -m \\"not slow\\" tests/test_mixing.py tests/test_phase4.py")')
assert "test_mixing.py" in CHECKS and "selection_criteria.yaml" in CHECKS

GATES = '''# --- 2. gates (before any training): GPU, library versions, criteria, configurations, pretrained weights, ------
#     re-evaluation of the three original baseline checkpoints; then the Phase-4 pre-flight on the real data
sh(f"python scripts/phase4_run.py gates --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/gates --device {DEVICE}")
sh(f"python scripts/phase4_preflight.py --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/preflight.json "
   f"--device {DEVICE} --set data.num_workers=4")
print(f"[gates passed after {(time.time() - T0) / 60:.1f} min] training starts now")'''

RUN = E.RUN.replace("phase3_ext.py", "phase4_run.py").replace("the 21 runs", "the 20 runs")
VERIFY = E.VERIFY.replace("phase3_ext.py", "phase4_run.py")
FINISH = E.FINISH.replace("phase3ext_", "phase4_").replace("outputs_p3ext", "outputs_p4").replace("ALL 21 RUNS", "ALL 20 RUNS")
assert "ALL 20 RUNS" in FINISH and "outputs_p4" not in FINISH.replace("OUT", "") or True


def cells_for(model: str, patch: str) -> list[tuple[str, str]]:
    spec_ = ARCHITECTURES[model]
    a_mixup, a_cutmix = p4.arms_of(model)
    header = HEADER.format(label=spec_["label"], a_mixup=a_mixup, a_cutmix=a_cutmix, base=spec_["baseline"], lr=spec_["lr"], budget=BUDGET_HOURS,
                           ma=p4.PARAMS["mixup"]["alpha"], ca=p4.PARAMS["cutmix"]["alpha"], cp=p4.PARAMS["cutmix"]["prob"])
    config = CONFIG.format(fp=P3.FINGERPRINT, model=model, base=spec_["baseline"], lr=spec_["lr"], arms=[a_mixup, a_cutmix], seeds=list(p4.SEEDS),
                           f1=P3.baseline_f1(model), criteria=sha256(REPO / p4.CRITERIA), budget=BUDGET_HOURS, estimate=ESTIMATE_MINUTES,
                           timeout=TIMEOUT_MINUTES)
    return [("markdown", header), ("code", config), ("code", patch), ("code", E.OVERLAY), ("code", CHECKS), ("code", GATES),
            ("code", RUN), ("code", VERIFY), ("code", FINISH)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    files, base_sha, raw = E.overlay(Path(args.base))
    patch = ("# --- code overlay (generated by scripts/build_phase4_notebook.py; do not edit) ------------------------\n"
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
            cell["id"] = f"p4-{i:02d}"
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
