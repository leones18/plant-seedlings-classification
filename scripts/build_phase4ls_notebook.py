"""Generate the two Kaggle notebooks of Phase 4b (label smoothing), one per architecture, 20 new runs each, with the same
SHA-256-checked code overlay mechanism as the Phase-3 extension / Phase-4 notebooks, and the launch folders (kernel-metadata.json,
README) of both. Nothing is uploaded.

    python scripts/build_phase4ls_notebook.py --base results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project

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
from plant_seedlings import phase4ls as p4ls  # noqa: E402
from plant_seedlings.extension import sha256  # noqa: E402
from plant_seedlings.phase3 import ARCHITECTURES  # noqa: E402

OVERLAY_GLOBS = [*P3.OVERLAY_GLOBS, "scripts/phase3_ext.py", "scripts/phase4_preflight.py", "scripts/phase4ls_run.py", "scripts/phase4ls_preflight.py",
                 "configs/phase3/reference/*.yaml", "configs/phase3/selection_criteria_extension.sha256", "configs/phase4/*", "configs/phase4_ls/*",
                 "tests/test_phase3_extension.py", "tests/test_mixing.py", "tests/test_phase4.py", "tests/test_label_smoothing.py",
                 "tests/test_calibration.py", "tests/test_phase4ls.py"]
E.OVERLAY_GLOBS = OVERLAY_GLOBS
OUT_DIR = REPO / "notebooks" / "phase4_ls"
LAUNCH_DIR = REPO / "results" / "phase4_ls" / "launch"
NOTEBOOKS = {"efficientnet_b0": "kaggle_phase4ls_efficientnet_b0_cutmix_ls.ipynb", "convnext_tiny": "kaggle_phase4ls_convnext_tiny_ls.ipynb"}
SLUGS = {"efficientnet_b0": "psc-p4ls-efficientnet-b0-cutmix-ls", "convnext_tiny": "psc-p4ls-convnext-tiny-ls"}
# the reference runs are READ from the saved outputs of earlier notebooks (attached as inputs); nothing of them is retrained
REFERENCE_SOURCES = {"efficientnet_b0": ["leonhirschpeck/psc-p4-efficientnet-b0-mixup-cutmix"],       # A2, seeds 0-9 (version 3)
                     "convnext_tiny": ["leonhirschpeck/psc-p3ext-convnext-tiny-seeds-3-9"]}            # C0, seeds 3-9 (seeds 0-2: notebook428cc7fd3f)
BUDGET_HOURS, ESTIMATE_MINUTES, TIMEOUT_MINUTES = 11.0, 25, 45
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"

HEADER = """# Plant Seedlings Classification - Phase 4b: {label}, label smoothing (20 runs)

Trains **{a1}** (label smoothing epsilon = {e1:g}) and **{a2}** (epsilon = {e2:g}) for the seeds **0-9** (20 runs) on top of the
currently selected configuration of this architecture: **{ref}** ({ref_desc}). The reference runs (seeds 0-9) are **not
retrained**: their verified outputs are attached as inputs and only read; their validation logits (not stored at the time) are
recovered by deterministic inference of the saved checkpoints (`reflogits`). Target distribution `q = (1 - epsilon) * t + epsilon / K`
(K = 12), applied once to the final training target (for CutMix: to the mixed target); validation, early stopping on validation
macro-F1 (patience 7), checkpoint selection and every reported metric use the original hard labels and are unchanged. Same training
code, split v2d, preprocessing, augmentation, learning rate {lr:g}, AdamW, weight decay, 30 epochs, batch size 32, pretrained weights and
library versions as before. **No other change and no additional regularisation.** The epsilon values were fixed in
`docs/phase4_label_smoothing_plan.md` before any run; the selection rule (`configs/phase4_ls/selection_criteria.yaml`) and the
calibration analysis are applied only locally, after both notebooks have finished.

**Settings:** Accelerator **GPU T4 x2** (one GPU per run), **Internet ON**. **Inputs:** competition `plant-seedlings-classification`,
dataset `plant-seedlings-code` (version 4), outputs of the notebooks {inputs} (reference runs, only read). No test image is read,
nothing is submitted. Run this notebook and the one of the other architecture **one after the other**.

**Order of work:** checks and gates (any failure stops before training) -> pre-flight on the real data -> recovery of the reference
logits -> 20 runs, interleaved by seed -> verification. Every finished run is stored at once with a SHA-256 marker
(`run_complete.json`). A failed run is set aside and the others continue; after three failures in a row, or when a further run might
not fit into {budget} h, no new run is started. The notebook then still ends normally, so that its output is saved: **read the final RUN STATUS.**

**To resume** an incomplete session: attach the output of the earlier version as an additional input and run again; verified finished
runs are copied, only the missing ones are trained."""

CONFIG = '''# --- configuration -----------------------------------------------------------
import time
T0 = time.time()                       # start of the session: the time budget counts from here
EXPECTED_V2_FINGERPRINT = "{fp}"  # pinned split v2d
MODEL, BASELINE, REFERENCE, LR = "{model}", "{base}", "{ref}", {lr}
ARMS = {arms}             # epsilon {eps}
SEEDS = {seeds}      # all ten seeds; the reference runs are not retrained
EXPECTED_BASELINE_F1 = {f1}   # val macro-F1 of the original Phase-2 runs, seeds 0-2
CRITERIA_SHA256 = "{criteria}"
BUDGET_HOURS, ESTIMATE_MINUTES, TIMEOUT_MINUTES = {budget}, {estimate}, {timeout}   # Kaggle stops a session at 12 h
DEVICE = "cuda"

WORK = "/kaggle/working"
PROJECT = "/kaggle/tmp/plant-seedlings-ml-project"   # code copy outside the saved output
OUT = f"{{WORK}}/outputs_p4ls"'''

CHECKS = E.CHECKS.replace('"configs/phase3/selection_criteria_extension.yaml"', '"configs/phase4_ls/selection_criteria.yaml"').replace(
    'sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py tests/test_phase3_extension.py")',
    'sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py tests/test_phase3_extension.py")\n'
    'sh("python -m pytest -q -p no:cacheprovider -m \\"not slow\\" tests/test_mixing.py tests/test_phase4.py "\n'
    '   "tests/test_label_smoothing.py tests/test_calibration.py tests/test_phase4ls.py")')
assert "test_label_smoothing.py" in CHECKS and "phase4_ls/selection_criteria.yaml" in CHECKS

GATES = '''# --- 2. gates (before any training): GPU, library versions, criteria, configurations, pretrained weights, ------
#     re-evaluation of the three original baseline checkpoints, presence of the reference runs (seeds 0-9);
#     then the Phase-4b pre-flight on the real data; then the recovery of the reference logits
sh(f"python scripts/phase4ls_run.py gates --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/gates --device {DEVICE} "
   f"--reference-search /kaggle/input")
sh(f"python scripts/phase4ls_preflight.py --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/preflight.json "
   f"--device {DEVICE} --set data.num_workers=4")
sh(f"python scripts/phase4ls_run.py reflogits --model {MODEL} --baseline-runs {SOURCE} --out {OUT} --device {DEVICE} "
   f"--reference-search /kaggle/input")
print(f"[gates passed after {(time.time() - T0) / 60:.1f} min] training starts now")'''

RUN = E.RUN.replace("phase3_ext.py", "phase4ls_run.py").replace("the 21 runs", "the 20 runs")
VERIFY = E.VERIFY.replace("phase3_ext.py", "phase4ls_run.py")
FINISH = E.FINISH.replace("phase3ext_", "phase4ls_").replace("outputs_p3ext", "outputs_p4ls").replace("ALL 21 RUNS", "ALL 20 RUNS")
assert "ALL 20 RUNS" in FINISH and "phase4ls_{MODEL}_results.zip" in FINISH and "phase4ls_run.py" in RUN + VERIFY


def reference_text(model: str) -> tuple[str, str]:
    if model == "efficientnet_b0":
        return ("EfficientNet-B0 with CutMix, alpha 1.0, probability 0.5, epsilon 0", "`psc-p4-efficientnet-b0-mixup-cutmix` (version 3) and `notebook428cc7fd3f`")
    return ("the unbalanced ConvNeXt-Tiny baseline, epsilon 0", "`psc-p3ext-convnext-tiny-seeds-3-9` and `notebook428cc7fd3f`")


def cells_for(model: str, patch: str) -> list[tuple[str, str]]:
    spec_ = ARCHITECTURES[model]
    a1, a2 = p4ls.arms_of(model)
    desc, inputs = reference_text(model)
    header = HEADER.format(label=spec_["label"], a1=a1, a2=a2, e1=p4ls.EPSILONS[a1], e2=p4ls.EPSILONS[a2], ref=p4ls.reference_of(model), ref_desc=desc,
                           lr=spec_["lr"], inputs=inputs, budget=BUDGET_HOURS)
    config = CONFIG.format(fp=P3.FINGERPRINT, model=model, base=spec_["baseline"], ref=p4ls.reference_of(model), lr=spec_["lr"], arms=[a1, a2],
                           eps=[p4ls.EPSILONS[a1], p4ls.EPSILONS[a2]], seeds=list(p4ls.SEEDS), f1=P3.baseline_f1(model),
                           criteria=sha256(REPO / p4ls.CRITERIA), budget=BUDGET_HOURS, estimate=ESTIMATE_MINUTES, timeout=TIMEOUT_MINUTES)
    return [("markdown", header), ("code", config), ("code", patch), ("code", E.OVERLAY), ("code", CHECKS), ("code", GATES),
            ("code", RUN), ("code", VERIFY), ("code", FINISH)]


def metadata(model: str) -> dict:
    return {"id": f"leonhirschpeck/{SLUGS[model]}", "title": SLUGS[model], "code_file": NOTEBOOKS[model], "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": ["leonhirschpeck/plant-seedlings-code"],
            "kernel_sources": ["leonhirschpeck/notebook428cc7fd3f", *REFERENCE_SOURCES[model]],
            "competition_sources": ["plant-seedlings-classification"], "model_sources": [],
            "docker_image": DOCKER, "docker_image_pinning_type": "original", "machine_shape": "NvidiaTeslaT4"}


README = """# Phase 4b launch folders (prepared, NOT pushed)

Each folder holds the notebook and the `kernel-metadata.json` (private, GPU, internet on, inputs: dataset `plant-seedlings-code`, the
reference outputs listed under `kernel_sources` (`notebook428cc7fd3f` = original Phase-2 baselines, plus the output of the notebook that holds
the reference runs of that architecture), the competition, the pinned Docker image of the earlier sessions). Nothing has been uploaded or run.

CLI route (only after approval): `kaggle kernels push -p results/phase4_ls/launch/<model> --accelerator NvidiaTeslaT4`
(one session per architecture; Kaggle allows two concurrent batch GPU sessions, but queued sessions can wait for hours - Phase 4: up to
about 4.5 h). Browser route: Kaggle > New Notebook > File > Import notebook > the `.ipynb`; Settings: GPU T4 x2, Internet on, add the inputs of
`kernel-metadata.json`, Save Version > Save & Run All. Read the final line `RUN STATUS:` of each notebook.
`kernel_sources` without a version use the latest version of that notebook: `psc-p4-efficientnet-b0-mixup-cutmix` must resolve to version 3
(the only version with output), `psc-p3ext-convnext-tiny-seeds-3-9` to version 1.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--launch-dir", default=str(LAUNCH_DIR))
    args = ap.parse_args()
    files, base_sha, raw = E.overlay(Path(args.base))
    patch = ("# --- code overlay (generated by scripts/build_phase4ls_notebook.py; do not edit) ------------------------\n"
             "# applied on top of the UNCHANGED dataset `plant-seedlings-code` version 4; every file is checked by SHA-256\n"
             f"# Files: {', '.join(files)}\n"
             f'PATCH_SHA256 = "{hashlib.sha256(raw).hexdigest()}"\nBASE_SHA256 = {json.dumps(base_sha)}\n'
             f'PATCH_B64 = "{base64.b64encode(raw).decode()}"\n')
    template = json.loads((REPO / "notebooks/phase2/kaggle_phase2b_e3_e4_smoke.ipynb").read_text())
    template.pop("cells")
    out_dir, launch = Path(args.out_dir), Path(args.launch_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    launch.mkdir(parents=True, exist_ok=True)
    (launch / "README.md").write_text(README)
    for model, filename in NOTEBOOKS.items():
        cells = cells_for(model, patch)
        for kind, src in cells:
            if kind == "code":
                compile(src, kind, "exec")
        nb = P3.notebook(cells, template)
        for i, cell in enumerate(nb["cells"]):
            cell["id"] = f"p4ls-{i:02d}"
        text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
        for path in (out_dir / filename, launch / model / filename):
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and not os.access(path, os.W_OK):
                print(f"[kept] {path} is read-only (already executed) - not rewritten")
                continue
            path.write_text(text)
        (launch / model / "kernel-metadata.json").write_text(json.dumps(metadata(model), indent=2) + "\n")
        print(f"[saved] {out_dir / filename} ({len(text) / 1024:.0f} KiB, SHA-256 {sha256(out_dir / filename)[:16]}) + launch folder {launch / model}")
    print(f"overlay: {len(files)} files, {len(base_sha)} replace dataset files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
