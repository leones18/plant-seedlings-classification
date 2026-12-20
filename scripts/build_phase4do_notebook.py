"""Generate the two Kaggle notebooks of Phase 4c (classifier dropout), one per architecture, 20 new runs each, with the same
SHA-256-checked code overlay mechanism as the Phase-3 extension / 4 / 4b notebooks, and the launch folders (kernel-metadata.json,
README) of both. Nothing is uploaded.

    python scripts/build_phase4do_notebook.py --base results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project

Reuses the cells and helpers of scripts/build_phase4ls_notebook.py (and through it of the Phase-3 builders); those files are not changed.
Differences to Phase 4b: no reference-logit recovery (the Phase-4b recovered logits of A2 / C0 are reused locally), therefore the only
attached earlier output is the original Phase-2 notebook (needed by the original-baseline and re-evaluation gates).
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
spec = importlib.util.spec_from_file_location("p4lsbuilder", REPO / "scripts" / "build_phase4ls_notebook.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
E, P3 = B.E, B.P3
from plant_seedlings import phase4do as p4do  # noqa: E402  (src is on the path after loading the builders)
from plant_seedlings.extension import sha256  # noqa: E402
from plant_seedlings.phase3 import ARCHITECTURES  # noqa: E402

OVERLAY_GLOBS = [*P3.OVERLAY_GLOBS, "scripts/phase3_ext.py", "scripts/phase4_preflight.py", "scripts/phase4do_run.py", "scripts/phase4do_preflight.py",
                 "configs/phase3/reference/*.yaml", "configs/phase3/selection_criteria_extension.sha256", "configs/phase4/*", "configs/phase4_ls/*",
                 "configs/phase4_do/*", "tests/test_phase3_extension.py", "tests/test_mixing.py", "tests/test_phase4.py", "tests/test_calibration.py",
                 "tests/test_dropout.py", "tests/test_phase4do.py"]
OUT_DIR = REPO / "notebooks" / "phase4_do"
LAUNCH_DIR = REPO / "results" / "phase4_do" / "launch"
NOTEBOOKS = {"efficientnet_b0": "kaggle_phase4do_efficientnet_b0_cutmix_dropout.ipynb", "convnext_tiny": "kaggle_phase4do_convnext_tiny_dropout.ipynb"}
SLUGS = {"efficientnet_b0": "psc-p4do-efficientnet-b0-cutmix-dropout", "convnext_tiny": "psc-p4do-convnext-tiny-dropout"}
BUDGET_HOURS, ESTIMATE_MINUTES, TIMEOUT_MINUTES = B.BUDGET_HOURS, B.ESTIMATE_MINUTES, B.TIMEOUT_MINUTES
DOCKER = B.DOCKER

HEADER = """# Plant Seedlings Classification - Phase 4c: {label}, classifier dropout (20 runs)

Trains **{a1}** (classifier dropout p = {p1:g}) and **{a2}** (p = {p2:g}) for the seeds **0-9** (20 runs) on top of the currently
selected configuration of this architecture: **{ref}** ({ref_desc}, classifier dropout p = {p0:g}). The reference runs are **not
retrained** and not needed here: they and their validation logits (recovered in Phase 4b) are compared locally after both notebooks
have finished. The only change is the probability of the architecture's **own** classifier dropout (timm `drop_rate`: {where});
no layer is added, stochastic depth stays 0, label smoothing stays 0, validation and inference are deterministic (no MC dropout).
Same training code, split v2d, preprocessing, augmentation, learning rate {lr:g}, AdamW, weight decay, 30 epochs, early stopping on
validation macro-F1 (patience 7), batch size 32, pretrained weights and library versions as before. The probabilities were fixed in
`docs/phase4_dropout_plan.md` before any run; the selection rule (`configs/phase4_do/selection_criteria.yaml`) and the calibration
analysis are applied only locally.

**Settings:** Accelerator **GPU T4 x2** (one GPU per run), **Internet ON**. **Inputs:** competition `plant-seedlings-classification`,
dataset `plant-seedlings-code` (version 4), output of the notebook `notebook428cc7fd3f` (original Phase-2 baselines, only read). No
test image is read, nothing is submitted.

**Order of work:** checks and gates (any failure stops before training) -> pre-flight on the real data -> 20 runs, interleaved by
seed -> verification. Every finished run is stored at once with a SHA-256 marker (`run_complete.json`). A failed run is set aside and
the others continue; after three failures in a row, or when a further run might not fit into {budget} h, no new run is started. The
notebook then still ends normally, so that its output is saved: **read the final RUN STATUS.**

**To resume** an incomplete session: attach the output of the earlier version as an additional input and run again; verified finished
runs are copied, only the missing ones are trained."""

CONFIG = B.CONFIG.replace("ARMS = {arms}             # epsilon {eps}", "ARMS = {arms}             # classifier dropout {eps}").replace(
    "outputs_p4ls", p4do.OUTPUT)
assert "classifier dropout {eps}" in CONFIG and p4do.OUTPUT in CONFIG

CHECKS = E.CHECKS.replace('"configs/phase3/selection_criteria_extension.yaml"', f'"{p4do.CRITERIA}"').replace(
    'sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py tests/test_phase3_extension.py")',
    'sh("python -m pytest -q -p no:cacheprovider tests/test_phase3.py tests/test_reload_check.py tests/test_phase3_extension.py")\n'
    'sh("python -m pytest -q -p no:cacheprovider -m \\"not slow\\" tests/test_mixing.py tests/test_phase4.py "\n'
    '   "tests/test_calibration.py tests/test_dropout.py tests/test_phase4do.py")')
assert "test_dropout.py" in CHECKS and p4do.CRITERIA in CHECKS

GATES = '''# --- 2. gates (before any training): GPU, library versions, criteria, configurations, pretrained weights, ------
#     re-evaluation of the three original baseline checkpoints; then the Phase-4c pre-flight on the real data
sh(f"python scripts/phase4do_run.py gates --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/gates --device {DEVICE}")
sh(f"python scripts/phase4do_preflight.py --model {MODEL} --baseline-runs {SOURCE} --out {OUT}/preflight.json "
   f"--device {DEVICE} --set data.num_workers=4")
print(f"[gates passed after {(time.time() - T0) / 60:.1f} min] training starts now")'''

RUN = B.RUN.replace("phase4ls_run.py", "phase4do_run.py")
VERIFY = B.VERIFY.replace("phase4ls_run.py", "phase4do_run.py")
FINISH = B.FINISH.replace("phase4ls_", "phase4do_").replace("outputs_p4ls", p4do.OUTPUT)
assert "phase4do_run.py" in RUN + VERIFY and "phase4do_{MODEL}_results.zip" in FINISH and "ALL 20 RUNS" in FINISH


def reference_text(model: str) -> tuple[str, str]:
    if model == "efficientnet_b0":
        return "EfficientNet-B0 with CutMix, alpha 1.0, probability 0.5", "functional dropout after global average pooling, before the classifier"
    return "the unbalanced ConvNeXt-Tiny baseline", "`head.drop` before `head.fc`"


def cells_for(model: str, patch: str) -> list[tuple[str, str]]:
    spec_ = ARCHITECTURES[model]
    a1, a2 = p4do.arms_of(model)
    desc, where = reference_text(model)
    header = HEADER.format(label=spec_["label"], a1=a1, a2=a2, p1=p4do.DROPOUT[a1], p2=p4do.DROPOUT[a2], ref=p4do.reference_of(model), ref_desc=desc,
                           p0=p4do.REFERENCE_DROPOUT[model], where=where, lr=spec_["lr"], budget=BUDGET_HOURS)
    config = CONFIG.format(fp=P3.FINGERPRINT, model=model, base=spec_["baseline"], ref=p4do.reference_of(model), lr=spec_["lr"], arms=[a1, a2],
                           eps=[p4do.DROPOUT[a1], p4do.DROPOUT[a2]], seeds=list(p4do.SEEDS), f1=P3.baseline_f1(model),
                           criteria=sha256(REPO / p4do.CRITERIA), budget=BUDGET_HOURS, estimate=ESTIMATE_MINUTES, timeout=TIMEOUT_MINUTES)
    return [("markdown", header), ("code", config), ("code", patch), ("code", E.OVERLAY), ("code", CHECKS), ("code", GATES),
            ("code", RUN), ("code", VERIFY), ("code", FINISH)]


def metadata(model: str) -> dict:
    return {"id": f"leonhirschpeck/{SLUGS[model]}", "title": SLUGS[model], "code_file": NOTEBOOKS[model], "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": ["leonhirschpeck/plant-seedlings-code"],
            "kernel_sources": ["leonhirschpeck/notebook428cc7fd3f"],
            "competition_sources": ["plant-seedlings-classification"], "model_sources": [],
            "docker_image": DOCKER, "docker_image_pinning_type": "original", "machine_shape": "NvidiaTeslaT4"}


README = """# Phase 4c launch folders (prepared, NOT pushed)

Each folder holds the notebook and the `kernel-metadata.json` (private, GPU T4, internet on, inputs: dataset `plant-seedlings-code`, the
output of `notebook428cc7fd3f` (original Phase-2 baselines, read by the original-baseline and re-evaluation gates), the competition, the
pinned Docker image of the earlier sessions). The reference runs A2 / C0 are not attached: they are not retrained, and their validation
logits recovered in Phase 4b are reused locally. Nothing has been uploaded or run.

CLI route (only after approval): `kaggle kernels push -p results/phase4_do/launch/<model> --accelerator NvidiaTeslaT4`
(one session per architecture; Kaggle allows two concurrent batch GPU sessions, but queued sessions can wait for hours - Phase 4: up to
about 4.5 h). Browser route: Kaggle > New Notebook > File > Import notebook > the `.ipynb`; Settings: GPU T4 x2, Internet on, add the inputs of
`kernel-metadata.json`, Save Version > Save & Run All. Read the final line `RUN STATUS:` of each notebook.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--launch-dir", default=str(LAUNCH_DIR))
    args = ap.parse_args()
    E.OVERLAY_GLOBS = OVERLAY_GLOBS
    files, base_sha, raw = E.overlay(Path(args.base))
    patch = ("# --- code overlay (generated by scripts/build_phase4do_notebook.py; do not edit) ------------------------\n"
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
            cell["id"] = f"p4do-{i:02d}"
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
