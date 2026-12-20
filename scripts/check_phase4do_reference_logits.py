"""Phase 4c: may the reference logits recovered in Phase 4b be reused (no new inference)?

    .venv/bin/python scripts/check_phase4do_reference_logits.py [--out results/phase4_do/preparation/reference_logits_reuse.json]

For each reference run (A2 EfficientNet-B0 + CutMix, C0 ConvNeXt-Tiny; seeds 0-9) the recovered logits
<Phase-4b output>/reference_logits/<ref>/<model>/seed<N>/val_logits.npy are checked against
  * the SHA-256 recorded in reference_logits_manifest.json of the Phase-4b notebook,
  * the checkpoint SHA-256 recorded there = SHA-256 of best.pt of the local reference run = its entry in the backup MANIFEST,
  * the saved-predictions SHA-256 recorded there = val_predictions.csv of the local reference run,
  * argmax(logits) against the saved predictions (accepted: at most 2 label flips, the tolerance of every earlier re-evaluation;
    the actual count is recorded, 0 expected),
  * shape (950, 12), finite, float32,
  * sample ordering: the filepath / true-label order of the reference predictions equals the pinned validation split
    (splits/v2_grouped/val.csv) and the order of the Phase-4b runs (the Phase-4c runs are produced by the same code path and are
    checked again in the analysis),
  * class ordering: class_to_idx of the reference run equals that of the Phase-4b runs and the sorted class names.
Read-only on all backups; writes one JSON file.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import _bootstrap  # noqa: E402,F401
import importlib.util  # noqa: E402

MAX_FLIPS = 2
REFS = {"efficientnet_b0": "A2", "convnext_tiny": "C0"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest_index() -> dict[str, str]:
    """absolute path -> sha256 of every file listed in the backup manifests of Phases 1/2, 3, 3-extension and 4."""
    idx = {}
    for root, names in ((REPO / "results/kaggle_backup", ["MANIFEST.csv", "MANIFEST_PHASE3.csv"]),
                        (REPO / "results/kaggle_backup_phase3_extension", ["MANIFEST_PHASE3_EXT.csv"]),
                        (REPO / "results/kaggle_backup_phase4", ["MANIFEST_PHASE4.csv"])):
        for n in names:
            for r in csv.DictReader(open(root / n, newline="")):
                idx[str((root / r["relative_path"]).resolve())] = r["sha256"]
    return idx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ls-roots", action="append", default=None)
    ap.add_argument("--out", default=str(REPO / "results/phase4_do/preparation/reference_logits_reuse.json"))
    args = ap.parse_args()
    lsa = _load("phase4ls_analysis_mod", "phase4ls_analysis.py")
    roots = [Path(r) for r in (args.ls_roots or sorted(glob.glob(str(REPO / "results/kaggle_backup_phase4ls/*/kaggle_output/outputs_p4ls"))))]
    p4_roots = sorted(glob.glob(str(REPO / "results/kaggle_backup_phase4/*_v*/kaggle_output/outputs_p4")))
    midx = manifest_index()
    val = pd.read_csv(REPO / "splits/v2_grouped/val.csv")
    classes = sorted(val["label"].unique())
    rows, problems = [], []
    for model, ref in REFS.items():
        root = next((r for r in roots if (r / "reference_logits_manifest.json").is_file()
                     and json.loads((r / "reference_logits_manifest.json").read_text())["model"] == model), None)
        if root is None:
            problems.append(f"{model}: no Phase-4b reference_logits_manifest.json")
            continue
        man = json.loads((root / "reference_logits_manifest.json").read_text())
        entries = {e["seed"]: e for e in man["runs"]}
        # a Phase-4b new run of this model: same evaluation code path as the Phase-4c runs (order / class reference)
        p4b_run = next(iter(sorted((root / "runs").glob(f"*/{model}/*seed0"))))
        p4b_pred = pd.read_csv(p4b_run / "val_predictions.csv")
        p4b_classes = json.loads((p4b_run / "split_manifest.json").read_text())["class_to_idx"]
        ref_dirs = lsa.reference_dirs(model, p4_roots, REPO / "results/kaggle_backup", REPO / "results/kaggle_backup_phase3_extension")
        for seed in range(10):
            e, d = entries.get(seed), ref_dirs.get(seed)
            row = {"model": model, "reference_arm": ref, "seed": seed}
            if e is None or d is None:
                problems.append(f"{model} {ref} seed {seed}: manifest entry or local reference run missing")
                rows.append({**row, "ok": False})
                continue
            f = root / e["logits_file"]
            z = np.load(f)
            pred = pd.read_csv(d / "val_predictions.csv")
            c2i = json.loads((d / "split_manifest.json").read_text())["class_to_idx"]
            ck_local = sha(d / "best.pt")
            ck_manifest = midx.get(str((d / "best.pt").resolve()))
            flips = int((z.argmax(1) != pred["pred"].map(c2i).to_numpy()).sum())
            checks = {
                "logits_sha256_equals_phase4b_manifest": sha(f) == e["logits_sha256"],
                "checkpoint_sha256_recorded_equals_local_best_pt": e["checkpoint_sha256"] == ck_local,
                "local_best_pt_equals_backup_manifest": ck_manifest == ck_local,
                "saved_predictions_sha256_recorded_equals_local": e["saved_predictions_sha256"] == sha(d / "val_predictions.csv"),
                "shape_950x12_finite_float32": z.shape == (950, 12) and bool(np.isfinite(z).all()) and z.dtype == np.float32,
                f"label_flips_at_most_{MAX_FLIPS}": flips <= MAX_FLIPS,
                "sample_order_equals_pinned_val_split": pred["filepath"].tolist() == val["filepath"].tolist() and pred["true"].tolist() == val["label"].tolist(),
                "sample_order_equals_phase4b_runs": pred[["filepath", "true"]].equals(p4b_pred[["filepath", "true"]]),
                "class_order_equals_phase4b_runs_and_sorted_names": c2i == p4b_classes and list(c2i) == classes and list(c2i.values()) == list(range(12)),
                "phase4b_manifest_entry_ok": bool(e.get("ok")) and bool(e.get("true_labels_ok")) and bool(e.get("same_validation_files")),
            }
            ok = all(checks.values())
            if not ok:
                problems.append(f"{model} {ref} seed {seed}: " + ", ".join(k for k, v in checks.items() if not v))
            rows.append({**row, "ok": ok, "label_flips": flips, "max_prob_max_difference_phase4b": e.get("max_prob_max_difference"),
                         "logits_file": str(f.relative_to(REPO) if f.is_relative_to(REPO) else f), "logits_sha256": e["logits_sha256"], "checkpoint_sha256": ck_local,
                         "reference_run": str(d.relative_to(REPO)), "checks": checks})
    n_ok = sum(r["ok"] for r in rows)
    result = {"purpose": "Phase 4c reuses the Phase-4b recovered reference logits; no new reference inference",
              "status": "PASS" if n_ok == 20 and not problems else "FAIL", "runs_ok": n_ok, "runs": len(rows),
              "max_label_flips": max((r.get("label_flips", 99) for r in rows), default=None),
              "max_prob_max_difference_phase4b": max((r.get("max_prob_max_difference_phase4b") or 0 for r in rows), default=None),
              "problems": problems, "runs_detail": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"reference-logit reuse: {result['status']} ({n_ok}/{len(rows)} runs; max label flips {result['max_label_flips']}; "
          f"max top-probability difference in Phase 4b {result['max_prob_max_difference_phase4b']:.2e})")
    for p in problems:
        print("[FAIL]", p)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
