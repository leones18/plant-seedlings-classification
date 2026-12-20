"""Verify the local backup of the Phase-3 Kaggle notebooks and write a SHA-256 manifest.

    .venv/bin/python -I scripts/build_phase3_backup_manifest.py [--root results/kaggle_backup]

Same folder layout, readers and manifest columns as scripts/build_backup_manifest.py (Phase 1/2), written to separate
files (MANIFEST_PHASE3.csv/.json/_SUMMARY.md) so that the existing manifest stays untouched. In addition:
completeness against the remote file list of each notebook version, notebook source vs. the executed local notebook,
result zip vs. extracted files, baseline copies vs. the Phase-2 backup, every checkpoint loaded with
weights_only=True (new checkpoints additionally loaded strictly into their architecture and run on a dummy batch), and
a re-verification of every hash of the Phase-1/2 manifest. Read-only on all backed-up files; downloaded files are never
executed or unpickled.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
spec = importlib.util.spec_from_file_location("backup_manifest_p12", REPO / "scripts" / "build_backup_manifest.py")
p12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p12)

SMOKE, FULL = "leonhirschpeck/notebookfb0a8015fb", "kaggle_phase3"
# folder -> metadata (versions and outcomes as observed on Kaggle; see docs/phase3_plan.md section 8-10)
NOTEBOOKS = {
    "phase3_efficientnet_b0_notebookd88e9f6b27_v1": ("Phase 3 (full)", "leonhirschpeck/notebookd88e9f6b27", 1, "passed",
        "kaggle_phase3_efficientnet_b0_full.ipynb", "Full run EfficientNet-B0: B1, B2 x seeds 0-2, comparison with B0"),
    "phase3_convnext_tiny_notebook65ee84282e_v1": ("Phase 3 (full)", "leonhirschpeck/notebook65ee84282e", 1, "passed",
        "kaggle_phase3_convnext_tiny_full.ipynb", "Full run ConvNeXt-Tiny: B3, B4 x seeds 0-2, comparison with C0"),
    "phase3_smoke_notebookfb0a8015fb_v1_cancelled": ("Phase 3 (smoke)", SMOKE, 1, "cancelled while queued",
        "kaggle_phase3_smoke.ipynb", "EfficientNet-B0 smoke; never executed (no log, no output)"),
    "phase3_smoke_notebookfb0a8015fb_v2_failed": ("Phase 3 (smoke)", SMOKE, 2, "failed",
        "kaggle_phase3_smoke.ipynb", "EfficientNet-B0 smoke; stopped in the pre-flight (defect of one check), no training"),
    "phase3_smoke_notebookfb0a8015fb_v3_passed": ("Phase 3 (smoke)", SMOKE, 3, "passed",
        "kaggle_phase3_smoke_r2.ipynb", "EfficientNet-B0 smoke with corrected pre-flight; 1-epoch pipeline check"),
    "phase3_smoke_notebookfb0a8015fb_v4_failed": ("Phase 3 (smoke)", SMOKE, 4, "failed",
        "kaggle_phase3_convnext_tiny_smoke.ipynb", "ConvNeXt-Tiny smoke; failed in the former checkpoint-reload check"),
    "phase3_smoke_notebookfb0a8015fb_v5_cancelled": ("Phase 3 (smoke)", SMOKE, 5, "cancelled while queued",
        "kaggle_phase3_convnext_tiny_smoke_r2.ipynb", "Revised ConvNeXt-Tiny smoke; never executed (no log, no output)"),
    "phase3_smoke_notebookfb0a8015fb_v6_passed": ("Phase 3 (smoke)", SMOKE, 6, "passed",
        "kaggle_phase3_convnext_tiny_smoke_r2.ipynb", "Revised ConvNeXt-Tiny smoke incl. new reload check; 1-epoch pipeline check"),
}
OUT_NAMES = ("MANIFEST_PHASE3.csv", "MANIFEST_PHASE3.json", "MANIFEST_PHASE3_SUMMARY.md")


def check_file(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pyc":
        path.read_bytes()
        return "ok: bytes (compiled file, never executed)"
    if suf == ".npz":
        import numpy as np
        with np.load(path, allow_pickle=False) as z:
            return "ok: npz " + ", ".join(f"{k}{z[k].shape}" for k in z.files)
    if suf == ".pt":
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=True)
        state = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
        tensors = [v for v in state.values() if torch.is_tensor(v)]
        if not tensors or any(v.is_floating_point() and not torch.isfinite(v).all() for v in tensors):
            raise ValueError("no tensors or non-finite values")
        epoch = ck.get("epoch") if isinstance(ck, dict) else None
        return f"ok: checkpoint epoch {epoch}, {len(tensors)} tensors, {sum(v.numel() for v in tensors):,} values, finite"
    return p12.check_readable(path)


def load_into_architecture(path: Path) -> dict:
    """Strict load of a training checkpoint into a freshly built model (no pretrained download) + dummy forward pass."""
    import torch
    from plant_seedlings.models.factory import build_model, count_parameters

    ck = torch.load(path, map_location="cpu", weights_only=True)
    metrics = json.loads((path.parent / "metrics.json").read_text())
    manifest = json.loads((path.parent / "split_manifest.json").read_text())
    names = [c for c, _ in sorted(manifest["class_to_idx"].items(), key=lambda kv: kv[1])]
    model = build_model({**ck["config"]["model"], "pretrained": False}, len(ck["class_names"]))
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()
    torch.manual_seed(0)
    with torch.inference_mode():
        out = model(torch.randn(2, 3, 224, 224))
    problems = []
    if count_parameters(model) != metrics["num_parameters"]:
        problems.append(f"parameters {count_parameters(model)} != {metrics['num_parameters']}")
    if ck["epoch"] != metrics["best_epoch"]:
        problems.append(f"epoch {ck['epoch']} != best_epoch {metrics['best_epoch']}")
    if list(ck["class_names"]) != names:
        problems.append("class order differs from split manifest")
    if tuple(out.shape) != (2, len(names)) or not torch.isfinite(out).all():
        problems.append(f"bad output {tuple(out.shape)}")
    return {"parameters": count_parameters(model), "epoch": ck["epoch"], "problems": problems}


def notebook_cells(path: Path) -> list[tuple[str, str]]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if src.strip():
            cells.append((c["cell_type"], src.rstrip()))
    return cells


def remote_names(base: Path) -> list[str] | None:
    f = base / "remote_file_list.json"
    return None if not f.is_file() else [e["name"] for e in json.loads(f.read_text())]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO / "results" / "kaggle_backup"))
    args = ap.parse_args()
    root = Path(args.root)
    rows, summary, failures, notes, loaded = [], [], [], [], []

    for folder, (phase, notebook, version, status, executed, purpose) in NOTEBOOKS.items():
        base = root / folder
        if not base.is_dir() or not (base / "downloaded_at_utc.txt").is_file():
            failures.append(f"{folder}: missing or incomplete download")
            continue
        files = sorted(p for p in base.rglob("*") if p.is_file())
        kinds = collections.Counter(p.suffix.lower() or "(none)" for p in files)
        for p in files:
            try:
                state = check_file(p)
            except Exception as e:  # noqa: BLE001 - reported, not hidden
                state = f"FAIL: {type(e).__name__}: {e}"
                failures.append(f"{p.relative_to(root)}: {state}")
            rows.append({"notebook_folder": folder, "phase": phase, "kaggle_notebook": notebook, "kaggle_version": version,
                         "relative_path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": p12.sha256(p),
                         "check": state})

        # completeness: names of all output files on Kaggle vs. the downloaded files (the log is delivered separately)
        out = base / "kaggle_output"
        slug = notebook.split("/")[1]
        local = collections.Counter(p.name for p in out.rglob("*") if p.is_file() and p != out / f"{slug}.log") if out.is_dir() else collections.Counter()
        remote = remote_names(base)
        if remote is None:
            failures.append(f"{folder}: remote_file_list.json missing")
            complete = "not checked"
        else:
            r = collections.Counter(remote)
            complete = f"{sum(local.values())}/{sum(r.values())}"
            if r != local:
                failures.append(f"{folder}: output files differ from the remote list; missing {dict(r - local)}, extra {dict(local - r)}")
        has_log = (out / f"{slug}.log").is_file() and (out / f"{slug}.log").stat().st_size > 2

        # notebook source on Kaggle vs. the executed local notebook
        pulled = sorted((base / "notebook_source").glob("*.ipynb"))
        local_nb = REPO / "notebooks" / "phase3" / executed
        if not pulled:
            source = "no source"
            failures.append(f"{folder}: notebook source missing")
        else:
            a, b = notebook_cells(pulled[0]), notebook_cells(local_nb)
            source = "identical cells" if a == b else f"DIFFERS ({len(a)} vs {len(b)} cells)"
            if a != b:
                notes.append(f"{folder}: pulled source differs from {executed} in "
                             f"{sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))} cell(s)")

        # result zip(s) vs. extracted files
        zips = []
        for z in sorted(out.glob("*.zip")) if out.is_dir() else []:
            target = next((d for d in out.iterdir() if d.is_dir() and d.name.startswith("outputs")), None)
            if target is None:
                continue
            n, bad = p12.zip_consistency(z, target)
            with zipfile.ZipFile(z) as zf:
                members = sum(not m.endswith("/") for m in zf.namelist())
            zips.append({"zip": z.name, "members": members, "members_compared": n, "mismatches": bad, "bytes": z.stat().st_size})
            if bad or n != members:
                failures.append(f"{z.relative_to(root)}: compared {n}/{members}, different: {bad}")

        # checkpoints: strict load into the architecture
        ckpts = sorted(base.rglob("best.pt"))  # copies of baseline checkpoints included
        for c in ckpts:
            try:
                res = load_into_architecture(c)
            except Exception as e:  # noqa: BLE001
                res = {"problems": [f"{type(e).__name__}: {e}"]}
            res["path"] = str(c.relative_to(root))
            res["kind"] = "baseline copy" if {"baseline_runs", "b0_runs"} & set(c.parts) else ("new run" if folder.endswith("_v1") and "full" in phase else "smoke run")
            loaded.append(res)
            if res["problems"]:
                failures.append(f"{res['path']}: {res['problems']}")

        summary.append({"folder": folder, "phase": phase, "kaggle_notebook": notebook, "version": version, "status": status,
                        "purpose": purpose, "executed_file": executed, "source_vs_local": source, "n_files": len(files),
                        "output_files_downloaded_vs_remote": complete, "has_log": has_log,
                        "total_bytes": sum(p.stat().st_size for p in files), "file_types": dict(kinds),
                        "checkpoints_pt": sum(p.suffix == ".pt" for p in files), "best_pt": len(ckpts),
                        "downloaded_at_utc": (base / "downloaded_at_utc.txt").read_text().strip(), "zip_checks": zips})

    # baseline copies inside the Phase-3 outputs vs. the Phase-2 backup (byte identity)
    p2 = {"efficientnet_b0": root / "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs",
          "convnext_tiny": root / "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"}
    by_path = {r["relative_path"]: r["sha256"] for r in rows}
    identity = collections.defaultdict(lambda: {"equal": 0, "different": [], "only_in_copy": 0, "checkpoints_equal": 0})
    for r in rows:
        parts = Path(r["relative_path"]).parts
        copy_dir = next((d for d in ("baseline_runs", "b0_runs") if d in parts), None)  # b0_runs: first smoke notebook
        if copy_dir is None:
            continue
        rel = Path(*parts[parts.index(copy_dir) + 1:])
        orig = p2.get(rel.parts[0], Path()) / rel
        slot = identity[r["notebook_folder"]]
        if not orig.is_file():
            slot["only_in_copy"] += 1
        elif p12.sha256(orig) == r["sha256"]:
            slot["equal"] += 1
            slot["checkpoints_equal"] += rel.name == "best.pt"
        else:
            slot["different"].append(str(rel))
    for folder, s in identity.items():
        for d in s["different"]:
            if d.endswith(("best.pt", "val_predictions.csv", "metrics.json", "history.csv", "config.yaml")):
                failures.append(f"{folder}: baseline copy differs from the Phase-2 backup: {d}")

    # checkpoint hashes recorded on Kaggle by the reload check (smoke V6)
    recorded = []
    for f in sorted(root.glob("phase3_smoke_*/kaggle_output/**/original.json")):
        want = json.loads(f.read_text()).get("checkpoint_sha256")
        arm, folder = f.parent.name, f.relative_to(root).parts[0]
        hits = [r for r in rows if r["notebook_folder"] == folder and r["relative_path"].endswith("best.pt")
                and f"/smoke_runs/{arm}/" in r["relative_path"]]
        match = len(hits) == 1 and hits[0]["sha256"] == want
        recorded.append({"record": str(f.relative_to(root)), "recorded_sha256": want, "match": match,
                         "checkpoint": hits[0]["relative_path"] if hits else None})
        if not match:
            failures.append(f"{f.relative_to(root)}: recorded checkpoint hash does not match the downloaded best.pt")

    # Phase-1/2 backup untouched
    old = list(csv.DictReader(open(root / "MANIFEST.csv", newline="")))
    old_bad = [r["relative_path"] for r in old
               if not (root / r["relative_path"]).is_file() or p12.sha256(root / r["relative_path"]) != r["sha256"]]
    if old_bad:
        failures.append(f"Phase-1/2 backup changed: {old_bad[:10]}")

    with open(root / OUT_NAMES[0], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    extra = {"baseline_copy_identity": identity, "checkpoint_loads": loaded, "kaggle_recorded_checkpoint_hashes": recorded,
             "phase12_manifest_reverified": {"files": len(old), "unchanged": len(old) - len(old_bad)}, "notes": notes}
    (root / OUT_NAMES[1]).write_text(json.dumps({"notebooks": summary, "failures": failures, **extra, "files": rows}, indent=1))

    ok = sum(r["check"].startswith(("ok", "not opened")) for r in rows)
    new = [x for x in loaded if x["kind"] == "new run"]
    lines = ["# Kaggle backup – Phase 3 manifest summary", "",
             f"Files: {len(rows)} | readable: {ok} | size: {sum(r['bytes'] for r in rows) / 1e6:.1f} MB | failures: {len(failures)}", "",
             "| Folder | Version | Status | Files | Size (MB) | .pt files | Outputs local/remote | Log | Source vs. executed file | Zip vs. extracted | Downloaded (UTC) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        zc = "; ".join(f"{z['members_compared']}/{z['members']} equal" if not z["mismatches"] else f"{len(z['mismatches'])} DIFFER"
                       for z in s["zip_checks"]) or "–"
        lines.append(f"| `{s['folder']}` | {s['version']} | {s['status']} | {s['n_files']} | {s['total_bytes'] / 1e6:.1f} | "
                     f"{s['checkpoints_pt']} | {s['output_files_downloaded_vs_remote']} | {'yes' if s['has_log'] else 'no'} | "
                     f"{s['source_vs_local']} | {zc} | {s['downloaded_at_utc']} |")
    lines += ["", f"Checkpoints: {len(new)} new full-run `best.pt`, {sum(not x['problems'] for x in new)} loaded strictly into their "
              f"architecture (parameter count, best epoch, class order, finite dummy forward pass); all `best.pt`: "
              f"{sum(not x['problems'] for x in loaded)}/{len(loaded)} loaded.",
              "", "Baseline copies inside the Phase-3 outputs vs. the Phase-2 backup (byte comparison):", ""]
    lines += [f"- `{k}`: {v['equal']} identical (incl. {v['checkpoints_equal']} checkpoints), {len(v['different'])} different"
              f"{' (' + ', '.join(sorted({Path(d).name for d in v['different']})) + ')' if v['different'] else ''}, "
              f"{v['only_in_copy']} only in the copy" for k, v in identity.items()]
    lines += ["", f"Checkpoint SHA-256 recorded on Kaggle at save time (smoke V6) equal to the downloaded files: "
              f"{sum(x['match'] for x in recorded)}/{len(recorded)}.",
              f"Phase-1/2 backup re-verified against MANIFEST.csv: {len(old) - len(old_bad)}/{len(old)} unchanged.", "",
              "Purpose of each version:", ""] + [f"- `{s['folder']}`: {s['purpose']}" for s in summary]
    if notes:
        lines += ["", "Notes:", ""] + [f"- {n}" for n in notes]
    lines += ["", "Failures:" if failures else "No failures.", ""] + [f"- {x}" for x in failures]
    lines += ["", "Full per-file list with SHA-256: `MANIFEST_PHASE3.csv` / `MANIFEST_PHASE3.json`."]
    (root / OUT_NAMES[2]).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
