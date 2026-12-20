"""Verify the local backup of the Kaggle notebooks and write a SHA-256 manifest.

    .venv/bin/python -I scripts/build_backup_manifest.py [--root results/kaggle_backup]

Every file below <root>/<notebook folder>/ is hashed and opened with a reader that matches its type (JSON, CSV, PNG,
zip, Kaggle log, notebook, PyTorch checkpoint with weights_only=True). The zip archives written by the notebooks are
compared member by member with the extracted output files. Writes <root>/MANIFEST.csv, MANIFEST.json and
MANIFEST_SUMMARY.md. Read-only on the backed-up files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

# folder -> notebook metadata (versions as verified on Kaggle; see docs/phase2_plan.md)
NOTEBOOKS = {
    "phase1_final_notebookaaee266647_v2": {
        "phase": "Phase 1", "kaggle_notebook": "leonhirschpeck/notebookaaee266647", "version": 2,
        "purpose": "Final data/split verification (mode FINAL, pinned split v2d, 120 unit tests on Kaggle)",
        "accelerator": "GPU T4 x2"},
    "phase2a_e1_e2_notebooke07d2b60b8_v1": {
        "phase": "Phase 2a", "kaggle_notebook": "leonhirschpeck/notebooke07d2b60b8", "version": 1,
        "purpose": "E1 simple CNN and E2 ResNet18: LR sweep (seed 0) + seeds 1, 2; aggregation and verification",
        "accelerator": "GPU T4 x2"},
    "phase2b_e3_e4_notebook428cc7fd3f_v1": {
        "phase": "Phase 2b", "kaggle_notebook": "leonhirschpeck/notebook428cc7fd3f", "version": 1,
        "purpose": "E3 EfficientNet-B0 and E4 ConvNeXt-Tiny: LR sweep + seeds 1, 2; four-model comparison and verification",
        "accelerator": "GPU T4 x2"},
    "phase2b_smoke_notebook3ea7077983_v1": {
        "phase": "Phase 2b (smoke)", "kaggle_notebook": "leonhirschpeck/notebook3ea7077983", "version": 1,
        "purpose": "Pre-flight checks for E3/E4 (E1/E2 load test, GPU probe, 1-epoch smoke runs, budget estimate); no results",
        "accelerator": "GPU T4 x2"},
}
MANIFEST_NAMES = {"MANIFEST.csv", "MANIFEST.json", "MANIFEST_SUMMARY.md"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_readable(path: Path) -> str:
    """Open the file with a type-specific reader. Returns 'ok: ...' or raises."""
    suf = path.suffix.lower()
    if suf in (".json", ".ipynb"):
        obj = json.loads(path.read_text(encoding="utf-8"))
        if suf == ".ipynb":
            return f"ok: notebook, {len(obj['cells'])} cells"
        return "ok: json"
    if suf == ".log":  # Kaggle execution log = JSON list of stream records
        recs = json.loads(path.read_text(encoding="utf-8"))
        return f"ok: kaggle log, {len(recs)} records"
    if suf == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        return f"ok: csv, {len(rows)} rows"
    if suf in (".md", ".txt", ".yaml", ".yml", ".py", ".toml", ".cfg", ".sh", ".xml", ".html"):
        path.read_text(encoding="utf-8")
        return "ok: text"
    if suf in (".png", ".jpg", ".jpeg"):
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return f"ok: image {im.size[0]}x{im.size[1]}"
    if suf == ".zip":
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f"corrupt member {bad}")
            return f"ok: zip, {len(z.namelist())} members"
    if suf == ".pt":
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=True)
        n = sum(v.numel() for v in ck["model_state"].values())
        return f"ok: checkpoint epoch {ck.get('epoch')}, {n:,} params"
    if suf == ".npy":
        import numpy as np
        a = np.load(path, allow_pickle=False)
        return f"ok: npy {a.shape}"
    if suf == ".pkl":
        return "not opened (pickle is never unpickled; hash only)"
    path.read_bytes()
    return "ok: bytes"


def zip_consistency(zip_path: Path, extracted_root: Path) -> tuple[int, list[str]]:
    """Members of a results zip vs. the extracted files: same SHA-256 for every member that exists on disk."""
    mismatches, n = [], 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            target = extracted_root / name
            if not target.is_file():
                continue
            n += 1
            if hashlib.sha256(z.read(name)).hexdigest() != sha256(target):
                mismatches.append(name)
    return n, mismatches


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/kaggle_backup")
    args = ap.parse_args()
    root = Path(args.root)

    rows, summary, failures = [], [], []
    for folder, meta in NOTEBOOKS.items():
        base = root / folder
        if not base.is_dir():
            failures.append(f"{folder}: missing")
            continue
        files = sorted(p for p in base.rglob("*") if p.is_file() and p.name not in MANIFEST_NAMES)
        kinds: dict[str, int] = {}
        for p in files:
            try:
                status = check_readable(p)
            except Exception as e:  # noqa: BLE001 - reported, not hidden
                status = f"FAIL: {type(e).__name__}: {e}"
                failures.append(f"{p}: {status}")
            kinds[p.suffix.lower() or "(none)"] = kinds.get(p.suffix.lower() or "(none)", 0) + 1
            rows.append({"notebook_folder": folder, "phase": meta["phase"], "kaggle_notebook": meta["kaggle_notebook"],
                         "kaggle_version": meta["version"], "relative_path": str(p.relative_to(root)),
                         "bytes": p.stat().st_size, "sha256": sha256(p), "check": status})
        zips = []
        for z in sorted((base / "kaggle_output").glob("*.zip")):
            out_dir = next((d for d in (base / "kaggle_output").iterdir() if d.is_dir() and d.name.startswith("outputs")), None)
            if out_dir is None:
                continue
            n, bad = zip_consistency(z, out_dir)
            zips.append({"zip": z.name, "compared_with": out_dir.name, "members_compared": n, "mismatches": bad})
            if bad:
                failures.append(f"{z}: {len(bad)} members differ from the extracted files")
        ckpts = [r for r in rows if r["notebook_folder"] == folder and r["relative_path"].endswith("best.pt")]
        summary.append({**meta, "folder": folder, "n_files": len(files),
                        "total_bytes": sum(p.stat().st_size for p in files), "file_types": kinds,
                        "checkpoints": len(ckpts), "downloaded_at_utc": (base / "downloaded_at_utc.txt").read_text().strip()
                        if (base / "downloaded_at_utc.txt").is_file() else None, "zip_checks": zips})

    with open(root / "MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (root / "MANIFEST.json").write_text(json.dumps({"notebooks": summary, "failures": failures, "files": rows}, indent=1))

    lines = ["# Kaggle backup – manifest summary", "",
             f"Files: {len(rows)} | readable: {sum(r['check'].startswith(('ok', 'not opened')) for r in rows)} | "
             f"failures: {len(failures)}", "",
             "| Folder | Kaggle notebook | Version | Files | Size (MB) | Checkpoints | Downloaded (UTC) | Zip vs. extracted |",
             "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        zc = "; ".join(f"{z['zip']}: {z['members_compared']} equal" if not z["mismatches"] else f"{z['zip']}: {len(z['mismatches'])} DIFFER"
                       for z in s["zip_checks"]) or "–"
        lines.append(f"| `{s['folder']}` | `{s['kaggle_notebook']}` | {s['version']} | {s['n_files']} | "
                     f"{s['total_bytes'] / 1e6:.1f} | {s['checkpoints']} | {s['downloaded_at_utc']} | {zc} |")
    lines += ["", "Purpose of each notebook:", ""] + [f"- `{s['folder']}`: {s['purpose']}" for s in summary]
    lines += ["", "Failures:" if failures else "No failures.", ""] + [f"- {x}" for x in failures]
    lines += ["", "Full per-file list with SHA-256: `MANIFEST.csv` / `MANIFEST.json`."]
    (root / "MANIFEST_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
