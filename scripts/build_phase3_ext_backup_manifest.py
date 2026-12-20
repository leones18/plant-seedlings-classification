"""SHA-256 manifest and completeness check of the Phase-3 EXTENSION backup; re-check of all earlier artifacts.

    .venv/bin/python scripts/build_phase3_ext_backup_manifest.py

Reads results/kaggle_backup_phase3_extension/, queries the remote output-file lists (read-only) and writes
MANIFEST_PHASE3_EXT.{csv,json} and MANIFEST_PHASE3_EXT_SUMMARY.md there. Earlier backups are re-hashed against their
manifests, and every file recorded before the extension work began is compared with that snapshot.
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results" / "kaggle_backup_phase3_extension"
OLD = REPO / "results" / "kaggle_backup"
SNAPSHOT = REPO / "results/phase3_extension/overnight/preexisting_files_sha256.json"


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P3 = load_module("manifest_p3", "build_phase3_backup_manifest.py")
LISTS = load_module("remote_lists", "fetch_phase3_remote_lists.py")
p12 = P3.p12
# folder -> (notebook slug, version, state on Kaggle, has output, executed local notebook, purpose)
NOTEBOOKS = {
    "convnext_tiny_v1": ("psc-p3ext-convnext-tiny-seeds-3-9", 1, "complete", True, "convnext_tiny",
                         "ConvNeXt-Tiny extension: C0, B3, B4 x seeds 3-9 (21 runs)"),
    "efficientnet_b0_v1_cancelled": ("psc-p3ext-efficientnet-b0-seeds-3-9", 1, "cancelled while queued", False, "efficientnet_b0",
                                     "EfficientNet-B0 extension, first save: never executed (no log, no output)"),
    "efficientnet_b0_v2": ("psc-p3ext-efficientnet-b0-seeds-3-9", 2, "complete", True, "efficientnet_b0",
                           "EfficientNet-B0 extension: B0, B1, B2 x seeds 3-9 (21 runs)"),
}


def main() -> int:
    rows, summary, failures = [], [], []
    for folder, (slug, version, state, has_output, model, purpose) in NOTEBOOKS.items():
        base = ROOT / folder
        if not (base / "downloaded_at_utc.txt").is_file():
            failures.append(f"{folder}: missing or incomplete download")
            continue
        complete = "no output exists"
        if has_output:
            listing = base / "remote_file_list.json"
            if not listing.exists():
                files, _ = LISTS.pages(f"leonhirschpeck/{slug}/{version}")
                listing.write_text(json.dumps([{"name": f["name"], "creationDate": f.get("creationDate")} for f in files], indent=1))
            remote = collections.Counter(e["name"] for e in json.loads(listing.read_text()))
            out = base / "kaggle_output"
            log = out / f"{slug}.log"
            local = collections.Counter(p.name for p in out.rglob("*") if p.is_file() and p != log)
            complete = f"{sum(local.values())}/{sum(remote.values())}"
            if local != remote:
                failures.append(f"{folder}: output differs from the remote list; missing {dict(remote - local)}, extra {dict(local - remote)}")
            if not (log.is_file() and log.stat().st_size > 2):
                failures.append(f"{folder}: execution log missing")
        pulled = sorted((base / "notebook_source").glob("*.ipynb"))
        local_nb = REPO / "notebooks/phase3/extension" / f"kaggle_phase3_ext_{model}_seeds3-9.ipynb"
        if not pulled:
            source = "no source"
            failures.append(f"{folder}: notebook source missing")
        else:
            source = "identical cells" if P3.notebook_cells(pulled[0]) == P3.notebook_cells(local_nb) else "DIFFERS"
            if source == "DIFFERS":
                failures.append(f"{folder}: pulled source differs from {local_nb.name}")
        files = sorted(p for p in base.rglob("*") if p.is_file())
        for p in files:
            try:
                if p.suffix == ".log" and p.name != f"{slug}.log":  # plain-text training logs (the Kaggle log is JSON)
                    text = p.read_text(encoding="utf-8")
                    state_ = f"ok: text, {len(text.splitlines())} lines" if text.strip() else "FAIL: empty log"
                    if not text.strip():
                        failures.append(f"{p.relative_to(ROOT)}: empty log")
                else:
                    state_ = P3.check_file(p)
            except Exception as e:  # noqa: BLE001 - reported, not hidden
                state_ = f"FAIL: {type(e).__name__}: {e}"
                failures.append(f"{p.relative_to(ROOT)}: {state_}")
            rows.append({"notebook_folder": folder, "kaggle_notebook": f"leonhirschpeck/{slug}", "kaggle_version": version,
                         "relative_path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": p12.sha256(p),
                         "check": state_})
        zips = []
        out = base / "kaggle_output"
        for z in sorted(out.glob("*.zip")) if out.is_dir() else []:
            target = next((d for d in out.iterdir() if d.is_dir() and d.name.startswith("outputs")), None)
            n, bad = p12.zip_consistency(z, target)
            zips.append({"zip": z.name, "members_compared": n, "mismatches": bad})
            if bad:
                failures.append(f"{z.relative_to(ROOT)}: {len(bad)} members differ")
        summary.append({"folder": folder, "kaggle_notebook": f"leonhirschpeck/{slug}", "version": version, "state": state,
                        "purpose": purpose, "n_files": len(files), "total_bytes": sum(p.stat().st_size for p in files),
                        "output_downloaded_vs_remote": complete, "has_log": (out / f"{slug}.log").is_file(),
                        "source_vs_local": source, "checkpoints": sum(p.suffix == ".pt" for p in files), "zip_checks": zips,
                        "file_types": dict(collections.Counter(p.suffix.lower() or "(none)" for p in files)),
                        "downloaded_at_utc": (base / "downloaded_at_utc.txt").read_text().strip()})
    earlier = {}
    for manifest in ("MANIFEST.csv", "MANIFEST_PHASE3.csv"):
        old = list(csv.DictReader(open(OLD / manifest, newline="")))
        bad = [r["relative_path"] for r in old if not (OLD / r["relative_path"]).is_file()
               or p12.sha256(OLD / r["relative_path"]) != r["sha256"]]
        earlier[manifest] = (len(old) - len(bad), len(old))
        if bad:
            failures.append(f"earlier backup changed ({manifest}): {bad[:10]}")
    snap = json.loads(SNAPSHOT.read_text())
    changed = [k for k, h in snap.items() if not (REPO / k).is_file() or p12.sha256(REPO / k) != h]
    if changed:
        failures.append(f"files recorded before the extension work have changed: {changed[:20]}")
    readable = sum(r["check"].startswith(("ok", "not opened")) for r in rows)
    counts = {
        "extension backup files readable": (readable, len(rows)),
        "Phase-1/2 backup files unchanged (MANIFEST.csv)": earlier["MANIFEST.csv"],
        "Phase-3 backup files unchanged (MANIFEST_PHASE3.csv)": earlier["MANIFEST_PHASE3.csv"],
        "pre-existing project files unchanged": (len(snap) - len(changed), len(snap)),
    }
    total = sum(r["bytes"] for r in rows)
    with open(ROOT / "MANIFEST_PHASE3_EXT.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "MANIFEST_PHASE3_EXT.json").write_text(json.dumps(
        {"notebooks": summary, "failures": failures, "summary_counts": counts, "total_bytes": total, "files": rows}, indent=1))
    lines = ["# Kaggle backup – Phase 3 extension manifest summary", "",
             f"Files: {len(rows)} | readable: {readable} | size: {total / 1e9:.3f} GB | failures: {len(failures)}", "",
             "| Folder | Version | State | Files | Size (MB) | .pt | Outputs local/remote | Log | Source vs. local notebook | Downloaded (UTC) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| `{s['folder']}` | {s['version']} | {s['state']} | {s['n_files']} | {s['total_bytes'] / 1e6:.1f} | {s['checkpoints']} | "
              f"{s['output_downloaded_vs_remote']} | {'yes' if s['has_log'] else 'no'} | {s['source_vs_local']} | {s['downloaded_at_utc']} |"
              for s in summary]
    lines += ["", "Re-checks:", ""] + [f"- {k}: {a}/{b}" for k, (a, b) in counts.items()]
    lines += ["", "Purpose of each version:", ""] + [f"- `{s['folder']}`: {s['purpose']}" for s in summary]
    lines += ["", "Failures:" if failures else "No failures.", ""] + [f"- {x}" for x in failures]
    lines += ["", "Full per-file list with SHA-256: `MANIFEST_PHASE3_EXT.csv` / `.json`."]
    (ROOT / "MANIFEST_PHASE3_EXT_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
