"""Dry run of the Phase-4b analysis infrastructure on a STAND-IN tree (pipeline test only, no Phase-4b result).

    .venv/bin/python results/phase4_ls/preparation/analysis_dry_run.py [--scratch DIR] [--keep]

1. builds the stand-in tree (fake_tree_for_ls_pipeline_test.py: verified Phase-3 balanced runs relabelled L1-L4, consistent
   label-smoothing records, fake validation logits, fake recovered reference logits for the real A2 / C0 runs),
2. runs scripts/phase4ls_analysis.py -> scripts/verify_phase4ls_results.py --stand-in -> scripts/build_phase4ls_assets.py --dry-run,
   and scripts/build_phase4ls_backup_manifest.py on the stand-in backup (the remote file list is synthesised, nothing is queried),
3. mutation checks: six deliberate corruptions, each of which the verifier must report as FAIL (the corruption is undone afterwards),
4. checks that nothing earlier changed (hash of paper_assets and of the Phase-3/4 analysis / verification results, size+mtime of backups),
5. writes results/phase4_ls/preparation/analysis_dry_run.json.
The stand-in numbers are meaningless (fake logits, Phase-3 balancing runs); only the plumbing is tested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
OUT = REPO / "results/phase4_ls/preparation/analysis_dry_run.json"
FAKE = REPO / "results/phase4_ls/preparation/fake_tree_for_ls_pipeline_test.py"


def run(cmd, **kw):
    t = time.time()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=REPO, **kw)
    return {"returncode": p.returncode, "seconds": round(time.time() - t, 1), "stdout_tail": p.stdout.strip().splitlines()[-6:], "stderr_tail": p.stderr.strip().splitlines()[-6:]}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprint() -> dict:
    """SHA-256 of the small earlier results/assets, size+mtime of the large backups: must be identical after the dry run."""
    out = {}
    for base in (REPO / "paper_assets", REPO / "results/phase4/analysis", REPO / "results/phase4/verification", REPO / "results/phase3_extension"):
        for p in sorted(base.rglob("*")) if base.exists() else []:
            if p.is_file():
                out[str(p.relative_to(REPO))] = sha(p)
    for base in (REPO / "results/kaggle_backup", REPO / "results/kaggle_backup_phase3_extension", REPO / "results/kaggle_backup_phase4"):
        for p in sorted(base.rglob("*")):
            if p.is_file():
                st = p.stat()
                out[str(p.relative_to(REPO))] = f"{st.st_size}:{st.st_mtime_ns}"
    return out


def verify(S: Path, analysis: Path, out: Path):
    r = run([PY, "-I", "scripts/verify_phase4ls_results.py", "--ls-root", S, "--analysis", analysis, "--out", out, "--stand-in"])
    f = out / "verification_60_runs.json"
    res = json.loads(f.read_text()) if f.is_file() else None
    return r, res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} exists - nothing is overwritten")
    S = Path(args.scratch or tempfile.mkdtemp(prefix="ls_dry_run_"))
    S.mkdir(parents=True, exist_ok=True)
    tree = S / "tree"
    ev: dict = {"stand_in": True, "note": "pipeline test only; stand-in numbers are meaningless (fake logits, relabelled Phase-3 balancing runs)", "steps": {}}
    before = fingerprint()
    ev["steps"]["build_stand_in_tree"] = run([PY, FAKE, REPO, tree])
    folders = [p for p in sorted(tree.iterdir()) if p.is_dir() and p.name != "analysis"]
    ev["stand_in_folders"] = [p.name for p in folders]
    roots = [p / "kaggle_output/outputs_p4ls" for p in folders]
    analysis = S / "analysis"
    ev["steps"]["analysis"] = run([PY, "scripts/phase4ls_analysis.py", *[x for r in roots for x in ("--phase4ls", r)], "--out", analysis])
    ev["analysis_files"] = sorted(p.name for p in analysis.iterdir())
    r, res = verify(tree, analysis, S / "verification")
    ev["steps"]["verify"] = r
    ev["verification"] = {"passed": res["passed"], "total": res["total"], "groups": res["groups"]} if res else None
    ev["steps"]["assets"] = run([PY, "-I", "scripts/build_phase4ls_assets.py", "--ls-root", tree, "--analysis", analysis, "--dry-run", S / "assets"])
    assets = S / "assets"
    ev["assets"] = {"tables": sorted(p.name for p in (assets / "tables").glob("table*")), "figures": sorted(p.name for p in (assets / "figures").glob("fig*.svg")),
                    "captions": (assets / "captions_phase4ls.md").is_file(), "readme": (assets / "README_phase4ls.md").is_file()}
    # --- backup manifest on the stand-in backup (no network: remote list synthesised, snapshot absent -> reported)
    for f in folders:
        (f / "downloaded_at_utc.txt").write_text("2000-01-01T00:00:00Z\n")
        out = f / "kaggle_output"
        slug = "psc-p4ls-" + f.name.split("_ls_v")[0].replace("_", "-")
        (out / f"{slug}.log").write_text(json.dumps([{"stream_name": "stdout", "time": 0, "data": "stand-in\n"}]))
        (f / "notebook_source").mkdir(exist_ok=True)
        (f / "notebook_source/stand_in.ipynb").write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
        files = [p.name for p in out.rglob("*") if p.is_file() and p.name != f"{slug}.log"]
        (f / "remote_file_list.json").write_text(json.dumps([{"name": n, "creationDate": None} for n in files]))
    spec = [f"{f.name}=psc-p4ls-{f.name.split('_ls_v')[0].replace('_', '-')}:1" for f in folders]
    ev["steps"]["backup_manifest"] = run([PY, "scripts/build_phase4ls_backup_manifest.py", "--root", tree, *[x for s in spec for x in ("--notebook", s)]])
    mf = tree / "MANIFEST_PHASE4LS.json"
    if mf.is_file():
        m = json.loads(mf.read_text())
        ev["backup_manifest"] = {"files": len(m["files"]), "failures": m["failures"], "summary_counts": m["summary_counts"],
                                 "note": "the failures listed are the expected ones for a stand-in tree: no prepared notebook, no pre-run snapshot"}
    ev["steps"]["backup_script_syntax"] = run(["bash", "-n", "scripts/backup_phase4ls_kaggle.sh"])
    # --- mutation checks: each corruption must be caught, then restored
    L1 = tree / "efficientnet_b0_ls_v1" / "kaggle_output/outputs_p4ls/runs/L1/efficientnet_b0/lr0.001_seed0"
    refl = tree / "efficientnet_b0_ls_v1" / "kaggle_output/outputs_p4ls/reference_logits/A2/efficientnet_b0/seed1/val_logits.npy"
    manifest = tree / "efficientnet_b0_ls_v1" / "kaggle_output/outputs_p4ls/reference_logits_manifest.json"
    cfg = L1.parent / "lr0.001_seed3" / "config.yaml"
    mut = []

    def attempt(name, files: dict, expect_group: str, analysis_dir: Path = analysis):
        saved = {p: p.read_bytes() for p in files}
        try:
            for p, new in files.items():
                p.write_bytes(new(saved[p]))
            rr, rs = verify(tree, analysis_dir, S / f"v_{name}")
            failed = [c for c in rs["checks"] if c["status"] == "FAIL"] if rs else []
            mut.append({"mutation": name, "caught": bool(failed), "expected_group_hit": any(c["group"] == expect_group for c in failed), "failed_checks": len(failed),
                        "first_failures": [f"{c['group']}: {c['check']}"[:150] for c in failed[:3]]})
        finally:
            for p, b in saved.items():
                p.write_bytes(b)

    def flip_logits(b):
        import io
        z = np.load(io.BytesIO(b)); z[0] = np.roll(z[0], 1)
        buf = io.BytesIO(); np.save(buf, z); return buf.getvalue()

    attempt("new run: argmax of one logits row no longer equals the saved prediction", {L1 / "val_logits.npy": flip_logits}, "validation logits")
    attempt("reference logits file replaced (SHA-256 of the manifest no longer matches)", {refl: flip_logits}, "recovered reference logits")
    attempt("manifest claims a different checkpoint hash", {manifest: lambda b: b.replace(json.loads(b)["runs"][0]["checkpoint_sha256"].encode(), b"0" * 64)}, "recovered reference logits")
    attempt("label smoothing of one run silently set to 0.10 in config.yaml", {cfg: lambda b: b.replace(b"label_smoothing: 0.05", b"label_smoothing: 0.1")}, "experimental conditions")
    for name, fn, tab, grp in (("analysis: one per-run metric changed", lambda t: t.replace(t.splitlines()[1].split(",")[4], "0.5", 1), "per_run.csv", "cross-check of the analysis files"),
                               ("analysis: one ECE value changed", lambda t: t.replace(t.splitlines()[1].split(",")[3], "0.5", 1), "calibration_per_run.csv", "calibration analysis (secondary)")):
        alt = S / ("analysis_" + tab.replace(".csv", ""))
        shutil.copytree(analysis, alt)
        p = alt / tab
        p.write_text(fn(p.read_text()))
        rr, rs = verify(tree, alt, S / f"v_{tab}")
        failed = [c for c in rs["checks"] if c["status"] == "FAIL"] if rs else []
        mut.append({"mutation": name, "caught": bool(failed), "expected_group_hit": any(c["group"] == grp for c in failed), "failed_checks": len(failed),
                    "first_failures": [f"{c['group']}: {c['check']}"[:150] for c in failed[:3]]})
    ev["mutations"] = mut
    ev["steps"]["verify_after_mutations_restored"] = None
    r, res2 = verify(tree, analysis, S / "verification_after")
    ev["verify_after_restore"] = {"passed": res2["passed"], "total": res2["total"]} if res2 else None
    ev["earlier_artifacts_unchanged"] = fingerprint() == before
    ev["n_earlier_files_fingerprinted"] = len(before)
    ev["ok"] = bool(res and res["passed"] == res["total"] and res2 and res2["passed"] == res2["total"] and all(m["caught"] and m["expected_group_hit"] for m in mut)
                    and ev["earlier_artifacts_unchanged"] and all(v["returncode"] == 0 for k, v in ev["steps"].items() if v and k != "backup_manifest"))
    OUT.write_text(json.dumps(ev, indent=1))
    print(json.dumps({k: ev[k] for k in ("verification", "verify_after_restore", "earlier_artifacts_unchanged", "ok")}, indent=1))
    print(*(f"{'CAUGHT' if m['caught'] else 'MISSED'}  {m['mutation']} ({m['failed_checks']} failing checks)" for m in mut), sep="\n")
    if not args.keep and not args.scratch:
        shutil.rmtree(S, ignore_errors=True)
    return 0 if ev["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
