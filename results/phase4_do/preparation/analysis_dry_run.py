"""Dry run of the whole Phase-4c analysis and report chain on a STAND-IN tree (pipeline test only, no Phase-4c result).

    .venv/bin/python results/phase4_do/preparation/analysis_dry_run.py --scratch DIR [--node-path DIR]

Adapted from results/phase4_ls/preparation/analysis_dry_run.py.
1. builds the stand-in tree (fake_tree_for_do_pipeline_test.py: the verified Phase-4b runs L1-L4 relabelled D1-D4 with consistent
   dropout records and their real logits; the REAL Phase-4b backup serves as the source of the reference logits),
2. runs scripts/phase4do_analysis.py -> scripts/verify_phase4do_results.py --stand-in -> scripts/build_phase4do_assets.py --dry-run ->
   scripts/make_phase4do_literature_file.py -> scripts/build_phase4do_report.cjs --stand-in -> scripts/build_phase4do_pdf.cjs ->
   scripts/verify_phase4do_report.py --stand-in -> scripts/build_phase4do_verification_report.py --stand-in, and
   scripts/build_phase4do_backup_manifest.py on the stand-in backup (remote file list synthesised, nothing is queried),
3. corruption checks: every deliberate corruption must be reported (FAIL in the expected group, or a refusal of the analysis);
   the corruption is undone afterwards and the verification is repeated,
4. checks that nothing earlier changed (SHA-256 of results / docs / paper_assets / configs outside the backups, size + mtime of the backups,
   and the Phase-4b snapshot with its addendum),
5. writes results/phase4_do/preparation/analysis_dry_run.json.
The stand-in numbers are meaningless (they are the Phase-4b label-smoothing runs under other names); only the plumbing is tested.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
OUT = REPO / "results/phase4_do/preparation/analysis_dry_run.json"
FAKE = REPO / "results/phase4_do/preparation/fake_tree_for_do_pipeline_test.py"
LS_ROOT = REPO / "results/kaggle_backup_phase4ls"


def run(cmd, env=None):
    t = time.time()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=REPO, env={**os.environ, **(env or {})})
    return {"returncode": p.returncode, "seconds": round(time.time() - t, 1), "stdout_tail": p.stdout.strip().splitlines()[-6:], "stderr_tail": p.stderr.strip().splitlines()[-6:]}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


BACKUPS = ("results/kaggle_backup", "results/kaggle_backup_phase3_extension", "results/kaggle_backup_phase4", "results/kaggle_backup_phase4ls")


def fingerprint() -> dict:
    """SHA-256 of every earlier small file (results outside the backups, docs, paper_assets, configs), size + mtime of the backups."""
    out = {}
    for base in ("results", "docs", "paper_assets", "configs"):
        for p in sorted((REPO / base).rglob("*")):
            rel = str(p.relative_to(REPO))
            if not p.is_file() or rel.startswith("results/phase4_do") or rel.startswith("configs/phase4_do"):
                continue
            if rel.startswith(BACKUPS):
                st = p.stat()
                out[rel] = f"{st.st_size}:{st.st_mtime_ns}"
            else:
                out[rel] = sha(p)
    return out


def phase4b_snapshot() -> dict:
    snap = json.loads((REPO / "results/phase4_ls/preparation/files_before_the_runs_sha256.json").read_text())
    fix = json.loads((REPO / "results/phase4_ls/preparation/files_after_assets_fix_sha256.json").read_text())["files"]
    changed = [k for k, h in snap.items() if not (REPO / k).is_file() or sha(REPO / k) != (fix[k]["sha256_after_fix"] if k in fix else h)]
    art = [k for k in changed if k.split("/")[0] in ("results", "docs", "paper_assets", "notebooks")]
    return {"files": len(snap), "addendum_files": len(fix), "changed": changed, "changed_artifacts": art}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--node-path", default=os.environ.get("NODE_PATH", ""))
    args = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} exists - nothing is overwritten")
    S = Path(args.scratch)
    if S.exists():
        shutil.rmtree(S)
    S.mkdir(parents=True)
    node = {"NODE_PATH": args.node_path, "REPORT_DATE": "20 December 2026"}
    tree, analysis, ver, assets, rep = S / "tree", S / "analysis", S / "verification", S / "assets", S / "report"
    lit = S / "literature_claims_phase4c_report.json"
    ev: dict = {"stand_in": True, "note": "pipeline test only; stand-in numbers are the Phase-4b label-smoothing runs relabelled, meaningless as Phase-4c results", "steps": {}}
    before, snap_before = fingerprint(), phase4b_snapshot()
    ev["steps"]["build_stand_in_tree"] = run([PY, FAKE, REPO, tree])
    roots = [x for f in sorted(tree.iterdir()) for x in ("--phase4do", f / "kaggle_output/outputs_p4do")]
    ev["steps"]["analysis"] = run([PY, "scripts/phase4do_analysis.py", *roots, "--out", analysis])
    ev["analysis_files"] = sorted(p.name for p in analysis.iterdir()) if analysis.is_dir() else []

    def verify(analysis_dir: Path, out: Path, ls_root: Path = LS_ROOT):
        r = run([PY, "-I", "scripts/verify_phase4do_results.py", "--do-root", tree, "--ls-root", ls_root, "--analysis", analysis_dir, "--out", out, "--stand-in"])
        f = out / "verification_60_runs.json"
        return r, (json.loads(f.read_text()) if f.is_file() else None)

    r, res = verify(analysis, ver)
    ev["steps"]["verify"] = r
    ev["verification"] = {"passed": res["passed"], "total": res["total"], "groups": res["groups"]} if res else None
    ev["steps"]["assets"] = run([PY, "-I", "scripts/build_phase4do_assets.py", "--do-root", tree, "--analysis", analysis, "--dry-run", assets])
    ev["assets"] = {"tables": sorted(p.name for p in (assets / "tables").glob("table*")), "figures": sorted(p.name for p in (assets / "figures").glob("fig*.svg"))}
    ev["steps"]["literature"] = run([PY, "-I", "scripts/make_phase4do_literature_file.py", "--out", lit])
    ev["steps"]["flip_check"] = run(["node", "scripts/build_phase4do_report.cjs", "--analysis", analysis, "--assets", assets, "--verification", ver / "verification_60_runs.json",
                                     "--literature", lit, "--out", rep, "--stand-in", "--flip-check"], node)
    ev["steps"]["report"] = run(["node", "scripts/build_phase4do_report.cjs", "--analysis", analysis, "--assets", assets, "--verification", ver / "verification_60_runs.json",
                                 "--literature", lit, "--out", rep, "--stand-in"], node)
    ev["steps"]["pdf"] = run(["node", "scripts/build_phase4do_pdf.cjs", "--out", rep], node)
    rv = S / "report_verification"

    def verify_report(claims=rep / "phase4do_report_claims.json", md=rep / "paper_ready_results_phase4_dropout.md", literature=lit, out=rv):
        r = run([PY, "-I", "scripts/verify_phase4do_report.py", "--stand-in", "--claims", claims, "--docx", rep / "Phase_4_Dropout_Results.docx", "--pdf", rep / "Phase_4_Dropout_Results.pdf",
                 "--md", md, "--do-root", tree, "--assets", assets, "--literature", literature, "--verification", ver / "verification_60_runs.json", "--out", out])
        f = out / "report_verification_phase4do.json"
        return r, (json.loads(f.read_text()) if f.is_file() else None)

    r, rres = verify_report()
    ev["steps"]["verify_report"] = r
    ev["report_verification"] = {"passed": rres["passed"], "total": rres["total"], "groups": rres["groups"]} if rres else None
    ev["steps"]["verification_report"] = run([PY, "-I", "scripts/build_phase4do_verification_report.py", "--stand-in", "--out", S / "Phase_4_Dropout_Verification_Report.md",
                                              "--runs", ver / "verification_60_runs.json", "--report", rv / "report_verification_phase4do.json", "--claims", rep / "phase4do_report_claims.json",
                                              "--manifest", tree / "MANIFEST_PHASE4DO.json"])
    # --- backup manifest on the stand-in backup (no network: remote list synthesised; expected failures: no pre-run snapshot, stand-in notebook source)
    folders = [f for f in sorted(tree.iterdir()) if f.is_dir()]
    for f in folders:
        (f / "downloaded_at_utc.txt").write_text("2000-01-01T00:00:00Z\n")
        out = f / "kaggle_output"
        slug = {"efficientnet_b0": "psc-p4do-efficientnet-b0-cutmix-dropout", "convnext_tiny": "psc-p4do-convnext-tiny-dropout"}[f.name.split("_do_v")[0]]
        (out / f"{slug}.log").write_text(json.dumps([{"stream_name": "stdout", "time": 0, "data": "stand-in\n"}]))
        (f / "notebook_source").mkdir(exist_ok=True)
        (f / "notebook_source/stand_in.ipynb").write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
        files = [p.name for p in out.rglob("*") if p.is_file() and p.name != f"{slug}.log"]
        (f / "remote_file_list.json").write_text(json.dumps([{"name": n, "creationDate": None} for n in files]))
    ev["steps"]["backup_manifest"] = run([PY, "scripts/build_phase4do_backup_manifest.py", "--root", tree])
    mf = tree / "MANIFEST_PHASE4DO.json"
    if mf.is_file():
        m = json.loads(mf.read_text())
        ev["backup_manifest"] = {"files": len(m["files"]), "failures": m["failures"], "summary_counts": m["summary_counts"],
                                 "note": "expected failures on a stand-in tree only: no pre-run snapshot of Phase 4c yet, stand-in notebook source differs from the prepared notebook"}
    ev["steps"]["backup_script_syntax"] = run(["bash", "-n", "scripts/backup_phase4do_kaggle.sh"])

    # --- corruption checks
    mut = []

    def record(name, rs, group):
        failed = [c for c in rs["checks"] if c["status"] == "FAIL"] if rs else []
        mut.append({"corruption": name, "caught": bool(failed), "expected_group_hit": any(c["group"] == group for c in failed), "failed_checks": len(failed),
                    "first_failures": [f"{c['group']}: {c['check']}"[:160] for c in failed[:3]]})

    def attempt(name, files: dict, group: str, ls_root: Path = LS_ROOT):
        saved = {p: p.read_bytes() for p in files}
        try:
            for p, new in files.items():
                p.write_bytes(new(saved[p]))
            _, rs = verify(analysis, S / f"v_{len(mut)}", ls_root)
            record(name, rs, group)
        finally:
            for p, b in saved.items():
                p.write_bytes(b)

    def flip_logits(b):
        z = np.load(io.BytesIO(b))
        z[0] = np.roll(z[0], 1)
        buf = io.BytesIO()
        np.save(buf, z)
        return buf.getvalue()

    D1 = tree / "efficientnet_b0_do_v1/kaggle_output/outputs_p4do/runs/D1/efficientnet_b0/lr0.001_seed0"
    D3 = tree / "convnext_tiny_do_v1/kaggle_output/outputs_p4do/runs/D3/convnext_tiny/lr0.0001_seed4"
    attempt("new run: argmax of one logits row no longer equals the saved prediction", {D1 / "val_logits.npy": flip_logits}, "validation logits")
    attempt("classifier dropout of one run silently 0.4 instead of 0.2 in config.yaml", {D3 / "config.yaml": lambda b: b.replace(b"dropout: 0.2", b"dropout: 0.4")}, "experimental conditions")
    attempt("metrics.json of one run records dropout 0.4 instead of 0.2", {D1 / "metrics.json": lambda b: b.replace(b'"dropout": 0.2', b'"dropout": 0.4')}, "dropout records")
    attempt("label smoothing re-enabled in one run (config.yaml)", {D3 / "config.yaml": lambda b: b.replace(b"label_smoothing: 0.0", b"label_smoothing: 0.05")}, "experimental conditions")
    # reference logits: a copy of the Phase-4b reference-logit files is corrupted, never the backup itself
    lsc = S / "ls_copy"
    for f in sorted(LS_ROOT.glob("*_ls_v*")):
        src = f / "kaggle_output/outputs_p4ls"
        dst = lsc / f.name / "kaggle_output/outputs_p4ls"
        shutil.copytree(src / "reference_logits", dst / "reference_logits", copy_function=shutil.copyfile)
        shutil.copyfile(src / "reference_logits_manifest.json", dst / "reference_logits_manifest.json")
    refl = lsc / "efficientnet_b0_ls_v1/kaggle_output/outputs_p4ls/reference_logits/A2/efficientnet_b0/seed1/val_logits.npy"
    man = lsc / "convnext_tiny_ls_v1/kaggle_output/outputs_p4ls/reference_logits_manifest.json"
    attempt("reference logits file replaced (SHA-256 of the Phase-4b manifest no longer matches)", {refl: flip_logits}, "reused reference logits (Phase 4b)", lsc)
    attempt("Phase-4b manifest claims a different checkpoint hash", {man: lambda b: b.replace(json.loads(b)["runs"][0]["checkpoint_sha256"].encode(), b"0" * 64)}, "reused reference logits (Phase 4b)", lsc)
    for name, tab, col, grp in (("analysis: one per-run metric changed", "per_run.csv", "val_macro_f1", "cross-check of the analysis files"),
                                ("analysis: one ECE value changed", "calibration_per_run.csv", "ece", "calibration analysis (secondary)"),
                                ("analysis: one fitting value changed", "fitting_per_run.csv", "val_loss_rise", "fitting analysis (descriptive)")):
        import pandas as pd
        alt = S / ("analysis_" + tab.replace(".csv", ""))
        shutil.copytree(analysis, alt)
        t = pd.read_csv(alt / tab)
        t.loc[0, col] = t.loc[0, col] + 0.01
        t.to_csv(alt / tab, index=False)
        _, rs = verify(alt, S / f"v_{tab}")
        record(name, rs, grp)
    alt = S / "analysis_fitting_verdicts"
    shutil.copytree(analysis, alt)
    t = pd.read_csv(alt / "fitting_verdicts.csv")
    t.loc[0, "overfitting"] = "less" if t.loc[0, "overfitting"] != "less" else "more"
    t.to_csv(alt / "fitting_verdicts.csv", index=False)
    _, rs = verify(alt, S / "v_fitting_verdicts")
    record("analysis: one fitting verdict changed", rs, "fitting analysis (descriptive)")
    # the analysis must refuse a run whose conditions differ from its reference
    cfg = D3 / "config.yaml"
    keep = cfg.read_bytes()
    cfg.write_bytes(keep.replace(b"label_smoothing: 0.0", b"label_smoothing: 0.05"))
    # the completion marker is rewritten so that only the condition check can reject the run
    sys.path.insert(0, str(REPO / "src"))
    from plant_seedlings import extension as ext  # noqa: E402
    info = json.loads((D3 / "run_complete.json").read_text())
    marker = (D3 / "run_complete.json").read_bytes()
    ext.write_marker(D3, {k: v for k, v in info.items() if k != "files"})
    r = run([PY, "scripts/phase4do_analysis.py", *roots, "--out", S / "analysis_refused"])
    mut.append({"corruption": "analysis input: label smoothing re-enabled in one run (consistent completion marker)", "caught": r["returncode"] != 0 and not (S / "analysis_refused").exists(),
                "expected_group_hit": any("comparison conditions violated" in x for x in r["stderr_tail"] + r["stdout_tail"]), "failed_checks": None, "first_failures": r["stdout_tail"][-3:] + r["stderr_tail"][-2:]})
    cfg.write_bytes(keep)
    (D3 / "run_complete.json").write_bytes(marker)
    # report-level corruptions
    claims = json.loads((rep / "phase4do_report_claims.json").read_text())
    bad = S / "claims_bad.json"
    c0 = next(c for c in claims["claims"] if c["key"].startswith("d|D1|val_macro_f1|mean"))
    claims_bad = json.loads(json.dumps(claims))
    for c in claims_bad["claims"]:
        if c["id"] == c0["id"]:
            c["text"] = "99.99"
    bad.write_text(json.dumps(claims_bad))
    _, rs = verify_report(claims=bad, out=S / "rv_claims")
    record("report: one recorded data value replaced", rs, "data values")
    mdbad = S / "paper_bad.md"
    mdbad.write_text((rep / "paper_ready_results_phase4_dropout.md").read_text().replace("not distinguishable from", "smaller than", 1))
    _, rs = verify_report(md=mdbad, out=S / "rv_md")
    record("report: fitting wording of the paper summary edited by hand", rs, "data values")
    litbad = S / "lit_bad.json"
    L = json.loads(lit.read_text())
    L[0]["status"] = "unverified"
    litbad.write_text(json.dumps(L))
    _, rs = verify_report(literature=litbad, out=S / "rv_lit")
    record("report: a cited literature claim is unverified but not marked in the text", rs, "literature")
    ev["corruptions"] = mut
    r, res2 = verify(analysis, S / "verification_after")
    ev["verify_after_restore"] = {"passed": res2["passed"], "total": res2["total"]} if res2 else None
    after, snap_after = fingerprint(), phase4b_snapshot()
    ev["earlier_files_fingerprinted"] = len(before)
    ev["earlier_files_changed_during_dry_run"] = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    ev["phase4b_snapshot"] = {"before": snap_before, "after": snap_after}
    ok_steps = all(v["returncode"] == 0 for k, v in ev["steps"].items() if k != "backup_manifest")
    ev["ok"] = bool(ok_steps and res and res["passed"] == res["total"] and rres and rres["passed"] == rres["total"] and res2 and res2["passed"] == res2["total"]
                    and all(m["caught"] and m["expected_group_hit"] for m in mut) and not ev["earlier_files_changed_during_dry_run"] and not snap_after["changed_artifacts"])
    OUT.write_text(json.dumps(ev, indent=1, default=str))
    print(json.dumps({k: ev[k] for k in ("verification", "report_verification", "verify_after_restore", "earlier_files_fingerprinted", "earlier_files_changed_during_dry_run", "ok")}, indent=1))
    print("phase-4b snapshot: changed", snap_after["changed"][:10], "artifacts", snap_after["changed_artifacts"])
    print(*(f"{'CAUGHT' if m['caught'] and m['expected_group_hit'] else 'MISSED'}  {m['corruption']} ({m['failed_checks']} failing checks)" for m in mut), sep="\n")
    print(*(f"step {k}: rc {v['returncode']} {v['seconds']} s" for k, v in ev["steps"].items()), sep="\n")
    return 0 if ev["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
