"""Dry run of the Phase-4d analysis, independent verifier and backup manifest on a STAND-IN tree, done BEFORE the launch (no Phase-4d result).

    .venv/bin/python results/phase4_wd/preparation/analysis_dry_run.py --scratch DIR

1. builds the stand-in tree (fake_tree_for_wd_pipeline_test.py: the verified Phase-4c runs D1-D4 relabelled W1-W4; real Phase-4b reference logits),
2. runs scripts/phase4wd_analysis.py, scripts/verify_phase4wd_results.py --stand-in and scripts/build_phase4wd_backup_manifest.py (remote file
   list synthesised, nothing is queried),
3. corruption checks: every deliberate corruption (each on its own clone of the files) must be reported in the expected group; the verification is then repeated,
4. checks that nothing earlier changed (SHA-256 of results / docs / paper_assets / configs outside the backups, size + mtime of the backups,
   and the Phase-4c snapshot with its addendum),
5. writes results/phase4_wd/preparation/analysis_dry_run.json.
The report chain has its own dry run (report_dry_run.py), written while the runs execute.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
OUT = REPO / "results/phase4_wd/preparation/analysis_dry_run.json"
FAKE = REPO / "results/phase4_wd/preparation/fake_tree_for_wd_pipeline_test.py"
LS_ROOT = REPO / "results/kaggle_backup_phase4ls"


def run(cmd, env=None):
    t = time.time()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=REPO, env={**os.environ, **(env or {})})
    return {"returncode": p.returncode, "seconds": round(time.time() - t, 1), "stdout_tail": p.stdout.strip().splitlines()[-6:], "stderr_tail": p.stderr.strip().splitlines()[-6:]}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


BACKUPS = ("results/kaggle_backup", "results/kaggle_backup_phase3_extension", "results/kaggle_backup_phase4", "results/kaggle_backup_phase4ls", "results/kaggle_backup_phase4do")


def fingerprint() -> dict:
    """SHA-256 of every earlier small file (results outside the backups, docs, paper_assets, configs), size + mtime of the backups."""
    out = {}
    for base in ("results", "docs", "paper_assets", "configs"):
        for p in sorted((REPO / base).rglob("*")):
            rel = str(p.relative_to(REPO))
            if not p.is_file() or rel.startswith("results/phase4_wd") or rel.startswith("configs/phase4_wd"):
                continue
            if rel.startswith(BACKUPS):
                st = p.stat()
                out[rel] = f"{st.st_size}:{st.st_mtime_ns}"
            else:
                out[rel] = sha(p)
    return out


def phase4c_snapshot() -> dict:
    P = REPO / "results/phase4_do/preparation"
    snap = json.loads((P / "files_before_the_runs_sha256.json").read_text())
    fix = json.loads((P / "files_after_report_additions_sha256.json").read_text())["files"]
    fix.update(json.loads((REPO / "results/phase4_wd/preparation/changed_earlier_files.json").read_text())["files"])  # one historical test, changed before the runs
    return {"files": len(snap), "addendum_files": len(fix),
            "changed": [k for k, h in snap.items() if not (REPO / k).is_file() or sha(REPO / k) != (fix[k]["sha256_after_fix"] if k in fix else h)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} exists - nothing is overwritten")
    S = Path(args.scratch)
    if S.exists():
        shutil.rmtree(S)
    S.mkdir(parents=True)
    tree, analysis, ver = S / "tree", S / "analysis", S / "verification"
    ev: dict = {"stand_in": True, "note": "pipeline test only; stand-in numbers are the Phase-4c dropout runs relabelled, meaningless as Phase-4d results", "steps": {}}
    before, snap_before = fingerprint(), phase4c_snapshot()
    ev["steps"]["build_stand_in_tree"] = run([PY, FAKE, REPO, tree])
    roots = [x for f in sorted(tree.iterdir()) for x in ("--phase4wd", f / "kaggle_output/outputs_p4wd")]
    ev["steps"]["analysis"] = run([PY, "scripts/phase4wd_analysis.py", *roots, "--out", analysis])
    ev["analysis_files"] = sorted(p.name for p in analysis.iterdir()) if analysis.is_dir() else []

    def verify(analysis_dir: Path, out: Path, ls_root: Path = LS_ROOT, tree: Path = tree):
        r = run([PY, "-I", "scripts/verify_phase4wd_results.py", "--wd-root", tree, "--ls-root", ls_root, "--analysis", analysis_dir, "--out", out, "--stand-in"])
        f = out / "verification_60_runs.json"
        return r, (json.loads(f.read_text()) if f.is_file() else None)

    r, res = verify(analysis, ver)
    ev["steps"]["verify"] = r
    ev["verification"] = {"passed": res["passed"], "total": res["total"], "groups": res["groups"]} if res else None
    # --- backup manifest on the stand-in backup (no network: remote list synthesised; expected failures: no pre-run snapshot, stand-in notebook source)
    folders = [f for f in sorted(tree.iterdir()) if f.is_dir()]
    for f in folders:
        (f / "downloaded_at_utc.txt").write_text("2000-01-01T00:00:00Z\n")
        out = f / "kaggle_output"
        slug = {"efficientnet_b0": "psc-p4wd-efficientnet-b0-cutmix-wd", "convnext_tiny": "psc-p4wd-convnext-tiny-wd"}[f.name.split("_wd_v")[0]]
        (out / f"{slug}.log").write_text(json.dumps([{"stream_name": "stdout", "time": 0, "data": "stand-in\n"}]))
        (f / "notebook_source").mkdir(exist_ok=True)
        (f / "notebook_source/stand_in.ipynb").write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
        files = [p.name for p in out.rglob("*") if p.is_file() and p.name != f"{slug}.log"]
        (f / "remote_file_list.json").write_text(json.dumps([{"name": n, "creationDate": None} for n in files]))
    ev["steps"]["backup_manifest"] = run([PY, "scripts/build_phase4wd_backup_manifest.py", "--root", tree])
    mf = tree / "MANIFEST_PHASE4WD.json"
    if mf.is_file():
        m = json.loads(mf.read_text())
        ev["backup_manifest"] = {"files": len(m["files"]), "failures": m["failures"], "summary_counts": m["summary_counts"],
                                 "note": "expected failures on a stand-in tree only: no pre-run snapshot of Phase 4d yet, stand-in notebook source differs from the prepared notebook"}
    ev["steps"]["backup_script_syntax"] = run(["bash", "-n", "scripts/backup_phase4wd_kaggle.sh"])

    # --- corruption checks: every corruption is applied to its own copy-on-write clone of the stand-in files, four verifications at a time
    jobs = []

    def clone(src: Path, dst: Path) -> Path:
        subprocess.run(["cp", "-cR", str(src), str(dst)], check=True)
        return dst

    def verdict(name, rs, group):
        failed = [c for c in rs["checks"] if c["status"] == "FAIL"] if rs else []
        return {"corruption": name, "caught": bool(failed), "expected_group_hit": any(c["group"] == group for c in failed), "failed_checks": len(failed),
                "first_failures": [f"{c['group']}: {c['check']}"[:160] for c in failed[:3]]}

    def attempt(name, files: dict, group: str, ls_root: Path = LS_ROOT):
        n = len(jobs)

        def job():
            tr = clone(tree, S / f"tree_{n}")
            lr = ls_root if ls_root == LS_ROOT else clone(ls_root, S / f"ls_{n}")
            for f, new in files.items():
                g = tr / f.relative_to(tree) if f.is_relative_to(tree) else lr / f.relative_to(ls_root)
                old = g.read_bytes()
                changed = new(old)
                assert changed != old, f"corruption without effect: {name}"
                g.write_bytes(changed)
            _, rs = verify(analysis, S / f"v_{n}", lr, tr)
            shutil.rmtree(tr)
            return verdict(name, rs, group)

        jobs.append(job)

    def attempt_analysis(name, tab, change, group):
        n = len(jobs)

        def job():
            import pandas as pd
            alt = clone(analysis, S / f"analysis_{n}")
            d = pd.read_csv(alt / tab)
            change(d)
            d.to_csv(alt / tab, index=False)
            _, rs = verify(alt, S / f"v_{n}")
            return verdict(name, rs, group)

        jobs.append(job)

    def flip_logits(b):
        z = np.load(io.BytesIO(b))
        z[0] = np.roll(z[0], 1)
        buf = io.BytesIO()
        np.save(buf, z)
        return buf.getvalue()

    W1 = tree / "efficientnet_b0_wd_v1/kaggle_output/outputs_p4wd/runs/W1/efficientnet_b0/lr0.001_seed0"
    W3 = tree / "convnext_tiny_wd_v1/kaggle_output/outputs_p4wd/runs/W3/convnext_tiny/lr0.0001_seed4"
    attempt("new run: argmax of one logits row no longer equals the saved prediction", {W1 / "val_logits.npy": flip_logits}, "validation logits")
    attempt("weight decay of one run 5.0 instead of 0.5 in config.yaml", {W3 / "config.yaml": lambda b: b.replace(b"weight_decay: 0.5", b"weight_decay: 5.0")}, "experimental conditions")
    attempt("classifier dropout switched on in one run (config.yaml)", {W1 / "config.yaml": lambda b: b.replace(b"dropout: 0.0", b"dropout: 0.2")}, "experimental conditions")

    def reference_weights(b):  # the checkpoint of the reference run with the record of the new run: a decay that never reached the weights
        import torch
        new = torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
        ref = torch.load(next((REPO / "results/kaggle_backup_phase4").glob("*efficientnet*/kaggle_output/outputs_p4/runs/A2/efficientnet_b0/lr0.001_seed0/best.pt")), map_location="cpu", weights_only=True)
        new["model_state"] = ref["model_state"]
        buf = io.BytesIO()
        torch.save(new, buf)
        return buf.getvalue()

    attempt("checkpoint of one run holds undecayed (reference) weights", {W1 / "best.pt": reference_weights}, "treatment check (weight norms, decay strength)")

    def constant_lr(b):
        import pandas as pd
        h = pd.read_csv(io.BytesIO(b))
        h["lr"] = h["lr"].iloc[0]
        return h.to_csv(index=False).encode()

    attempt("learning rate of one run not scheduled (constant in history.csv)", {W3 / "history.csv": constant_lr}, "weight-decay records")
    attempt("label smoothing re-enabled in one run (config.yaml)", {W3 / "config.yaml": lambda b: b.replace(b"label_smoothing: 0.0", b"label_smoothing: 0.05")}, "experimental conditions")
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
                                ("analysis: one fitting value changed", "fitting_per_run.csv", "val_loss_rise", "fitting analysis (descriptive)"),
                                ("analysis: one weight norm changed", "treatment_per_run.csv", "norm_weights", "treatment check (weight norms, decay strength)")):
        attempt_analysis(name, tab, lambda d, col=col: d.__setitem__(col, [d[col].iloc[0] + 0.01, *d[col].iloc[1:]]), grp)
    attempt_analysis("analysis: one fitting verdict changed", "fitting_verdicts.csv",
                     lambda d: d.__setitem__("overfitting", ["less" if d.overfitting.iloc[0] != "less" else "more", *d.overfitting.iloc[1:]]), "fitting analysis (descriptive)")
    with ThreadPoolExecutor(4) as pool:
        mut = list(pool.map(lambda f: f(), jobs))
    # the analysis must refuse a run whose conditions differ from its reference
    cfg = W3 / "config.yaml"
    keep = cfg.read_bytes()
    cfg.write_bytes(keep.replace(b"label_smoothing: 0.0", b"label_smoothing: 0.05"))
    # the completion marker is rewritten so that only the condition check can reject the run
    sys.path.insert(0, str(REPO / "src"))
    from plant_seedlings import extension as ext  # noqa: E402
    info = json.loads((W3 / "run_complete.json").read_text())
    marker = (W3 / "run_complete.json").read_bytes()
    ext.write_marker(W3, {k: v for k, v in info.items() if k != "files"})
    r = run([PY, "scripts/phase4wd_analysis.py", *roots, "--out", S / "analysis_refused"])
    mut.append({"corruption": "analysis input: label smoothing re-enabled in one run (consistent completion marker)", "caught": r["returncode"] != 0 and not (S / "analysis_refused").exists(),
                "expected_group_hit": any("comparison conditions violated" in x for x in r["stderr_tail"] + r["stdout_tail"]), "failed_checks": None, "first_failures": r["stdout_tail"][-3:] + r["stderr_tail"][-2:]})
    cfg.write_bytes(keep)
    (W3 / "run_complete.json").write_bytes(marker)
    ev["corruptions"] = mut
    r, res2 = verify(analysis, S / "verification_after")
    ev["verify_after_restore"] = {"passed": res2["passed"], "total": res2["total"]} if res2 else None
    after, snap_after = fingerprint(), phase4c_snapshot()
    ev["earlier_files_fingerprinted"] = len(before)
    ev["earlier_files_changed_during_dry_run"] = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    ev["phase4c_snapshot"] = {"before": snap_before, "after": snap_after}
    ok_steps = all(v["returncode"] == 0 for k, v in ev["steps"].items() if k != "backup_manifest")
    ev["ok"] = bool(ok_steps and res and res["passed"] == res["total"] and res2 and res2["passed"] == res2["total"]
                    and all(m["caught"] and m["expected_group_hit"] for m in mut) and not ev["earlier_files_changed_during_dry_run"] and not snap_after["changed"])
    OUT.write_text(json.dumps(ev, indent=1, default=str))
    print(json.dumps({k: ev[k] for k in ("verification", "verify_after_restore", "earlier_files_fingerprinted", "earlier_files_changed_during_dry_run", "ok")}, indent=1))
    print("phase-4c snapshot: changed", snap_after["changed"][:10])
    print(*(f"{'CAUGHT' if m['caught'] and m['expected_group_hit'] else 'MISSED'}  {m['corruption']} ({m['failed_checks']} failing checks)" for m in mut), sep="\n")
    print(*(f"step {k}: rc {v['returncode']} {v['seconds']} s" for k, v in ev["steps"].items()), sep="\n")
    return 0 if ev["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
