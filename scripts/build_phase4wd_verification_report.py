"""Generate docs/Phase_4_Weight_Decay_Verification_Report.md from the JSON logs of the run verifier and the report verifier.

    .venv/bin/python scripts/build_phase4wd_verification_report.py [--out docs/Phase_4_Weight_Decay_Verification_Report.md] [--stand-in]
        [--runs results/phase4_wd/verification/verification_60_runs.json]
        [--report results/phase4_wd/verification/report_verification_phase4wd.json]
        [--claims paper_assets/phase4wd_report_claims.json] [--manifest results/kaggle_backup_phase4wd/MANIFEST_PHASE4WD.json]

Nothing is computed here: every number is copied from a log written by scripts/verify_phase4wd_results.py, scripts/verify_phase4wd_report.py,
scripts/build_phase4wd_backup_manifest.py or scripts/build_phase4wd_report.cjs. The conclusion line is derived from those logs by an explicit
rule: PASS only if no check of either verifier failed, the manifest lists no failure, and (without --stand-in) no log is marked as a stand-in.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=str(REPO / "docs/Phase_4_Weight_Decay_Verification_Report.md"))
ap.add_argument("--runs", default=str(REPO / "results/phase4_wd/verification/verification_60_runs.json"))
ap.add_argument("--report", default=str(REPO / "results/phase4_wd/verification/report_verification_phase4wd.json"))
ap.add_argument("--claims", default=str(REPO / "paper_assets/phase4wd_report_claims.json"))
ap.add_argument("--manifest", default=str(REPO / "results/kaggle_backup_phase4wd/MANIFEST_PHASE4WD.json"))
ap.add_argument("--stand-in", action="store_true", help="the logs come from a stand-in dry run; the document says so and never concludes PASS")
ARGS = ap.parse_args()


def load(p, required=True):
    f = Path(p)
    if not f.is_file():
        if required:
            raise SystemExit(f"missing log: {f}")
        return None
    return json.loads(f.read_text())


runs, rep, claims, man = load(ARGS.runs), load(ARGS.report), load(ARGS.claims), load(ARGS.manifest, required=not ARGS.stand_in)
stand = bool(ARGS.stand_in or runs.get("stand_in") or rep.get("stand_in") or claims.get("stand_in"))
if stand and not ARGS.stand_in:
    raise SystemExit("a log is marked as stand-in: pass --stand-in to write a (clearly marked) dry-run document")
failed_runs = [c for c in runs["checks"] if c["status"] != "PASS"]
failed_rep = [c for c in rep["checks"] if c["status"] != "PASS"]
man_fail = (man or {}).get("failures", [])
flip = claims.get("flip_check") or {}
ok = not failed_runs and not failed_rep and not man_fail and flip.get("passed") and runs["passed"] == runs["total"] and rep["passed"] == rep["total"]
verdict = "STAND-IN DRY RUN (no Phase-4d result)" if stand else ("PASS" if ok else "FAIL")


def table(head, body):
    return "\n".join([f"| {' | '.join(head)} |", f"|{'|'.join('---' for _ in head)}|", *[f"| {' | '.join(str(c) for c in r)} |" for r in body]])


L = [f"# Phase 4d (weight decay) – verification report: {verdict}", ""]
if stand:
    L += ["> **STAND-IN DRY RUN.** The logs behind this document were produced on a pipeline-test tree (relabelled earlier runs, changed configuration records). Nothing here is a Phase-4d result.", ""]
L += [f"Generated {date.today().strftime('%-d %B %Y')} by `scripts/build_phase4wd_verification_report.py` from the JSON logs listed in Section 7. "
      "No number in this document was computed by hand.", "",
      "## 1  Conclusion", "",
      f"- Run verification (60 runs: 40 new, 20 reused): **{runs['passed']} of {runs['total']}** checks passed.",
      f"- Report verification (every number and result-dependent statement of the report): **{rep['passed']} of {rep['total']}** checks passed.",
      f"- Wording rules: the build script's flip check changed {flip.get('fields_changed', '?')} wording fields between a forced favourable and a forced unfavourable state "
      f"({flip.get('fields_required', '?')} required); deterministic: {flip.get('deterministic', '?')}.",
      f"- Backup manifest: " + (f"{len(man['files'])} files, {man['total_bytes']:,} bytes, {len(man_fail)} failure(s)." if man else "not available (stand-in)."), "",
      "The conclusion above is derived by the rule: PASS only if no check failed in either verifier, the manifest lists no failure, the flip check passed and no log is a stand-in.", ""]
if failed_runs or failed_rep or man_fail:
    L += ["### Failed checks", ""]
    L += [f"- run verifier – {c['group']}: {c['check']} ({c['detail'][:160]})" for c in failed_runs[:40]]
    L += [f"- report verifier – {c['group']}: {c['check']} ({c['detail'][:160]})" for c in failed_rep[:40]]
    L += [f"- manifest: {f}" for f in man_fail[:20]]
    L += [""]
L += ["## 2  Run verification by group", "", table(["Group", "Passed", "Total"], [[g["group"], g["passed"], g["total"]] for g in runs["groups"]]), ""]
L += ["## 3  Report verification by group", "", table(["Group", "Passed", "Total"], [[g["group"], g["passed"], g["total"]] for g in rep["groups"]]), "",
      "Documents covered (SHA-256 at verification time):", "", table(["File", "SHA-256"], [[f"`{k}`", f"`{v}`"] for k, v in rep.get("files", {}).items()]), ""]
lit = claims.get("literature_cited", [])
L += ["## 4  Literature claims", "",
      f"The report cites {len(lit)} claim ids from `docs/literature_claims_phase4d_report.json`. The report verifier fails if a cited claim is not marked `verified` "
      "(with real results) or a verified claim has no location in the original paper; in a stand-in run unverified claims are tolerated and marked in the text.", ""]
cd = {c["check"]: c for c in rep["checks"] if c["group"] == "literature"}
L += [f"- {'PASS' if c['status'] == 'PASS' else 'FAIL'}: {k}" for k, c in cd.items()] + [""]
L += ["## 5  Backup, snapshot and earlier artifacts", ""]
if man:
    L += [table(["Check", "Passed", "Total"], [[k, v[0], v[1]] for k, v in man.get("summary_counts", {}).items()]), "",
          table(["Notebook folder", "Kaggle notebook", "Version", "State", "Files", "Bytes", "Checkpoints"],
                [[n["folder"], n.get("kaggle_notebook"), n.get("version"), n.get("state"), n.get("n_files"), f"{n.get('total_bytes', 0):,}", n.get("checkpoints")] for n in man.get("notebooks", [])]), ""]
else:
    L += ["The backup manifest was not available (stand-in).", ""]
snap = [c for c in rep["checks"] if c["group"] == "earlier artifacts"]
L += [f"- {'PASS' if c['status'] == 'PASS' else 'FAIL'}: {c['check']}" for c in snap] + [""]
L += ["## 6  Limitations recorded by the run verifier", ""] + [f"- {x}" for x in runs.get("limitations", [])] + [""]
if runs.get("checkpoints"):
    L += ["Checkpoint environment: " + ", ".join(f"{k} = {v}" for k, v in runs["checkpoints"].items()) + ".", ""]
L += ["### Not covered by the report verifier", "",
      "- Literal constants are checked by phrase and against the configurations, not re-derived from external sources.",
      "- Qualitative statements about the original papers are covered only through the literature claims file and its `verified` status; the verifier does not re-read the papers.",
      "- The DOCX was not opened in Microsoft Word; the layout was inspected on the rendered PDF pages.", "",
      "## 7  Logs used", "",
      f"- `{Path(ARGS.runs).relative_to(REPO) if Path(ARGS.runs).is_relative_to(REPO) else ARGS.runs}` (scripts/verify_phase4wd_results.py)",
      f"- `{Path(ARGS.report).relative_to(REPO) if Path(ARGS.report).is_relative_to(REPO) else ARGS.report}` (scripts/verify_phase4wd_report.py)",
      f"- `{Path(ARGS.claims).relative_to(REPO) if Path(ARGS.claims).is_relative_to(REPO) else ARGS.claims}` (scripts/build_phase4wd_report.cjs)",
      f"- `{Path(ARGS.manifest).relative_to(REPO) if Path(ARGS.manifest).is_relative_to(REPO) else ARGS.manifest}` (scripts/build_phase4wd_backup_manifest.py)", ""]
out = Path(ARGS.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(L))
print(f"wrote {out} ({verdict}; run verifier {runs['passed']}/{runs['total']}, report verifier {rep['passed']}/{rep['total']})")
raise SystemExit(0 if (ok or stand) else 1)
