"""Phase 4d: does the report verifier notice a wrong report? Every deliberate corruption is applied to a copy in a scratch folder (the
report files themselves are never changed) and has to be reported as FAIL in the expected group.

    .venv/bin/python scripts/check_phase4wd_report_corruptions.py --scratch DIR   -> results/phase4_wd/verification/report_corruption_checks.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLAIMS, MD = REPO / "paper_assets/phase4wd_report_claims.json", REPO / "docs/paper_ready_results_phase4_weight_decay.md"
LIT, DOCX = REPO / "docs/literature_claims_phase4d_report.json", REPO / "docs/Phase_4_Weight_Decay_Results.docx"

TYPED = "\nThe macro-F1 rose by 1.37 points.\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", default=str(REPO / "results/phase4_wd/verification/report_corruption_checks.json"))
    a = ap.parse_args()
    s = Path(a.scratch)
    shutil.rmtree(s, ignore_errors=True)
    s.mkdir(parents=True)
    sha = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (CLAIMS, MD, LIT, DOCX)}  # noqa: E731
    before = sha()

    def changed(src: Path, name: str, fn) -> Path:
        old = src.read_text()
        new = fn(old)
        assert new != old, f"corruption without effect: {name}"
        (s / name).write_text(new)
        return s / name

    def claim(key):
        def fn(t):
            d = json.loads(t)
            c = next(c for c in d["claims"] if c["key"].startswith(key))
            cid = c["id"]
            for c in d["claims"]:
                if c["id"] == cid:
                    c["text"] = "99.99"
            return json.dumps(d)
        return fn

    def typed_in_builder(t):
        d = json.loads(t)
        d["markdown"]["text"] += TYPED
        return json.dumps(d)

    def unverified(t):
        d = json.loads(t)
        d[0]["status"] = "unverified"
        return json.dumps(d)

    cases = [
        ("none (control)", [], None),
        ("one recorded macro-F1 value replaced", ["--claims", changed(CLAIMS, "claims_f1.json", claim("d|W1|val_macro_f1|mean"))], "data values"),
        ("one recorded interval bound replaced", ["--claims", changed(CLAIMS, "claims_iv.json", claim("iv|W3|"))], "data values"),
        ("decision wording of the paper summary edited by hand", ["--md", changed(MD, "md_dec.md", lambda t: t.replace(" is kept", " is replaced", 1))], "data values"),
        # typed into the file only: the file no longer equals the recorded text; typed into the builder: file and record agree, only the digit scan can notice
        ("a number typed into the paper summary file by hand", ["--md", changed(MD, "md_num.md", lambda t: t + TYPED)], "data values"),
        ("a number typed into the text of the report builder", ["--md", changed(MD, "md_num2.md", lambda t: t + TYPED), "--claims", changed(CLAIMS, "claims_num.json", typed_in_builder)], "literal numbers"),
        ("a cited literature claim is unverified but not marked in the text", ["--literature", changed(LIT, "lit.json", unverified)], "literature"),
    ]

    def run(c):
        name, extra, group = c
        out = s / f"out_{cases.index(c)}"
        p = subprocess.run([sys.executable, "-I", str(REPO / "scripts/verify_phase4wd_report.py"), *map(str, extra), "--out", str(out)], cwd=REPO, capture_output=True, text=True)
        fails = [x for x in p.stdout.splitlines() if x.startswith("FAIL")]
        ok = (not fails and p.returncode == 0) if group is None else (p.returncode != 0 and any(x.startswith(f"FAIL {group}") for x in fails))
        return {"corruption": name, "expected_group": group, "as_expected": ok, "failed_checks": [x[:200] for x in fails], "returncode": p.returncode}

    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(run, cases))
    ok = all(r["as_expected"] for r in res) and sha() == before
    Path(a.out).write_text(json.dumps({"ok": ok, "report_files_unchanged": sha() == before, "report_files_sha256": before, "cases": res}, indent=1) + "\n")
    print(*(f"{'OK    ' if r['as_expected'] else 'MISSED'} {r['corruption']} ({len(r['failed_checks'])} failing checks)" for r in res), sep="\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
