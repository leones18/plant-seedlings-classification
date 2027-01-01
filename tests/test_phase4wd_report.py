"""Phase 4d report infrastructure: asset numbering and captions, backup scripts, report wording rules, cited literature and the
grouping of the literature claims. Written while the runs were executing; no analysis or selection code is touched."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ASSETS = load("assets_p4wd_t", "build_phase4wd_assets.py")


def test_asset_numbers_continue_after_phase4c():
    assert (ASSETS.FIRST_TABLE, ASSETS.FIRST_FIGURE) == (86, 64)
    tab, fig = REPO / "paper_assets/tables", REPO / "paper_assets/figures"
    nums = lambda files, pre: [int(re.match(pre + r"(\d+)_", p.name)[1]) for p in files if re.match(pre + r"\d+_", p.name) and "_p4wd_" not in p.name]  # noqa: E731
    assert max(nums(tab.glob("table*"), "table")) == 85 and max(nums(fig.glob("fig*"), "fig")) == 63


def test_every_asset_tag_has_a_caption():
    src = (REPO / "scripts/build_phase4wd_assets.py").read_text()
    tags = set(re.findall(r'name\("([a-z0-9_]+)"\)', src))
    assert len(tags) >= 32 and tags <= set(ASSETS.CAPTIONS_TEXT) and {"fitting", "fitting_verdicts"} <= tags and any("treatment" in t for t in tags)


def test_backup_scripts_touch_only_the_phase4wd_folder():
    sh = (REPO / "scripts/backup_phase4wd_kaggle.sh").read_text()
    assert "ROOT=results/kaggle_backup_phase4wd" in sh and "set -euo pipefail" in sh and "phase4do" not in sh and "phase4ls" not in sh
    assert "push" not in sh and "delete" not in sh
    py = (REPO / "scripts/build_phase4wd_backup_manifest.py").read_text()
    assert 'root / "MANIFEST_PHASE4WD.csv"' in py and "MANIFEST_PHASE4DO.csv" in py and "changed_earlier_files.json" in py
    assert "rmtree" not in py and ".unlink(" not in py


def test_report_scripts_point_to_the_phase4d_files_and_cite_the_directive_literature():
    js = (REPO / "scripts/build_phase4wd_report.cjs").read_text()
    for s in ("Phase_4_Weight_Decay_Results.docx", "paper_ready_results_phase4_weight_decay.md", "literature_claims_phase4d_report.json", "phase4wd_report_claims.json"):
        assert s in js
    cited = set(re.findall(r'"([a-z0-9_]+)"', " ".join(re.findall(r"cite\(([^)]*)\)", js))))
    grouped = load("lit_p4wd_t", "make_phase4wd_literature_file.py")
    assert len(cited) >= 15 and cited <= set(grouped.CLAIMS)
    assert not re.search(r"\b(statistically )?significant(ly)?\b", re.sub(r"Do not write “significant”", "", js))


def test_literature_grouping(tmp_path):
    out = tmp_path / "rep.json"
    p = subprocess.run([sys.executable, "-I", str(REPO / "scripts/make_phase4wd_literature_file.py"), "--out", str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    rep = json.loads(out.read_text())
    atoms = json.loads((REPO / "docs/literature_claims_phase4d.json").read_text())["claims"]
    used = [a for c in rep for a in c["atomic_ids"]]
    assert len(rep) == 18 and all(c["status"] == "verified" for c in rep)
    assert len(used) == len(set(used)) and set(used) <= {a["id"] for a in atoms}


def test_dry_run_evidence_is_complete_and_passing():
    f = REPO / "results/phase4_wd/preparation/analysis_dry_run.json"
    if not f.is_file():
        pytest.skip("dry-run evidence not part of this copy")
    ev = json.loads(f.read_text())
    assert ev["stand_in"] is True and ev["ok"] is True and ev["earlier_files_changed_during_dry_run"] == []
    assert ev["verification"]["passed"] == ev["verification"]["total"] > 1500 and ev["verify_after_restore"]["passed"] == ev["verify_after_restore"]["total"]
    assert len(ev["corruptions"]) >= 14 and all(m["caught"] and m["expected_group_hit"] for m in ev["corruptions"])
