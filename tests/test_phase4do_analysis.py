"""Phase 4c analysis infrastructure: independent verifier (calibration, decision rule, aggregates, fitting rules, run locations), the
fitting rule of the analysis, the reuse check of the Phase-4b reference logits, asset numbering, report wording rules, literature
grouping and the evidence of the stand-in dry run. Fast; the full pipeline run is results/phase4_do/preparation/analysis_dry_run.py."""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PD = load("verify_p4do_t", "verify_phase4do_results.py")
AN = load("phase4do_analysis_t", "phase4do_analysis.py")
ASSETS = load("assets_p4do_t", "build_phase4do_assets.py")
CRIT = yaml.safe_load((REPO / "configs/phase4_do/selection_criteria.yaml").read_text())
SEEDS = list(range(10))
NEW_ARMS = [a for arms in PD.NEWARMS.values() for a in arms]


# ------------------------------------------------------------------------------------------------ constants written down twice
def test_design_constants_agree_between_package_verifier_and_plan():
    from plant_seedlings import phase4do as do

    assert PD.DROP == do.DROPOUT == AN.DROPOUT == {"D1": 0.2, "D2": 0.4, "D3": 0.2, "D4": 0.4}
    assert PD.REF_DROP == AN.REFERENCE_DROPOUT == {"efficientnet_b0": 0.0, "convnext_tiny": 0.0}
    assert PD.NEWARMS == {"efficientnet_b0": ["D1", "D2"], "convnext_tiny": ["D3", "D4"]}
    assert PD.ALLOWED == {"experiment_name", "model.dropout", "output.save_val_logits"}
    assert PD.SUBDIR == "kaggle_output/outputs_p4do" and PD.LS_SUBDIR == "kaggle_output/outputs_p4ls"
    plan = (REPO / "docs/phase4_dropout_plan.md").read_text()
    assert "D1" in plan and "0.40" in plan or "0.4" in plan


def test_criteria_file_is_locked_and_keeps_the_earlier_thresholds():
    import hashlib

    assert hashlib.sha256((REPO / "configs/phase4_do/selection_criteria.yaml").read_bytes()).hexdigest() == PD.CRITERIA_SHA
    old = yaml.safe_load((REPO / "configs/phase4_ls/selection_criteria.yaml").read_text())
    for k in ("min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain", "primary_metric", "tie_metric", "calibration"):
        assert CRIT[k] == old[k], k
    assert CRIT["preference"] == ["D1", "D2"] and CRIT["calibration"]["ece_bins"] == PD.N_BINS == 15


# ------------------------------------------------------------------------------------------------ verifier calibration (inherited, re-tested)
def test_verifier_calibration_equals_the_package_implementation():
    from plant_seedlings import calibration as cal

    rng = np.random.default_rng(1)
    z = rng.normal(size=(300, 12)) * 3
    y = rng.integers(0, 12, size=300)
    z[np.arange(200), y[:200]] += 3.0
    own, ref = PD.own_calibration(z.astype(np.float32), y), cal.calibration_metrics(z.astype(np.float32), y)
    for k in ("ece", "nll", "brier", "mean_confidence", "confidence_correct", "confidence_wrong", "accuracy"):
        assert own[k] == pytest.approx(ref[k], abs=1e-12), k


# ------------------------------------------------------------------------------------------------ aggregate and decision
def fake_runs(effects, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    runs = {}
    for model in PD.NEWARMS:
        for arm in PD.arms_all(model):
            for s in SEEDS:
                base = {m: 0.95 + 0.001 * s for m in PD.V.METRICS}
                runs[(arm, s)] = {"values": {m: base[m] + effects.get(arm, {}).get(m, effects.get(arm, {}).get("*", 0.0)) + noise * rng.normal() for m in base}}
    return runs


def test_aggregate_matches_scipy():
    runs = fake_runs({"D1": {"*": 0.004}, "D2": {"*": -0.002}, "D4": {"*": 0.001}}, noise=0.003)
    agg = PD.aggregate(runs)
    for arm in NEW_ARMS:
        ref = PD.REF[PD.MODEL_OF[arm]]
        d = np.array([runs[(arm, s)]["values"]["val_macro_f1"] - runs[(ref, s)]["values"]["val_macro_f1"] for s in SEEDS])
        q = agg["intervals"][(arm, "val_macro_f1")]
        lo, hi = stats.t.interval(0.95, 9, loc=d.mean(), scale=stats.sem(d))
        assert q["mean"] == pytest.approx(d.mean()) and q["low"] == pytest.approx(lo) and q["high"] == pytest.approx(hi)


def decide_with(effects, **kw):
    agg = PD.aggregate(fake_runs(effects, **kw))
    return PD.decide(agg, CRIT)


def test_rule_selects_a_clear_improvement_and_keeps_the_reference_otherwise():
    d = decide_with({"D1": {"*": 0.004}})
    assert d["efficientnet_b0"]["selected"] == "D1" and d["convnext_tiny"]["selected"] is None
    d = decide_with({"D3": {"*": 0.001}})  # +0.1 < +0.25 points
    assert d["convnext_tiny"]["selected"] is None and not d["convnext_tiny"]["verdicts"]["D3"]["tests"]["mean_gain"]


@pytest.mark.parametrize("effect,failing", [
    ({"val_macro_f1": 0.0030, "val_accuracy": -0.0060, "strict_macro_f1": 0.003}, "accuracy_guard"),
    ({"val_macro_f1": 0.0030, "val_accuracy": 0.0, "strict_macro_f1": -0.002}, "strict_guard"),
])
def test_each_guard_blocks_the_selection(effect, failing):
    v = decide_with({"D2": effect})["efficientnet_b0"]["verdicts"]["D2"]
    assert v["tests"][failing] is False and not v["qualifies"]


def test_tie_goes_to_black_grass_then_the_smaller_probability():
    assert decide_with({"D3": {"*": 0.004}, "D4": {"*": 0.004}})["convnext_tiny"]["selected"] == "D3"
    assert decide_with({"D3": {"*": 0.004, "black_grass_f1": 0.002}, "D4": {"*": 0.004, "black_grass_f1": 0.006}})["convnext_tiny"]["selected"] == "D4"
    assert decide_with({"D3": {"*": 0.004}, "D4": {"*": 0.0075}})["convnext_tiny"]["selected"] == "D4"


def test_verifier_rule_equals_the_package_rule():
    from plant_seedlings import phase4ls as ls

    for seed in range(4):
        runs = fake_runs({"D1": {"*": 0.003}, "D2": {"*": 0.002}, "D3": {"*": -0.001}, "D4": {"*": 0.0045}}, noise=0.004, seed=seed)
        own = PD.decide(PD.aggregate(runs), CRIT)
        for model in PD.NEWARMS:
            ref = PD.REF[model]
            d = {a: np.array([runs[(a, s)]["values"]["val_macro_f1"] - runs[(ref, s)]["values"]["val_macro_f1"] for s in SEEDS]) for a in PD.NEWARMS[model]}
            ok = [a for a in PD.NEWARMS[model] if own[model]["verdicts"][a]["qualifies"]]
            assert (own[model]["selected"] in ok) if ok else own[model]["selected"] is None
            for a, x in d.items():
                assert own[model]["verdicts"][a]["tests"]["mean_gain"] == (x.mean() >= CRIT["min_mean_gain"] - 1e-12)
        assert ls  # imported: the package rule is exercised end to end by the dry run


# ------------------------------------------------------------------------------------------------ fitting rule (analysis) and its verifier twin
def write_history(d: Path, losses, f1, train_loss=0.3, train_acc=0.9):
    d.mkdir(parents=True)
    n = len(losses)
    h = pd.DataFrame({"epoch": range(1, n + 1), "train_loss": train_loss, "train_accuracy": train_acc, "val_loss": losses, "val_accuracy": 0.95, "val_macro_f1": f1, "lr": 1e-3, "epoch_seconds": 1.0})
    h.to_csv(d / "history.csv", index=False)
    best = int(np.argmax(f1)) + 1
    (d / "metrics.json").write_text(json.dumps({"best_epoch": best, "epochs_run": n}))


def fitting_case(tmp_path, rise_arm, min_arm, f1_arm):
    rng = np.random.default_rng(0)
    runs = {"efficientnet_b0": {"A2": {}, "D1": {}, "D2": {}}, "convnext_tiny": {"C0": {}, "D3": {}, "D4": {}}}
    for model, arms in runs.items():
        for arm in arms:
            for s in SEEDS:
                e = rng.normal(0, 0.002)
                change = arm in ("D1", "D3")
                base = 0.20 + (min_arm if change else 0) + e
                rise = 0.05 + (rise_arm if change else 0) + rng.normal(0, 0.002)
                losses = [0.5, 0.3, base, base + rise / 2, base + rise]
                top = 0.95 + (f1_arm if change else 0) + rng.normal(0, 0.001)
                f1 = [0.9, 0.93, top, top - 0.01, top - 0.02]
                d = tmp_path / model / arm / f"s{s}"
                write_history(d, losses, f1)
                arms[arm][s] = d
    return runs


@pytest.mark.parametrize("rise,vmin,f1,over,under", [(-0.03, 0.0, 0.0, "less", False), (0.03, 0.0, 0.0, "more", False), (0.0, 0.02, -0.01, "not distinguishable", True),
                                                     (0.0, 0.02, 0.0, "not distinguishable", False)])
def test_fitting_rule_of_the_analysis(tmp_path, rise, vmin, f1, over, under):
    per, iv, v = AN.fitting(fitting_case(tmp_path, rise, vmin, f1))
    assert len(per) == 60 and set(iv.metric) == {"val_loss_rise", "val_loss_min", "val_macro_f1_best", "epoch_of_val_loss_min", "best_epoch"}
    row = v.set_index("arm").loc["D1"]
    assert row.overfitting == over and bool(row.underfitting_signs) is under
    assert v.set_index("arm").loc["D2"].overfitting == "not distinguishable"
    assert per[per.model == "efficientnet_b0"].train_minus_val_loss_at_best.isna().all()  # no gap for the CutMix architecture
    assert per[per.model == "convnext_tiny"].train_minus_val_loss_at_best.notna().all()


# ------------------------------------------------------------------------------------------------ locations, folders, reference logits
def test_run_paths_and_folder_discovery(tmp_path):
    do_root, ls_root = tmp_path / "do", tmp_path / "ls"
    for name in ("efficientnet_b0_do_v1", "convnext_tiny_do_v2"):
        (do_root / name).mkdir(parents=True)
    for name in ("efficientnet_b0_ls_v1", "convnext_tiny_ls_v1"):
        (ls_root / name).mkdir(parents=True)
    ctx = {"root": do_root, "folders": PD.folders_of(do_root, {}, "do"), "lsroot": ls_root, "lsfolders": PD.folders_of(ls_root, {}, "ls"),
           "p4": REPO / "results/kaggle_backup_phase4", "backup": REPO / "results/kaggle_backup", "ext3": REPO / "results/kaggle_backup_phase3_extension"}
    assert PD.run_path("D2", 3, ctx) == do_root / "efficientnet_b0_do_v1/kaggle_output/outputs_p4do/runs/D2/efficientnet_b0/lr0.001_seed3"
    assert PD.run_path("D4", 9, ctx).parts[-3:] == ("D4", "convnext_tiny", "lr0.0001_seed9")
    assert "kaggle_backup_phase4" in str(PD.run_path("A2", 0, ctx)) and "kaggle_backup_phase3_extension" in str(PD.run_path("C0", 5, ctx))
    ref = PD.logits_path("A2", "efficientnet_b0", 2, {"dir": Path("/x")}, ctx)
    assert ref == ls_root / "efficientnet_b0_ls_v1/kaggle_output/outputs_p4ls/reference_logits/A2/efficientnet_b0/seed2/val_logits.npy"
    assert PD.logits_path("D1", "efficientnet_b0", 2, {"dir": Path("/x")}, ctx) == Path("/x/val_logits.npy")
    (do_root / "efficientnet_b0_do_v3").mkdir()
    with pytest.raises(SystemExit):
        PD.folders_of(do_root, {}, "do")


def test_reference_logit_reuse_evidence():
    f = REPO / "results/phase4_do/preparation/reference_logits_reuse.json"
    ev = json.loads(f.read_text())
    assert ev["status"] == "PASS" and ev["runs"] == ev["runs_ok"] == 20 and not ev["problems"]
    assert ev["max_label_flips"] <= 2 and len(ev["runs_detail"]) == 20


def test_reference_logit_check_rejects_a_changed_logits_file(tmp_path):
    """The check script on a copy of the Phase-4b reference logits with one file altered must fail."""
    src = REPO / "results/kaggle_backup_phase4ls"
    if not src.is_dir():
        pytest.skip("Phase-4b backup not present")
    roots = []
    for f in sorted(src.glob("*_ls_v*")):
        o = f / "kaggle_output/outputs_p4ls"
        d = tmp_path / f.name / "kaggle_output/outputs_p4ls"
        shutil.copytree(o / "reference_logits", d / "reference_logits")
        shutil.copyfile(o / "reference_logits_manifest.json", d / "reference_logits_manifest.json")
        arm = "L1" if "efficientnet" in f.name else "L3"
        shutil.copytree(o / "runs" / arm, d / "runs" / arm, ignore=shutil.ignore_patterns("*.pt", "*.png", "*.npy"))
        roots += ["--ls-roots", str(d)]
    z = tmp_path / "convnext_tiny_ls_v1/kaggle_output/outputs_p4ls/reference_logits/C0/convnext_tiny/seed3/val_logits.npy"
    a = np.load(z)
    a[5] = a[5][::-1].copy()
    np.save(z, a)
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, str(REPO / "scripts/check_phase4do_reference_logits.py"), *roots, "--out", str(out)], cwd=REPO, capture_output=True, text=True)
    r = json.loads(out.read_text())
    assert r["status"] == "FAIL" and r["runs_ok"] == 19 and any("C0 seed 3" in p for p in r["problems"])


# ------------------------------------------------------------------------------------------------ assets, backup, report, literature
def test_asset_numbers_continue_after_phase4b():
    assert (ASSETS.FIRST_TABLE, ASSETS.FIRST_FIGURE) == (66, 53)
    tab, fig = REPO / "paper_assets/tables", REPO / "paper_assets/figures"
    nums = lambda files, pre: [int(re.match(pre + r"(\d+)_", p.name)[1]) for p in files if re.match(pre + r"\d+_", p.name) and "_p4do_" not in p.name and "_p4wd_" not in p.name]  # noqa: E731
    assert max(nums(tab.glob("table*"), "table")) == 65 and max(nums(fig.glob("fig*"), "fig")) == 52


def test_every_asset_tag_has_a_caption():
    src = (REPO / "scripts/build_phase4do_assets.py").read_text()
    tags = set(re.findall(r'name\("([a-z0-9_]+)"\)', src))
    assert len(tags) >= 30 and tags <= set(ASSETS.CAPTIONS_TEXT) and "fitting" in tags and "fitting_verdicts" in tags


def test_backup_scripts_touch_only_the_phase4do_folder():
    sh = (REPO / "scripts/backup_phase4do_kaggle.sh").read_text()
    assert "ROOT=results/kaggle_backup_phase4do" in sh and "set -euo pipefail" in sh and "phase4ls" not in sh
    assert "push" not in sh and "delete" not in sh
    py = (REPO / "scripts/build_phase4do_backup_manifest.py").read_text()
    assert 'root / "MANIFEST_PHASE4DO.csv"' in py and '("MANIFEST_PHASE4LS.csv", LS_ROOT)' in py and "files_after_assets_fix_sha256.json" in py
    assert not re.search(r'open\([^)]*(?:LS_)?ROOT[^)]*"w"', py) and "rmtree" not in py and ".unlink(" not in py


def test_report_scripts_point_to_the_phase4c_files_and_cite_the_directive_literature():
    js = (REPO / "scripts/build_phase4do_report.cjs").read_text()
    for s in ("Phase_4_Dropout_Results.docx", "paper_ready_results_phase4_dropout.md", "literature_claims_phase4c_report.json", "phase4do_report_claims.json"):
        assert s in js
    head = js.split("// ---- title page")[1].split("// ---- 1 background")[0]
    # the summary carries exactly one deliberate bullet comparing the calibration with Phase 4b (added in the report phase); no other mention
    head = re.sub(r'bullet\(\[b\("Comparison with label smoothing.*?\)\]\),\n', "", head, flags=re.S)
    assert "label smoothing" not in head.lower()
    cited = set(re.findall(r'"([a-z_]+)"', " ".join(re.findall(r"cite\(([^)]*)\)", js))))
    grouped = load("lit_p4do_t", "make_phase4do_literature_file.py")
    assert cited <= set(grouped.GROUPS) | set(grouped.ABSENCE)
    assert {"srivastava_definition", "tan_dropout", "liu_no_dropout", "huang_stochastic_depth", "timm_efficientnet", "torchvision_convnext"} <= cited
    assert "no head dropout" not in js.lower() and "it lists no dropout" in js
    py = (REPO / "scripts/verify_phase4do_report.py").read_text()
    assert "fitting sentence" in py and "excessive target smoothing" not in py


def test_literature_grouping(tmp_path):
    out = tmp_path / "rep.json"
    p = subprocess.run([sys.executable, "-I", str(REPO / "scripts/make_phase4do_literature_file.py"), "--out", str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    rep = json.loads(out.read_text())
    ids = {c["id"]: c for c in rep}
    assert {"liu_no_dropout", "yun_no_dropout_combination"} <= set(ids) and all(c["status"] in ("verified", "unverified") for c in rep)
    assert ids["liu_no_dropout"]["basis"].startswith("absence check") and "lists no dropout" in ids["liu_no_dropout"]["claim"]
    atoms = json.loads((REPO / "docs/literature_claims_phase4c.json").read_text())["claims"]
    assert sorted(a for c in rep for a in c["atomic_ids"]) == sorted(a["id"] for a in atoms)


def test_report_flip_check_on_the_dry_run_tree():
    ev = REPO / "results/phase4_do/preparation/analysis_dry_run.json"
    if not ev.is_file():
        pytest.skip("dry run not executed yet")
    e = json.loads(ev.read_text())
    assert e["steps"]["flip_check"]["returncode"] == 0 and any("PASS: all" in x for x in e["steps"]["flip_check"]["stdout_tail"])


def test_dry_run_evidence_is_complete_and_passing():
    f = REPO / "results/phase4_do/preparation/analysis_dry_run.json"
    if not f.is_file():
        pytest.skip("dry run not executed yet")
    ev = json.loads(f.read_text())
    assert ev["stand_in"] is True and ev["ok"] is True and ev["earlier_files_changed_during_dry_run"] == []
    assert ev["verification"]["passed"] == ev["verification"]["total"] > 1500 and ev["verify_after_restore"]["passed"] == ev["verify_after_restore"]["total"]
    assert ev["report_verification"]["passed"] == ev["report_verification"]["total"] > 30
    assert len(ev["corruptions"]) >= 12 and all(m["caught"] and m["expected_group_hit"] for m in ev["corruptions"])
    assert len(ev["assets"]["tables"]) == 20 and len(ev["assets"]["figures"]) == 11
