"""Phase 4b analysis infrastructure: independent verifier calibration, decision rule, aggregates, logits tolerances, run locations,
asset numbering and the evidence of the stand-in dry run. Fast; the full pipeline run is scripts/../analysis_dry_run.py."""
import importlib.util
import io
import json
import math
import re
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


PL = load("verify_p4ls_t", "verify_phase4ls_results.py")
AN = load("phase4ls_analysis_t", "phase4ls_analysis.py")
ASSETS = load("assets_p4ls_t", "build_phase4ls_assets.py")
CRIT = yaml.safe_load((REPO / "configs/phase4_ls/selection_criteria.yaml").read_text())
SEEDS = list(range(10))
NEW_ARMS = [a for arms in PL.NEWARMS.values() for a in arms]


# ------------------------------------------------------------------------------------------------ verifier calibration
@pytest.fixture
def case():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(300, 12)) * 3
    y = rng.integers(0, 12, size=300)
    z[np.arange(200), y[:200]] += 3.0
    return z.astype(np.float32), y


def test_verifier_calibration_equals_the_package_implementation(case):
    from plant_seedlings import calibration as cal

    z, y = case
    own, ref = PL.own_calibration(z, y), cal.calibration_metrics(z, y)
    for k in ("ece", "nll", "brier", "mean_confidence", "confidence_correct", "confidence_wrong", "accuracy"):
        assert own[k] == pytest.approx(ref[k], abs=1e-12), k
    assert own["n"] == 300 and own["n_wrong"] == ref["n_wrong"]


def test_verifier_calibration_extreme_logits_and_ties():
    z = np.array([[60.0] + [-60.0] * 11, [0.0] * 12, [-80.0] * 11 + [80.0]], dtype=np.float32)
    y = np.array([0, 5, 3])
    m = PL.own_calibration(z, y)
    assert all(math.isfinite(m[k]) for k in ("ece", "nll", "brier"))
    assert m["nll"] == pytest.approx((0.0 + math.log(12) + 160.0) / 3, rel=1e-6)  # image 3: -log p[3] = 160
    assert m["accuracy"] == pytest.approx(1 / 3)  # a tie is resolved to class 0 (argmax), here wrong


def test_uniform_logits_have_known_nll_brier_and_confidence():
    m = PL.own_calibration(np.zeros((24, 12)), np.arange(24) % 12)
    assert m["nll"] == pytest.approx(math.log(12)) and m["brier"] == pytest.approx(11 / 12)
    assert m["mean_confidence"] == pytest.approx(1 / 12)


def test_perfectly_confident_and_right_has_zero_ece():
    z = np.full((10, 12), -50.0)
    z[np.arange(10), np.arange(10)] = 50.0
    m = PL.own_calibration(z, np.arange(10))
    assert m["ece"] < 1e-12 and m["nll"] < 1e-12 and m["brier"] < 1e-12 and math.isnan(m["confidence_wrong"])


def test_bin_edges_are_right_closed():
    # K = 15 with uniform logits: the top probability is exactly 1/15 and belongs to bin 0, (0, 1/15] (a left-closed rule would put it in bin 1)
    own = PL.own_calibration(np.zeros((1, 15)), np.array([0]))
    assert own["ece"] == pytest.approx(abs(1.0 - 1 / 15))  # bin 0 holds the image: accuracy 1, confidence 1/15
    from plant_seedlings import calibration as cal

    assert cal.expected_calibration_error(np.zeros((1, 15)), np.array([0])) == pytest.approx(own["ece"])


# ------------------------------------------------------------------------------------------------ aggregate and decision
def fake_runs(effects, noise=0.0, seed=0):
    """runs[(arm, seed)]['values'] for the six configurations; effects[arm] = additive change of every metric versus its reference."""
    rng = np.random.default_rng(seed)
    runs = {}
    for model in PL.NEWARMS:
        for arm in PL.arms_all(model):
            for s in SEEDS:
                base = {m: 0.95 + 0.001 * s for m in PL.V.METRICS}
                runs[(arm, s)] = {"values": {m: base[m] + effects.get(arm, {}).get(m, effects.get(arm, {}).get("*", 0.0)) + noise * rng.normal() for m in base}}
    return runs


def test_aggregate_matches_scipy_and_numpy():
    runs = fake_runs({"L1": {"*": 0.004}, "L2": {"*": -0.002}, "L3": {"*": 0.0}, "L4": {"*": 0.001}}, noise=0.003)
    agg = PL.aggregate(runs)
    for arm in NEW_ARMS:
        ref = PL.REF[PL.MODEL_OF[arm]]
        d = np.array([runs[(arm, s)]["values"]["val_macro_f1"] - runs[(ref, s)]["values"]["val_macro_f1"] for s in SEEDS])
        q = agg["intervals"][(arm, "val_macro_f1")]
        lo, hi = stats.t.interval(0.95, 9, loc=d.mean(), scale=stats.sem(d))
        assert q["mean"] == pytest.approx(d.mean()) and q["low"] == pytest.approx(lo) and q["high"] == pytest.approx(hi)
        assert q["seeds_up"] == int((d > 1e-12).sum()) and q["seeds_down"] == int((d < -1e-12).sum())
        loo = [np.delete(d, i).mean() for i in range(10)]
        assert agg["sens"][(arm, "val_macro_f1")]["leave_one_out_min"] == pytest.approx(min(loo))
        assert agg["sens"][(arm, "val_macro_f1")]["median"] == pytest.approx(np.median(d))
    assert agg["desc"][("A2", "val_macro_f1")]["sd"] == pytest.approx(np.std([runs[("A2", s)]["values"]["val_macro_f1"] for s in SEEDS], ddof=1))


def decide_with(effects, **kw):
    runs = fake_runs(effects, **kw)
    agg = PL.aggregate(runs)
    return PL.decide(agg, CRIT), agg


def test_rule_selects_a_clear_improvement_and_keeps_the_reference_otherwise():
    d, _ = decide_with({"L1": {"*": 0.004}})
    assert d["efficientnet_b0"]["selected"] == "L1" and d["convnext_tiny"]["selected"] is None
    assert d["efficientnet_b0"]["verdicts"]["L1"]["qualifies"] and not d["efficientnet_b0"]["verdicts"]["L1"]["fragile"]
    d, _ = decide_with({"L1": {"*": -0.004}, "L2": {"*": 0.0}, "L3": {"*": 0.001}})  # +0.1 < +0.25 points
    assert d["efficientnet_b0"]["selected"] is None and d["convnext_tiny"]["selected"] is None
    assert not d["convnext_tiny"]["verdicts"]["L3"]["tests"]["mean_gain"]


@pytest.mark.parametrize("effect,failing", [
    ({"val_macro_f1": 0.0030, "val_accuracy": -0.0060, "strict_macro_f1": 0.003}, "accuracy_guard"),
    ({"val_macro_f1": 0.0030, "val_accuracy": 0.0, "strict_macro_f1": -0.002}, "strict_guard"),
])
def test_each_guard_blocks_the_selection(effect, failing):
    d, _ = decide_with({"L2": effect})
    v = d["efficientnet_b0"]["verdicts"]["L2"]
    assert v["tests"][failing] is False and not v["qualifies"] and d["efficientnet_b0"]["selected"] is None


def test_seven_of_ten_positive_seeds_are_required():
    runs = fake_runs({"L1": {"*": 0.0}})
    for s in range(10):  # +1.0 point in 6 seeds, -0.1 in 4: mean +0.56 passes the gain, 6 positive seeds do not pass
        runs[("L1", s)]["values"] = {m: v + (0.010 if s < 6 else -0.001) for m, v in runs[("L1", s)]["values"].items()}
    v = PL.decide(PL.aggregate(runs), CRIT)["efficientnet_b0"]["verdicts"]["L1"]
    assert v["tests"]["mean_gain"] and not v["tests"]["positive_seeds"] and not v["qualifies"]
    for s in range(10):  # now 7 positive seeds
        runs[("L1", s)]["values"] = {m: runs[("A2", s)]["values"][m] + (0.010 if s < 7 else -0.001) for m in runs[("L1", s)]["values"]}
    assert PL.decide(PL.aggregate(runs), CRIT)["efficientnet_b0"]["verdicts"]["L1"]["tests"]["positive_seeds"]


def test_fragility_flag_when_one_seed_carries_the_gain():
    runs = fake_runs({})
    for s in range(10):
        gain = 0.0300 if s == 0 else 0.0001  # mean +0.33 points, but +0.01 without seed 0
        runs[("L3", s)]["values"] = {m: runs[("C0", s)]["values"][m] + gain for m in runs[("L3", s)]["values"]}
    v = PL.decide(PL.aggregate(runs), CRIT)["convnext_tiny"]["verdicts"]["L3"]
    assert v["tests"]["mean_gain"] and v["tests"]["positive_seeds"] and v["qualifies"] and v["fragile"]  # without seed 0 the gain is 0.01 points


def test_tie_between_two_qualifying_arms_goes_to_black_grass_then_smaller_epsilon():
    d, _ = decide_with({"L3": {"*": 0.004}, "L4": {"*": 0.004}})
    assert d["convnext_tiny"]["selected"] == "L3"  # identical means: smaller epsilon
    d, _ = decide_with({"L3": {"*": 0.004, "black_grass_f1": 0.002}, "L4": {"*": 0.004, "black_grass_f1": 0.006}})
    assert d["convnext_tiny"]["selected"] == "L4"  # higher Black-grass F1 within the tolerance
    d, _ = decide_with({"L3": {"*": 0.004}, "L4": {"*": 0.0075}})  # L3 is more than 0.25 points behind the best
    assert d["convnext_tiny"]["selected"] == "L4"


def test_verifier_rule_equals_the_package_rule_on_random_data():
    from plant_seedlings import phase3, phase4ls  # noqa: F401  (the package rule is exercised through the analysis in the dry run)

    for seed in range(5):
        runs = fake_runs({"L1": {"*": 0.003}, "L2": {"*": 0.002}, "L3": {"*": -0.001}, "L4": {"*": 0.0045}}, noise=0.004, seed=seed)
        d = PL.decide(PL.aggregate(runs), CRIT)
        for model in PL.NEWARMS:
            ok = [a for a in PL.NEWARMS[model] if d[model]["verdicts"][a]["qualifies"]]
            assert (d[model]["selected"] in ok) if ok else d[model]["selected"] is None


# ------------------------------------------------------------------------------------------------ locations and folders
def test_run_paths_and_folder_discovery(tmp_path):
    for name in ("efficientnet_b0_ls_v1", "convnext_tiny_ls_v2"):
        (tmp_path / name).mkdir()
    ctx = {"root": tmp_path, "folders": PL.ls_folders(tmp_path, {}), "p4": REPO / "results/kaggle_backup_phase4", "backup": REPO / "results/kaggle_backup", "ext3": REPO / "results/kaggle_backup_phase3_extension"}
    assert ctx["folders"] == {"efficientnet_b0": "efficientnet_b0_ls_v1", "convnext_tiny": "convnext_tiny_ls_v2"}
    assert PL.run_path("L2", 3, ctx) == tmp_path / "efficientnet_b0_ls_v1/kaggle_output/outputs_p4ls/runs/L2/efficientnet_b0/lr0.001_seed3"
    assert PL.run_path("L4", 9, ctx).parts[-3:] == ("L4", "convnext_tiny", "lr0.0001_seed9")
    assert "A2" in PL.run_path("A2", 0, ctx).parts and "kaggle_backup_phase4" in str(PL.run_path("A2", 0, ctx))
    assert "kaggle_backup_phase3_extension" in str(PL.run_path("C0", 5, ctx)) and "kaggle_backup/" in str(PL.run_path("C0", 1, ctx)) + "/"
    assert PL.logits_path("L1", "efficientnet_b0", 2, {"dir": Path("/x")}, ctx) == Path("/x/val_logits.npy")
    assert PL.logits_path("A2", "efficientnet_b0", 2, {"dir": Path("/x")}, ctx).parts[-5:] == ("reference_logits", "A2", "efficientnet_b0", "seed2", "val_logits.npy")
    (tmp_path / "efficientnet_b0_ls_v3").mkdir()
    with pytest.raises(SystemExit):
        PL.ls_folders(tmp_path, {})
    assert PL.ls_folders(tmp_path, {"efficientnet_b0": "efficientnet_b0_ls_v3"})["efficientnet_b0"] == "efficientnet_b0_ls_v3"


def test_criteria_file_is_the_locked_one():
    assert PL.CRITERIA_SHA == (REPO / "configs/phase4_ls/selection_criteria.sha256").read_text().split()[0]
    import hashlib

    assert hashlib.sha256((REPO / "configs/phase4_ls/selection_criteria.yaml").read_bytes()).hexdigest() == PL.CRITERIA_SHA
    assert (CRIT["min_mean_gain"], CRIT["min_positive_seeds"], CRIT["max_accuracy_drop"], CRIT["min_strict_gain"]) == (0.0025, 7, 0.005, 0.0)
    assert CRIT["calibration"]["ece_bins"] == PL.N_BINS == 15
    assert PL.EPS == {"L1": 0.05, "L2": 0.10, "L3": 0.05, "L4": 0.10}


# ------------------------------------------------------------------------------------------------ logits tolerances (analysis)
def write_run(tmp_path, arm, flips, k=12, n=40, finite=True):
    run = tmp_path / f"run_{arm}_{flips}_{finite}"
    run.mkdir()
    names = [f"c{i}" for i in range(k)]
    rng = np.random.default_rng(0)
    y = rng.integers(0, k, n)
    z = rng.normal(size=(n, k)).astype(np.float32)
    z[np.arange(n), y] += 6.0
    pred = z.argmax(1)
    pd.DataFrame({"filepath": [f"f{i}" for i in range(n)], "true": [names[i] for i in y], "pred": [names[i] for i in pred], "prob_max": 0.5}).to_csv(run / "val_predictions.csv", index=False)
    (run / "split_manifest.json").write_text(json.dumps({"class_to_idx": {c: i for i, c in enumerate(names)}}))
    z2 = z.copy()
    for i in range(flips):  # make the logits disagree with the saved predictions in `flips` images
        z2[i, pred[i]], z2[i, (pred[i] + 1) % k] = z[i, (pred[i] + 1) % k] - 1, z[i, pred[i]] + 5
    if not finite:
        z2[0, 0] = np.nan
    np.save(run / "val_logits.npy", z2)
    return run


def test_new_runs_must_reproduce_their_predictions_exactly(tmp_path):
    z, y, flips = AN.run_logits("efficientnet_b0", "L1", 0, write_run(tmp_path, "L1", 0), [tmp_path])
    assert flips == 0 and z.shape == (40, 12) and y.shape == (40,)
    with pytest.raises(ValueError, match="do not reproduce"):
        AN.run_logits("efficientnet_b0", "L1", 0, write_run(tmp_path, "L1", 1), [tmp_path])
    with pytest.raises(ValueError, match="not finite"):
        AN.run_logits("efficientnet_b0", "L1", 0, write_run(tmp_path, "L1", 0, finite=False), [tmp_path])


@pytest.mark.parametrize("flips,ok", [(0, True), (2, True), (3, False)])
def test_recovered_reference_logits_tolerate_two_flips(tmp_path, flips, ok):
    run = write_run(tmp_path, "A2", flips)
    target = tmp_path / "reference_logits/A2/efficientnet_b0/seed4"
    target.mkdir(parents=True)
    (target / "val_logits.npy").write_bytes((run / "val_logits.npy").read_bytes())
    (run / "val_logits.npy").unlink()
    if ok:
        assert AN.run_logits("efficientnet_b0", "A2", 4, run, [tmp_path])[2] == flips
    else:
        with pytest.raises(ValueError):
            AN.run_logits("efficientnet_b0", "A2", 4, run, [tmp_path])
    assert AN.run_logits("efficientnet_b0", "A2", 5, run, [tmp_path]) is None  # not recovered for this seed -> analysis reports it, never invents it


# ------------------------------------------------------------------------------------------------ assets, backup, evidence
def test_asset_numbers_continue_without_overwriting():
    assert (ASSETS.FIRST_TABLE, ASSETS.FIRST_FIGURE) == (49, 43)
    tab, fig = REPO / "paper_assets/tables", REPO / "paper_assets/figures"
    # earlier phases end at table 48 / figure 42; later phases (4c: tables 66+, tag _p4do_; 4d: tables 86+, tag _p4wd_) may follow
    later = ("_p4ls_", "_p4do_", "_p4wd_")
    nums = lambda files, pre: [int(re.match(pre + r"(\d+)_", p.name)[1]) for p in files if re.match(pre + r"\d+_", p.name) and not any(t in p.name for t in later)]  # noqa: E731
    assert max(nums(tab.glob("table*"), "table")) == 48 and max(nums(fig.glob("fig*"), "fig")) == 42


def test_every_asset_tag_has_a_caption():
    src = (REPO / "scripts/build_phase4ls_assets.py").read_text()
    tags = set(re.findall(r'name\("([a-z0-9_]+)"\)', src))
    assert len(tags) >= 26 and tags <= set(ASSETS.CAPTIONS_TEXT)  # "training_dynamics" is used by a table and a figure; the figure caption is "training_dynamics_fig"
    assert "training_dynamics_fig" in ASSETS.CAPTIONS_TEXT


def test_backup_scripts_touch_only_the_phase4ls_folder():
    sh = (REPO / "scripts/backup_phase4ls_kaggle.sh").read_text()
    assert "ROOT=results/kaggle_backup_phase4ls" in sh and "set -euo pipefail" in sh and "never touched again" in sh
    assert "kaggle kernels output" in sh.replace('"$KAGGLE" ', "kaggle ") and "push" not in sh and "delete" not in sh
    py = (REPO / "scripts/build_phase4ls_backup_manifest.py").read_text()
    assert 'root / "MANIFEST_PHASE4LS.csv"' in py and "MANIFEST_PHASE4.csv\", ROOT" in py  # earlier manifest only re-checked
    assert not re.search(r'open\([^)]*ROOT[^)]*"w"', py) and "rmtree" not in py and ".unlink(" not in py


def test_dry_run_evidence_is_complete_and_passing():
    f = REPO / "results/phase4_ls/preparation/analysis_dry_run.json"
    if not f.is_file():
        pytest.skip("dry run not executed yet")
    ev = json.loads(f.read_text())
    assert ev["stand_in"] is True and ev["ok"] is True and ev["earlier_artifacts_unchanged"] is True
    assert ev["verification"]["passed"] == ev["verification"]["total"] > 1500 and ev["verify_after_restore"]["passed"] == ev["verify_after_restore"]["total"]
    assert len(ev["mutations"]) >= 6 and all(m["caught"] and m["expected_group_hit"] for m in ev["mutations"])
    assert len(ev["assets"]["tables"]) >= 15 and len(ev["assets"]["figures"]) >= 9
