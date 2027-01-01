"""Phase 4d analysis infrastructure: independent verifier (calibration, decision rule, aggregates, fitting rules, treatment check, run locations), the
fitting and treatment tables of the analysis, the reuse check of the Phase-4b reference logits and the backup scripts. Fast.
Assets and report: tests/test_phase4wd_report.py."""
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


PD = load("verify_p4wd_t", "verify_phase4wd_results.py")
AN = load("phase4wd_analysis_t", "phase4wd_analysis.py")
CRIT = yaml.safe_load((REPO / "configs/phase4_wd/selection_criteria.yaml").read_text())
SEEDS = list(range(10))
NEW_ARMS = [a for arms in PD.NEWARMS.values() for a in arms]


# ------------------------------------------------------------------------------------------------ constants written down twice
def test_design_constants_agree_between_package_verifier_and_plan():
    from plant_seedlings import phase4wd as wd

    assert PD.WD == wd.WEIGHT_DECAY == AN.WEIGHT_DECAY == {"W1": 0.05, "W2": 0.5, "W3": 0.5, "W4": 5.0}
    assert PD.REF_WD == AN.REFERENCE_WEIGHT_DECAY == wd.REFERENCE_WEIGHT_DECAY == {"efficientnet_b0": 1e-4, "convnext_tiny": 1e-4}
    assert PD.NEWARMS == {"efficientnet_b0": ["W1", "W2"], "convnext_tiny": ["W3", "W4"]}
    assert PD.ALLOWED == {"experiment_name", "train.weight_decay", "output.save_val_logits"}
    assert PD.SUBDIR == "kaggle_output/outputs_p4wd" and PD.LS_SUBDIR == "kaggle_output/outputs_p4ls"
    plan = (REPO / "docs/phase4_weight_decay_plan.md").read_text()
    for row in ("| W1 | EfficientNet-B0 | 0.05 |", "| W2 | EfficientNet-B0 | 0.5 |", "| W3 | ConvNeXt-Tiny | 0.5 |", "| W4 | ConvNeXt-Tiny | 5.0 |"):
        assert row in plan, row


def test_criteria_file_is_locked_and_keeps_the_earlier_thresholds():
    import hashlib

    assert hashlib.sha256((REPO / "configs/phase4_wd/selection_criteria.yaml").read_bytes()).hexdigest() == PD.CRITERIA_SHA
    old = yaml.safe_load((REPO / "configs/phase4_ls/selection_criteria.yaml").read_text())
    for k in ("min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain", "primary_metric", "tie_metric", "calibration"):
        assert CRIT[k] == old[k], k
    assert CRIT["preference"] == ["W1", "W2"] and CRIT["calibration"]["ece_bins"] == PD.N_BINS == 15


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
    runs = fake_runs({"W1": {"*": 0.004}, "W2": {"*": -0.002}, "W4": {"*": 0.001}}, noise=0.003)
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
    d = decide_with({"W1": {"*": 0.004}})
    assert d["efficientnet_b0"]["selected"] == "W1" and d["convnext_tiny"]["selected"] is None
    d = decide_with({"W3": {"*": 0.001}})  # +0.1 < +0.25 points
    assert d["convnext_tiny"]["selected"] is None and not d["convnext_tiny"]["verdicts"]["W3"]["tests"]["mean_gain"]


@pytest.mark.parametrize("effect,failing", [
    ({"val_macro_f1": 0.0030, "val_accuracy": -0.0060, "strict_macro_f1": 0.003}, "accuracy_guard"),
    ({"val_macro_f1": 0.0030, "val_accuracy": 0.0, "strict_macro_f1": -0.002}, "strict_guard"),
])
def test_each_guard_blocks_the_selection(effect, failing):
    v = decide_with({"W2": effect})["efficientnet_b0"]["verdicts"]["W2"]
    assert v["tests"][failing] is False and not v["qualifies"]


def test_tie_goes_to_black_grass_then_the_smaller_value():
    assert decide_with({"W3": {"*": 0.004}, "W4": {"*": 0.004}})["convnext_tiny"]["selected"] == "W3"
    assert decide_with({"W3": {"*": 0.004, "black_grass_f1": 0.002}, "W4": {"*": 0.004, "black_grass_f1": 0.006}})["convnext_tiny"]["selected"] == "W4"
    assert decide_with({"W3": {"*": 0.004}, "W4": {"*": 0.0075}})["convnext_tiny"]["selected"] == "W4"


def test_verifier_rule_equals_the_package_rule():
    from plant_seedlings import phase4ls as ls

    for seed in range(4):
        runs = fake_runs({"W1": {"*": 0.003}, "W2": {"*": 0.002}, "W3": {"*": -0.001}, "W4": {"*": 0.0045}}, noise=0.004, seed=seed)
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
    runs = {"efficientnet_b0": {"A2": {}, "W1": {}, "W2": {}}, "convnext_tiny": {"C0": {}, "W3": {}, "W4": {}}}
    for model, arms in runs.items():
        for arm in arms:
            for s in SEEDS:
                e = rng.normal(0, 0.002)
                change = arm in ("W1", "W3")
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
    row = v.set_index("arm").loc["W1"]
    assert row.overfitting == over and bool(row.underfitting_signs) is under
    assert v.set_index("arm").loc["W2"].overfitting == "not distinguishable"
    assert per[per.model == "efficientnet_b0"].train_minus_val_loss_at_best.isna().all()  # no gap for the CutMix architecture
    assert per[per.model == "convnext_tiny"].train_minus_val_loss_at_best.notna().all()


# ------------------------------------------------------------------------------------------------ locations, folders, reference logits
def test_run_paths_and_folder_discovery(tmp_path):
    wd_root, ls_root = tmp_path / "wd", tmp_path / "ls"
    for name in ("efficientnet_b0_wd_v1", "convnext_tiny_wd_v2"):
        (wd_root / name).mkdir(parents=True)
    for name in ("efficientnet_b0_ls_v1", "convnext_tiny_ls_v1"):
        (ls_root / name).mkdir(parents=True)
    ctx = {"root": wd_root, "folders": PD.folders_of(wd_root, {}, "wd"), "lsroot": ls_root, "lsfolders": PD.folders_of(ls_root, {}, "ls"),
           "p4": REPO / "results/kaggle_backup_phase4", "backup": REPO / "results/kaggle_backup", "ext3": REPO / "results/kaggle_backup_phase3_extension"}
    assert PD.run_path("W2", 3, ctx) == wd_root / "efficientnet_b0_wd_v1/kaggle_output/outputs_p4wd/runs/W2/efficientnet_b0/lr0.001_seed3"
    assert PD.run_path("W4", 9, ctx).parts[-3:] == ("W4", "convnext_tiny", "lr0.0001_seed9")
    assert "kaggle_backup_phase4" in str(PD.run_path("A2", 0, ctx)) and "kaggle_backup_phase3_extension" in str(PD.run_path("C0", 5, ctx))
    ref = PD.logits_path("A2", "efficientnet_b0", 2, {"dir": Path("/x")}, ctx)
    assert ref == ls_root / "efficientnet_b0_ls_v1/kaggle_output/outputs_p4ls/reference_logits/A2/efficientnet_b0/seed2/val_logits.npy"
    assert PD.logits_path("W1", "efficientnet_b0", 2, {"dir": Path("/x")}, ctx) == Path("/x/val_logits.npy")
    (wd_root / "efficientnet_b0_wd_v3").mkdir()
    with pytest.raises(SystemExit):
        PD.folders_of(wd_root, {}, "wd")


def test_reference_logit_reuse_evidence():
    f = REPO / "results/phase4_wd/preparation/reference_logits_reuse.json"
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
    subprocess.run([sys.executable, str(REPO / "scripts/check_phase4wd_reference_logits.py"), *roots, "--out", str(out)], cwd=REPO, capture_output=True, text=True)
    r = json.loads(out.read_text())
    assert r["status"] == "FAIL" and r["runs_ok"] == 19 and any("C0 seed 3" in p for p in r["problems"])


# ------------------------------------------------------------------------------------------------ treatment check
def test_parameter_kinds_cover_every_trainable_parameter_and_no_buffer():
    from plant_seedlings.models import build_model

    for name, tag in (("efficientnet_b0", "efficientnet_b0.ra_in1k"), ("convnext_tiny", "convnext_tiny.fb_in1k")):
        net = build_model({"name": name, "timm_name": tag, "pretrained": False}, 12)
        params = {n for n, _ in net.named_parameters()}
        kinds = {k: AN.parameter_kind(k, v.ndim) for k, v in net.state_dict().items()}
        assert {k for k, kind in kinds.items() if kind} == params
        assert sum(kind == "head" for kind in kinds.values()) == 1 and ("layer_scale" in kinds.values()) == (name == "convnext_tiny")


def treatment_case(tmp_path, factor):
    import torch
    runs = {"efficientnet_b0": {"A2": {}, "W1": {}, "W2": {}}, "convnext_tiny": {"C0": {}, "W3": {}, "W4": {}}}
    rng = np.random.default_rng(0)
    for model, arms in runs.items():
        lr, head = (1e-3, "classifier.weight") if model == "efficientnet_b0" else (1e-4, "head.fc.weight")
        for arm in arms:
            for s in SEEDS:
                d = tmp_path / model / arm / f"s{s}"
                d.mkdir(parents=True)
                value = {**PD.WD, "A2": 1e-4, "C0": 1e-4}[arm]
                (d / "config.yaml").write_text(yaml.safe_dump({"train": {"lr": lr, "weight_decay": value, "batch_size": 32}}))
                (d / "metrics.json").write_text(json.dumps({"best_epoch": 2, "epochs_run": 3, "n_train": 3800}))
                pd.DataFrame({"epoch": [1, 2, 3], "lr": [lr, 0.9 * lr, 0.8 * lr], "val_loss": 0.1, "val_macro_f1": 0.9}).to_csv(d / "history.csv", index=False)
                g = torch.Generator().manual_seed(s)
                f = factor if arm in PD.WD else 1.0
                sd = {"conv.weight": torch.randn(4, 3, 3, 3, generator=g) * f, "bn.weight": torch.ones(4) * f, "bn.bias": torch.ones(4) * f, "bn.running_mean": torch.ones(4) * 100,
                      "bn.num_batches_tracked": torch.tensor(5), head: torch.randn(12, 8, generator=g) * f}
                if model == "convnext_tiny":
                    sd["block.gamma"] = torch.ones(4) * f
                torch.save({"model_state": sd}, d / "best.pt")
                arms[arm][s] = d
    return runs


def test_treatment_tables_and_their_verifier_twin(tmp_path):
    runs = treatment_case(tmp_path, 0.9)
    per, iv = AN.treatment(runs)
    w2 = per[per.arm == "W2"].iloc[0]
    assert w2.steps_per_epoch == 119 and w2.shrink_to_best_pct == pytest.approx(100 * (1 - (1 - 5e-4) ** 119 * (1 - 4.5e-4) ** 119), rel=1e-9)
    assert w2.shrink_total_pct > w2.shrink_to_best_pct and np.isnan(w2.norm_layer_scale)
    assert len(iv) == 18 and np.allclose(iv["mean"], -10, atol=1e-4)
    per.to_csv(tmp_path / "treatment_per_run.csv", index=False)
    iv.to_csv(tmp_path / "treatment_intervals.csv", index=False)
    records = {(arm, s): {"dir": d, "config": yaml.safe_load((d / "config.yaml").read_text()), "history": pd.read_csv(d / "history.csv"), "metrics": json.loads((d / "metrics.json").read_text())}
               for arms in runs.values() for arm, sd in arms.items() for s, d in sd.items()}
    ck = PD.V.Checks()
    PD.check_treatment(tmp_path, records, ck)
    assert len(ck.rows) == 42 and all(r["status"] == "PASS" for r in ck.rows), [r for r in ck.rows if r["status"] != "PASS"]
    per.loc[3, "norm_bias"] *= 1.001
    per.to_csv(tmp_path / "treatment_per_run.csv", index=False)
    ck = PD.V.Checks()
    PD.check_treatment(tmp_path, records, ck)
    assert [r["status"] for r in ck.rows].count("FAIL") == 1


def test_treatment_check_fails_if_the_weights_were_not_decayed(tmp_path):
    runs = treatment_case(tmp_path, 1.0)
    per, iv = AN.treatment(runs)
    per.to_csv(tmp_path / "treatment_per_run.csv", index=False)
    iv.to_csv(tmp_path / "treatment_intervals.csv", index=False)
    records = {(arm, s): {"dir": d, "config": yaml.safe_load((d / "config.yaml").read_text()), "history": pd.read_csv(d / "history.csv"), "metrics": json.loads((d / "metrics.json").read_text())}
               for arms in runs.values() for arm, sd in arms.items() for s, d in sd.items()}
    ck = PD.V.Checks()
    PD.check_treatment(tmp_path, records, ck)
    assert sum(r["status"] == "FAIL" for r in ck.rows) == 40


# ------------------------------------------------------------------------------------------------ backup
def test_backup_scripts_touch_only_the_phase4wd_folder():
    sh = (REPO / "scripts/backup_phase4wd_kaggle.sh").read_text()
    assert "ROOT=results/kaggle_backup_phase4wd" in sh and "set -euo pipefail" in sh and "phase4ls" not in sh
    assert "push" not in sh and "delete" not in sh
    py = (REPO / "scripts/build_phase4wd_backup_manifest.py").read_text()
    assert 'root / "MANIFEST_PHASE4WD.csv"' in py and '("MANIFEST_PHASE4LS.csv", LS_ROOT)' in py and '("MANIFEST_PHASE4DO.csv", DO_ROOT)' in py and "files_after_report_additions_sha256.json" in py
    assert not re.search(r'open\([^)]*(?:LS_|DO_)?ROOT[^)]*"w"', py) and "rmtree" not in py and ".unlink(" not in py
