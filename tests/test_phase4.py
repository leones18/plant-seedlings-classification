"""Phase 4 (MixUp / CutMix): plan, gates, run records, resumable execution and the pre-defined analysis (CPU, synthetic data)."""
import json
import shutil
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest
import yaml

from plant_seedlings import extension as ext
from plant_seedlings import phase4 as p4
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.phase3 import SCALAR_METRICS
from plant_seedlings.utils.env import environment_info

from conftest import REPO_ROOT

MODEL = "efficientnet_b0"
ENV = environment_info()
CRIT = p4.load_criteria(REPO_ROOT)


# --------------------------------------------------------------------------- plan and configuration
def test_matrix_is_40_new_runs_over_ten_seeds():
    plan = [(m, a, s) for m in ("efficientnet_b0", "convnext_tiny") for a, s in p4.jobs(m)]
    assert len(plan) == 40 and len(set(plan)) == 40
    assert {s for _, _, s in plan} == set(range(10)) and {a for _, a, _ in plan} == {"A1", "A2", "A3", "A4"}
    assert p4.jobs(MODEL)[:4] == [("A1", 0), ("A2", 0), ("A1", 1), ("A2", 1)]  # interleaved by seed
    assert {a: p4.method_of(a) for a in p4.ARMS} == {"A1": "mixup", "A2": "cutmix", "A3": "mixup", "A4": "cutmix"}
    for bad in ([10], [-1], [3, 3]):
        with pytest.raises(ValueError):
            p4.jobs(MODEL, bad)


def test_command_has_exactly_the_overrides_of_the_earlier_notebooks():
    cmd = p4.train_command("convnext_tiny", "A4", 7, "/out/run")
    assert cmd[1:] == ["scripts/train.py", "--config", "configs/phase4/a4_convnext_tiny_cutmix.yaml", "--set", "seed=7",
                       "--set", "train.lr=0.0001", "--set", "data.num_workers=4", "--set", "device=cuda", "--run-dir", "/out/run"]


def test_fixed_parameters_equal_the_configuration_files():
    for arm, (model, method, path) in p4.ARMS.items():
        cfg = yaml.safe_load((REPO_ROOT / path).read_text())
        assert cfg["mixing"] == {"method": method, **p4.PARAMS[method]}
    assert p4.PARAMS == {"mixup": {"alpha": 0.2, "prob": 1.0}, "cutmix": {"alpha": 1.0, "prob": 0.5}}


@pytest.mark.parametrize("model", ["efficientnet_b0", "convnext_tiny"])
def test_new_configurations_equal_the_baseline_except_the_mixing_section(model):
    checks = p4.config_gate(REPO_ROOT, model)
    assert len(checks) == 2 and all(c["status"] == "PASS" for c in checks), checks
    for arm in p4.arms_of(model):
        a = ext.flat(p4.resolved_config(REPO_ROOT, model, arm, 5))
        b = ext.flat(yaml.safe_load((REPO_ROOT / f"configs/phase3/reference/{p4.baseline_of(model)}_seed0.yaml").read_text()))
        assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"seed", "experiment_name", "mixing.method", "mixing.alpha", "mixing.prob"}
        assert a["train.label_smoothing"] == 0 and "balancing.strategy" not in a and a["model.dropout"] == 0.0
        assert a["train.weight_decay"] == b["train.weight_decay"] and a["train.epochs"] == 30 and a["data.image_size"] == 224


@pytest.mark.parametrize("edit", [("train", "epochs", 31), ("train", "label_smoothing", 0.1), ("train", "weight_decay", 0.01),
                                  ("model", "dropout", 0.2), ("augmentation", "color_jitter", 0.2), ("mixing", "alpha", 0.4),
                                  ("mixing", "prob", 0.9), ("early_stopping", "patience", 5), ("train", "batch_size", 64)])
def test_config_gate_detects_any_changed_setting(tmp_path, edit):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4/a2_efficientnet_b0_cutmix.yaml"
    cfg = yaml.safe_load(f.read_text())
    cfg.setdefault(edit[0], {})[edit[1]] = edit[2]
    f.write_text(yaml.safe_dump(cfg))
    assert [c["status"] for c in p4.config_gate(tmp_path, MODEL)] == ["PASS", "FAIL"]


def test_the_learning_rate_is_fixed_by_the_command_and_checked_against_the_reference(tmp_path):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    ref = tmp_path / "configs/phase3/reference/B0_seed0.yaml"
    cfg = yaml.safe_load(ref.read_text())
    cfg["train"]["lr"] = 0.0003
    ref.write_text(yaml.safe_dump(cfg))
    assert [c["status"] for c in p4.config_gate(tmp_path, MODEL)] == ["FAIL", "FAIL"]


def test_config_gate_detects_a_changed_method(tmp_path):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4/a1_efficientnet_b0_mixup.yaml"
    f.write_text(f.read_text().replace("method: mixup", "method: cutmix"))
    assert p4.config_gate(tmp_path, MODEL)[0]["status"] == "FAIL"


def test_criteria_keep_every_threshold_of_the_extended_phase3_rule():
    old = yaml.safe_load((REPO_ROOT / "configs/phase3/selection_criteria_extension.yaml").read_text())
    keys = ("seeds", "primary_metric", "min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain", "tie_metric")
    assert {k: CRIT[k] for k in keys} == {k: old[k] for k in keys}
    assert CRIT["preference"] == ["A1", "A2"] and CRIT["seeds"] == list(range(10))
    assert p4.criteria_for(CRIT, "convnext_tiny")["preference"] == ["A3", "A4"] and p4.criteria_for(CRIT, "convnext_tiny")["baseline"] == "C0"


def test_criteria_gate_detects_a_later_change(tmp_path):
    assert p4.criteria_gate(REPO_ROOT)["status"] == "PASS"
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4/selection_criteria.yaml"
    f.write_text(f.read_text().replace("min_mean_gain: 0.0025", "min_mean_gain: 0.002"))
    assert p4.criteria_gate(tmp_path)["status"] == "FAIL"


# --------------------------------------------------------------------------- real runs (1 baseline + 2 methods, CPU)
@pytest.fixture(scope="module")
def synth(tmp_path_factory, train_dir):
    root = tmp_path_factory.mktemp("p4")
    splits = root / "splits"
    _, _, man = ensure_split(index_image_folder(train_dir), splits, seed=42, val_size=0.2, train_dir=train_dir)
    val = pd.read_csv(splits / "val.csv")
    subset = root / "strict.csv"
    val.assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
    extra = [f"data.train_dir={train_dir}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
             "data.require_existing_split=true", "data.image_size=32", "model.pretrained=false", "train.epochs=2", "data.num_workers=0"]
    common = dict(reference_env=ENV, device="cpu", extra=extra, fingerprint=man["fingerprint_sha256"], n_train=man["n_train"],
                  n_val=man["n_val"], subset=subset)
    base = ext.execute(REPO_ROOT, MODEL, root / "base", ENV, seeds=(), plan=[("B0", 0)], **{k: v for k, v in common.items() if k != "reference_env"})
    first = p4.execute(REPO_ROOT, MODEL, root / "real", seeds=[0], **common)
    return {"root": root, "common": common, "first": first, "real": root / "real", "base": root / "base", "man": man, "splits": splits, "subset": subset}


def test_real_runs_are_recorded_with_their_mixing_records(synth):
    assert synth["first"]["complete"] and synth["first"]["summary"] == {"completed": 2} and synth["first"]["seeds"] == [0]
    for arm, method in (("A1", "mixup"), ("A2", "cutmix")):
        d = ext.run_dir(synth["real"], MODEL, arm, 0)
        for f in ("best.pt", "metrics.json", "val_predictions.csv", "config.yaml", "history.csv", "train.log", ext.MARKER, "strict_metrics.json",
                  "mixing.json", "train_mixing.csv"):
            assert (d / f).is_file(), (arm, f)
        assert not (d / "balancing.json").exists() and not ext.verify_marker(d, MODEL, arm, 0)
        assert json.loads((d / "mixing.json").read_text())["method"] == method
        cfg = p4.resolved_config(REPO_ROOT, MODEL, arm, 0, "cpu", synth["common"]["extra"])
        assert p4.run_problems(d, MODEL, arm, 0, cfg, ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"]) == []


def _problems(synth, tmp_path, arm, mutate):
    d = tmp_path / "copy"
    shutil.copytree(ext.run_dir(synth["real"], MODEL, arm, 0), d)
    mutate(d)
    cfg = p4.resolved_config(REPO_ROOT, MODEL, arm, 0, "cpu", synth["common"]["extra"])
    return p4.run_problems(d, MODEL, arm, 0, cfg, ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"])


def _edit_json(name, **kw):
    def go(d):
        f = d / name
        f.write_text(json.dumps({**json.loads(f.read_text()), **kw}))
    return go


def _edit_csv(**cols):
    def go(d):
        t = pd.read_csv(d / "train_mixing.csv")
        for k, v in cols.items():
            t[k] = v
        t.to_csv(d / "train_mixing.csv", index=False)
    return go


@pytest.mark.parametrize("arm, mutate, fragment", [
    ("A1", lambda d: (d / "mixing.json").unlink(), "unreadable"),
    ("A1", lambda d: (d / "train_mixing.csv").unlink(), "unreadable"),
    ("A1", _edit_json("mixing.json", alpha=0.4), "differ"),
    ("A1", _edit_json("mixing.json", method="cutmix"), "differ"),
    ("A1", _edit_json("metrics.json", mixing="cutmix"), "does not name"),
    ("A1", _edit_csv(mixed_batches=0), "every batch must be mixed"),
    ("A1", _edit_csv(batches=7), "batches"),
    ("A1", _edit_csv(mean_lambda=1.5), "lambda"),
    ("A2", _edit_csv(mixed_batches=10 ** 6), "more mixed"),
    ("A1", lambda d: (d / "balancing.json").write_text("{}"), "balancing"),
])
def test_run_checks_detect_a_damaged_or_inconsistent_mixing_record(synth, tmp_path, arm, mutate, fragment):
    bad = _problems(synth, tmp_path, arm, mutate)
    assert bad and any(fragment in b for b in bad), bad


@pytest.mark.parametrize("mixed, ok", [(60, True), (0, False), (119, False), (30, False)])
def test_the_fraction_of_mixed_batches_must_match_the_probability(tmp_path, mixed, ok):
    """Ten epochs of 119 batches with CutMix probability 0.5: 60 mixed batches per epoch is fine, 0, 119 or 30 is not."""
    (tmp_path / "mixing.json").write_text(json.dumps({"method": "cutmix", "alpha": 1.0, "prob": 0.5}))
    (tmp_path / "metrics.json").write_text(json.dumps({"mixing": "cutmix"}))
    epochs = list(range(1, 11))
    pd.DataFrame({"epoch": epochs}).to_csv(tmp_path / "history.csv", index=False)
    pd.DataFrame({"epoch": epochs, "batches": 119, "mixed_batches": mixed, "mean_lambda": 0.6, "mean_minor_share": 0.3}).to_csv(
        tmp_path / "train_mixing.csv", index=False)
    cfg = {"mixing": {"method": "cutmix", "alpha": 1.0, "prob": 0.5}, "train": {"batch_size": 32}}
    assert (p4.mixing_problems(tmp_path, "A2", cfg) == []) == ok


def test_conditions_against_the_baseline_of_the_same_seed(synth, tmp_path):
    from plant_seedlings.phase3 import collect
    dirs = {"B0": [ext.run_dir(synth["base"], MODEL, "B0", 0)], "A1": [ext.run_dir(synth["real"], MODEL, "A1", 0)],
            "A2": [ext.run_dir(synth["real"], MODEL, "A2", 0)]}
    rows = collect(dirs, synth["subset"], synth["splits"] / "train.csv")
    checks = p4.conditions(rows, synth["splits"] / "train.csv")
    assert checks and all(c["status"] == "PASS" for c in checks), [c for c in checks if c["status"] != "PASS"]
    # a run trained with another setting is detected
    copy = tmp_path / "A1"
    shutil.copytree(dirs["A1"][0], copy)
    cfg = yaml.safe_load((copy / "config.yaml").read_text()); cfg["train"]["label_smoothing"] = 0.1
    (copy / "config.yaml").write_text(yaml.safe_dump(cfg))
    rows2 = collect({"B0": dirs["B0"], "A1": [copy]}, synth["subset"], synth["splits"] / "train.csv")
    assert any(c["status"] == "FAIL" for c in p4.conditions(rows2, synth["splits"] / "train.csv"))


# --------------------------------------------------------------------------- resumable execution (fake training command)
FAKE = textwrap.dedent("""
    import json, shutil, sys, time, pathlib, yaml
    mode, template, target, seed = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
    if mode == "fail":
        target.mkdir(parents=True); print("boom"); sys.exit(7)
    shutil.copytree(template, target, ignore=shutil.ignore_patterns("run_complete.json", "train.log", "strict_metrics.json"))
    m = json.loads((target / "metrics.json").read_text()); m["seed"] = seed
    (target / "metrics.json").write_text(json.dumps(m))
    cfg = yaml.safe_load((target / "config.yaml").read_text()); cfg["seed"] = seed
    (target / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
""")


@pytest.fixture
def fake(synth, tmp_path):
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE)
    calls = []

    def command(modes):
        def build(arm, seed, target):
            calls.append((arm, seed))
            mode = modes.get((arm, seed), "ok")
            if mode == "forbidden":
                raise AssertionError(f"{arm} seed {seed} must not be trained again")
            return [sys.executable, str(script), mode, str(ext.run_dir(synth["real"], MODEL, arm, 0)), str(target), str(seed)]
        return build

    def run(out, modes=None, seeds=(1, 2), **kw):
        return p4.execute(REPO_ROOT, MODEL, out, seeds=list(seeds), command=command(modes or {}), **{**synth["common"], **kw})

    run.calls = calls
    return run


def test_a_failed_run_does_not_affect_the_others_and_resume_repeats_only_it(fake, tmp_path):
    first = tmp_path / "v1"
    state = fake(first, {("A2", 1): "fail"})
    assert state["summary"] == {"completed": 3, "failed": 1} and not state["complete"]
    forbidden = {k: "forbidden" for k in p4.jobs(MODEL, [1, 2]) if k != ("A2", 1)}
    fake.calls.clear()
    again = fake(tmp_path / "v2", forbidden, resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert again["complete"] and again["summary"] == {"resumed": 3, "completed": 1} and fake.calls == [("A2", 1)]


def test_wrong_method_in_a_finished_run_is_not_accepted_for_resume(fake, tmp_path):
    first = tmp_path / "v1"
    fake(first, seeds=(1,))
    d = ext.run_dir(first, MODEL, "A1", 1)
    (d / "mixing.json").write_text(json.dumps({"method": "cutmix", "alpha": 1.0, "prob": 0.5}))
    info = json.loads((d / ext.MARKER).read_text())
    ext.write_marker(d, {k: v for k, v in info.items() if k != "files"})  # consistent marker, wrong content
    fake.calls.clear()
    state = fake(tmp_path / "v2", seeds=(1,), resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert state["jobs"]["A1 seed 1"]["state"] == "completed" and fake.calls == [("A1", 1)] and state["jobs"]["A2 seed 1"]["state"] == "resumed"


# --------------------------------------------------------------------------- analysis
def _rows(model, gains, base_f1=0.97, acc_gain=0.0, strict_gain=None, extra_arm=None, bg=None):
    """Fake `collect` rows: baseline plus two methods; gains[arm] = list of ten paired macro-F1 differences."""
    base, arms = p4.baseline_of(model), p4.arms_of(model)
    out = []
    for s in range(10):
        out.append({"arm": base, "seed": s, "run_dir": "x", **{m: 0.5 for m in SCALAR_METRICS}, "val_macro_f1": base_f1, "val_accuracy": 0.98,
                    "strict_macro_f1": 0.97, "black_grass_f1": 0.9})
        for a in arms:
            row = {m: 0.5 for m in SCALAR_METRICS}
            row.update({"arm": a, "seed": s, "run_dir": "x", "val_macro_f1": base_f1 + gains[a][s], "val_accuracy": 0.98 + (acc_gain if a == arms[0] else 0.0),
                        "strict_macro_f1": 0.97 + (gains[a][s] if strict_gain is None else strict_gain.get(a, 0.0)),
                        "black_grass_f1": (bg or {}).get(a, 0.9)})
            out.append(row)
    return out


def _analyse(monkeypatch, rows, missing_seed=None, require_complete=True):
    monkeypatch.setattr(p4, "collect", lambda arms, subset, train: [r for r in rows if r["arm"] in arms and not (missing_seed is not None and r["seed"] == missing_seed and r["arm"] != p4.baseline_of(MODEL))])
    runs = {MODEL: {a: {s: "x" for s in range(10) if s != missing_seed} for a in [p4.baseline_of(MODEL), *p4.arms_of(MODEL)]}}
    return p4.analyse(runs, "s.csv", "t.csv", CRIT, require_complete=require_complete)


def test_decision_rule_qualifies_a_consistent_gain(monkeypatch):
    res = _analyse(monkeypatch, _rows(MODEL, {"A1": [0.004] * 10, "A2": [0.0] * 10}))
    d = res["decisions"][0]
    assert d["selected"] == "A1" and d["verdicts"]["A1"]["qualifies"] and not d["verdicts"]["A1"]["fragile"] and not d["verdicts"]["A2"]["qualifies"]
    iv = res["intervals"].query("arm == 'A1' and metric == 'val_macro_f1'").iloc[0]
    assert iv["mean"] == pytest.approx(0.004) and iv["seeds_up"] == 10 and iv["n"] == 10


def test_a_gain_that_depends_on_one_seed_is_flagged_fragile(monkeypatch):
    gains = [0.03] + [0.0001] * 6 + [-0.0001] * 3  # mean 0.0031, 7 positive seeds, but 0.0003 without the big one
    d = _analyse(monkeypatch, _rows(MODEL, {"A1": gains, "A2": [0.0] * 10}))["decisions"][0]
    assert d["verdicts"]["A1"]["qualifies"] and d["verdicts"]["A1"]["fragile"] and d["selected"] == "A1"


@pytest.mark.parametrize("gains", [[0.01] * 6 + [-0.001] * 4,        # mean fine, only 6 positive seeds
                                   [0.002] * 10,                      # all positive, mean below 0.25 points
                                   [0.0025 - 1e-6] * 10])
def test_thresholds_of_the_gain_and_the_number_of_positive_seeds(monkeypatch, gains):
    assert not _analyse(monkeypatch, _rows(MODEL, {"A1": gains, "A2": [0.0] * 10}))["decisions"][0]["verdicts"]["A1"]["qualifies"]


def test_exactly_the_thresholds_qualify(monkeypatch):
    res = _analyse(monkeypatch, _rows(MODEL, {"A1": [0.0025] * 7 + [0.0025] * 3, "A2": [0.0] * 10}))
    assert res["decisions"][0]["verdicts"]["A1"]["qualifies"]


def test_accuracy_and_strict_guards(monkeypatch):
    g = {"A1": [0.004] * 10, "A2": [0.0] * 10}
    assert not _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.006))["decisions"][0]["verdicts"]["A1"]["qualifies"]
    assert _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.005))["decisions"][0]["verdicts"]["A1"]["qualifies"]
    assert not _analyse(monkeypatch, _rows(MODEL, g, strict_gain={"A1": -0.001}))["decisions"][0]["verdicts"]["A1"]["qualifies"]


def test_tie_between_two_qualifying_methods(monkeypatch):
    g = {"A1": [0.0040] * 10, "A2": [0.0050] * 10}  # means within 0.25 points: Black-grass F1 decides
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"A1": 0.9, "A2": 0.95}))["decisions"][0]["selected"] == "A2"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"A1": 0.95, "A2": 0.9}))["decisions"][0]["selected"] == "A1"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"A1": 0.9, "A2": 0.9}))["decisions"][0]["selected"] == "A1"  # then the preference order
    far = {"A1": [0.0040] * 10, "A2": [0.0080] * 10}  # more than 0.25 points apart: the higher mean wins whatever the Black-grass F1
    assert _analyse(monkeypatch, _rows(MODEL, far, bg={"A1": 0.99, "A2": 0.5}))["decisions"][0]["selected"] == "A2"


def test_no_decision_on_missing_seeds(monkeypatch):
    with pytest.raises(ValueError, match="missing"):
        _analyse(monkeypatch, _rows(MODEL, {"A1": [0.004] * 10, "A2": [0.0] * 10}), missing_seed=9)
    res = _analyse(monkeypatch, _rows(MODEL, {"A1": [0.004] * 10, "A2": [0.0] * 10}), missing_seed=9, require_complete=False)
    assert not res["decisions"][0]["decided"] and len(res["missing"]) == 3


def test_sensitivity_median_and_leave_one_out(monkeypatch):
    gains = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.05]
    res = _analyse(monkeypatch, _rows(MODEL, {"A1": gains, "A2": [0.0] * 10}))
    s = res["sensitivity"].query("arm == 'A1' and metric == 'val_macro_f1'").iloc[0]
    d = np.array(gains)
    assert s["median"] == pytest.approx(np.median(d)) and s["leave_one_out_max"] == pytest.approx(np.delete(d, 0).mean())
    assert s["leave_one_out_min"] == pytest.approx(np.delete(d, 9).mean())


@pytest.mark.skipif(not (REPO_ROOT / "results/kaggle_backup_phase3_extension/MANIFEST_PHASE3_EXT.csv").is_file(), reason="backups not present")
def test_analysis_reproduces_the_verified_phase3_ten_seed_numbers():
    """Maps A1..A4 onto the verified Phase-3 runs B1..B4: the paired numbers must equal the extension analysis."""
    from plant_seedlings import ext_stats
    backup = REPO_ROOT / "results/kaggle_backup"
    ext_dirs = [REPO_ROOT / "results/kaggle_backup_phase3_extension" / n / "kaggle_output" for n in ("efficientnet_b0_v2", "convnext_tiny_v1")]
    runs, mapping = {}, {"A1": "B1", "A2": "B2", "A3": "B3", "A4": "B4"}
    for model in ("efficientnet_b0", "convnext_tiny"):
        old, new = ext_stats.original_dirs(backup, model), ext_stats.extension_dirs(ext_dirs, model)
        full = {a: {**old[a], **new[a]} for a in old}
        runs[model] = {p4.baseline_of(model): full[p4.baseline_of(model)], **{a: full[mapping[a]] for a in p4.arms_of(model)}}
    res = p4.analyse(runs, REPO_ROOT / "configs/val_strict_subset.csv", REPO_ROOT / "splits/v2_grouped/train.csv", CRIT)
    got = res["intervals"].query("model == 'convnext_tiny' and arm == 'A3' and metric == 'val_macro_f1'").iloc[0]
    assert got["mean"] * 100 == pytest.approx(-0.257, abs=1e-3) and got["seeds_up"] == 1
    assert [d["selected"] for d in res["decisions"]] == [None, None]


# --------------------------------------------------------------------------- pre-flight script (synthetic data)
@pytest.mark.slow
@pytest.mark.parametrize("model", ["efficientnet_b0", "convnext_tiny"])
def test_preflight_script_on_synthetic_data(model, train_dir, tmp_path):
    import subprocess

    from plant_seedlings.config import apply_overrides, load_config, save_config
    from plant_seedlings.phase3 import ARCHITECTURES
    spec = ARCHITECTURES[model]
    split_dir = tmp_path / "splits"
    ensure_split(index_image_folder(train_dir), split_dir, seed=42, val_size=0.2, train_dir=train_dir)
    sets = [f"data.train_dir={train_dir}", f"data.split_dir={split_dir}", "data.expected_split_fingerprint=null",
            "data.image_size=32", "data.num_workers=0", "model.pretrained=false"]
    for seed in (0, 1, 2):
        ref = apply_overrides(load_config(REPO_ROOT / spec["configs"][spec["baseline"]]), [f"seed={seed}", f"train.lr={spec['lr']}", *sets])
        if seed == 2:
            ref["train"]["weight_decay"] = 0.5  # one baseline config that differs -> must be reported
        save_config(ref, tmp_path / "base" / model / f"lr{spec['lr']:g}_seed{seed}" / "config.yaml")
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "phase4_preflight.py"), "--out", str(tmp_path / "pre.json"), "--model", model,
                          "--device", "cpu", "--baseline-runs", str(tmp_path / "base"), *[x for s in sets for x in ("--set", s)]],
                         capture_output=True, text=True, cwd=tmp_path)
    report = json.loads((tmp_path / "pre.json").read_text())
    failed = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    assert sorted(f.split(":")[0] for f in failed) == [f"{arm} seed 2" for arm in p4.arms_of(model)], res.stdout + res.stderr
    names = " ".join(c["check"] for c in report["checks"])
    for arm in p4.arms_of(model):
        assert f"{arm}: mixed batch = independent re-implementation" in names or f"{arm}: first batch is not mixed" in names
        assert f"{arm}: unmixed batch" in names or f"{arm}: mixed batch: training loss" in names
