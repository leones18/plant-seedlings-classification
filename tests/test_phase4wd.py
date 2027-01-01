"""Phase 4d (weight decay): plan, gates, run records, resumable execution, analysis (CPU, synthetic data)."""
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
from plant_seedlings import phase4wd as p4wd
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.phase3 import SCALAR_METRICS
from plant_seedlings.utils.env import environment_info

from conftest import REPO_ROOT

MODEL = "efficientnet_b0"
ENV = environment_info()
CRIT = p4wd.load_criteria(REPO_ROOT)


# --------------------------------------------------------------------------- plan and configuration
def test_matrix_is_40_new_runs_over_ten_seeds_against_two_reference_arms():
    plan = [(m, a, s) for m in ("efficientnet_b0", "convnext_tiny") for a, s in p4wd.jobs(m)]
    assert len(plan) == 40 and len(set(plan)) == 40
    assert {s for _, _, s in plan} == set(range(10)) and {a for _, a, _ in plan} == {"W1", "W2", "W3", "W4"}
    assert p4wd.jobs(MODEL)[:4] == [("W1", 0), ("W2", 0), ("W1", 1), ("W2", 1)]
    assert p4wd.REFERENCE == {"efficientnet_b0": "A2", "convnext_tiny": "C0"}
    assert p4wd.WEIGHT_DECAY == {"W1": 0.05, "W2": 0.5, "W3": 0.5, "W4": 5.0}
    assert p4wd.REFERENCE_WEIGHT_DECAY == {"efficientnet_b0": 1e-4, "convnext_tiny": 1e-4}
    for bad in ([10], [-1], [3, 3]):
        with pytest.raises(ValueError):
            p4wd.jobs(MODEL, bad)


def test_command_has_exactly_the_overrides_of_the_earlier_notebooks():
    cmd = p4wd.train_command("convnext_tiny", "W4", 7, "/out/run")
    assert cmd[1:] == ["scripts/train.py", "--config", "configs/phase4_wd/w4_convnext_tiny_wd500.yaml", "--set", "seed=7",
                       "--set", "train.lr=0.0001", "--set", "data.num_workers=4", "--set", "device=cuda", "--run-dir", "/out/run"]


def test_the_weight_decay_and_everything_else_of_the_configuration_files_are_the_fixed_ones():
    for arm, (model, _) in p4wd.ARMS.items():
        cfg = p4wd.resolved_config(REPO_ROOT, model, arm, 3, "cuda")
        assert cfg["train"]["weight_decay"] == p4wd.WEIGHT_DECAY[arm] and cfg["output"]["save_val_logits"] is True
        assert not any("drop_path" in k for k in cfg["model"]) and cfg["train"].get("label_smoothing", 0.0) == 0.0
        assert cfg.get("mixing") == p4wd.REFERENCE_MIXING[model] and not cfg.get("balancing")
        assert cfg["model"]["dropout"] == 0.0 and cfg["train"]["epochs"] == 30 and cfg["train"]["batch_size"] == 32
        assert cfg["train"]["optimizer"] == "adamw" and cfg["train"]["scheduler"] == "cosine" and cfg["train"]["lr"] == (1e-3 if model == MODEL else 1e-4)


@pytest.mark.parametrize("model", ["efficientnet_b0", "convnext_tiny"])
def test_config_gate_passes_for_the_real_configurations(model):
    checks = p4wd.config_gate(REPO_ROOT, model)
    assert len(checks) == 2 and all(c["status"] == "PASS" for c in checks), checks


@pytest.mark.parametrize("edit", [("train", "epochs", 31), ("train", "weight_decay", 0.01), ("train", "label_smoothing", 0.1),
                                  ("model", "dropout", 0.2), ("train", "optimizer", "sgd"), ("train", "scheduler", "none"), ("model", "drop_path_rate", 0.1), ("data", "image_size", 192),
                                  ("mixing", "prob", 1.0), ("output", "save_val_logits", False)])
def test_config_gate_detects_any_other_difference(tmp_path, edit):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4_wd/w1_efficientnet_b0_cutmix_wd005.yaml"
    cfg = yaml.safe_load(f.read_text())
    section, key, value = edit
    cfg.setdefault(section, {})[key] = value
    f.write_text(yaml.safe_dump(cfg))
    assert [c["status"] for c in p4wd.config_gate(tmp_path, MODEL)] == ["FAIL", "PASS"]


@pytest.mark.parametrize("value", ["0.05", "0.5", "-5.0", "0", ".nan", "true", "'5.0'", "null"])
def test_config_gate_refuses_another_or_an_invalid_weight_decay(tmp_path, value):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4_wd/w4_convnext_tiny_wd500.yaml"
    text = f.read_text()
    assert text.count("  weight_decay: 5.0\n") == 1
    f.write_text(text.replace("  weight_decay: 5.0\n", f"  weight_decay: {value}\n"))
    assert [c["status"] for c in p4wd.config_gate(tmp_path, "convnext_tiny")] == ["PASS", "FAIL"]


def test_config_gate_checks_the_type_of_the_value(tmp_path):
    """True == 1.0 and 1 == 1.0 in Python: with a planned value of 1.0 a boolean or an integer would pass the plain comparison."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4_wd/w4_convnext_tiny_wd500.yaml"
    f.write_text(f.read_text().replace("  weight_decay: 5.0\n", "  weight_decay: 5\n"))
    assert [c["status"] for c in p4wd.config_gate(tmp_path, "convnext_tiny")] == ["PASS", "FAIL"]


def test_criteria_gate_detects_a_changed_file(tmp_path):
    assert p4wd.criteria_gate(REPO_ROOT)["status"] == "PASS"
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / p4wd.CRITERIA
    f.write_text(f.read_text().replace("min_mean_gain: 0.0025", "min_mean_gain: 0.002"))
    assert p4wd.criteria_gate(tmp_path)["status"] == "FAIL"


def test_the_criteria_equal_the_ten_seed_rule_of_phases_4b_and_4c_except_the_arms():
    old, prev = (yaml.safe_load((REPO_ROOT / f"configs/{d}/selection_criteria.yaml").read_text()) for d in ("phase4_ls", "phase4_do"))
    for k in ("seeds", "primary_metric", "min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain", "tie_metric", "calibration"):
        assert CRIT[k] == old[k] == prev[k], k
    assert CRIT["baseline"] == "A2" and CRIT["preference"] == ["W1", "W2"]


# --------------------------------------------------------------------------- real runs (W1, W2 on CPU)
@pytest.fixture(scope="module")
def synth(tmp_path_factory, train_dir):
    root = tmp_path_factory.mktemp("p4wd")
    splits = root / "splits"
    _, _, man = ensure_split(index_image_folder(train_dir), splits, seed=42, val_size=0.2, train_dir=train_dir)
    subset = root / "strict.csv"
    pd.read_csv(splits / "val.csv").assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
    extra = [f"data.train_dir={train_dir}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
             "data.require_existing_split=true", "data.image_size=32", "model.pretrained=false", "train.epochs=2", "data.num_workers=0"]
    common = dict(reference_env=ENV, device="cpu", extra=extra, fingerprint=man["fingerprint_sha256"], n_train=man["n_train"],
                  n_val=man["n_val"], subset=subset)
    first = p4wd.execute(REPO_ROOT, MODEL, root / "wd", seeds=[0], **common)
    return {"root": root, "common": common, "first": first, "wd": root / "wd", "man": man, "extra": extra}


def _cfg(synth, arm, seed=0, model=MODEL):
    return p4wd.resolved_config(REPO_ROOT, model, arm, seed, "cpu", synth["extra"])


def _problems(synth, tmp_path, arm, mutate, check_arm=None):
    d = tmp_path / "copy"
    shutil.copytree(ext.run_dir(synth["wd"], MODEL, arm, 0), d)
    mutate(d)
    return p4wd.run_problems(d, MODEL, check_arm or arm, 0, _cfg(synth, arm), ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"])


def test_real_runs_are_recorded_with_their_weight_decay_mixing_records_and_logits(synth):
    assert synth["first"]["complete"] and synth["first"]["summary"] == {"completed": 2}
    for arm in ("W1", "W2"):
        d = ext.run_dir(synth["wd"], MODEL, arm, 0)
        for f in ("best.pt", "metrics.json", "val_predictions.csv", "config.yaml", "history.csv", ext.MARKER, "strict_metrics.json", "mixing.json",
                  "train_mixing.csv", "val_logits.npy"):
            assert (d / f).is_file(), (arm, f)
        assert not (d / "balancing.json").exists() and not ext.verify_marker(d, MODEL, arm, 0)
        assert yaml.safe_load((d / "config.yaml").read_text())["train"]["weight_decay"] == p4wd.WEIGHT_DECAY[arm]
        m = json.loads((d / "metrics.json").read_text())
        assert "label_smoothing" not in m or m["label_smoothing"] == 0.0
        assert p4wd.run_problems(d, MODEL, arm, 0, _cfg(synth, arm), ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"]) == []


def test_the_two_values_give_different_runs_from_the_same_seed(synth):
    a, b = (np.load(ext.run_dir(synth["wd"], MODEL, arm, 0) / "val_logits.npy") for arm in ("W1", "W2"))
    assert not np.array_equal(a, b)


def _weight_norm(run):
    import torch
    sd = torch.load(run / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    return float(sum((v.double() ** 2).sum() for k, v in sd.items() if v.ndim > 1) ** 0.5)


def test_the_configured_decay_reaches_the_weights_of_a_real_run(synth, tmp_path):
    """Same seed, 2 epochs, decay raised to 50 (5 % per step at lr 1e-3): the trained weights must be clearly smaller, i.e. the value of the
    configuration is really used by the training script."""
    import subprocess
    cmd = p4wd.train_command(MODEL, "W1", 0, tmp_path / "strong", "cpu", [*synth["extra"], "train.weight_decay=50.0"])
    subprocess.run(cmd, cwd=REPO_ROOT, check=True, capture_output=True)
    assert _weight_norm(tmp_path / "strong") < 0.9 * _weight_norm(ext.run_dir(synth["wd"], MODEL, "W1", 0))


def _edit_json(name, **kw):
    def go(d):
        f = d / name
        f.write_text(json.dumps({**json.loads(f.read_text()), **kw}))
    return go


def _logits(fn):
    def go(d):
        np.save(d / "val_logits.npy", fn(np.load(d / "val_logits.npy")))
    return go


def _edit_config(section, **kw):
    def go(d):
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        cfg.setdefault(section, {}).update(kw)
        (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return go


def _edit_history(fn):
    def go(d):
        fn(pd.read_csv(d / "history.csv")).to_csv(d / "history.csv", index=False)
    return go


@pytest.mark.parametrize("mutate, fragment", [
    (lambda d: (d / "val_logits.npy").unlink(), "unreadable"),
    (_logits(lambda z: z.astype(np.float64)), "dtype"),
    (_logits(lambda z: z[:-1]), "shape"),
    (_logits(lambda z: np.where(np.eye(len(z), z.shape[1], dtype=bool), np.nan, z).astype(np.float32)), "non-finite"),
    (_logits(lambda z: -z), "reproduce the saved predictions"),
    (_logits(lambda z: (z * 1.5).astype(np.float32)), "NLL"),
    (_edit_json("metrics.json", label_smoothing=0.1), "label smoothing is not"),
    (_edit_json("mixing.json", label_smoothing=0.1), "label smoothing"),
    (_edit_json("mixing.json", alpha=0.4), "differ"),
    (_edit_json("metrics.json", mixing="mixup"), "does not name"),
    (lambda d: (d / "mixing.json").unlink(), "unreadable"),
    (lambda d: (d / "balancing.json").write_text("{}"), "balancing"),
    (_edit_history(lambda h: h.assign(lr=h.lr[0])), "cosine schedule"),
    (_edit_history(lambda h: h.assign(lr=h.lr * 1.001)), "cosine schedule"),
])
def test_run_checks_detect_a_damaged_or_inconsistent_record(synth, tmp_path, mutate, fragment):
    bad = _problems(synth, tmp_path, "W1", mutate)
    assert bad and any(fragment in b for b in bad), bad


@pytest.mark.parametrize("section, kw", [("train", {"weight_decay": 0.5}), ("train", {"weight_decay": 1e-4}), ("train", {"scheduler": "none"}),
                                         ("train", {"optimizer": "sgd"}), ("model", {"dropout": 0.2}), ("model", {"drop_path_rate": 0.1}),
                                         ("train", {"label_smoothing": 0.1}), ("output", {"save_val_logits": False})])
def test_a_run_with_another_decay_optimiser_schedule_dropout_smoothing_or_logits_flag_is_not_accepted(synth, tmp_path, section, kw):
    assert _problems(synth, tmp_path, "W1", _edit_config(section, **kw))


def test_a_d1_run_is_not_accepted_as_d2(synth, tmp_path):
    d = ext.run_dir(synth["wd"], MODEL, "W1", 0)
    bad = p4wd.decay_problems(d, MODEL, "W2", _cfg(synth, "W2"), synth["man"]["n_val"], synth["man"]["n_train"])
    assert any("weight decay is not 0.5" in b for b in bad)


def test_a_mixing_free_architecture_may_not_carry_a_mixing_record(synth):
    d = ext.run_dir(synth["wd"], MODEL, "W1", 0)
    bad = p4wd.decay_problems(d, "convnext_tiny", "W3", _cfg(synth, "W3", model="convnext_tiny"), synth["man"]["n_val"], synth["man"]["n_train"])
    assert any("mixing record or section present" in b for b in bad)


# --------------------------------------------------------------------------- resumable execution (fake training command)
FAKE = textwrap.dedent("""
    import json, shutil, sys, pathlib, yaml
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
            return [sys.executable, str(script), mode, str(ext.run_dir(synth["wd"], MODEL, arm, 0)), str(target), str(seed)]
        return build

    def run(out, modes=None, seeds=(1, 2), **kw):
        return p4wd.execute(REPO_ROOT, MODEL, out, seeds=list(seeds), command=command(modes or {}), **{**synth["common"], **kw})

    run.calls = calls
    return run


def test_a_failed_run_does_not_affect_the_others_and_resume_repeats_only_it(fake, tmp_path):
    first = tmp_path / "v1"
    state = fake(first, {("W2", 1): "fail"})
    assert state["summary"] == {"completed": 3, "failed": 1} and not state["complete"]
    forbidden = {k: "forbidden" for k in p4wd.jobs(MODEL, [1, 2]) if k != ("W2", 1)}
    fake.calls.clear()
    again = fake(tmp_path / "v2", forbidden, resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert again["complete"] and again["summary"] == {"resumed": 3, "completed": 1} and fake.calls == [("W2", 1)]


def test_a_finished_run_with_the_wrong_weight_decay_is_not_accepted_for_resume(fake, tmp_path):
    first = tmp_path / "v1"
    fake(first, seeds=(1,))
    d = ext.run_dir(first, MODEL, "W1", 1)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    cfg["train"]["weight_decay"] = 0.5
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    info = json.loads((d / ext.MARKER).read_text())
    ext.write_marker(d, {k: v for k, v in info.items() if k != "files"})  # consistent marker, wrong content
    fake.calls.clear()
    state = fake(tmp_path / "v2", seeds=(1,), resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert state["jobs"]["W1 seed 1"]["state"] == "completed" and fake.calls == [("W1", 1)] and state["jobs"]["W2 seed 1"]["state"] == "resumed"


def test_runs_of_earlier_phases_attached_as_inputs_are_never_resumed_as_weight_decay_runs(synth, fake, tmp_path):
    top = tmp_path / "attached" / "outputs_p4do"
    for arm in ("D1", "D2", "L1", "A2"):  # other arm names of the same model and seed
        dst = ext.run_dir(top, MODEL, arm, 1)
        shutil.copytree(ext.run_dir(synth["wd"], MODEL, "W1", 0), dst, ignore=shutil.ignore_patterns(ext.MARKER))
        ext.write_marker(dst, {"model": MODEL, "arm": arm, "seed": 1, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    fake.calls.clear()
    state = fake(tmp_path / "v", seeds=(1,), resume_roots=[m.parent for m in top.rglob(ext.MARKER)])
    assert state["summary"] == {"completed": 2} and fake.calls == [("W1", 1), ("W2", 1)]


# --------------------------------------------------------------------------- analysis
def _rows(model, gains, base_f1=0.97, acc_gain=0.0, strict_gain=None, bg=None):
    ref_arm, arms = p4wd.reference_of(model), p4wd.arms_of(model)
    out = []
    for s in range(10):
        out.append({"arm": ref_arm, "seed": s, "run_dir": "x", **{m: 0.5 for m in SCALAR_METRICS}, "val_macro_f1": base_f1, "val_accuracy": 0.98,
                    "strict_macro_f1": 0.97, "black_grass_f1": 0.9})
        for a in arms:
            row = {m: 0.5 for m in SCALAR_METRICS}
            row.update({"arm": a, "seed": s, "run_dir": "x", "val_macro_f1": base_f1 + gains[a][s], "val_accuracy": 0.98 + (acc_gain if a == arms[0] else 0.0),
                        "strict_macro_f1": 0.97 + (gains[a][s] if strict_gain is None else strict_gain.get(a, 0.0)), "black_grass_f1": (bg or {}).get(a, 0.9)})
            out.append(row)
    return out


def _analyse(monkeypatch, rows, model=MODEL, missing_seed=None, require_complete=True):
    ref_arm = p4wd.reference_of(model)
    monkeypatch.setattr(p4wd, "collect", lambda arms, subset, train: [r for r in rows if r["arm"] in arms and not (missing_seed is not None and r["seed"] == missing_seed and r["arm"] != ref_arm)])
    runs = {model: {a: {s: "x" for s in range(10) if s != missing_seed} for a in [ref_arm, *p4wd.arms_of(model)]}}
    return p4wd.analyse(runs, "s.csv", "t.csv", CRIT, require_complete=require_complete)


def test_decision_against_the_reference_arm(monkeypatch):
    res = _analyse(monkeypatch, _rows(MODEL, {"W1": [0.004] * 10, "W2": [0.0] * 10}))
    d = res["decisions"][0]
    assert d["selected"] == "W1" and d["verdicts"]["W1"]["qualifies"] and not d["verdicts"]["W2"]["qualifies"]
    iv = res["intervals"].query("arm == 'W1' and metric == 'val_macro_f1'").iloc[0]
    assert iv["baseline"] == "A2" and iv["mean"] == pytest.approx(0.004) and iv["seeds_up"] == 10
    assert set(res["per_run"].arm) == {"A2", "W1", "W2"}


def test_convnext_is_compared_with_c0(monkeypatch):
    res = _analyse(monkeypatch, _rows("convnext_tiny", {"W3": [0.0] * 10, "W4": [0.006] * 10}), model="convnext_tiny")
    assert res["decisions"][0]["selected"] == "W4" and set(res["paired_differences"].baseline) == {"C0"}


def test_no_candidate_keeps_the_reference(monkeypatch):
    assert _analyse(monkeypatch, _rows(MODEL, {"W1": [0.001] * 10, "W2": [-0.001] * 10}))["decisions"][0]["selected"] in (None, "A2")


def test_fragile_and_thresholds(monkeypatch):
    gains = [0.03] + [0.0001] * 6 + [-0.0001] * 3
    d = _analyse(monkeypatch, _rows(MODEL, {"W1": gains, "W2": [0.0] * 10}))["decisions"][0]
    assert d["verdicts"]["W1"]["qualifies"] and d["verdicts"]["W1"]["fragile"]
    for g in ([0.01] * 6 + [-0.001] * 4, [0.0025 - 1e-6] * 10):
        assert not _analyse(monkeypatch, _rows(MODEL, {"W1": g, "W2": [0.0] * 10}))["decisions"][0]["verdicts"]["W1"]["qualifies"]
    assert _analyse(monkeypatch, _rows(MODEL, {"W1": [0.0025] * 10, "W2": [0.0] * 10}))["decisions"][0]["verdicts"]["W1"]["qualifies"]


def test_accuracy_and_strict_guards(monkeypatch):
    g = {"W1": [0.004] * 10, "W2": [0.0] * 10}
    assert not _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.006))["decisions"][0]["verdicts"]["W1"]["qualifies"]
    assert _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.005))["decisions"][0]["verdicts"]["W1"]["qualifies"]
    assert not _analyse(monkeypatch, _rows(MODEL, g, strict_gain={"W1": -0.001}))["decisions"][0]["verdicts"]["W1"]["qualifies"]


def test_tie_between_two_qualifying_values_prefers_the_smaller_one_last(monkeypatch):
    g = {"W1": [0.0040] * 10, "W2": [0.0050] * 10}
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"W1": 0.9, "W2": 0.95}))["decisions"][0]["selected"] == "W2"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"W1": 0.95, "W2": 0.9}))["decisions"][0]["selected"] == "W1"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"W1": 0.9, "W2": 0.9}))["decisions"][0]["selected"] == "W1"
    far = {"W1": [0.0040] * 10, "W2": [0.0080] * 10}
    assert _analyse(monkeypatch, _rows(MODEL, far, bg={"W1": 0.99, "W2": 0.5}))["decisions"][0]["selected"] == "W2"


def test_no_decision_on_missing_seeds(monkeypatch):
    with pytest.raises(ValueError, match="missing"):
        _analyse(monkeypatch, _rows(MODEL, {"W1": [0.004] * 10, "W2": [0.0] * 10}), missing_seed=9)
    res = _analyse(monkeypatch, _rows(MODEL, {"W1": [0.004] * 10, "W2": [0.0] * 10}), missing_seed=9, require_complete=False)
    assert not res["decisions"][0]["decided"] and len(res["missing"]) == 3


@pytest.mark.parametrize("section, kw, fragment", [("model", {"drop_path_rate": 0.1}, "drop-path"), ("model", {"dropout": 0.2}, "dropout"),
                                                   ("train", {"optimizer": "sgd"}, "not adamw"), ("train", {"scheduler": "none"}, "not cosine"), ("train", {"label_smoothing": 0.1}, "label smoothing is not 0"),
                                                   ("output", {"save_val_logits": False}, "does not request the validation logits"),
                                                   ("train", {"weight_decay": 0.5}, "weight decay is not 0.05")])
def test_the_decay_checks_themselves_detect_each_wrong_setting(synth, tmp_path, section, kw, fragment):
    d = tmp_path / "copy"
    shutil.copytree(ext.run_dir(synth["wd"], MODEL, "W1", 0), d)
    _edit_config(section, **kw)(d)
    bad = p4wd.decay_problems(d, MODEL, "W1", _cfg(synth, "W1"), synth["man"]["n_val"], synth["man"]["n_train"])
    assert any(fragment in b for b in bad), bad
