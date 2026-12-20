"""Phase 4c (classifier dropout): plan, gates, run records, resumable execution, analysis (CPU, synthetic data)."""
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
from plant_seedlings import phase4do as p4do
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.phase3 import SCALAR_METRICS
from plant_seedlings.utils.env import environment_info

from conftest import REPO_ROOT

MODEL = "efficientnet_b0"
ENV = environment_info()
CRIT = p4do.load_criteria(REPO_ROOT)


# --------------------------------------------------------------------------- plan and configuration
def test_matrix_is_40_new_runs_over_ten_seeds_against_two_reference_arms():
    plan = [(m, a, s) for m in ("efficientnet_b0", "convnext_tiny") for a, s in p4do.jobs(m)]
    assert len(plan) == 40 and len(set(plan)) == 40
    assert {s for _, _, s in plan} == set(range(10)) and {a for _, a, _ in plan} == {"D1", "D2", "D3", "D4"}
    assert p4do.jobs(MODEL)[:4] == [("D1", 0), ("D2", 0), ("D1", 1), ("D2", 1)]
    assert p4do.REFERENCE == {"efficientnet_b0": "A2", "convnext_tiny": "C0"}
    assert p4do.DROPOUT == {"D1": 0.2, "D2": 0.4, "D3": 0.2, "D4": 0.4}
    assert p4do.REFERENCE_DROPOUT == {"efficientnet_b0": 0.0, "convnext_tiny": 0.0}
    for bad in ([10], [-1], [3, 3]):
        with pytest.raises(ValueError):
            p4do.jobs(MODEL, bad)


def test_command_has_exactly_the_overrides_of_the_earlier_notebooks():
    cmd = p4do.train_command("convnext_tiny", "D4", 7, "/out/run")
    assert cmd[1:] == ["scripts/train.py", "--config", "configs/phase4_do/d4_convnext_tiny_do040.yaml", "--set", "seed=7",
                       "--set", "train.lr=0.0001", "--set", "data.num_workers=4", "--set", "device=cuda", "--run-dir", "/out/run"]


def test_the_dropout_and_everything_else_of_the_configuration_files_are_the_fixed_ones():
    for arm, (model, _) in p4do.ARMS.items():
        cfg = p4do.resolved_config(REPO_ROOT, model, arm, 3, "cuda")
        assert cfg["model"]["dropout"] == p4do.DROPOUT[arm] and cfg["output"]["save_val_logits"] is True
        assert not any("drop_path" in k for k in cfg["model"]) and cfg["train"].get("label_smoothing", 0.0) == 0.0
        assert cfg.get("mixing") == p4do.REFERENCE_MIXING[model] and not cfg.get("balancing")
        assert cfg["train"]["weight_decay"] == 1e-4 and cfg["train"]["epochs"] == 30


@pytest.mark.parametrize("model", ["efficientnet_b0", "convnext_tiny"])
def test_config_gate_passes_for_the_real_configurations(model):
    checks = p4do.config_gate(REPO_ROOT, model)
    assert len(checks) == 2 and all(c["status"] == "PASS" for c in checks), checks


@pytest.mark.parametrize("edit", [("train", "epochs", 31), ("train", "weight_decay", 0.01), ("train", "label_smoothing", 0.1),
                                  ("model", "dropout", 0.3), ("model", "drop_path_rate", 0.1), ("data", "image_size", 192),
                                  ("mixing", "prob", 1.0), ("output", "save_val_logits", False)])
def test_config_gate_detects_any_other_difference(tmp_path, edit):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4_do/d1_efficientnet_b0_cutmix_do020.yaml"
    cfg = yaml.safe_load(f.read_text())
    section, key, value = edit
    cfg.setdefault(section, {})[key] = value
    f.write_text(yaml.safe_dump(cfg))
    assert [c["status"] for c in p4do.config_gate(tmp_path, MODEL)] == ["FAIL", "PASS"]


def test_config_gate_refuses_an_invalid_probability(tmp_path):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4_do/d4_convnext_tiny_do040.yaml"
    f.write_text(f.read_text().replace("dropout: 0.4", "dropout: 1.0"))
    checks = p4do.config_gate(tmp_path, "convnext_tiny")
    assert [c["status"] for c in checks] == ["PASS", "FAIL"] and "model.dropout must be" in str(checks[1]["detail"])


def test_criteria_gate_detects_a_changed_file(tmp_path):
    assert p4do.criteria_gate(REPO_ROOT)["status"] == "PASS"
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / p4do.CRITERIA
    f.write_text(f.read_text().replace("min_mean_gain: 0.0025", "min_mean_gain: 0.002"))
    assert p4do.criteria_gate(tmp_path)["status"] == "FAIL"


def test_the_criteria_equal_the_ten_seed_rule_of_phase_4b_except_the_arms():
    old = yaml.safe_load((REPO_ROOT / "configs/phase4_ls/selection_criteria.yaml").read_text())
    for k in ("seeds", "primary_metric", "min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain", "tie_metric", "calibration"):
        assert CRIT[k] == old[k], k
    assert CRIT["baseline"] == "A2" and CRIT["preference"] == ["D1", "D2"]


# --------------------------------------------------------------------------- real runs (D1, D2 on CPU)
@pytest.fixture(scope="module")
def synth(tmp_path_factory, train_dir):
    root = tmp_path_factory.mktemp("p4do")
    splits = root / "splits"
    _, _, man = ensure_split(index_image_folder(train_dir), splits, seed=42, val_size=0.2, train_dir=train_dir)
    subset = root / "strict.csv"
    pd.read_csv(splits / "val.csv").assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
    extra = [f"data.train_dir={train_dir}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
             "data.require_existing_split=true", "data.image_size=32", "model.pretrained=false", "train.epochs=2", "data.num_workers=0"]
    common = dict(reference_env=ENV, device="cpu", extra=extra, fingerprint=man["fingerprint_sha256"], n_train=man["n_train"],
                  n_val=man["n_val"], subset=subset)
    first = p4do.execute(REPO_ROOT, MODEL, root / "do", seeds=[0], **common)
    return {"root": root, "common": common, "first": first, "do": root / "do", "man": man, "extra": extra}


def _cfg(synth, arm, seed=0, model=MODEL):
    return p4do.resolved_config(REPO_ROOT, model, arm, seed, "cpu", synth["extra"])


def _problems(synth, tmp_path, arm, mutate, check_arm=None):
    d = tmp_path / "copy"
    shutil.copytree(ext.run_dir(synth["do"], MODEL, arm, 0), d)
    mutate(d)
    return p4do.run_problems(d, MODEL, check_arm or arm, 0, _cfg(synth, arm), ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"])


def test_real_runs_are_recorded_with_their_dropout_mixing_records_and_logits(synth):
    assert synth["first"]["complete"] and synth["first"]["summary"] == {"completed": 2}
    for arm in ("D1", "D2"):
        d = ext.run_dir(synth["do"], MODEL, arm, 0)
        for f in ("best.pt", "metrics.json", "val_predictions.csv", "config.yaml", "history.csv", ext.MARKER, "strict_metrics.json", "mixing.json",
                  "train_mixing.csv", "val_logits.npy"):
            assert (d / f).is_file(), (arm, f)
        assert not (d / "balancing.json").exists() and not ext.verify_marker(d, MODEL, arm, 0)
        assert yaml.safe_load((d / "config.yaml").read_text())["model"]["dropout"] == p4do.DROPOUT[arm]
        m = json.loads((d / "metrics.json").read_text())
        assert "label_smoothing" not in m or m["label_smoothing"] == 0.0
        assert p4do.run_problems(d, MODEL, arm, 0, _cfg(synth, arm), ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"]) == []


def test_the_two_probabilities_give_different_runs_from_the_same_seed(synth):
    a, b = (np.load(ext.run_dir(synth["do"], MODEL, arm, 0) / "val_logits.npy") for arm in ("D1", "D2"))
    assert not np.array_equal(a, b)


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
])
def test_run_checks_detect_a_damaged_or_inconsistent_record(synth, tmp_path, mutate, fragment):
    bad = _problems(synth, tmp_path, "D1", mutate)
    assert bad and any(fragment in b for b in bad), bad


@pytest.mark.parametrize("section, kw", [("model", {"dropout": 0.4}), ("model", {"dropout": 0.0}), ("model", {"drop_path_rate": 0.1}),
                                         ("train", {"label_smoothing": 0.1}), ("output", {"save_val_logits": False})])
def test_a_run_with_another_dropout_drop_path_smoothing_or_logits_flag_is_not_accepted(synth, tmp_path, section, kw):
    assert _problems(synth, tmp_path, "D1", _edit_config(section, **kw))


def test_a_d1_run_is_not_accepted_as_d2(synth, tmp_path):
    d = ext.run_dir(synth["do"], MODEL, "D1", 0)
    bad = p4do.dropout_problems(d, MODEL, "D2", _cfg(synth, "D2"), synth["man"]["n_val"], synth["man"]["n_train"])
    assert any("classifier dropout is not 0.4" in b for b in bad)


def test_a_mixing_free_architecture_may_not_carry_a_mixing_record(synth):
    d = ext.run_dir(synth["do"], MODEL, "D1", 0)
    bad = p4do.dropout_problems(d, "convnext_tiny", "D3", _cfg(synth, "D3", model="convnext_tiny"), synth["man"]["n_val"], synth["man"]["n_train"])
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
            return [sys.executable, str(script), mode, str(ext.run_dir(synth["do"], MODEL, arm, 0)), str(target), str(seed)]
        return build

    def run(out, modes=None, seeds=(1, 2), **kw):
        return p4do.execute(REPO_ROOT, MODEL, out, seeds=list(seeds), command=command(modes or {}), **{**synth["common"], **kw})

    run.calls = calls
    return run


def test_a_failed_run_does_not_affect_the_others_and_resume_repeats_only_it(fake, tmp_path):
    first = tmp_path / "v1"
    state = fake(first, {("D2", 1): "fail"})
    assert state["summary"] == {"completed": 3, "failed": 1} and not state["complete"]
    forbidden = {k: "forbidden" for k in p4do.jobs(MODEL, [1, 2]) if k != ("D2", 1)}
    fake.calls.clear()
    again = fake(tmp_path / "v2", forbidden, resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert again["complete"] and again["summary"] == {"resumed": 3, "completed": 1} and fake.calls == [("D2", 1)]


def test_a_finished_run_with_the_wrong_dropout_is_not_accepted_for_resume(fake, tmp_path):
    first = tmp_path / "v1"
    fake(first, seeds=(1,))
    d = ext.run_dir(first, MODEL, "D1", 1)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    cfg["model"]["dropout"] = 0.4
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    info = json.loads((d / ext.MARKER).read_text())
    ext.write_marker(d, {k: v for k, v in info.items() if k != "files"})  # consistent marker, wrong content
    fake.calls.clear()
    state = fake(tmp_path / "v2", seeds=(1,), resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert state["jobs"]["D1 seed 1"]["state"] == "completed" and fake.calls == [("D1", 1)] and state["jobs"]["D2 seed 1"]["state"] == "resumed"


def test_phase_4b_runs_attached_as_inputs_are_never_resumed_as_dropout_runs(synth, fake, tmp_path):
    top = tmp_path / "attached" / "outputs_p4ls"
    for arm in ("L1", "L2", "A2"):  # other arm names of the same model and seed
        dst = ext.run_dir(top, MODEL, arm, 1)
        shutil.copytree(ext.run_dir(synth["do"], MODEL, "D1", 0), dst, ignore=shutil.ignore_patterns(ext.MARKER))
        ext.write_marker(dst, {"model": MODEL, "arm": arm, "seed": 1, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    fake.calls.clear()
    state = fake(tmp_path / "v", seeds=(1,), resume_roots=[m.parent for m in top.rglob(ext.MARKER)])
    assert state["summary"] == {"completed": 2} and fake.calls == [("D1", 1), ("D2", 1)]


# --------------------------------------------------------------------------- analysis
def _rows(model, gains, base_f1=0.97, acc_gain=0.0, strict_gain=None, bg=None):
    ref_arm, arms = p4do.reference_of(model), p4do.arms_of(model)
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
    ref_arm = p4do.reference_of(model)
    monkeypatch.setattr(p4do, "collect", lambda arms, subset, train: [r for r in rows if r["arm"] in arms and not (missing_seed is not None and r["seed"] == missing_seed and r["arm"] != ref_arm)])
    runs = {model: {a: {s: "x" for s in range(10) if s != missing_seed} for a in [ref_arm, *p4do.arms_of(model)]}}
    return p4do.analyse(runs, "s.csv", "t.csv", CRIT, require_complete=require_complete)


def test_decision_against_the_reference_arm(monkeypatch):
    res = _analyse(monkeypatch, _rows(MODEL, {"D1": [0.004] * 10, "D2": [0.0] * 10}))
    d = res["decisions"][0]
    assert d["selected"] == "D1" and d["verdicts"]["D1"]["qualifies"] and not d["verdicts"]["D2"]["qualifies"]
    iv = res["intervals"].query("arm == 'D1' and metric == 'val_macro_f1'").iloc[0]
    assert iv["baseline"] == "A2" and iv["mean"] == pytest.approx(0.004) and iv["seeds_up"] == 10
    assert set(res["per_run"].arm) == {"A2", "D1", "D2"}


def test_convnext_is_compared_with_c0(monkeypatch):
    res = _analyse(monkeypatch, _rows("convnext_tiny", {"D3": [0.0] * 10, "D4": [0.006] * 10}), model="convnext_tiny")
    assert res["decisions"][0]["selected"] == "D4" and set(res["paired_differences"].baseline) == {"C0"}


def test_no_candidate_keeps_the_reference(monkeypatch):
    assert _analyse(monkeypatch, _rows(MODEL, {"D1": [0.001] * 10, "D2": [-0.001] * 10}))["decisions"][0]["selected"] in (None, "A2")


def test_fragile_and_thresholds(monkeypatch):
    gains = [0.03] + [0.0001] * 6 + [-0.0001] * 3
    d = _analyse(monkeypatch, _rows(MODEL, {"D1": gains, "D2": [0.0] * 10}))["decisions"][0]
    assert d["verdicts"]["D1"]["qualifies"] and d["verdicts"]["D1"]["fragile"]
    for g in ([0.01] * 6 + [-0.001] * 4, [0.0025 - 1e-6] * 10):
        assert not _analyse(monkeypatch, _rows(MODEL, {"D1": g, "D2": [0.0] * 10}))["decisions"][0]["verdicts"]["D1"]["qualifies"]
    assert _analyse(monkeypatch, _rows(MODEL, {"D1": [0.0025] * 10, "D2": [0.0] * 10}))["decisions"][0]["verdicts"]["D1"]["qualifies"]


def test_accuracy_and_strict_guards(monkeypatch):
    g = {"D1": [0.004] * 10, "D2": [0.0] * 10}
    assert not _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.006))["decisions"][0]["verdicts"]["D1"]["qualifies"]
    assert _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.005))["decisions"][0]["verdicts"]["D1"]["qualifies"]
    assert not _analyse(monkeypatch, _rows(MODEL, g, strict_gain={"D1": -0.001}))["decisions"][0]["verdicts"]["D1"]["qualifies"]


def test_tie_between_two_qualifying_probabilities_prefers_the_smaller_one_last(monkeypatch):
    g = {"D1": [0.0040] * 10, "D2": [0.0050] * 10}
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"D1": 0.9, "D2": 0.95}))["decisions"][0]["selected"] == "D2"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"D1": 0.95, "D2": 0.9}))["decisions"][0]["selected"] == "D1"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"D1": 0.9, "D2": 0.9}))["decisions"][0]["selected"] == "D1"
    far = {"D1": [0.0040] * 10, "D2": [0.0080] * 10}
    assert _analyse(monkeypatch, _rows(MODEL, far, bg={"D1": 0.99, "D2": 0.5}))["decisions"][0]["selected"] == "D2"


def test_no_decision_on_missing_seeds(monkeypatch):
    with pytest.raises(ValueError, match="missing"):
        _analyse(monkeypatch, _rows(MODEL, {"D1": [0.004] * 10, "D2": [0.0] * 10}), missing_seed=9)
    res = _analyse(monkeypatch, _rows(MODEL, {"D1": [0.004] * 10, "D2": [0.0] * 10}), missing_seed=9, require_complete=False)
    assert not res["decisions"][0]["decided"] and len(res["missing"]) == 3


@pytest.mark.parametrize("section, kw, fragment", [("model", {"drop_path_rate": 0.1}, "drop-path"), ("train", {"label_smoothing": 0.1}, "label smoothing is not 0"),
                                                   ("output", {"save_val_logits": False}, "does not request the validation logits"),
                                                   ("model", {"dropout": 0.4}, "classifier dropout is not 0.2")])
def test_the_dropout_checks_themselves_detect_each_wrong_setting(synth, tmp_path, section, kw, fragment):
    d = tmp_path / "copy"
    shutil.copytree(ext.run_dir(synth["do"], MODEL, "D1", 0), d)
    _edit_config(section, **kw)(d)
    bad = p4do.dropout_problems(d, MODEL, "D1", _cfg(synth, "D1"), synth["man"]["n_val"], synth["man"]["n_train"])
    assert any(fragment in b for b in bad), bad
