"""Phase 4b (label smoothing): plan, gates, run records, reference runs and logit recovery, resumable execution, analysis
(CPU, synthetic data)."""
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
from plant_seedlings import phase4ls as p4ls
from plant_seedlings import phase4ls_reference as ref
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.phase3 import SCALAR_METRICS
from plant_seedlings.utils.env import environment_info

from conftest import REPO_ROOT

MODEL = "efficientnet_b0"
ENV = environment_info()
CRIT = p4ls.load_criteria(REPO_ROOT)


# --------------------------------------------------------------------------- plan and configuration
def test_matrix_is_40_new_runs_over_ten_seeds_against_two_reference_arms():
    plan = [(m, a, s) for m in ("efficientnet_b0", "convnext_tiny") for a, s in p4ls.jobs(m)]
    assert len(plan) == 40 and len(set(plan)) == 40
    assert {s for _, _, s in plan} == set(range(10)) and {a for _, a, _ in plan} == {"L1", "L2", "L3", "L4"}
    assert p4ls.jobs(MODEL)[:4] == [("L1", 0), ("L2", 0), ("L1", 1), ("L2", 1)]  # interleaved by seed
    assert p4ls.REFERENCE == {"efficientnet_b0": "A2", "convnext_tiny": "C0"}
    assert p4ls.EPSILONS == {"L1": 0.05, "L2": 0.10, "L3": 0.05, "L4": 0.10}
    for bad in ([10], [-1], [3, 3]):
        with pytest.raises(ValueError):
            p4ls.jobs(MODEL, bad)


def test_command_has_exactly_the_overrides_of_the_earlier_notebooks():
    cmd = p4ls.train_command("convnext_tiny", "L4", 7, "/out/run")
    assert cmd[1:] == ["scripts/train.py", "--config", "configs/phase4_ls/l4_convnext_tiny_ls010.yaml", "--set", "seed=7",
                       "--set", "train.lr=0.0001", "--set", "data.num_workers=4", "--set", "device=cuda", "--run-dir", "/out/run"]


def test_the_epsilons_and_mixing_of_the_configuration_files_are_the_fixed_ones():
    for arm, (model, path) in p4ls.ARMS.items():
        cfg = p4ls.resolved_config(REPO_ROOT, model, arm, 3, "cuda")
        assert cfg["train"]["label_smoothing"] == p4ls.EPSILONS[arm] and cfg["output"]["save_val_logits"] is True
        assert cfg.get("mixing") == p4ls.REFERENCE_MIXING[model] and not cfg.get("balancing")
        assert cfg["model"]["dropout"] == 0.0 and cfg["train"]["weight_decay"] == 1e-4 and cfg["train"]["epochs"] == 30


@pytest.mark.parametrize("model", ["efficientnet_b0", "convnext_tiny"])
def test_config_gate_passes_for_the_real_configurations(model):
    checks = p4ls.config_gate(REPO_ROOT, model)
    assert len(checks) == 2 and all(c["status"] == "PASS" for c in checks), checks


@pytest.mark.parametrize("edit", [("train", "epochs", 31), ("train", "weight_decay", 0.01), ("train", "label_smoothing", 0.2),
                                  ("model", "dropout", 0.2), ("data", "image_size", 192), ("mixing", "prob", 1.0)])
def test_config_gate_detects_any_other_difference(tmp_path, edit):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4_ls/l1_efficientnet_b0_cutmix_ls005.yaml"
    cfg = yaml.safe_load(f.read_text())
    section, key, value = edit
    cfg.setdefault(section, {})[key] = value
    f.write_text(yaml.safe_dump(cfg))
    checks = p4ls.config_gate(tmp_path, MODEL)
    assert [c["status"] for c in checks] == ["FAIL", "PASS"]


def test_criteria_gate_detects_a_changed_file(tmp_path):
    assert p4ls.criteria_gate(REPO_ROOT)["status"] == "PASS"
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / "configs/phase4_ls/selection_criteria.yaml"
    f.write_text(f.read_text().replace("min_mean_gain: 0.0025", "min_mean_gain: 0.002"))
    assert p4ls.criteria_gate(tmp_path)["status"] == "FAIL"


def test_the_criteria_equal_the_ten_seed_rule_of_phase_4_except_the_reference_arm():
    old = p4.load_criteria(REPO_ROOT)
    for k in ("seeds", "primary_metric", "min_mean_gain", "min_positive_seeds", "max_accuracy_drop", "min_strict_gain", "tie_metric"):
        assert CRIT[k] == old[k], k
    assert CRIT["baseline"] == "A2" and CRIT["preference"] == ["L1", "L2"] and CRIT["calibration"]["ece_bins"] == 15


# --------------------------------------------------------------------------- real runs (reference A2 + L1 on CPU)
@pytest.fixture(scope="module")
def synth(tmp_path_factory, train_dir):
    root = tmp_path_factory.mktemp("p4ls")
    splits = root / "splits"
    _, _, man = ensure_split(index_image_folder(train_dir), splits, seed=42, val_size=0.2, train_dir=train_dir)
    val = pd.read_csv(splits / "val.csv")
    subset = root / "strict.csv"
    val.assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
    extra = [f"data.train_dir={train_dir}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
             "data.require_existing_split=true", "data.image_size=32", "model.pretrained=false", "train.epochs=2", "data.num_workers=0"]
    common = dict(reference_env=ENV, device="cpu", extra=extra, fingerprint=man["fingerprint_sha256"], n_train=man["n_train"],
                  n_val=man["n_val"], subset=subset)
    reference = p4.execute(REPO_ROOT, MODEL, root / "reference", seeds=[0], **common)  # A1 and A2, seed 0: A2 is the reference arm
    first = p4ls.execute(REPO_ROOT, MODEL, root / "ls", seeds=[0], **common)
    return {"root": root, "common": common, "first": first, "ls": root / "ls", "reference": root / "reference", "man": man,
            "splits": splits, "subset": subset, "extra": extra}


def _cfg(synth, arm, seed=0):
    return p4ls.resolved_config(REPO_ROOT, MODEL, arm, seed, "cpu", synth["extra"])


def _problems(synth, tmp_path, arm, mutate, model=MODEL, check_arm=None):
    d = tmp_path / "copy"
    shutil.copytree(ext.run_dir(synth["ls"], MODEL, arm, 0), d)
    mutate(d)
    return p4ls.run_problems(d, model, check_arm or arm, 0, _cfg(synth, arm), ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"])


def test_real_runs_are_recorded_with_their_smoothing_records_and_logits(synth):
    assert synth["first"]["complete"] and synth["first"]["summary"] == {"completed": 2}
    for arm in ("L1", "L2"):
        d = ext.run_dir(synth["ls"], MODEL, arm, 0)
        for f in ("best.pt", "metrics.json", "val_predictions.csv", "config.yaml", "history.csv", ext.MARKER, "strict_metrics.json", "mixing.json",
                  "train_mixing.csv", "val_logits.npy"):
            assert (d / f).is_file(), (arm, f)
        assert not (d / "balancing.json").exists() and not ext.verify_marker(d, MODEL, arm, 0)
        assert json.loads((d / "mixing.json").read_text())["label_smoothing"] == p4ls.EPSILONS[arm]
        assert json.loads((d / "metrics.json").read_text())["label_smoothing"] == p4ls.EPSILONS[arm]
        assert p4ls.run_problems(d, MODEL, arm, 0, _cfg(synth, arm), ENV, synth["common"]["fingerprint"], synth["man"]["n_train"], synth["man"]["n_val"]) == []
    assert not (ext.run_dir(synth["reference"], MODEL, "A2", 0) / "val_logits.npy").exists()  # the reference runs did not store logits


def _edit_json(name, **kw):
    def go(d):
        f = d / name
        f.write_text(json.dumps({**json.loads(f.read_text()), **kw}))
    return go


def _drop_key(name, key):
    def go(d):
        f = d / name
        info = json.loads(f.read_text())
        info.pop(key)
        f.write_text(json.dumps(info))
    return go


def _logits(fn):
    def go(d):
        z = np.load(d / "val_logits.npy")
        np.save(d / "val_logits.npy", fn(z))
    return go


def _edit_config(**train):
    def go(d):
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        cfg["train"].update(train)
        (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return go


@pytest.mark.parametrize("arm, mutate, fragment", [
    ("L1", lambda d: (d / "val_logits.npy").unlink(), "unreadable"),
    ("L1", _logits(lambda z: z.astype(np.float64)), "dtype"),
    ("L1", _logits(lambda z: z[:-1]), "shape"),
    ("L1", _logits(lambda z: np.where(np.eye(len(z), z.shape[1], dtype=bool), np.nan, z).astype(np.float32)), "non-finite"),
    ("L1", _logits(lambda z: -z), "reproduce the saved predictions"),                    # argmax changes
    ("L1", _logits(lambda z: (z * 1.5).astype(np.float32)), "NLL"),   # argmax kept, loss and confidences differ
    ("L1", _edit_json("metrics.json", label_smoothing=0.1), "label smoothing is not"),
    ("L1", _drop_key("metrics.json", "label_smoothing"), "label smoothing is not"),
    ("L1", _drop_key("mixing.json", "label_smoothing"), "does not record"),
    ("L1", _edit_json("mixing.json", alpha=0.4), "differ"),
    ("L1", _edit_json("metrics.json", mixing="mixup"), "does not name"),
    ("L1", lambda d: (d / "mixing.json").unlink(), "unreadable"),
    ("L1", lambda d: (d / "balancing.json").write_text("{}"), "balancing"),
])
def test_run_checks_detect_a_damaged_or_inconsistent_record(synth, tmp_path, arm, mutate, fragment):
    bad = _problems(synth, tmp_path, arm, mutate)
    assert bad and any(fragment in b for b in bad), bad


def test_a_run_trained_with_another_epsilon_is_not_accepted(synth, tmp_path):
    bad = _problems(synth, tmp_path, "L1", _edit_config(label_smoothing=0.1))
    assert bad and any("configuration differs" in b or "label smoothing" in b for b in bad)


def test_a_mixing_free_architecture_may_not_carry_a_mixing_record(synth, tmp_path):
    # the L1 record seen as an L3 run (ConvNeXt-Tiny, no mixing): wrong epsilon and a mixing record -> both are reported
    d = tmp_path / "copy"
    shutil.copytree(ext.run_dir(synth["ls"], MODEL, "L1", 0), d)
    cfg = p4ls.resolved_config(REPO_ROOT, "convnext_tiny", "L3", 0, "cpu", synth["extra"])
    bad = p4ls.smoothing_problems(d, "convnext_tiny", "L3", cfg, synth["man"]["n_val"], synth["man"]["n_train"])
    assert any("mixing record or section present" in b for b in bad)


# --------------------------------------------------------------------------- reference runs and logit recovery
def _clone_reference(synth, tmp_path, seeds):
    """A fake attached input: the real A2 run of seed 0 copied under the other seeds (identity and configuration adapted)."""
    src = ext.run_dir(synth["reference"], MODEL, "A2", 0)
    top = tmp_path / "attached"
    for seed in seeds:
        dst = ext.run_dir(top / "outputs_p4", MODEL, "A2", seed)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(ext.MARKER))
        m = json.loads((dst / "metrics.json").read_text()); m["seed"] = seed
        (dst / "metrics.json").write_text(json.dumps(m))
        cfg = yaml.safe_load((dst / "config.yaml").read_text()); cfg["seed"] = seed
        (dst / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        ext.write_marker(dst, {"model": MODEL, "arm": "A2", "seed": seed, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    return top


def test_reference_gate_finds_all_ten_seeds_and_records_the_checkpoint_hashes(synth, tmp_path):
    top = _clone_reference(synth, tmp_path, range(10))
    checks = ref.reference_gate(REPO_ROOT, MODEL, [top], tmp_path / "none", "cpu", synth["extra"], fingerprint=synth["common"]["fingerprint"])
    assert len(checks) == 11 and all(c["status"] == "PASS" for c in checks), [c for c in checks if c["status"] != "PASS"]
    assert "sha256" in checks[1]["detail"]


def test_reference_gate_reports_missing_seeds_a_damaged_marker_and_a_wrong_configuration(synth, tmp_path):
    top = _clone_reference(synth, tmp_path, [0, 1, 2])
    gate = ref.reference_gate(REPO_ROOT, MODEL, [top], tmp_path / "none", "cpu", synth["extra"], seeds=range(4), fingerprint=synth["common"]["fingerprint"])
    assert gate[0]["status"] == "FAIL" and "[3]" in gate[0]["detail"]
    (ext.run_dir(top / "outputs_p4", MODEL, "A2", 1) / "val_predictions.csv").write_text("x")
    assert 1 not in ref.unique_runs(ref.find_reference_runs([top], tmp_path / "none", MODEL, range(3)))  # the marker no longer verifies
    cfgf = ext.run_dir(top / "outputs_p4", MODEL, "A2", 2) / "config.yaml"
    cfg = yaml.safe_load(cfgf.read_text()); cfg["train"]["epochs"] = 17; cfgf.write_text(yaml.safe_dump(cfg, sort_keys=False))
    ext.write_marker(cfgf.parent, {"model": MODEL, "arm": "A2", "seed": 2, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    gate = ref.reference_gate(REPO_ROOT, MODEL, [top], tmp_path / "none", "cpu", synth["extra"], seeds=[2], fingerprint=synth["common"]["fingerprint"])
    assert gate[1]["status"] == "FAIL" and "configuration differs" in gate[1]["detail"]


def test_two_different_copies_of_a_reference_run_are_refused(synth, tmp_path):
    top = _clone_reference(synth, tmp_path, [0])
    twin = tmp_path / "attached2"
    shutil.copytree(top, twin)
    assert list(ref.unique_runs(ref.find_reference_runs([top, twin], tmp_path / "none", MODEL, [0]))) == [0]  # identical copies are fine
    f = ext.run_dir(twin / "outputs_p4", MODEL, "A2", 0) / "val_predictions.csv"
    f.write_text(f.read_text().replace("prob_max", "prob_max ", 1))
    ext.write_marker(f.parent, {"model": MODEL, "arm": "A2", "seed": 0, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    with pytest.raises(ValueError, match="several different"):
        ref.unique_runs(ref.find_reference_runs([top, twin], tmp_path / "none", MODEL, [0]))


def test_recovered_logits_reproduce_the_saved_predictions_of_the_reference_run(synth, tmp_path):
    top = _clone_reference(synth, tmp_path, [0])
    out = tmp_path / "out"
    result = ref.recover_logits(REPO_ROOT, MODEL, [top], tmp_path / "none", out, "cpu", synth["extra"], seeds=[0])
    entry = result["manifest"]["runs"][0]
    assert result["manifest"]["all_ok"] and entry["label_flips"] == 0 and entry["max_prob_max_difference"] < 1e-4 and entry["true_labels_ok"]
    logits = np.load(ref.reference_dir(out, MODEL, 0) / "val_logits.npy")
    run = ext.run_dir(top / "outputs_p4", MODEL, "A2", 0)
    saved = pd.read_csv(run / "val_predictions.csv")
    assert logits.dtype == np.float32 and logits.shape == (len(saved), 12 if False else logits.shape[1])
    assert entry["checkpoint_sha256"] == ext.sha256(run / "best.pt") and entry["logits_sha256"] == ext.sha256(ref.reference_dir(out, MODEL, 0) / "val_logits.npy")
    assert (out / "reference_logits_manifest.json").is_file() and all(c["status"] == "PASS" for c in result["checks"])
    # the recovered logits of the reference are on the same footing as the logits stored by a new run of the same kind
    from plant_seedlings.calibration import softmax64
    assert np.allclose(softmax64(logits).max(1), saved["prob_max"].to_numpy(), atol=1e-4)


def test_recovery_flags_a_reference_whose_saved_predictions_disagree(synth, tmp_path):
    top = _clone_reference(synth, tmp_path, [0])
    f = ext.run_dir(top / "outputs_p4", MODEL, "A2", 0) / "val_predictions.csv"
    t = pd.read_csv(f)
    classes = sorted(t["true"].unique())
    t["pred"] = [classes[(classes.index(p) + 1) % len(classes)] for p in t["pred"]]
    t.to_csv(f, index=False)
    ext.write_marker(f.parent, {"model": MODEL, "arm": "A2", "seed": 0, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    result = ref.recover_logits(REPO_ROOT, MODEL, [top], tmp_path / "none", tmp_path / "out", "cpu", synth["extra"], seeds=[0])
    assert not result["manifest"]["all_ok"] and result["checks"][0]["status"] == "FAIL"


def test_recovery_refuses_a_reference_whose_marker_no_longer_verifies(synth, tmp_path):
    top = _clone_reference(synth, tmp_path, [0])
    (ext.run_dir(top / "outputs_p4", MODEL, "A2", 0) / "val_predictions.csv").write_text("x")
    with pytest.raises(FileNotFoundError, match="no verified reference run"):
        ref.recover_logits(REPO_ROOT, MODEL, [top], tmp_path / "none", tmp_path / "out", "cpu", synth["extra"], seeds=[0])


def test_c0_references_come_from_two_places(tmp_path):
    """C0 seeds 0-2 are the Phase-2 runs (no marker, found through --baseline-runs), seeds 3-9 carry a marker."""
    model = "convnext_tiny"
    for s in (0, 1, 2):
        d = tmp_path / "base" / model / f"lr0.0001_seed{s}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text("{}")
    ext_run = ext.run_dir(tmp_path / "attached" / "outputs_p3ext", model, "C0", 5)
    ext_run.mkdir(parents=True)
    for n in ("best.pt", "val_predictions.csv", "metrics.json", "config.yaml"):
        (ext_run / n).write_text("x")
    ext.write_marker(ext_run, {"model": model, "arm": "C0", "seed": 5, "started_at": 0, "wall_seconds": 1, "libraries": {}})
    found = ref.find_reference_runs([tmp_path / "attached"], tmp_path / "base", model)
    assert [bool(found[s]) for s in range(10)] == [True] * 3 + [False] * 2 + [True] + [False] * 4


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
            return [sys.executable, str(script), mode, str(ext.run_dir(synth["ls"], MODEL, arm, 0)), str(target), str(seed)]
        return build

    def run(out, modes=None, seeds=(1, 2), **kw):
        return p4ls.execute(REPO_ROOT, MODEL, out, seeds=list(seeds), command=command(modes or {}), **{**synth["common"], **kw})

    run.calls = calls
    return run


def test_a_failed_run_does_not_affect_the_others_and_resume_repeats_only_it(fake, tmp_path):
    first = tmp_path / "v1"
    state = fake(first, {("L2", 1): "fail"})
    assert state["summary"] == {"completed": 3, "failed": 1} and not state["complete"]
    forbidden = {k: "forbidden" for k in p4ls.jobs(MODEL, [1, 2]) if k != ("L2", 1)}
    fake.calls.clear()
    again = fake(tmp_path / "v2", forbidden, resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert again["complete"] and again["summary"] == {"resumed": 3, "completed": 1} and fake.calls == [("L2", 1)]


def test_a_finished_run_with_the_wrong_epsilon_is_not_accepted_for_resume(fake, tmp_path):
    first = tmp_path / "v1"
    fake(first, seeds=(1,))
    d = ext.run_dir(first, MODEL, "L1", 1)
    f = d / "metrics.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "label_smoothing": 0.1}))
    info = json.loads((d / ext.MARKER).read_text())
    ext.write_marker(d, {k: v for k, v in info.items() if k != "files"})  # consistent marker, wrong content
    fake.calls.clear()
    state = fake(tmp_path / "v2", seeds=(1,), resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert state["jobs"]["L1 seed 1"]["state"] == "completed" and fake.calls == [("L1", 1)] and state["jobs"]["L2 seed 1"]["state"] == "resumed"


def test_reference_outputs_attached_as_inputs_are_never_resumed_as_new_runs(synth, fake, tmp_path):
    top = _clone_reference(synth, tmp_path, [1])
    fake.calls.clear()
    state = fake(tmp_path / "v", seeds=(1,), resume_roots=[m.parent for m in top.rglob(ext.MARKER)])
    assert state["summary"] == {"completed": 2} and fake.calls == [("L1", 1), ("L2", 1)]


# --------------------------------------------------------------------------- analysis (reference arm instead of the baseline)
def _rows(model, gains, base_f1=0.97, acc_gain=0.0, strict_gain=None, bg=None):
    ref_arm, arms = p4ls.reference_of(model), p4ls.arms_of(model)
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
    ref_arm = p4ls.reference_of(model)
    monkeypatch.setattr(p4ls, "collect", lambda arms, subset, train: [r for r in rows if r["arm"] in arms and not (missing_seed is not None and r["seed"] == missing_seed and r["arm"] != ref_arm)])
    runs = {model: {a: {s: "x" for s in range(10) if s != missing_seed} for a in [ref_arm, *p4ls.arms_of(model)]}}
    return p4ls.analyse(runs, "s.csv", "t.csv", CRIT, require_complete=require_complete)


def test_decision_against_the_reference_arm(monkeypatch):
    res = _analyse(monkeypatch, _rows(MODEL, {"L1": [0.004] * 10, "L2": [0.0] * 10}))
    d = res["decisions"][0]
    assert d["selected"] == "L1" and d["verdicts"]["L1"]["qualifies"] and not d["verdicts"]["L2"]["qualifies"]
    iv = res["intervals"].query("arm == 'L1' and metric == 'val_macro_f1'").iloc[0]
    assert iv["baseline"] == "A2" and iv["mean"] == pytest.approx(0.004) and iv["seeds_up"] == 10
    assert set(res["per_run"].arm) == {"A2", "L1", "L2"}


def test_convnext_is_compared_with_c0(monkeypatch):
    res = _analyse(monkeypatch, _rows("convnext_tiny", {"L3": [0.0] * 10, "L4": [0.006] * 10}), model="convnext_tiny")
    assert res["decisions"][0]["selected"] == "L4" and set(res["paired_differences"].baseline) == {"C0"}


def test_no_candidate_keeps_the_reference(monkeypatch):
    assert _analyse(monkeypatch, _rows(MODEL, {"L1": [0.001] * 10, "L2": [-0.001] * 10}))["decisions"][0]["selected"] in (None, "A2")


def test_fragile_and_thresholds(monkeypatch):
    gains = [0.03] + [0.0001] * 6 + [-0.0001] * 3
    d = _analyse(monkeypatch, _rows(MODEL, {"L1": gains, "L2": [0.0] * 10}))["decisions"][0]
    assert d["verdicts"]["L1"]["qualifies"] and d["verdicts"]["L1"]["fragile"]
    for g in ([0.01] * 6 + [-0.001] * 4, [0.0025 - 1e-6] * 10):
        assert not _analyse(monkeypatch, _rows(MODEL, {"L1": g, "L2": [0.0] * 10}))["decisions"][0]["verdicts"]["L1"]["qualifies"]
    assert _analyse(monkeypatch, _rows(MODEL, {"L1": [0.0025] * 10, "L2": [0.0] * 10}))["decisions"][0]["verdicts"]["L1"]["qualifies"]


def test_accuracy_and_strict_guards(monkeypatch):
    g = {"L1": [0.004] * 10, "L2": [0.0] * 10}
    assert not _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.006))["decisions"][0]["verdicts"]["L1"]["qualifies"]
    assert _analyse(monkeypatch, _rows(MODEL, g, acc_gain=-0.005))["decisions"][0]["verdicts"]["L1"]["qualifies"]
    assert not _analyse(monkeypatch, _rows(MODEL, g, strict_gain={"L1": -0.001}))["decisions"][0]["verdicts"]["L1"]["qualifies"]


def test_tie_between_two_qualifying_epsilons_prefers_the_smaller_epsilon_last(monkeypatch):
    g = {"L1": [0.0040] * 10, "L2": [0.0050] * 10}  # within 0.25 points: Black-grass F1 decides, then the order L1 (eps 0.05), L2 (eps 0.10)
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"L1": 0.9, "L2": 0.95}))["decisions"][0]["selected"] == "L2"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"L1": 0.95, "L2": 0.9}))["decisions"][0]["selected"] == "L1"
    assert _analyse(monkeypatch, _rows(MODEL, g, bg={"L1": 0.9, "L2": 0.9}))["decisions"][0]["selected"] == "L1"
    far = {"L1": [0.0040] * 10, "L2": [0.0080] * 10}
    assert _analyse(monkeypatch, _rows(MODEL, far, bg={"L1": 0.99, "L2": 0.5}))["decisions"][0]["selected"] == "L2"


def test_no_decision_on_missing_seeds(monkeypatch):
    with pytest.raises(ValueError, match="missing"):
        _analyse(monkeypatch, _rows(MODEL, {"L1": [0.004] * 10, "L2": [0.0] * 10}), missing_seed=9)
    res = _analyse(monkeypatch, _rows(MODEL, {"L1": [0.004] * 10, "L2": [0.0] * 10}), missing_seed=9, require_complete=False)
    assert not res["decisions"][0]["decided"] and len(res["missing"]) == 3
