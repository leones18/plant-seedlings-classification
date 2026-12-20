"""Phase-3 extension (seeds 3-9): plan, gates, resumable execution and ten-seed statistics (CPU, synthetic data)."""
import json
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from plant_seedlings import ext_stats
from plant_seedlings import extension as ext
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.phase3 import apply_selection, criteria_for
from plant_seedlings.utils.env import environment_info

from conftest import REPO_ROOT

MODEL = "efficientnet_b0"
ENV = environment_info()
CRIT, CRIT10 = ext_stats.load_criteria(REPO_ROOT)


# --------------------------------------------------------------------------- plan and configuration
def test_matrix_is_42_new_runs_with_seeds_3_to_9_only():
    all_jobs = [(m, a, s) for m in ("efficientnet_b0", "convnext_tiny") for a, s in ext.jobs(m)]
    assert len(all_jobs) == 42 and len(set(all_jobs)) == 42
    assert {s for _, _, s in all_jobs} == set(range(3, 10))
    assert {a for _, a, _ in all_jobs} == {"B0", "B1", "B2", "C0", "B3", "B4"}
    assert ext.jobs(MODEL)[:4] == [("B0", 3), ("B1", 3), ("B2", 3), ("B0", 4)]  # interleaved by seed
    for bad in ([0], [1, 3], [2], [10], [3, 3]):
        with pytest.raises(ValueError):
            ext.jobs(MODEL, bad)


def test_command_has_exactly_the_overrides_of_the_earlier_notebooks():
    cmd = ext.train_command("convnext_tiny", "C0", 7, "/out/run")
    assert cmd[1:] == ["scripts/train.py", "--config", "configs/phase2/e4_convnext_tiny.yaml", "--set", "seed=7",
                       "--set", "train.lr=0.0001", "--set", "data.num_workers=4", "--set", "device=cuda", "--run-dir", "/out/run"]
    assert ext.train_command(MODEL, "B2", 9, "x")[3] == "configs/phase3/b2_efficientnet_b0_weighted_sampler.yaml"


@pytest.mark.parametrize("model", ["efficientnet_b0", "convnext_tiny"])
def test_new_configurations_equal_the_original_runs_except_the_seed(model):
    checks = ext.config_gate(REPO_ROOT, model)
    assert len(checks) == 3 and all(c["status"] == "PASS" for c in checks), checks


@pytest.mark.parametrize("change", [("train", "lr", 0.0003), ("train", "epochs", 31), ("augmentation", "color_jitter", 0.2),
                                    ("data", "num_workers", 2), ("model", "timm_name", "efficientnet_b0.other")])
def test_config_gate_detects_any_changed_setting(tmp_path, change):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    ref = tmp_path / "configs/phase3/reference/B1_seed0.yaml"
    cfg = yaml.safe_load(ref.read_text())
    cfg[change[0]][change[1]] = change[2]
    ref.write_text(yaml.safe_dump(cfg))
    status = {c["check"].split(":")[0]: c["status"] for c in ext.config_gate(tmp_path, MODEL)}
    assert status == {"B0": "PASS", "B1": "FAIL", "B2": "PASS"}


def test_reference_configurations_are_the_original_run_files():
    backup = REPO_ROOT / "results" / "kaggle_backup"
    if not backup.is_dir():
        pytest.skip("local Kaggle backup not available (e.g. on Kaggle)")
    for model in ("efficientnet_b0", "convnext_tiny"):
        for arm, runs in ext_stats.original_dirs(backup, model).items():
            ref = REPO_ROOT / "configs/phase3/reference" / f"{arm}_seed0.yaml"
            assert ref.read_bytes() == (runs[0] / "config.yaml").read_bytes(), arm


def test_extended_criteria_change_only_the_seeds_and_the_seed_count():
    diff = {k for k in set(CRIT) | set(CRIT10) if CRIT.get(k) != CRIT10.get(k)}
    assert diff == {"seeds", "min_positive_seeds"}
    assert CRIT10["seeds"] == list(range(10)) and CRIT10["min_positive_seeds"] == 7
    assert (CRIT10["min_mean_gain"], CRIT10["max_accuracy_drop"], CRIT10["min_strict_gain"]) == (0.0025, 0.005, 0.0)
    assert CRIT["min_positive_seeds"] == 2 and CRIT["seeds"] == [0, 1, 2]


def test_criteria_gate_detects_a_later_change(tmp_path):
    assert ext.criteria_gate(REPO_ROOT)["status"] == "PASS"
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    f = tmp_path / ext.CRITERIA
    f.write_text(f.read_text().replace("min_positive_seeds: 7", "min_positive_seeds: 6"))
    assert ext.criteria_gate(tmp_path)["status"] == "FAIL"


# --------------------------------------------------------------------------- environment gates
def test_library_and_gpu_gates():
    ref = {k: "x" for k in ext.LIB_KEYS}
    assert ext.library_gate(ref, dict(ref, extra="y"))["status"] == "PASS"
    for key in ext.LIB_KEYS:
        assert ext.library_gate(ref, dict(ref, **{key: "other"}))["status"] == "FAIL", key
    assert ext.gpu_gate({"cuda_available": True, "gpus": ["Tesla T4", "Tesla T4"]})["status"] == "PASS"
    for info in ({"cuda_available": False, "gpus": []}, {"cuda_available": True, "gpus": ["Tesla P100-PCIE-16GB"]}):
        assert ext.gpu_gate(info)["status"] == "FAIL"


def _fake_cache(tmp_path, commit=None, name="model.safetensors", content=b"weights", extra=None):
    spec = ext.PRETRAINED[MODEL]
    snap = tmp_path / f"models--{spec['repo'].replace('/', '--')}" / "snapshots" / (commit or spec["commit"])
    snap.mkdir(parents=True)
    (snap / name).write_bytes(content)
    if extra:
        (snap / extra).write_bytes(content)
    return tmp_path


def test_weights_gate(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setitem(ext.PRETRAINED[MODEL], "sha256", hashlib.sha256(b"weights").hexdigest())
    ok = lambda cache: all(c["status"] == "PASS" for c in ext.weights_gate(MODEL, cache))  # noqa: E731
    assert ok(_fake_cache(tmp_path / "a"))
    assert not ok(_fake_cache(tmp_path / "b", content=b"other"))
    assert not ok(_fake_cache(tmp_path / "c", commit="0" * 40))
    assert not ok(_fake_cache(tmp_path / "d", extra="pytorch_model.bin"))
    assert not ok(tmp_path / "empty")


def test_recorded_weight_hashes_are_plausible():
    for spec in ext.PRETRAINED.values():
        assert len(spec["sha256"]) == 64 and len(spec["commit"]) == 40 and spec["file"] == "model.safetensors"


def test_reeval_compare():
    names = ["a", "b"]
    saved = pd.DataFrame({"pred": ["a"] * 10, "prob_max": [0.9] * 10})
    probs = np.tile([0.9, 0.1], (10, 1))
    y = np.zeros(10, dtype=int)
    assert ext.reeval_compare(saved, names, y, probs, "t")["status"] == "PASS"
    y2 = y.copy(); y2[:2] = 1
    assert ext.reeval_compare(saved, names, y2, probs, "t")["status"] == "PASS"
    y3 = y.copy(); y3[:3] = 1
    assert ext.reeval_compare(saved, names, y3, probs, "t")["status"] == "FAIL"
    far = probs.copy(); far[4] = [0.88, 0.12]
    assert ext.reeval_compare(saved, names, y, far, "t")["status"] == "FAIL"
    assert ext.reeval_compare(saved, names, y[:9], probs[:9], "t")["status"] == "FAIL"


# --------------------------------------------------------------------------- execution on synthetic data
@pytest.fixture(scope="module")
def synth(tmp_path_factory, train_dir):
    """Synthetic split plus one real (1-epoch, CPU) run per arm made by the unchanged train.py via the orchestrator."""
    root = tmp_path_factory.mktemp("ext")
    splits = root / "splits"
    _, _, man = ensure_split(index_image_folder(train_dir), splits, seed=42, val_size=0.2, train_dir=train_dir)
    val = pd.read_csv(splits / "val.csv")
    subset = root / "strict.csv"
    val.assign(strict=True)[["filepath", "label", "strict"]].to_csv(subset, index=False)
    extra = [f"data.train_dir={train_dir}", f"data.split_dir={splits}", f"data.expected_split_fingerprint={man['fingerprint_sha256']}",
             "data.require_existing_split=true", "data.image_size=32", "model.pretrained=false", "train.epochs=1", "data.num_workers=0"]
    common = dict(reference_env=ENV, device="cpu", extra=extra, fingerprint=man["fingerprint_sha256"], n_train=man["n_train"],
                  n_val=man["n_val"], subset=subset)
    first = ext.execute(REPO_ROOT, MODEL, root / "real", seeds=[3], **common)
    return {"root": root, "common": common, "first": first, "real": root / "real", "splits": splits, "subset": subset, "man": man}


def test_real_training_runs_are_recorded_immediately(synth):
    assert synth["first"]["complete"] and synth["first"]["summary"] == {"completed": 3}
    status = json.loads((synth["real"] / "status.json").read_text())
    assert set(status["jobs"]) == {"B0 seed 3", "B1 seed 3", "B2 seed 3"}
    for arm in ("B0", "B1", "B2"):
        d = ext.run_dir(synth["real"], MODEL, arm, 3)
        for f in ("best.pt", "metrics.json", "val_predictions.csv", "config.yaml", "history.csv", "train.log", ext.MARKER,
                  "strict_metrics.json", "environment.json", "confusion_matrix.csv"):
            assert (d / f).is_file(), (arm, f)
        assert not ext.verify_marker(d, MODEL, arm, 3)
        assert (d / "balancing.json").is_file() == (arm != "B0")


def test_verify_stage_on_real_runs(synth, tmp_path):
    lr = "lr0.001"
    base = tmp_path / "baseline" / MODEL
    for s in (0, 1, 2):
        shutil.copytree(ext.run_dir(synth["real"], MODEL, "B0", 3), base / f"{lr}_seed{s}")
    c = synth["common"]
    cmd = [sys.executable, "scripts/phase3_ext.py", "verify", "--model", MODEL, "--baseline-runs", str(tmp_path / "baseline"),
           "--out", str(synth["real"]), "--device", "cpu", "--seeds", "3", "--fingerprint", c["fingerprint"],
           "--n-train", str(c["n_train"]), "--n-val", str(c["n_val"]), "--subset", str(c["subset"]), "--split-dir", str(synth["splits"])]
    for item in c["extra"]:
        cmd += ["--set", item]
    p = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    report = json.loads((synth["real"] / "verification.json").read_text())
    failed = [x for x in report["checks"] if x["status"] != "PASS"]
    assert p.returncode == 0 and report["complete"] and not failed, (failed, p.stdout[-1500:], p.stderr[-1500:])
    assert report["paired_seeds"] == [3] and "COMPLETE AND VERIFIED" in p.stdout


FAKE = textwrap.dedent("""
    import json, shutil, sys, time, pathlib, yaml
    mode, template, target, seed = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
    if mode == "empty":  # reports success but wrote no usable artifacts: the follow-up evaluation raises
        target.mkdir(parents=True); print("claims success"); sys.exit(0)
    if mode == "hang":
        target.mkdir(parents=True); print("sleeping", flush=True); time.sleep(60)
    if mode == "fail":
        target.mkdir(parents=True); (target / "history.csv").write_text("partial"); print("boom"); sys.exit(7)
    shutil.copytree(template, target, ignore=shutil.ignore_patterns("run_complete.json", "train.log", "strict_metrics.json"))
    m = json.loads((target / "metrics.json").read_text()); m["seed"] = seed
    (target / "metrics.json").write_text(json.dumps(m))
    cfg = yaml.safe_load((target / "config.yaml").read_text()); cfg["seed"] = seed
    (target / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("fake run done")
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
            return [sys.executable, str(script), mode, str(ext.run_dir(synth["real"], MODEL, arm, 3)), str(target), str(seed)]
        return build

    def run(out, modes=None, seeds=(4, 5), **kw):
        return ext.execute(REPO_ROOT, MODEL, out, seeds=list(seeds), command=command(modes or {}), **{**synth["common"], **kw})

    run.calls = calls
    return run


def test_a_failed_run_does_not_affect_the_others(fake, tmp_path):
    state = fake(tmp_path / "out", {("B1", 4): "fail"})
    assert state["summary"] == {"completed": 5, "failed": 1} and not state["complete"]
    assert not ext.run_dir(tmp_path / "out", MODEL, "B1", 4).exists()
    bad = tmp_path / "out/failed/B1_seed4_attempt1"
    assert "exit code 7" in (bad / "error.txt").read_text() and "boom" in (bad / "train.log").read_text()
    assert (bad / "history.csv").read_text() == "partial"  # nothing is deleted
    assert not (bad / ext.MARKER).exists()
    for arm, seed in [("B0", 4), ("B2", 4), ("B1", 5)]:
        assert not ext.verify_marker(ext.run_dir(tmp_path / "out", MODEL, arm, seed), MODEL, arm, seed)


def test_a_run_whose_follow_up_evaluation_crashes_does_not_stop_the_others(fake, tmp_path):
    state = fake(tmp_path / "out", {("B0", 4): "empty"}, seeds=(4,))
    assert state["summary"] == {"failed": 1, "completed": 2}
    assert "FileNotFoundError" in state["jobs"]["B0 seed 4"]["detail"]
    assert (tmp_path / "out/failed/B0_seed4_attempt1/error.txt").is_file()
    assert not ext.run_dir(tmp_path / "out", MODEL, "B0", 4).exists()


def _tree(path):
    return {str(f.relative_to(path)): ext.sha256(f) for f in path.rglob("*") if f.is_file()}


def test_resume_repeats_only_unfinished_runs_and_leaves_the_source_untouched(fake, tmp_path):
    first = tmp_path / "v1"
    fake(first, {("B1", 4): "fail", ("B2", 5): "fail"})
    before = _tree(first)
    roots = [m.parent for m in first.rglob(ext.MARKER)]
    forbidden = {(a, s): "forbidden" for a, s in ext.jobs(MODEL, [4, 5]) if (a, s) not in {("B1", 4), ("B2", 5)}}
    fake.calls.clear()
    state = fake(tmp_path / "v2", forbidden, resume_roots=roots)
    assert state["complete"] and state["summary"] == {"resumed": 4, "completed": 2}
    assert sorted(fake.calls) == [("B1", 4), ("B2", 5)]
    assert _tree(first) == before
    # a third version resumes everything from the second one
    fake.calls.clear()
    again = fake(tmp_path / "v3", {k: "forbidden" for k in ext.jobs(MODEL, [4, 5])},
                 resume_roots=[m.parent for m in (tmp_path / "v2").rglob(ext.MARKER)])
    assert again["complete"] and again["summary"] == {"resumed": 6} and not fake.calls


def test_second_call_on_the_same_output_skips_finished_runs(fake, tmp_path):
    fake(tmp_path / "out", seeds=(4,))
    state = fake(tmp_path / "out", {k: "forbidden" for k in ext.jobs(MODEL, [4])}, seeds=(4,))
    assert state["complete"] and state["summary"] == {"completed": 3}


@pytest.mark.parametrize("damage", ["metrics", "checkpoint_removed", "libraries", "config", "marker_identity"])
def test_damaged_or_foreign_runs_are_not_resumed(fake, tmp_path, damage):
    first = tmp_path / "v1"
    fake(first, seeds=(4,))
    d = ext.run_dir(first, MODEL, "B1", 4)
    info = json.loads((d / ext.MARKER).read_text())
    if damage == "metrics":
        (d / "metrics.json").write_text((d / "metrics.json").read_text() + " ")
    elif damage == "checkpoint_removed":
        (d / "best.pt").unlink()
    elif damage == "libraries":  # consistent marker, but trained with another library version
        env = json.loads((d / "environment.json").read_text()); env["torch"] = "0.0.1"
        (d / "environment.json").write_text(json.dumps(env))
        ext.write_marker(d, {k: v for k, v in info.items() if k != "files"})
    elif damage == "config":
        cfg = yaml.safe_load((d / "config.yaml").read_text()); cfg["train"]["weight_decay"] = 0.5
        (d / "config.yaml").write_text(yaml.safe_dump(cfg))
        ext.write_marker(d, {k: v for k, v in info.items() if k != "files"})
    else:
        (d / ext.MARKER).write_text(json.dumps({**info, "seed": 9}))
    fake.calls.clear()
    state = fake(tmp_path / "v2", seeds=(4,), resume_roots=[m.parent for m in first.rglob(ext.MARKER)])
    assert state["jobs"]["B1 seed 4"]["state"] == "completed" and fake.calls == [("B1", 4)]
    assert state["summary"] == {"resumed": 2, "completed": 1}


def test_two_different_finished_runs_stop_instead_of_choosing(fake, tmp_path):
    fake(tmp_path / "a", seeds=(4,))
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    d = ext.run_dir(tmp_path / "b", MODEL, "B0", 4)
    p = pd.read_csv(d / "val_predictions.csv"); p["prob_max"] = p["prob_max"] * 0.5; p.to_csv(d / "val_predictions.csv", index=False)
    info = json.loads((d / ext.MARKER).read_text())
    ext.write_marker(d, {k: v for k, v in info.items() if k != "files"})
    roots = [m.parent for m in tmp_path.glob("[ab]/**/" + ext.MARKER)]
    with pytest.raises(RuntimeError, match="several different completed runs"):
        fake(tmp_path / "c", seeds=(4,), resume_roots=roots)


def test_no_run_is_started_that_may_exceed_the_time_budget(fake, tmp_path):
    now = {"t": 1000.0}

    def clock():
        now["t"] += 100.0
        return now["t"]

    state = fake(tmp_path / "out", clock=clock, started_at=1000.0, budget_seconds=900, estimate_seconds=450)
    states = [j["state"] for j in state["jobs"].values()]
    assert 0 < states.count("completed") < 6 and "not_started" in states and not state["complete"]
    assert states == sorted(states, key=lambda s: s != "completed")  # once the budget is reached, nothing else starts
    assert "time budget" in next(j["detail"] for j in state["jobs"].values() if j["state"] == "not_started")


def test_repeated_failures_stop_the_session(fake, tmp_path):
    state = fake(tmp_path / "out", {k: "fail" for k in ext.jobs(MODEL, [4, 5])})
    assert state["summary"] == {"failed": 3, "not_started": 3} and len(fake.calls) == 3


def test_a_hanging_run_is_stopped_and_the_next_one_runs(fake, tmp_path):
    state = fake(tmp_path / "out", {("B0", 4): "hang"}, seeds=(4,), timeout_seconds=15)
    assert state["jobs"]["B0 seed 4"]["state"] == "failed" and "time limit" in state["jobs"]["B0 seed 4"]["detail"]
    assert state["summary"] == {"failed": 1, "completed": 2}


def test_original_seeds_can_never_be_trained(tmp_path):
    with pytest.raises(ValueError):
        ext.execute(REPO_ROOT, MODEL, tmp_path, ENV, seeds=[0, 3])
    assert not list(tmp_path.rglob("*.json"))


# --------------------------------------------------------------------------- statistics
def test_describe_and_interval_against_scipy():
    d = [0.003, -0.001, 0.004, 0.002, 0.0, 0.005, -0.002, 0.003, 0.001, 0.002]
    s = ext_stats.describe(d)
    assert s["n"] == 10 and s["mean"] == pytest.approx(np.mean(d)) and s["sd"] == pytest.approx(np.std(d, ddof=1))
    assert (s["median"], s["min"], s["max"]) == (pytest.approx(np.median(d)), -0.002, 0.005)
    iv = ext_stats.paired_interval(d)
    low, high = stats.t.interval(0.95, 9, loc=np.mean(d), scale=stats.sem(d))
    assert iv["low"] == pytest.approx(low, abs=1e-15) and iv["high"] == pytest.approx(high, abs=1e-15)
    assert iv["t"] == pytest.approx(2.262157, abs=1e-6) and iv["seeds_up"] == 7 and iv["seeds_down"] == 2
    with pytest.raises(ValueError):
        ext_stats.paired_interval([0.1])


def _decision(deltas_f1, accuracy=0.0, strict=0.001):
    seeds = range(10)
    metrics = ["val_macro_f1", "val_accuracy", "strict_macro_f1", "black_grass_f1"]
    summary = pd.DataFrame([{"arm": a, "n_seeds": 10, **{f"{m}_mean": 0.9 for m in metrics}} for a in ("B0", "B1", "B2")])
    deltas = pd.DataFrame([{"arm": a, "seed": s, "val_macro_f1": deltas_f1[s] if a == "B1" else -0.01,
                            "val_accuracy": accuracy, "strict_macro_f1": strict} for a in ("B1", "B2") for s in seeds])
    return apply_selection(summary, deltas, criteria_for(CRIT10, MODEL))["verdicts"]["B1"]


def test_ten_seed_rule_needs_seven_positive_seeds_and_keeps_the_other_thresholds():
    seven = [0.006] * 7 + [-0.001] * 3
    assert _decision(seven)["qualifies"]
    six = [0.007] * 6 + [-0.001] * 4
    assert not _decision(six)["qualifies"] and not _decision(six)["tests"]["positive_seeds"]
    assert not _decision([0.0024] * 10)["tests"]["mean_gain"] and _decision([0.0025] * 10)["qualifies"]
    assert not _decision(seven, accuracy=-0.0051)["tests"]["accuracy_guard"]
    assert not _decision(seven, strict=-0.0001)["tests"]["strict_guard"]


@pytest.fixture(scope="module")
def ten_seeds(synth, tmp_path_factory):
    """Synthetic run directories for seeds 0-9: B1 is better than B0 in eight seeds, B2 equals B0."""
    root = tmp_path_factory.mktemp("ten")
    template = {a: ext.run_dir(synth["real"], MODEL, a, 3) for a in ("B0", "B1", "B2")}
    names = [c for c, _ in sorted(json.loads((template["B0"] / "split_manifest.json").read_text())["class_to_idx"].items(), key=lambda kv: kv[1])]
    runs = {}
    for arm, src in template.items():
        runs[arm] = {}
        for seed in range(10):
            d = root / arm / f"seed{seed}"
            shutil.copytree(src, d)
            p = pd.read_csv(d / "val_predictions.csv")
            p["pred"] = p["true"]
            wrong = 3 if (arm != "B1" or seed >= 8) else 1
            for i in range(wrong):
                p.loc[i, "pred"] = names[(names.index(p.loc[i, "true"]) + 1) % len(names)]
            p.to_csv(d / "val_predictions.csv", index=False)
            m = json.loads((d / "metrics.json").read_text())
            y = p["true"].map(names.index).to_numpy(); q = p["pred"].map(names.index).to_numpy()
            from sklearn.metrics import f1_score

            m.update(seed=seed, val_accuracy=float((y == q).mean()),
                     val_macro_f1=float(f1_score(y, q, labels=range(len(names)), average="macro", zero_division=0)))
            (d / "metrics.json").write_text(json.dumps(m))
            runs[arm][seed] = d
    return runs


def test_ten_seed_analysis(synth, ten_seeds):
    result = ext_stats.analyse({MODEL: ten_seeds}, synth["subset"], synth["splits"] / "train.csv", CRIT, CRIT10)
    d = result["descriptive"]
    row = d[(d.arm == "B1") & (d.seed_set == "all_0-9") & (d.metric == "val_accuracy")].iloc[0]
    n_val = synth["man"]["n_val"]
    assert row.n == 10 and row["mean"] == pytest.approx(1 - (8 * 1 + 2 * 3) / 10 / n_val)
    assert (row["min"], row["max"]) == (pytest.approx(1 - 3 / n_val), pytest.approx(1 - 1 / n_val))
    iv = result["intervals"].set_index(["arm", "seed_set", "metric"])
    assert iv.loc[("B1", "all_0-9", "val_accuracy"), "seeds_up"] == 8
    assert iv.loc[("B1", "all_0-9", "val_accuracy"), "mean"] == pytest.approx(8 * 2 / n_val / 10)
    assert iv.loc[("B1", "new_3-9", "val_accuracy"), "n"] == 7 and iv.loc[("B1", "original_0-2", "val_accuracy"), "n"] == 3
    assert iv.loc[("B2", "all_0-9", "val_accuracy"), "mean"] == 0 and iv.loc[("B2", "all_0-9", "val_accuracy"), "high"] == 0
    decisions = {x["seed_set"]: x for x in result["decisions"]}
    assert decisions["all_0-9"]["decided"] and decisions["all_0-9"]["selected"] == "B1"
    assert decisions["original_0-2"]["criteria"]["min_positive_seeds"] == 2
    assert decisions["all_0-9"]["criteria"]["min_positive_seeds"] == 7
    pc = result["per_class"]
    assert set(pc.metric) == {"precision", "recall", "f1"} and pc.n.max() == 10
    table = ext_stats.comparison_table(result)
    r = table[(table.arm == "B1") & (table.metric == "val_accuracy")].iloc[0]
    assert (r.n_3, r.n_new7, r.n_10) == (3, 7, 10) and bool(r.qualifies_10)
    assert "not preregistered" in ext_stats.markdown(result)


def test_no_decision_on_missing_seeds(synth, ten_seeds):
    partial = {a: {s: d for s, d in v.items() if not (a == "B2" and s == 7)} for a, v in ten_seeds.items()}
    with pytest.raises(ValueError, match="B2 seed 7"):
        ext_stats.analyse({MODEL: partial}, synth["subset"], synth["splits"] / "train.csv", CRIT, CRIT10)
    result = ext_stats.analyse({MODEL: partial}, synth["subset"], synth["splits"] / "train.csv", CRIT, CRIT10,
                               require_complete=False)
    decisions = {x["seed_set"]: x for x in result["decisions"]}
    assert decisions["original_0-2"]["decided"] and not decisions["all_0-9"]["decided"]
    assert "INCOMPLETE" in ext_stats.markdown(result)


def test_extension_dirs_accept_only_unchanged_marked_runs(fake, tmp_path):
    fake(tmp_path / "out", {("B2", 5): "fail"})
    found = ext_stats.extension_dirs([tmp_path / "out"], MODEL)
    assert {a: sorted(v) for a, v in found.items()} == {"B0": [4, 5], "B1": [4, 5], "B2": [4]}
    d = found["B0"][4]
    (d / "metrics.json").write_text((d / "metrics.json").read_text() + " ")
    assert sorted(ext_stats.extension_dirs([tmp_path / "out"], MODEL)["B0"]) == [5]


def test_original_dirs_point_to_the_original_runs():
    dirs = ext_stats.original_dirs("/backup", "convnext_tiny")
    assert set(dirs) == {"C0", "B3", "B4"} and set(dirs["C0"]) == {0, 1, 2}
    assert "phase2b_e3_e4" in str(dirs["C0"][0]) and "phase3_convnext_tiny" in str(dirs["B4"][2])
    assert str(dirs["B4"][2]).endswith("runs/B4/convnext_tiny/lr0.0001_seed2")
