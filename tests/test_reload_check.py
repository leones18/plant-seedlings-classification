"""Checkpoint verification of the smoke tests: bitwise integrity, evaluation conditions, logit tolerance, near-ties.
Wrong checkpoints and meaningful prediction differences must fail. End to end on synthetic data (CPU)."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from plant_seedlings.models import SimpleCNN
from plant_seedlings.reload_check import (LOGIT_TOL, MAX_MARGIN, MAX_MISMATCHES, capturing, compare_evaluations,
                                          condition_checks, model_state, passed, state_differences, write_capture)
from plant_seedlings.training import fit, trainer

from conftest import REPO_ROOT

NAMES = ["a", "b", "c"]


def test_safeguard_values():
    assert (LOGIT_TOL, MAX_MARGIN, MAX_MISMATCHES) == (0.05, 0.01, 2)


# --------------------------------------------------------------------------- integrity (bitwise)
def test_state_differences_is_bitwise_and_covers_buffers():
    torch.manual_seed(0)
    model = SimpleCNN(num_classes=3)
    a = model_state(model)
    buffers = dict(model.named_buffers())
    assert buffers and set(buffers) <= set(a) and set(dict(model.named_parameters())) <= set(a)
    assert state_differences(a, model_state(model)) == []
    weight = next(k for k, v in a.items() if v.dim() == 4)
    mean = next(k for k in buffers if k.endswith("running_mean"))
    for key in (weight, mean):  # one unit in the last place of one number is a difference
        b = {k: v.clone() for k, v in a.items()}
        flat = b[key].view(-1)
        flat[0] = torch.nextafter(flat[0], torch.tensor(float("inf")))
        assert state_differences(a, b) == [f"{key}: values differ"]
    counter = next(k for k in buffers if k.endswith("num_batches_tracked"))
    assert state_differences(a, {**a, counter: a[counter] + 1}) == [f"{counter}: values differ"]
    assert state_differences(a, {k: v for k, v in a.items() if k != weight}) == [f"{weight}: present in only one state"]
    assert len(state_differences(a, {**a, "extra": torch.zeros(1)})) == 1
    assert "float16" in state_differences(a, {**a, weight: a[weight].half()})[0]
    assert state_differences({"x": torch.tensor([float("nan")])}, {"x": torch.tensor([float("nan")])}) == []
    assert state_differences({"x": torch.tensor([0.0])}, {"x": torch.tensor([-0.0])})  # bitwise, not numerically


# --------------------------------------------------------------------------- comparing two evaluations
def _logits(n=20, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    z = rng.normal(0, 0.3, (n, 3))
    z[np.arange(n), y] += 6.0  # confident and correct
    return z, y, [f"{NAMES[c]}/img{i}.png" for i, c in enumerate(y)]


def _compare(z0, z1, y, files, strict=None):
    res = compare_evaluations(z0, z1, y, files, NAMES, set(files[2:]) if strict is None else strict)
    return res, [c["status"] == "PASS" for c in res["checks"]]  # [logits, near-ties, count]


def _tie(z0, z1, i, gap0=0.001, gap1=0.001):
    """Image i (true class y) flips from its class to the next one by a small numerical difference."""
    a, b = i % 3, (i + 1) % 3
    base = np.full(3, -6.0)
    base[a], base[b] = 1.0, 1.0
    z0[i], z1[i] = base.copy(), base.copy()
    z0[i, a] += gap0
    z1[i, b] += gap1


def test_identical_evaluations_pass():
    z, y, files = _logits()
    res, ok = _compare(z, z.copy(), y, files)
    assert all(ok) and res["mismatches"] == [] and res["max_abs_logit_difference"] == 0
    assert set(res["metrics"]["reloaded_minus_original"].values()) == {0.0} and res["n_strict"] == 18


def test_numerical_near_tie_is_identified_and_quantified():
    z0, y, files = _logits()
    z1 = z0 + np.random.default_rng(1).normal(0, 1e-4, z0.shape)
    _tie(z0, z1, 4)
    res, ok = _compare(z0, z1, y, files)
    assert all(ok)
    (m,) = res["mismatches"]
    assert (m["filepath"], m["true"], m["pred_original"], m["pred_reloaded"]) == (files[4], "b", "b", "c")
    assert 0 <= m["margin_original"] < 0.01 and 0 <= m["margin_reloaded"] < 0.01 and m["near_tie"]
    assert m["logit_gap_original"] <= 2 * m["max_logit_difference"] + 1e-12
    delta = res["metrics"]["reloaded_minus_original"]
    assert delta["accuracy"] == pytest.approx(-1 / 20) and delta["strict_accuracy"] == pytest.approx(-1 / 18)
    assert delta["macro_f1"] < 0 and delta["strict_macro_f1"] < 0


def test_impact_outside_the_strict_subset():
    z0, y, files = _logits()
    z1 = z0.copy()
    _tie(z0, z1, 0)  # img0 is not part of the strict subset
    delta = _compare(z0, z1, y, files)[0]["metrics"]["reloaded_minus_original"]
    assert delta["accuracy"] < 0 and delta["strict_accuracy"] == 0 and delta["strict_macro_f1"] == 0


def test_margin_above_limit_fails_even_within_logit_tolerance():
    z0, y, files = _logits()
    z1 = z0.copy()
    _tie(z0, z1, 3, gap0=0.045, gap1=0.0)
    _tie(z0.copy(), z1, 3, gap0=0.0, gap1=0.045)
    res, ok = _compare(z0, z1, y, files)
    assert ok[0] and not ok[1] and res["mismatches"][0]["margin_original"] >= 0.01


def test_confident_flip_fails():
    z0, y, files = _logits()
    z1 = z0.copy()
    z1[5] = z0[5][::-1]
    z1[5, 0] += 1
    res, ok = _compare(z0, z1, y, files)
    assert not ok[0] and not ok[1] and not res["mismatches"][0]["near_tie"]


def test_near_tie_with_large_logit_differences_elsewhere_fails():
    """Margin and count alone are not evidence: the logits of the two evaluations must agree."""
    z0, y, files = _logits()
    z1 = z0.copy()
    _tie(z0, z1, 4)
    z1[4, 0] += 0.5  # a third class of the same image moved a lot
    res, ok = _compare(z0, z1, y, files)
    assert ok[2] and not ok[0] and not ok[1]


def test_meaningful_logit_difference_without_any_flip_fails():
    z0, y, files = _logits()
    for change in (0.051, 0.5):
        z1 = z0.copy()
        z1[7, y[7]] += change
        res, ok = _compare(z0, z1, y, files)
        assert res["mismatches"] == [] and ok == [False, True, True]
    z1 = z0.copy()
    z1[7, y[7]] += 0.049
    assert all(_compare(z0, z1, y, files)[1])


@pytest.mark.parametrize("n_ties,allowed", [(1, True), (2, True), (3, False)])
def test_number_of_near_ties_is_limited(n_ties, allowed):
    z0, y, files = _logits()
    z1 = z0.copy()
    for i in range(n_ties):
        _tie(z0, z1, i)
    res, ok = _compare(z0, z1, y, files)
    assert len(res["mismatches"]) == n_ties and ok[:2] == [True, True] and ok[2] is allowed


def test_nan_and_wrong_shapes_fail():
    z0, y, files = _logits()
    z1 = z0.copy()
    z1[2, 0] = np.nan
    assert not _compare(z0, z1, y, files)[1][0]
    with pytest.raises(ValueError):
        compare_evaluations(z0, z0[:-1], y, files, NAMES, set())


def test_condition_differences_fail():
    base = {"cudnn_benchmark": True, "batch_size": 32, "autocast_dtype": "float16", "model_training_mode": False}
    assert passed(condition_checks(base, dict(base)))
    for key, value in (("cudnn_benchmark", False), ("batch_size", 16), ("autocast_dtype", "float32")):
        assert not passed(condition_checks(base, {**base, key: value}))
    assert not passed(condition_checks({**base, "model_training_mode": True}, {**base, "model_training_mode": True}))
    assert not passed([])


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def runs(train_dir, tmp_path_factory):
    """Two captured runs (seeds 0, 1) and one plain run of seed 0 with the same config."""
    from plant_seedlings.config import load_config

    from conftest import SYNTHETIC_CFG

    tmp = tmp_path_factory.mktemp("reload")
    cfg = load_config(SYNTHETIC_CFG)
    cfg["data"] |= {"train_dir": str(train_dir), "split_dir": str(tmp / "splits"), "require_existing_split": False,
                    "image_size": 32, "max_samples_per_class": None}
    cfg["train"]["epochs"], cfg["device"] = 2, "cpu"
    cfg["model"] = {"name": "simple_cnn", "pretrained": False, "dropout": 0.3}
    out = {"tmp": tmp, "plain": fit(cfg, run_dir=tmp / "plain", verbose=False)}
    originals = (trainer.save_checkpoint, trainer.load_checkpoint, trainer.predict)
    for seed in (0, 1):
        with capturing() as record:
            out[seed] = fit({**cfg, "seed": cfg["seed"] + seed}, run_dir=tmp / f"run{seed}", verbose=False)
        write_capture(record, tmp / f"capture{seed}")
    assert (trainer.save_checkpoint, trainer.load_checkpoint, trainer.predict) == originals  # restored
    val = pd.read_csv(tmp / "splits" / "val.csv")
    val.assign(strict=True)[["filepath", "label", "strict"]].to_csv(tmp / "strict.csv", index=False)
    return out


def _reload(runs, run, capture, name):
    out = runs["tmp"] / name
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "phase3_reload_check.py"), "--run", str(run),
                          "--capture", str(capture), "--out", str(out), "--subset", str(runs["tmp"] / "strict.csv")],
                         capture_output=True, text=True)
    report = json.loads((out / "reload_check.json").read_text())
    return res, report, [c["check"] for c in report["checks"] if c["status"] == "FAIL"]


@pytest.mark.slow
def test_capture_does_not_change_training(runs):
    a, b = runs["plain"], runs[0]
    columns = ["train_loss", "val_loss", "val_accuracy", "val_macro_f1", "lr"]
    pd.testing.assert_frame_equal(pd.read_csv(a / "history.csv")[columns], pd.read_csv(b / "history.csv")[columns])
    pd.testing.assert_frame_equal(pd.read_csv(a / "val_predictions.csv"), pd.read_csv(b / "val_predictions.csv"))
    load = lambda d: torch.load(d / "best.pt", map_location="cpu", weights_only=False)["model_state"]
    assert state_differences(load(a), load(b)) == []


@pytest.mark.slow
def test_reload_check_passes_for_an_intact_run(runs):
    res, report, failed = _reload(runs, runs[0], runs["tmp"] / "capture0", "ok")
    assert res.returncode == 0 and failed == [], res.stdout + res.stderr
    assert report["mismatches"] == [] and report["max_abs_logit_difference"] == 0  # CPU is deterministic
    z = np.load(runs["tmp"] / "ok" / "logits_and_probabilities.npz")
    assert z["logits_original"].shape == z["logits_reloaded"].shape == z["probabilities_reloaded"].shape
    assert len(pd.read_csv(runs["tmp"] / "ok" / "evaluations.csv")) == len(z["labels"])


def _copy(runs, name):
    return (shutil.copytree(runs[0], runs["tmp"] / name / "run"),
            shutil.copytree(runs["tmp"] / "capture0", runs["tmp"] / name / "capture"))


@pytest.mark.slow
@pytest.mark.parametrize("what", ["one_weight", "one_buffer", "other_run"])
def test_wrong_checkpoint_fails(runs, what):
    run, capture = _copy(runs, what)
    if what == "other_run":
        shutil.copy(runs[1] / "best.pt", run / "best.pt")
    else:
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        key = next(k for k, v in ck["model_state"].items()
                   if (v.dim() == 4 if what == "one_weight" else k.endswith("running_var")))
        flat = ck["model_state"][key].view(-1)
        flat[0] = torch.nextafter(flat[0], torch.tensor(float("inf")))  # far below any logit tolerance
        torch.save(ck, run / "best.pt")
    # even with a matching file hash the bitwise state comparison must fail
    info = json.loads((capture / "original.json").read_text())
    from plant_seedlings.reload_check import file_sha256
    (capture / "original.json").write_text(json.dumps({**info, "checkpoint_sha256": file_sha256(run / "best.pt")}))
    res, _, failed = _reload(runs, run, capture, f"{what}_out")
    assert res.returncode == 1
    assert "memory at save time == best.pt (bitwise)" in failed, failed
    assert "memory at save time == model loaded in this fresh process" in failed


@pytest.mark.slow
def test_changed_file_and_inconsistent_records_fail(runs):
    run, capture = _copy(runs, "records")
    pred = pd.read_csv(run / "val_predictions.csv")
    pred.loc[0, "pred"] = next(c for c in pred["true"].unique() if c != pred.loc[0, "pred"])
    pred.to_csv(run / "val_predictions.csv", index=False)
    with (run / "best.pt").open("ab") as f:
        f.write(b"x")
    info = json.loads((capture / "original.json").read_text())
    info["conditions"]["batch_size"] += 1
    (capture / "original.json").write_text(json.dumps(info))
    res, _, failed = _reload(runs, run, capture, "records_out")
    text = " | ".join(failed)
    assert res.returncode == 1
    for expected in ("SHA-256", "saved predictions", "conditions identical"):
        assert expected in text, failed


@pytest.mark.slow
def test_changed_original_logits_fail(runs):
    run, capture = _copy(runs, "logits")
    z = dict(np.load(capture / "original.npz"))
    z["logits"] = z["logits"].copy()
    z["logits"][0, 0] += 0.3
    np.savez_compressed(capture / "original.npz", **z)
    res, _, failed = _reload(runs, run, capture, "logits_out")
    assert res.returncode == 1 and any("logits agree" in f for f in failed), failed
