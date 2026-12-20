"""End-to-end smoke tests on the synthetic dataset (CPU, a few seconds)."""
import json
import subprocess
import sys

import pandas as pd
import pytest

from plant_seedlings.training import fit

from conftest import REPO_ROOT, SYNTHETIC_CFG

EXPECTED_ARTIFACTS = [
    "config.yaml", "environment.json", "split_manifest.json", "history.csv", "best.pt", "metrics.json",
    "per_class_report.csv", "confusion_matrix.csv", "confusion_matrix.png", "val_predictions.csv", "curves.png",
]


@pytest.mark.slow
def test_fit_produces_all_artifacts(smoke_cfg, tmp_path):
    run_dir = fit(smoke_cfg, run_dir=tmp_path / "run", verbose=False)
    for name in EXPECTED_ARTIFACTS:
        assert (run_dir / name).exists(), name
    m = json.loads((run_dir / "metrics.json").read_text())
    for key in ("val_accuracy", "val_macro_f1", "val_loss", "train_seconds"):
        assert m[key] == m[key] and m[key] >= 0  # finite, not NaN
    assert 1 <= m["best_epoch"] <= m["epochs_run"] <= smoke_cfg["train"]["epochs"]
    hist = pd.read_csv(run_dir / "history.csv")
    assert len(hist) == m["epochs_run"]
    cm = pd.read_csv(run_dir / "confusion_matrix.csv", index_col=0)
    assert cm.shape == (12, 12) and cm.to_numpy().sum() == m["n_val"]
    preds = pd.read_csv(run_dir / "val_predictions.csv")
    assert len(preds) == m["n_val"]


@pytest.mark.slow
def test_fit_is_reproducible_on_cpu(smoke_cfg, tmp_path):
    h1 = pd.read_csv(fit(smoke_cfg, run_dir=tmp_path / "a", verbose=False) / "history.csv")
    h2 = pd.read_csv(fit(smoke_cfg, run_dir=tmp_path / "b", verbose=False) / "history.csv")
    cols = ["train_loss", "val_loss", "val_accuracy", "val_macro_f1"]
    pd.testing.assert_frame_equal(h1[cols], h2[cols])


@pytest.mark.slow
def test_scripts_run(train_dir, tmp_path):
    py = sys.executable
    scripts = REPO_ROOT / "scripts"
    split_dir = tmp_path / "splits"

    def run(*args):
        res = subprocess.run([py, *map(str, args)], capture_output=True, text=True, cwd=tmp_path)
        assert res.returncode == 0, res.stdout + res.stderr
        return res.stdout

    out = run(scripts / "make_splits.py", "--train-dir", train_dir, "--out", split_dir)
    fingerprint = out.split("fingerprint : ")[1].split()[0]
    # regenerating must give the identical split
    out2 = run(scripts / "make_splits.py", "--train-dir", train_dir, "--out", tmp_path / "splits2",
               "--expected-fingerprint", fingerprint)
    assert "[OK]" in out2
    run(scripts / "check_duplicates.py", "--train-dir", train_dir, "--split-dir", split_dir,
        "--out", tmp_path / "dup", "--workers", "1")
    summary = json.loads((tmp_path / "dup" / "summary.json").read_text())
    assert summary["split_fingerprint"] == fingerprint
    run(scripts / "check_environment.py", "--train-dir", train_dir, "--out", tmp_path / "env.json")
    run(scripts / "train.py", "--config", SYNTHETIC_CFG,
        "--set", f"data.train_dir={train_dir}", "--set", f"data.split_dir={split_dir}",
        "--set", "data.image_size=32", "--set", "device=cpu", "--set", "train.epochs=1",
        "--set", f"output.root={tmp_path / 'outputs'}")
    assert list((tmp_path / "outputs" / "smoke").glob("*/metrics.json"))


@pytest.mark.slow
def test_phase1_pipeline_with_planted_duplicates(tmp_path):
    """Rehearsal of the Kaggle notebook order on synthetic data with planted duplicates."""
    import shutil

    from PIL import Image

    from plant_seedlings.data.synthetic import make_synthetic_dataset

    root = make_synthetic_dataset(tmp_path / "data", images_per_class=10, size=48, seed=3)
    train_dir = root / "train"
    # exact copies within a class, and a rotated Maize copy filed under Charlock (label conflict)
    for cls in ("Maize", "Charlock", "Fat Hen", "Cleavers", "Sugar beet", "Black-grass"):
        for i in (0, 1):
            shutil.copy(train_dir / cls / f"img_{i:04d}.png", train_dir / cls / f"dup_{i:04d}.png")
    Image.open(train_dir / "Maize" / "img_0005.png").rotate(90, expand=True).save(
        train_dir / "Charlock" / "conflict_0000.png")

    py, scripts, out, splits = sys.executable, REPO_ROOT / "scripts", tmp_path / "outputs", tmp_path / "splits"

    def run(*args, ok=(0,)):
        res = subprocess.run([py, *map(str, args)], capture_output=True, text=True, cwd=tmp_path)
        assert res.returncode in ok, res.stdout + res.stderr
        return res.stdout

    td = ("--train-dir", train_dir)
    v1_out = run(scripts / "make_splits.py", *td, "--out", splits / "v1")
    v1_fp = v1_out.split("fingerprint : ")[1].split()[0]
    run(scripts / "check_duplicates.py", *td, "--split-dir", splits / "v1", "--out", out / "duplicates_v1",
        "--workers", "1")
    run(scripts / "review_duplicates.py", *td, "--hashes", out / "duplicates_v1" / "hashes.pkl",
        "--out", out / "duplicate_review")
    review = json.loads((out / "duplicate_review" / "summary.json").read_text())
    assert review["n_label_conflict_pairs"] == 1
    assert review["n_cross_split_pairs"] >= 1, "fixture should produce at least one crossing pair"
    assert (out / "duplicate_review" / "label_conflicts.png").exists()

    v2_out = run(scripts / "make_group_split.py", *td, "--base-split", splits / "v1",
                 "--edges", out / "duplicate_review" / "candidate_pairs.csv", "--out", splits / "v2_grouped")
    v2_fp = v2_out.split("fingerprint : ")[1].split()[0]
    assert v2_fp != v1_fp
    # regenerating v2 from the same inputs gives the identical split
    run(scripts / "make_group_split.py", *td, "--base-split", splits / "v1",
        "--edges", out / "duplicate_review" / "candidate_pairs.csv", "--out", tmp_path / "v2_again",
        "--expected-fingerprint", v2_fp)
    run(scripts / "check_duplicates.py", *td, "--split-dir", splits / "v2_grouped", "--out", out / "duplicates_v2",
        "--workers", "1")
    after = json.loads((out / "duplicates_v2" / "summary.json").read_text())
    assert after["train_val_near_pairs"] == after["train_val_exact_file_pairs"] == 0

    run(scripts / "check_leakage.py", *td, "--split-dir", splits / "v2_grouped", "--out", out / "leakage",
        "--edges", out / "duplicate_review" / "candidate_pairs.csv", "--model", "resnet18", "--image-size", "64",
        "--no-pretrained", "--workers", "0", "--device", "cpu", "--top", "8")
    run(scripts / "check_environment.py", *td, "--out", out / "environment_check.json")
    run(scripts / "train.py", "--config", SYNTHETIC_CFG,
        "--set", f"data.train_dir={train_dir}", "--set", f"data.split_dir={splits / 'v2_grouped'}",
        "--set", "data.image_size=32", "--set", "device=cpu", "--set", "train.epochs=1",
        "--set", f"output.root={out}")
    (out / "pytest.xml").write_text(
        '<testsuites><testsuite tests="3" failures="0" errors="0" skipped="0">'
        '<testcase classname="t" name="a"/><testcase classname="t" name="b"/><testcase classname="t" name="c"/>'
        "</testsuite></testsuites>")

    # The smoke run is forced onto the CPU -> overall FAIL (exit 1) is expected on every host;
    # check the individual checks instead
    run(scripts / "phase1_verification.py", "--root", out, "--splits", splits,
        "--expected-base-fingerprint", v1_fp, "--expected-split-fingerprint", v2_fp, ok=(0, 1))
    status = {c["check"]: c["status"] for c in
              json.loads((out / "phase1_verification.json").read_text())["checks"]}
    assert status["Base split v1 reproduced"] == "PASS"
    assert status["v2: no duplicate group crosses train/val"] == "PASS"
    assert status["v2: sizes and per-class counts equal v1"] == "PASS"
    assert status["v2 fingerprint pinned"] == "PASS"
    assert status["Duplicate check v2: train/val free of candidates"] == "PASS"
    assert status["Label-conflict pairs reviewed visually"] == "PENDING"
    assert status["Unit tests on Kaggle"] == "PASS"
    # hardware-dependent: must agree with what check_environment.py observed on THIS host
    # (CPU-only laptop -> FAIL, Kaggle T4 -> PASS); both scenarios are covered with mocks
    # in test_verification.py
    env = json.loads((out / "environment_check.json").read_text())["environment"]
    has_gpu = bool(env["cuda_available"] and env["gpus"])
    assert status["GPU available"] == ("PASS" if has_gpu else "FAIL")
    # the smoke run above was forced onto the CPU -> FAIL on every host
    assert status["GPU smoke test (pipeline only, NOT a result)"] == "FAIL"
