"""Phase-2 tooling on synthetic data: subset evaluation, LR choice, aggregation and the output verification.

Two small models are really trained for 2 epochs on the synthetic data (CPU, 32 px). The verification must pass for
intact runs and fail for tampered ones.
"""
import copy
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from plant_seedlings.config import load_config
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.phase2 import (collect_runs, hard_classes, overall, select_lr, summarize, top_confusions,
                                      verify_runs, write_report)
from plant_seedlings.training import fit
from plant_seedlings.training.subset_eval import evaluate_run, evaluate_subset, load_subset, manual_metrics

from conftest import REPO_ROOT, SYNTHETIC_CFG

SCRIPTS = REPO_ROOT / "scripts"
MODELS = {"simple_cnn": {"name": "simple_cnn", "pretrained": False, "dropout": 0.3},
          "resnet18": {"name": "resnet18", "pretrained": False, "dropout": 0.0},
          "efficientnet_b0": {"name": "efficientnet_b0", "pretrained": False, "dropout": 0.0},
          "convnext_tiny": {"name": "convnext_tiny", "pretrained": False, "dropout": 0.0}}


@pytest.fixture(scope="module")
def phase2(train_dir, tmp_path_factory):
    """runs/<model>/lr<lr>_seed<seed>: simple_cnn lr {1e-3, 3e-4} seed 0 + seed 1 at 3e-4; resnet18 lr 1e-3 seed 0."""
    tmp = tmp_path_factory.mktemp("phase2")
    cfg = load_config(SYNTHETIC_CFG)
    cfg["data"] |= {"train_dir": str(train_dir), "split_dir": str(tmp / "splits"), "require_existing_split": False,
                    "image_size": 32, "max_samples_per_class": None}
    cfg["train"]["epochs"] = 2
    cfg["output"]["root"] = str(tmp / "outputs")
    cfg["device"] = "cpu"
    # "pin" the synthetic split like v2d is pinned: every run must carry and reproduce this fingerprint
    d = cfg["data"]
    _, _, man = ensure_split(index_image_folder(train_dir), d["split_dir"], seed=d["split_seed"], val_size=d["val_size"],
                             train_dir=train_dir)
    d["expected_split_fingerprint"], d["require_existing_split"] = man["fingerprint_sha256"], True
    runs = tmp / "runs"
    for model, lr, seed in [("simple_cnn", 1e-3, 0), ("simple_cnn", 3e-4, 0), ("simple_cnn", 3e-4, 1),
                            ("resnet18", 1e-3, 0), ("efficientnet_b0", 1e-3, 0), ("convnext_tiny", 1e-4, 0)]:
        c = copy.deepcopy(cfg)
        c["model"], c["seed"], c["train"]["lr"], c["experiment_name"] = MODELS[model], seed, lr, model
        fit(c, run_dir=runs / model / f"lr{lr:g}_seed{seed}", verbose=False)
    manifest = json.loads((tmp / "splits" / "split_manifest.json").read_text())
    val = pd.read_csv(tmp / "splits" / "val.csv")
    strict = val[["filepath", "label"]].assign(nn_train_cos=0.5, nn_train_filepath="x", strict=True)
    strict.loc[strict.index[:3], "strict"] = False  # three val images have a close train neighbour
    strict.to_csv(tmp / "val_strict_subset.csv", index=False)
    return {"tmp": tmp, "runs": runs, "subset": tmp / "val_strict_subset.csv", "splits": tmp / "splits",
            "fp": manifest["fingerprint_sha256"], "n_train": manifest["n_train"], "n_val": manifest["n_val"]}


def verify(p, root=None, **kw):
    return verify_runs(root or p["runs"], p["fp"], p["subset"], n_train=p["n_train"], n_val=p["n_val"],
                       split_dir=p["splits"], **kw)


def failed(checks):
    return [c["check"] for c in checks if c["status"] == "FAIL"]


def test_load_subset_uses_the_strict_flag(phase2):
    subset = load_subset(phase2["subset"])
    assert len(subset) == phase2["n_val"] - 3
    assert len(load_subset(REPO_ROOT / "configs" / "val_strict_subset.csv")) == 896  # the pinned file


def test_subset_metrics_by_hand():
    pred = pd.DataFrame({"filepath": list("abcdef"), "true": ["x", "x", "y", "y", "z", "z"],
                         "pred": ["x", "y", "y", "y", "z", "x"], "prob_max": 1.0})
    names = ["x", "y", "z"]
    full = evaluate_subset(pred, set(pred.filepath), names)
    assert full["accuracy"] == pytest.approx(4 / 6) and full["recall_per_class"] == {"x": 0.5, "y": 1.0, "z": 0.5}
    sub = evaluate_subset(pred, {"a", "c", "e"}, names)  # drops the two wrong ones and one more
    assert sub["n"] == 3 and sub["accuracy"] == 1.0
    assert sub["macro_f1"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        evaluate_subset(pred, {"a", "unknown"}, names)
    mm = manual_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], 3)
    assert mm["accuracy"] == pytest.approx(4 / 6) and mm["macro_f1"] == pytest.approx(np.mean([0.5, 0.8, 2 / 3]))


def test_evaluate_run_writes_strict_metrics_and_matches_fit(phase2):
    run = phase2["runs"] / "simple_cnn" / "lr0.001_seed0"
    res = evaluate_run(run, phase2["subset"])
    m = json.loads((run / "metrics.json").read_text())
    assert res["full"]["accuracy"] == pytest.approx(m["val_accuracy"]) and res["full"]["macro_f1"] == pytest.approx(m["val_macro_f1"])
    assert res["strict"]["n"] == phase2["n_val"] - 3
    assert res["gap_accuracy"] == pytest.approx(res["full"]["accuracy"] - res["strict"]["accuracy"])
    assert (run / "strict_metrics.json").exists()


def test_select_lr_and_summary(phase2):
    runs = collect_runs(phase2["runs"], phase2["subset"])
    assert len(runs) == 6 and set(runs["model"]) == set(MODELS)
    best = runs[(runs.model == "simple_cnn") & (runs.seed == 0)].sort_values(["val_macro_f1", "lr"], ascending=[False, True])
    assert select_lr(runs, "simple_cnn") == best.iloc[0]["lr"]
    assert select_lr(runs, "resnet18") == 1e-3
    with pytest.raises(ValueError):
        select_lr(runs, "resnet18", sweep_seed=5)
    # tie -> smaller learning rate
    tied = runs.copy()
    tied.loc[tied.model == "simple_cnn", "val_macro_f1"] = 0.5
    assert select_lr(tied, "simple_cnn") == 3e-4
    summ = summarize(runs, {"simple_cnn": 3e-4, "resnet18": 1e-3})
    cnn = summ[summ.model == "simple_cnn"].iloc[0]
    assert cnn["n_seeds"] == 2 and cnn["seeds"] == "0,1" and not np.isnan(cnn["val_accuracy_std"])
    assert np.isnan(summ[summ.model == "resnet18"].iloc[0]["val_accuracy_std"])  # one seed: no std


def test_report_files(phase2):
    runs = collect_runs(phase2["runs"], phase2["subset"])
    out = phase2["tmp"] / "comparison"
    sel = {"simple_cnn": 3e-4, "resnet18": 1e-3, "efficientnet_b0": 1e-3, "convnext_tiny": 1e-4}
    md = write_report(runs, sel, out)
    for f in ("runs_table.csv", "lr_sweep.csv", "summary_by_model.csv", "per_class_recall.csv", "per_class_precision.csv",
              "top_confusions.csv", "summary.md", "comparison.png"):
        assert (out / f).is_file(), f
    text = md.read_text()
    assert all(m in text for m in MODELS) and "Strikt-Accuracy" in text and "✔" in text
    assert "Precision je Klasse" in text and "häufigste Verwechslungen" in text
    prec = pd.read_csv(out / "per_class_precision.csv", index_col=0)
    assert set(prec.columns) == set(MODELS) and prec.notna().all().all() and ((prec >= 0) & (prec <= 1)).all().all()


def test_top_confusions_count_errors_by_hand(phase2):
    runs = collect_runs(phase2["runs"], phase2["subset"])
    sel = {"simple_cnn": 3e-4}
    cm = sum(pd.read_csv(r / "confusion_matrix.csv", index_col=0) for r in map(__import__("pathlib").Path,
             runs[(runs.model == "simple_cnn") & (runs.lr == 3e-4)].run_dir)) / 2
    cls = cm.index[0]
    conf = top_confusions(runs, sel, cls, k=2)
    errors_out = float(cm.loc[cls].sum() - cm.loc[cls, cls])
    assert conf[conf.direction == "true->pred"]["mean_count"].sum() <= errors_out + 1e-9
    assert (conf["cls"] == cls).all() and (conf["other_class"] != cls).all()


def test_hard_classes_always_lists_black_grass_first():
    recall = pd.DataFrame({("a", "full"): [0.9, 0.5, 0.7, 0.99], ("a", "strict"): 1.0},
                          index=["Black-grass", "x", "y", "z"])
    assert hard_classes(recall) == ["Black-grass", "x", "y"]
    assert hard_classes(recall.rename(index={"Black-grass": "w"}), n=2) == ["x", "y"]


def test_verification_passes_for_intact_runs(phase2):
    checks = verify(phase2, expected_models=list(MODELS), expected_seeds=[0])
    assert overall(checks) == "PASS", failed(checks)
    names = " ".join(c["check"] for c in checks)
    for what in ("Split-Fingerprint", "NaN", "best.pt", "unabhängig nachgerechnet", "Konfusionsmatrix", "strikte Teilmenge",
                 "identischer Config", "identische Bedingungen"):
        assert what in names, what


def tampered(phase2, tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(phase2["runs"], root)
    return root, root / "simple_cnn" / "lr0.001_seed0"


def test_verification_detects_wrong_fingerprint(phase2):
    checks = verify_runs(phase2["runs"], "0" * 64, phase2["subset"], n_train=phase2["n_train"], n_val=phase2["n_val"],
                         split_dir=phase2["splits"])
    assert any("Split-Fingerprint" in c for c in failed(checks))


def test_verification_detects_changed_prediction(phase2, tmp_path):
    root, run = tampered(phase2, tmp_path)
    pred = pd.read_csv(run / "val_predictions.csv")
    pred.loc[0, "pred"] = next(c for c in pred["true"].unique() if c != pred.loc[0, "pred"])
    pred.to_csv(run / "val_predictions.csv", index=False)
    assert any("nachgerechnet" in c or "Konfusionsmatrix" in c for c in failed(verify(phase2, root)))


def test_verification_detects_missing_checkpoint_and_nan(phase2, tmp_path):
    root, run = tampered(phase2, tmp_path)
    (run / "best.pt").unlink()
    assert any("alle Artefakte" in c for c in failed(verify(phase2, root)))
    root2, run2 = tampered(phase2, tmp_path / "b")
    hist = pd.read_csv(run2 / "history.csv")
    hist.loc[0, "val_loss"] = np.nan
    hist.to_csv(run2 / "history.csv", index=False)
    assert any("NaN" in c for c in failed(verify(phase2, root2)))


def test_verification_detects_capped_or_different_conditions(phase2, tmp_path):
    root, run = tampered(phase2, tmp_path)
    cfg_text = (run / "config.yaml").read_text().replace("max_samples_per_class: null", "max_samples_per_class: 5")
    (run / "config.yaml").write_text(cfg_text)
    assert any("max_samples_per_class" in c for c in failed(verify(phase2, root)))
    root2, run2 = tampered(phase2, tmp_path / "b")
    other = root2 / "simple_cnn" / "lr0.0003_seed1"
    (other / "config.yaml").write_text((other / "config.yaml").read_text().replace("patience: 5", "patience: 3"))
    assert any("identischer Config" in c for c in failed(verify(phase2, root2)))


def test_verification_detects_val_images_in_predictions_that_are_not_pinned(phase2, tmp_path):
    root, run = tampered(phase2, tmp_path)
    pred = pd.read_csv(run / "val_predictions.csv")
    pred.loc[0, "filepath"] = "test/img_0000.png"
    pred.to_csv(run / "val_predictions.csv", index=False)
    assert any("keine Testbilder" in c for c in failed(verify(phase2, root)))


def test_scripts_aggregate_and_verify(phase2, tmp_path):
    def run(*args, ok=(0,)):
        res = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
        assert res.returncode in ok, res.stdout + res.stderr
        return res.stdout

    out = run(SCRIPTS / "aggregate_runs.py", "--runs", phase2["runs"], "--out", tmp_path / "cmp", "--subset", phase2["subset"])
    assert "selected learning rates" in out and (tmp_path / "cmp" / "summary.md").exists()
    assert run(SCRIPTS / "aggregate_runs.py", "--runs", phase2["runs"], "--subset", phase2["subset"],
               "--select-lr", "resnet18").strip() == "0.001"
    out = run(SCRIPTS / "verify_phase2.py", "--runs", phase2["runs"], "--out", tmp_path / "cmp", "--subset", phase2["subset"],
              "--split-dir", phase2["splits"], "--expected-fingerprint", phase2["fp"], "--models", "simple_cnn", "resnet18",
              "--n-train", phase2["n_train"], "--n-val", phase2["n_val"])
    assert "OVERALL PASS" in out and json.loads((tmp_path / "cmp" / "phase2_verification.json").read_text())["overall"] == "PASS"
    run(SCRIPTS / "verify_phase2.py", "--runs", phase2["runs"], "--out", tmp_path / "cmp2", "--subset", phase2["subset"],
        "--split-dir", phase2["splits"], "--expected-fingerprint", "1" * 64, "--n-train", phase2["n_train"],
        "--n-val", phase2["n_val"], ok=(1,))
    run(SCRIPTS / "evaluate_subset.py", "--run-dir", phase2["runs"] / "resnet18" / "lr0.001_seed0", "--subset", phase2["subset"])


def test_pinned_split_gate_script(train_dir, tmp_path):
    """check_pinned_split.py rejects a split that is not the pinned one (the synthetic data can never be v2d)."""
    res = subprocess.run([sys.executable, str(SCRIPTS / "check_pinned_split.py"), "--train-dir", str(train_dir)],
                         capture_output=True, text=True)
    assert res.returncode != 0
