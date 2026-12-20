"""The production configuration pins the approved split v2d, and the real validation path rejects anything else.

Uses the real files configs/base.yaml, configs/split_pin.json and splits/v2_grouped/ (read-only;
tampering happens on copies in tmp_path). Synthetic tests use tests/configs/synthetic_smoke.yaml instead.
"""
import json
import shutil

import pandas as pd
import pytest

from plant_seedlings.config import load_config
from plant_seedlings.data.splits import SplitIntegrityError, ensure_split, split_fingerprint
from plant_seedlings.verification import run_checks

from conftest import REPO_ROOT, SYNTHETIC_CFG

# approved by the project owner on 2026-11-08 after the manual review (split v2d)
APPROVED_V2D = "d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1"
PINNED_SPLIT = REPO_ROOT / "splits" / "v2_grouped"


def production_cfg(name="base.yaml"):
    return load_config(REPO_ROOT / "configs" / name)


def index_of(split_dir):
    return pd.concat([pd.read_csv(split_dir / f"{s}.csv") for s in ("train", "val")])[["filepath", "label"]]


def validate(split_dir, cfg):
    """The validation build_dataloaders() runs before every training (minus the image-file check)."""
    d = cfg["data"]
    return ensure_split(index_of(split_dir), split_dir, seed=d["split_seed"], val_size=d["val_size"],
                        expected_fingerprint=d["expected_split_fingerprint"],
                        require_existing=d["require_existing_split"])


def test_production_configs_pin_the_approved_fingerprint():
    for name in ("base.yaml", "smoke.yaml"):
        assert production_cfg(name)["data"]["expected_split_fingerprint"] == APPROVED_V2D, name
    assert production_cfg()["data"]["split_dir"] == "splits/v2_grouped"
    assert production_cfg()["data"]["require_existing_split"] is True
    assert json.loads((REPO_ROOT / "configs" / "split_pin.json").read_text())["split_fingerprint"] == APPROVED_V2D
    # the test-only config is the only place where the check is switched off
    assert load_config(SYNTHETIC_CFG)["data"]["expected_split_fingerprint"] is None


def test_pinned_split_files_have_the_approved_fingerprint():
    train, val = (pd.read_csv(PINNED_SPLIT / f"{s}.csv") for s in ("train", "val"))
    assert split_fingerprint(train, val) == APPROVED_V2D
    assert (len(train), len(val)) == (3800, 950)
    strict = pd.read_csv(REPO_ROOT / "configs" / "val_strict_subset.csv")
    assert sorted(strict.filepath) == sorted(val.filepath) and int(strict.strict.sum()) == 896
    _, _, manifest = validate(PINNED_SPLIT, production_cfg())
    assert manifest["fingerprint_sha256"] == APPROVED_V2D


def test_wrong_expected_fingerprint_is_rejected():
    cfg = production_cfg()
    cfg["data"]["expected_split_fingerprint"] = "0" * 64
    with pytest.raises(SplitIntegrityError, match="!= expected"):
        validate(PINNED_SPLIT, cfg)


@pytest.mark.parametrize("update_manifest", [False, True])
def test_modified_split_is_rejected_by_the_production_config(tmp_path, update_manifest):
    split = tmp_path / "v2_grouped"
    shutil.copytree(PINNED_SPLIT, split)
    train, val = (pd.read_csv(split / f"{s}.csv") for s in ("train", "val"))
    # move one image of the same class each way (sizes and class counts unchanged)
    t = train.index[train.label == val.label.iloc[0]][0]
    a, b = train.loc[[t]].assign(split="val"), val.iloc[[0]].assign(split="train")
    train = pd.concat([train.drop(index=t), b]).sort_values(["label", "filepath"])
    val = pd.concat([val.iloc[1:], a]).sort_values(["label", "filepath"])
    train.to_csv(split / "train.csv", index=False)
    val.to_csv(split / "val.csv", index=False)
    if update_manifest:  # even a consistently rewritten manifest does not pass the pinned fingerprint
        m = json.loads((split / "split_manifest.json").read_text())
        m["fingerprint_sha256"] = split_fingerprint(train, val)
        (split / "split_manifest.json").write_text(json.dumps(m))
    with pytest.raises(SplitIntegrityError):
        validate(split, production_cfg())


def test_verification_rejects_a_different_v2_than_the_pinned_one(tmp_path):
    manifest = json.loads((PINNED_SPLIT / "split_manifest.json").read_text())
    (tmp_path / "splits" / "v2_grouped").mkdir(parents=True)
    (tmp_path / "splits" / "v2_grouped" / "split_manifest.json").write_text(
        json.dumps(manifest | {"fingerprint_sha256": "f" * 64}))
    pinned = production_cfg()["data"]["expected_split_fingerprint"]
    checks = {c["check"]: c["status"] for c in run_checks(tmp_path / "out", tmp_path / "splits", "x", pinned)}
    assert checks["v2 fingerprint pinned"] == "FAIL"
