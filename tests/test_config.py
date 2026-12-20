import pytest

from plant_seedlings.config import apply_overrides, deep_merge, load_config

from conftest import REPO_ROOT


def test_smoke_inherits_base():
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    assert cfg["experiment_name"] == "smoke"
    assert cfg["data"]["image_size"] == 64  # overridden
    assert cfg["data"]["val_size"] == 0.2  # inherited
    assert cfg["model"]["name"] == "simple_cnn"
    assert "_base_" not in cfg


def test_overrides_parse_yaml_types():
    cfg = apply_overrides({"train": {"lr": 0.1}}, ["train.lr=0.01", "train.amp=false", "data.train_dir=null"])
    assert cfg["train"]["lr"] == 0.01
    assert cfg["train"]["amp"] is False
    assert cfg["data"]["train_dir"] is None


def test_override_rejects_bad_syntax():
    with pytest.raises(ValueError):
        apply_overrides({}, ["no_equals_sign"])


def test_deep_merge_does_not_mutate():
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"b": 5}})
    assert merged == {"a": {"b": 5, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}
