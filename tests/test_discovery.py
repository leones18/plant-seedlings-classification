import pytest

from plant_seedlings.data.discovery import (
    ENV_VAR,
    EXPECTED_CLASSES,
    build_class_mapping,
    class_distribution,
    index_image_folder,
    resolve_train_dir,
)

from conftest import COUNTS


def test_index_counts_and_classes(train_dir):
    df = index_image_folder(train_dir)
    assert len(df) == sum(COUNTS)
    assert sorted(df["label"].unique()) == sorted(EXPECTED_CLASSES)
    dist = class_distribution(df).set_index("label")["count"]
    assert dist.min() == min(COUNTS) and dist.max() == max(COUNTS)


def test_index_is_sorted_and_relative(train_dir):
    df = index_image_folder(train_dir)
    assert df.equals(df.sort_values(["label", "filepath"]).reset_index(drop=True))
    assert all(not p.startswith("/") and "/" in p for p in df["filepath"])


def test_class_mapping_is_alphabetical():
    mapping = build_class_mapping(["b", "a", "c", "a"])
    assert mapping == {"a": 0, "b": 1, "c": 2}


def test_resolve_explicit_and_competition_root(train_dir):
    assert resolve_train_dir(train_dir) == train_dir.resolve()
    assert resolve_train_dir(train_dir.parent) == train_dir.resolve()


def test_resolve_env_var(train_dir, isolated_discovery, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(train_dir))
    assert resolve_train_dir(None) == train_dir.resolve()


def test_resolve_missing_raises(tmp_path, isolated_discovery):
    with pytest.raises(FileNotFoundError):
        resolve_train_dir(tmp_path / "nope")


def test_isolation_hides_real_kaggle_mount(isolated_discovery):
    from plant_seedlings.data import discovery

    assert all(str(p).startswith(str(isolated_discovery)) for p in discovery.kaggle_candidates())


@pytest.mark.parametrize(
    "layout",
    [
        ("competitions", "plant-seedlings-classification"),  # current Kaggle mount
        ("plant-seedlings-classification",),  # classic Kaggle mount
        ("some-user", "copy-of-seedlings", "data"),  # unknown mount -> breadth-first search
    ],
)
def test_autodetect_kaggle_layouts(isolated_discovery, layout):
    from plant_seedlings.data.synthetic import make_synthetic_dataset

    root = isolated_discovery.joinpath(*layout)
    make_synthetic_dataset(root, images_per_class=1, n_test=0)
    assert resolve_train_dir(None) == (root / "train").resolve()


def test_explicit_path_beats_kaggle_mount(train_dir, isolated_discovery):
    from plant_seedlings.data.synthetic import make_synthetic_dataset

    make_synthetic_dataset(isolated_discovery / "plant-seedlings-classification", images_per_class=1, n_test=0)
    assert resolve_train_dir(train_dir) == train_dir.resolve()


def test_unexpected_classes_warn(tmp_path):
    from plant_seedlings.data.synthetic import make_synthetic_dataset

    make_synthetic_dataset(tmp_path, images_per_class=2, class_names=("A", "B"), n_test=0)
    with pytest.warns(UserWarning, match="differ"):
        index_image_folder(tmp_path / "train")
