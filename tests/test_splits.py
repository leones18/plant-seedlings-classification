import numpy as np
import pandas as pd
import pytest

from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import (
    MANIFEST,
    SplitIntegrityError,
    ensure_split,
    limit_per_class,
    load_split,
    make_split,
    save_split,
    split_fingerprint,
)


@pytest.fixture
def index_df(train_dir):
    return index_image_folder(train_dir)


def test_split_is_disjoint_and_complete(index_df):
    tr, va = make_split(index_df, val_size=0.2, seed=42)
    assert set(tr["filepath"]).isdisjoint(va["filepath"])
    assert set(tr["filepath"]) | set(va["filepath"]) == set(index_df["filepath"])
    assert len(va) == pytest.approx(0.2 * len(index_df), abs=1)


def test_split_is_stratified(index_df):
    tr, va = make_split(index_df, val_size=0.2, seed=42)
    total = index_df["label"].value_counts()
    val_counts = va["label"].value_counts().reindex(total.index, fill_value=0)
    # every class in val, each with ~20 % (+-1 image because of rounding)
    assert (val_counts >= 1).all()
    assert (abs(val_counts - 0.2 * total) <= 1.0 + 1e-9).all()


def test_split_is_deterministic_and_order_independent(index_df):
    a = make_split(index_df, seed=42)
    shuffled = index_df.sample(frac=1.0, random_state=123).reset_index(drop=True)
    b = make_split(shuffled, seed=42)
    assert split_fingerprint(*a) == split_fingerprint(*b)
    c = make_split(index_df, seed=7)
    assert split_fingerprint(*a) != split_fingerprint(*c)


def test_label_idx_consistent(index_df):
    tr, va = make_split(index_df)
    mapping = {c: i for i, c in enumerate(sorted(index_df["label"].unique()))}
    for d, name in ((tr, "train"), (va, "val")):
        assert (d["label"].map(mapping) == d["label_idx"]).all()
        assert set(d["split"]) == {name}


def test_save_load_roundtrip(index_df, train_dir, tmp_path):
    tr, va = make_split(index_df)
    manifest = save_split(tr, va, tmp_path, seed=42, val_size=0.2, train_dir=train_dir)
    tr2, va2, m2 = load_split(tmp_path, train_dir=train_dir)
    pd.testing.assert_frame_equal(tr, tr2)
    pd.testing.assert_frame_equal(va, va2)
    assert m2["fingerprint_sha256"] == manifest["fingerprint_sha256"]
    assert m2["n_train"] + m2["n_val"] == len(index_df)


def test_tampered_split_detected(index_df, tmp_path):
    tr, va = make_split(index_df)
    save_split(tr, va, tmp_path, seed=42, val_size=0.2)
    # move one validation image into train -> leakage, must be detected
    moved = va.iloc[[0]].assign(split="train")
    pd.concat([tr, moved]).to_csv(tmp_path / "train.csv", index=False)
    with pytest.raises(SplitIntegrityError):
        load_split(tmp_path)


def test_ensure_split_reuses_and_verifies(index_df, train_dir, tmp_path):
    a = ensure_split(index_df, tmp_path, seed=42, val_size=0.2, train_dir=train_dir)
    b = ensure_split(index_df, tmp_path, seed=42, val_size=0.2, train_dir=train_dir,
                     expected_fingerprint=a[2]["fingerprint_sha256"])
    assert a[2]["fingerprint_sha256"] == b[2]["fingerprint_sha256"]
    with pytest.raises(SplitIntegrityError):
        ensure_split(index_df, tmp_path, seed=1, val_size=0.2)  # config changed
    with pytest.raises(SplitIntegrityError):
        ensure_split(index_df.iloc[:-1], tmp_path, seed=42, val_size=0.2)  # data changed
    with pytest.raises(SplitIntegrityError):
        ensure_split(index_df, tmp_path, seed=42, val_size=0.2, expected_fingerprint="0" * 64)
    assert (tmp_path / MANIFEST).exists()


def test_grouped_split_keeps_groups_together(index_df):
    sorted_df = index_df.sort_values(["label", "filepath"]).reset_index(drop=True)
    groups = np.arange(len(sorted_df)) // 2  # pairs of images form a group
    tr, va = make_split(sorted_df, val_size=0.2, seed=0, groups=groups)
    g = dict(zip(sorted_df["filepath"], groups))
    assert {g[p] for p in tr["filepath"]}.isdisjoint({g[p] for p in va["filepath"]})


def test_limit_per_class(index_df):
    small = limit_per_class(index_df, 3, seed=0)
    assert small["label"].value_counts().max() == 3
    assert limit_per_class(index_df, None, seed=0) is index_df
    pd.testing.assert_frame_equal(small, limit_per_class(index_df, 3, seed=0))


def test_invalid_val_size(index_df):
    with pytest.raises(ValueError):
        make_split(index_df, val_size=1.5)
