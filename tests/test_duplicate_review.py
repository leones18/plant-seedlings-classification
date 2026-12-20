import shutil

import pandas as pd
import pytest

from plant_seedlings.data.duplicate_review import (
    auto_verdict,
    candidate_edges,
    pixel_similarity,
    review_edges,
    threshold_sensitivity,
)
from plant_seedlings.data.duplicates import compute_hashes, leakage_report

from test_duplicates import _natural_image


@pytest.fixture
def planted(tmp_path):
    """6 train images, val: exact copy, rotated copy with a DIFFERENT label, new image."""
    root = tmp_path / "train"
    for cls in ("A", "B"):
        (root / cls).mkdir(parents=True)
    rows = []
    for i in range(6):
        cls = "A" if i < 3 else "B"
        _natural_image(i).save(root / cls / f"{i}.png")
        rows.append((f"{cls}/{i}.png", cls, "train"))
    shutil.copy(root / "A" / "0.png", root / "A" / "val_copy.png")
    _natural_image(4).rotate(90, expand=True).resize((90, 90)).save(root / "A" / "val_conflict.png")
    _natural_image(99).save(root / "B" / "val_new.png")
    rows += [("A/val_copy.png", "A", "val"), ("A/val_conflict.png", "A", "val"), ("B/val_new.png", "B", "val")]
    df = pd.DataFrame(rows, columns=["filepath", "label", "split"])
    return root, compute_hashes(df, root)


def test_pixel_similarity_aligned_copy_vs_different():
    a = _natural_image(1)
    same = pixel_similarity(a, a.rotate(270, expand=True).transpose(0).resize((80, 80)))
    diff = pixel_similarity(a, _natural_image(2))
    assert same["ncc"] > 0.95 and same["mae"] < 0.05
    assert diff["ncc"] < same["ncc"] and diff["mae"] > same["mae"]


def test_auto_verdict_rules():
    assert auto_verdict(0.0, 1.0, "file_md5") == "identical"
    assert auto_verdict(0.99, 0.01, "dhash") == "likely_duplicate"
    assert auto_verdict(0.3, 0.2, "dhash") == "likely_false_positive"
    assert auto_verdict(0.8, 0.1, "dhash") == "uncertain"


def test_candidate_edges_and_review(planted):
    root, hashed = planted
    edges = candidate_edges(hashed, threshold=4)
    pairs = {(a, b): m for a, b, m in zip(edges["filepath_a"], edges["filepath_b"], edges["method"])}
    assert pairs[("A/0.png", "A/val_copy.png")] == "file_md5"
    assert ("A/val_conflict.png", "B/4.png") in pairs
    assert not any("val_new" in a or "val_new" in b for a, b in pairs)
    assert (edges["filepath_a"] < edges["filepath_b"]).all()

    reviewed = review_edges(edges, root)
    row = reviewed[(reviewed["filepath_a"] == "A/val_conflict.png")].iloc[0]
    assert row["label_conflict"] and row["cross_split"]
    assert row["auto_verdict"] == "likely_duplicate"
    assert (reviewed["manual_verdict"] == "").all()


def test_leakage_report_is_symmetric_superset(planted):
    _, hashed = planted
    tr = hashed[hashed.split == "train"].reset_index(drop=True)
    va = hashed[hashed.split == "val"].reset_index(drop=True)
    near = leakage_report(tr, va, threshold=4)["train_val_near"]
    edges = candidate_edges(hashed, threshold=4)
    cross = edges[edges["split_a"] != edges["split_b"]]
    assert len(near) == len(cross)


def test_threshold_sensitivity_monotone(planted):
    _, hashed = planted
    sens = threshold_sensitivity(hashed, max_threshold=10)
    assert sens["train_val_pairs"].is_monotonic_increasing
    assert sens["val_images_affected"].is_monotonic_increasing
    assert sens.loc[0, "train_val_pairs"] >= 1  # the exact copy


def test_threshold_sensitivity_matches_symmetric_detection(planted):
    _, hashed = planted
    tr = hashed[hashed.split == "train"].reset_index(drop=True)
    va = hashed[hashed.split == "val"].reset_index(drop=True)
    sens = threshold_sensitivity(hashed, max_threshold=8).set_index("threshold")
    for t in (0, 4, 8):
        rep = leakage_report(tr, va, threshold=t)["summary"]
        assert sens.loc[t, "train_val_pairs"] == rep["train_val_near_pairs"]
        assert sens.loc[t, "val_images_affected"] == rep["val_images_with_near_duplicate_in_train"]

