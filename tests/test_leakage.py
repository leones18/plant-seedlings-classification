import numpy as np
import pandas as pd
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.leakage import filename_patterns, png_metadata, size_shortcut
from plant_seedlings.data.similarity import (
    component_stats,
    components_above,
    compute_embeddings,
    exclusions_digest,
    high_similarity_images,
    strict_val_subset,
    threshold_table,
    topk_neighbors,
)
from plant_seedlings.data.transforms import build_eval_transform
from plant_seedlings.models import SimpleCNN


def test_filename_patterns():
    rep = filename_patterns(["A/0050f38b3.png", "B/abc123def.png", "B/IMG_0767_12-11.png"])
    assert rep["lowercase_hex_stems"] == 2
    assert rep["stems_with_separators"] == 1
    assert rep["stem_length_counts"] == {9: 2, 14: 1}


def test_png_metadata(tmp_path):
    info = PngInfo()
    info.add_text("CreationTime", "2016-01-01")
    Image.new("RGB", (8, 8)).save(tmp_path / "with.png", pnginfo=info)
    Image.new("RGB", (8, 8)).save(tmp_path / "without.png")
    rep = png_metadata([tmp_path / "with.png", tmp_path / "without.png"])
    assert rep["files_with_metadata"] == 1
    assert rep["metadata_keys"] == {"CreationTime": 1}


def test_size_shortcut_detects_size_cue():
    rng = np.random.default_rng(0)

    def make(n):
        lbl = rng.choice(["a", "b"], size=n)
        w = np.where(lbl == "a", 100, 400) + rng.integers(-5, 5, size=n)
        return pd.DataFrame({"label": lbl, "width": w, "height": w})

    rep = size_shortcut(make(200), make(50))
    assert rep["val_accuracy_from_size_only"] > 0.95
    assert len(rep["per_class_size"]) == 2


def test_topk_neighbors_and_exclude_self():
    emb = np.eye(4, dtype=np.float32)
    emb[1] = emb[0] * 0.8 + emb[1] * 0.6  # close to 0
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sims, idx = topk_neighbors(emb, emb, k=1, exclude_self=True)
    assert idx[0, 0] == 1 and idx[1, 0] == 0
    assert np.isclose(sims[0, 0], 0.8)
    sims_self, idx_self = topk_neighbors(emb, emb, k=1)
    assert (idx_self[:, 0] == np.arange(4)).all()


def test_components_and_stats():
    emb = np.array([[1, 0], [0.99, 0.141], [0, 1], [0.1, 0.995]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    comp = components_above(emb, list("abcd"), threshold=0.95, k=3)
    assert comp[0] == comp[1] and comp[2] == comp[3] and comp[0] != comp[2]
    stats = component_stats(comp, np.array(["train", "val", "train", "train"]), np.array(["x", "x", "y", "z"]))
    assert stats["n_components_size_gt1"] == 2
    assert stats["components_crossing_split"] == 1
    assert stats["val_images_in_crossing_components"] == 1
    assert stats["components_with_mixed_labels"] == 1


def test_threshold_table():
    nn1 = pd.DataFrame({"val_label": ["a", "a", "b"], "train_label": ["a", "b", "b"], "cosine": [0.97, 0.91, 0.5]})
    t = threshold_table(nn1, np.array([0.99, 0.5]), [0.95, 0.9]).set_index("threshold")
    assert t.loc[0.95, "val_images_with_train_nn_above"] == 1
    assert t.loc[0.9, "nn_same_label_fraction"] == 0.5
    assert t.loc[0.9, "train_images_with_other_train_nn_above_fraction"] == 0.5


def test_compute_embeddings_normalised(train_dir):
    df = index_image_folder(train_dir).head(10).assign(label_idx=0)
    model = SimpleCNN(num_classes=16)
    emb = compute_embeddings(model, df, train_dir, build_eval_transform(32, [0.5] * 3, [0.5] * 3),
                             torch.device("cpu"), batch_size=4, num_workers=0)
    assert emb.shape == (10, 16)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5)


def _unit(rows):
    e = np.asarray(rows, dtype=np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def test_high_similarity_images_and_digest():
    emb = _unit([[1, 0, 0], [1, 0.05, 0], [0, 1, 0], [0, 0, 1]])
    files, labels = ["A/a", "A/b", "B/c", "C/d"], ["A", "A", "B", "C"]
    t = high_similarity_images(emb, files, labels, threshold=0.95)
    assert t["filepath"].tolist() == ["A/a", "A/b"]
    assert t.set_index("filepath").loc["A/a", "nn_filepath"] == "A/b"
    assert exclusions_digest(["x", "y"]) == exclusions_digest(["y", "x"]) != exclusions_digest(["x"])


def test_strict_val_subset_flags_close_train_neighbours():
    emb = _unit([[1, 0, 0], [0, 1, 0], [1, 0.02, 0], [0, 0.3, 1]])
    files = ["t1", "t2", "v1", "v2"]
    train = pd.DataFrame({"filepath": ["t1", "t2"], "label": ["A", "B"]})
    val = pd.DataFrame({"filepath": ["v1", "v2"], "label": ["A", "B"]})
    s = strict_val_subset(emb, files, train, val, threshold=0.95).set_index("filepath")
    assert not s.loc["v1", "strict"] and s.loc["v1", "nn_train_filepath"] == "t1"
    assert s.loc["v2", "strict"]
