import shutil

import numpy as np
import pandas as pd
from PIL import Image

from plant_seedlings.data.duplicates import (
    compute_hashes,
    dihedral_dhashes,
    duplicate_groups,
    hamming_matrix,
    leakage_report,
)


def _natural_image(seed: int, size: int = 96) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(12, 12, 3))
    arr = np.kron(base, np.ones((size // 12, size // 12, 1)))  # blocky structure, not pure noise
    arr = (255 * (arr - arr.min()) / (arr.max() - arr.min())).astype(np.uint8)
    return Image.fromarray(arr)


def test_hamming_matrix():
    a = np.array([0b0000, 0b1111], dtype=np.uint64)
    b = np.array([0b0001, 0b1111, 0], dtype=np.uint64)
    assert hamming_matrix(a, b).tolist() == [[1, 4, 0], [3, 0, 4]]


def test_dihedral_hash_matches_rotation():
    img = _natural_image(0)
    h = dihedral_dhashes(img)
    h_rot = dihedral_dhashes(img.rotate(90, expand=True))
    assert len(h) == 8
    d = hamming_matrix(h, h_rot[:1]).min()
    assert d <= 2


def test_leakage_report_finds_planted_duplicates(tmp_path):
    root = tmp_path / "train"
    for cls in ("A", "B"):
        (root / cls).mkdir(parents=True)
    rows = []
    for i in range(6):
        cls = "A" if i < 3 else "B"
        _natural_image(i).save(root / cls / f"{i}.png")
        rows.append((f"{cls}/{i}.png", cls, "train"))
    # val: an exact byte copy, a rotated + re-scaled copy, and a genuinely new image
    shutil.copy(root / "A" / "0.png", root / "A" / "val_copy.png")
    _natural_image(4).rotate(180).resize((80, 80)).save(root / "B" / "val_rot.png")
    _natural_image(99).save(root / "B" / "val_new.png")
    rows += [("A/val_copy.png", "A", "val"), ("B/val_rot.png", "B", "val"), ("B/val_new.png", "B", "val")]
    df = pd.DataFrame(rows, columns=["filepath", "label", "split"])

    hashed = compute_hashes(df, root)
    tr = hashed[hashed.split == "train"].reset_index(drop=True)
    va = hashed[hashed.split == "val"].reset_index(drop=True)
    rep = leakage_report(tr, va, threshold=4)
    s = rep["summary"]
    assert s["train_val_exact_file_pairs"] == 1
    assert s["train_val_exact_pixel_pairs"] == 1
    flagged = set(rep["train_val_near"]["query_filepath"])
    assert {"A/val_copy.png", "B/val_rot.png"} <= flagged
    assert "B/val_new.png" not in flagged

    groups = duplicate_groups(hashed, threshold=4)
    g = dict(zip(hashed["filepath"], groups))
    assert g["A/0.png"] == g["A/val_copy.png"]
    assert g["B/4.png"] == g["B/val_rot.png"]
    assert g["B/val_new.png"] != g["B/4.png"]
