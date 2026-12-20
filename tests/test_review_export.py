"""Export of review originals (Kaggle side) and the local assignment check + review page."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from plant_seedlings.data.dataset import load_rgb
from plant_seedlings.data.duplicate_review import pixel_similarity
from plant_seedlings.data.review_export import image_name, sha256_file

from conftest import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"


def run(*args, ok=(0,)):
    res = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    assert res.returncode in ok, res.stdout + res.stderr
    return res


@pytest.fixture
def setup(train_dir, tmp_path):
    files = sorted(p.relative_to(train_dir).as_posix() for p in train_dir.rglob("*.png"))
    by_label = {}
    for f in files:
        by_label.setdefault(f.split("/")[0], []).append(f)
    maize, charlock = by_label["Maize"], by_label["Charlock"]
    index = pd.DataFrame({"filepath": files, "label": [f.split("/")[0] for f in files]})
    emb = np.random.default_rng(0).normal(size=(len(files), 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.save(tmp_path / "emb.npy", emb)
    index.to_csv(tmp_path / "index.csv", index=False)
    pos = {f: i for i, f in enumerate(files)}

    a, b = load_rgb(train_dir / maize[0]), load_rgb(train_dir / charlock[0])
    s = pixel_similarity(a, b)
    rows = [
        {"review_id": "D07", "kind": "duplicate_candidate", "filepath_a": maize[0], "filepath_b": charlock[0],
         "candidate_pair_id": 7, "hamming": 3, "ncc": s["ncc"], "mae": s["mae"], "size_a": s["size_a"],
         "size_b": s["size_b"], "cosine": ""},
        {"review_id": "D09", "kind": "duplicate_candidate", "filepath_a": maize[0], "filepath_b": maize[1],
         "candidate_pair_id": 9, "hamming": 2, **{k: v for k, v in pixel_similarity(a, load_rgb(train_dir / maize[1])).items()},
         "cosine": ""},
        {"review_id": "E01", "kind": "embedding_neighbor", "filepath_a": maize[2], "filepath_b": maize[3],
         "cosine": round(float(emb[pos[maize[2]]] @ emb[pos[maize[3]]]), 4)},
        {"review_id": "X01", "kind": "scene_check", "filepath_a": charlock[1], "filepath_b": charlock[2],
         "cosine": round(float(emb[pos[charlock[1]]] @ emb[pos[charlock[2]]]), 4)},
    ]
    pairs = pd.DataFrame(rows)
    for side in ("a", "b"):
        pairs[f"label_{side}"] = pairs[f"filepath_{side}"].str.split("/").str[0]
        pairs[f"split_v1_{side}"] = "train"
        pairs[f"split_v2b_{side}"] = "val" if side == "a" else "train"
    for col in ("auto_verdict", "prior_category", "prior_finding", "suggested_verdict", "suggested_label_action", "reasoning"):
        pairs[col] = "x"
    pairs["candidate_pair_id"] = pairs["candidate_pair_id"].astype("Int64")
    pairs.to_csv(tmp_path / "review_pairs.csv", index=False)
    table = pd.DataFrame({"pair_id": [7, 9, 11], "filepath_a": ["a", "b", "c"], "manual_verdict": "",
                          "manual_label_action": "", "notes": ""})
    table.to_csv(tmp_path / "table.csv", index=False)
    return tmp_path, pairs


def export(train_dir, tmp, out):
    return run(SCRIPTS / "render_review_originals.py", "--train-dir", train_dir, "--review-pairs", tmp / "review_pairs.csv",
               "--embeddings", tmp / "emb.npy", "--index", tmp / "index.csv", "--out", out)


def build(tmp, out, ok=(0,)):
    return run(SCRIPTS / "build_review_page.py", "--originals", out, "--review-pairs", tmp / "review_pairs.csv",
               "--review-table", tmp / "table.csv", ok=ok)


def test_export_copies_originals_byte_identical(train_dir, setup):
    tmp, pairs = setup
    out = tmp / "orig"
    export(train_dir, tmp, out)
    imgs = pd.read_csv(out / "manifest_images.csv")
    assert len(imgs) == 2 * len(pairs) and imgs["file"].is_unique
    for r in imgs.itertuples():
        assert sha256_file(out / r.file) == sha256_file(train_dir / r.filepath) == r.sha256
    name = image_name("D07", "a", pairs.loc[0, "filepath_a"])
    assert name.startswith("D07_A__Maize__") and (out / "images" / name).exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["missing"] == [] and summary["n_unique_sources"] == 7  # maize[0] is used twice


def test_build_page_passes_and_contains_all_pairs(train_dir, setup):
    tmp, pairs = setup
    out = tmp / "orig"
    export(train_dir, tmp, out)
    res = build(tmp, out)
    assert "verification: PASS" in res.stdout
    ver = json.loads((out / "verification.json").read_text())
    assert ver["overall"] == "PASS" and set(ver["pairs"]) == set(pairs.review_id)
    html = (out / "index.html").read_text()
    for rid in pairs.review_id:
        assert f'id="{rid}"' in html
    assert (out / "diff" / "D07.png").exists() and not (out / "diff" / "E01.png").exists()


def test_swapped_images_are_detected(train_dir, setup):
    tmp, pairs = setup
    out = tmp / "orig"
    export(train_dir, tmp, out)
    imgs = pd.read_csv(out / "manifest_images.csv").set_index(["review_id", "role"])
    fa, fb = out / imgs.loc[("D07", "a"), "file"], out / imgs.loc[("D07", "b"), "file"]
    tmpf = fa.with_suffix(".tmp")
    shutil.move(fa, tmpf); shutil.move(fb, fa); shutil.move(tmpf, fb)  # noqa: E702
    res = build(tmp, out, ok=(1,))
    assert "[FAIL] D07" in res.stdout and "SHA-256" in res.stdout


def test_missing_and_changed_pair_list_are_detected(train_dir, setup):
    tmp, pairs = setup
    out = tmp / "orig"
    export(train_dir, tmp, out)
    (out / pd.read_csv(out / "manifest_images.csv").loc[0, "file"]).unlink()
    swapped = pairs.copy()
    swapped.loc[swapped.review_id == "E01", ["filepath_a", "filepath_b"]] = \
        swapped.loc[swapped.review_id == "E01", ["filepath_b", "filepath_a"]].to_numpy()
    swapped.to_csv(tmp / "review_pairs.csv", index=False)
    res = build(tmp, out, ok=(1,))
    assert "Gleiche Paarliste wie lokal (Digest)" in res.stdout
    ver = json.loads((out / "verification.json").read_text())
    failed = {c["check"] for c in ver["pairs"]["E01"] if c["status"] == "FAIL"}
    assert any(c.startswith("Bild A: Quelle") for c in failed)
    assert any(c["status"] == "FAIL" and "vorhanden" in c["check"] for c in ver["pairs"]["D07"])


def test_missing_source_file_fails_export(train_dir, setup):
    tmp, pairs = setup
    pairs.loc[0, "filepath_b"] = "Charlock/does_not_exist.png"
    pairs.to_csv(tmp / "review_pairs.csv", index=False)
    res = run(SCRIPTS / "render_review_originals.py", "--train-dir", train_dir, "--review-pairs",
              tmp / "review_pairs.csv", "--out", tmp / "orig", ok=(2,))
    assert "does_not_exist" in res.stdout


@pytest.mark.skipif(not (REPO_ROOT / "configs" / "review_pairs.csv").exists(), reason="no pinned review pairs")
def test_pinned_review_pairs_are_well_formed():
    from plant_seedlings.data.discovery import EXPECTED_CLASSES

    d = pd.read_csv(REPO_ROOT / "configs" / "review_pairs.csv", keep_default_na=False)
    assert d.review_id.is_unique
    assert set(d.kind) <= {"duplicate_candidate", "embedding_neighbor", "scene_check"}
    for side in ("a", "b"):
        assert (d[f"filepath_{side}"].str.split("/").str[0] == d[f"label_{side}"]).all()
        assert set(d[f"label_{side}"]) <= set(EXPECTED_CLASSES)
    assert not (d.filepath_a == d.filepath_b).any()
    dup = d[d.kind == "duplicate_candidate"]
    assert dup.size_a.str.fullmatch(r"\d+x\d+").all() and dup.ncc.astype(float).between(-1, 1).all()
