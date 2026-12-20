"""Offline v2 computation with swap exclusions, review merge and the pin workflow (synthetic data)."""
import json
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"
NOTEBOOK = REPO_ROOT / "notebooks" / "phase1" / "kaggle_phase1.ipynb"
NOTEBOOK_CONFIG = 'EXPECTED_BASE_FINGERPRINT = "abc"\nEXPECTED_V2_FINGERPRINT = ""\nRUN_EMBEDDINGS = True\n'


def run(*args, ok=(0,), cwd=None):
    res = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=cwd)
    assert res.returncode in ok, res.stdout + res.stderr
    return res


@pytest.fixture
def workflow(train_dir, tmp_path):
    """v1 split, a crossing candidate pair + a label-conflict pair, fake embeddings, exclusions."""
    run(SCRIPTS / "make_splits.py", "--train-dir", train_dir, "--out", tmp_path / "v1")
    tr = pd.read_csv(tmp_path / "v1" / "train.csv")
    va = pd.read_csv(tmp_path / "v1" / "val.csv")
    t = tr[tr.label == "Loose Silky-bent"].filepath.tolist()
    v = va[va.label == "Loose Silky-bent"].filepath.tolist()
    m = va[va.label == "Maize"].filepath.tolist()
    pairs = pd.DataFrame({
        "filepath_a": [v[0], m[0]], "label_a": ["Loose Silky-bent", "Maize"], "split_a": ["val", "val"],
        "filepath_b": [t[0], t[1]], "label_b": ["Loose Silky-bent", "Loose Silky-bent"],
        "split_b": ["train", "train"], "method": "dhash", "hamming": [1, 4], "ncc": [0.99, 0.3],
        "mae": [0.01, 0.2], "size_a": "40x40", "size_b": "40x40", "cross_split": [True, True],
        "label_conflict": [False, True], "auto_verdict": ["likely_duplicate", "likely_false_positive"],
        "manual_verdict": "", "notes": ""})
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    files = pd.concat([tr, va]).sort_values("filepath")
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(files), 16)).astype(np.float32)
    # make the first train singleton of the class a near-copy of a val image -> must be excluded
    emb[files.filepath.tolist().index(t[2])] = emb[files.filepath.tolist().index(v[1])] + 1e-3
    np.save(tmp_path / "emb.npy", emb)
    files[["filepath", "label"]].to_csv(tmp_path / "index.csv", index=False)
    run(SCRIPTS / "build_swap_exclusions.py", "--embeddings", tmp_path / "emb.npy", "--index", tmp_path / "index.csv",
        "--out", tmp_path / "excl.csv")
    return tmp_path, (t, v, m)


def make_v2(tmp, edges, out, *extra):
    return run(SCRIPTS / "make_group_split.py", "--offline", "--base-split", tmp / "v1", "--edges", edges,
               "--swap-exclusions", tmp / "excl.csv", "--out", out, *extra)


def test_offline_v2_with_exclusions_is_reproducible(workflow):
    tmp, (t, v, _) = workflow
    excl = set(pd.read_csv(tmp / "excl.csv").filepath)
    assert {t[2], v[1]} <= excl
    fp = make_v2(tmp, tmp / "pairs.csv", tmp / "v2").stdout.split("fingerprint : ")[1].split()[0]
    make_v2(tmp, tmp / "pairs.csv", tmp / "v2_again", "--expected-fingerprint", fp)
    manifest = json.loads((tmp / "v2" / "split_manifest.json").read_text())
    assert manifest["n_groups_crossing_after"] == 0 and manifest["n_swap_exclusions"] == len(excl)
    swaps = pd.read_csv(tmp / "v2" / "split_changes.csv").query("reason == 'rebalance'")
    assert not set(swaps.filepath) & excl


def test_pin_requires_review_and_applies_only_on_request(workflow):
    tmp, _ = workflow
    make_v2(tmp, tmp / "pairs.csv", tmp / "v2")
    run(SCRIPTS / "build_strict_val_subset.py", "--split-dir", tmp / "v2", "--embeddings", tmp / "emb.npy",
        "--index", tmp / "index.csv")
    repo = tmp / "repo"
    (repo / "configs").mkdir(parents=True)
    # unpinned copy of the production config for the synthetic repo (the real file is never touched)
    base, n = re.subn(r"(?m)^(\s*expected_split_fingerprint:).*$", r"\g<1> null",
                      (REPO_ROOT / "configs" / "base.yaml").read_text())
    assert n == 1
    (repo / "configs" / "base.yaml").write_text(base)
    # minimal notebook in the same JSON layout (the code bundle for Kaggle ships without notebooks/)
    nb = repo / "notebooks" / "phase1" / "kaggle_phase1.ipynb"
    nb.parent.mkdir(parents=True)
    nb.write_text(json.dumps({"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                                         "outputs": [], "source": NOTEBOOK_CONFIG.splitlines(keepends=True)}],
                              "metadata": {}, "nbformat": 4, "nbformat_minor": 5}, indent=1))
    pin = (SCRIPTS / "pin_split.py", "--split-dir", tmp / "v2", "--swap-exclusions", tmp / "excl.csv",
           "--repo", repo)

    res = run(*pin, "--edges", tmp / "pairs.csv", "--apply", ok=(1,))
    assert "have no manual_verdict" in res.stdout and not (repo / "configs" / "split_pin.json").exists()

    review = pd.read_csv(tmp / "pairs.csv", keep_default_na=False)
    review["manual_verdict"] = ["duplicate", "not_duplicate"]
    review.to_csv(tmp / "review.csv", index=False)
    run(SCRIPTS / "apply_review.py", "--pairs", tmp / "pairs.csv", "--review", tmp / "review.csv",
        "--out", tmp / "reviewed.csv")
    # verdicts changed the edge set -> the old v2 no longer matches
    res = run(*pin, "--edges", tmp / "reviewed.csv", ok=(1,))
    assert "edges differ" in res.stdout

    out = make_v2(tmp, tmp / "reviewed.csv", tmp / "v2r").stdout
    fp = out.split("fingerprint : ")[1].split()[0]
    pin = (SCRIPTS / "pin_split.py", "--split-dir", tmp / "v2r", "--swap-exclusions", tmp / "excl.csv",
           "--repo", repo, "--edges", tmp / "reviewed.csv")
    res = run(*pin)
    assert "[DRY RUN]" in res.stdout and "expected_split_fingerprint: null" in (repo / "configs/base.yaml").read_text()
    run(*pin, "--apply")
    assert f"expected_split_fingerprint: {fp}" in (repo / "configs" / "base.yaml").read_text()
    cell = [c for c in json.loads(nb.read_text())["cells"] if "EXPECTED_V2_FINGERPRINT =" in "".join(c["source"])]
    assert f'EXPECTED_V2_FINGERPRINT = "{fp}"' in "".join(cell[0]["source"])
    for f in ("duplicate_pairs.csv", "swap_exclusions.csv", "split_pin.json"):
        assert (repo / "configs" / f).exists()
    assert json.loads((repo / "splits" / "v2_grouped" / "split_manifest.json").read_text())["fingerprint_sha256"] == fp
    run(*pin, "--apply", ok=(1,))  # refuses to overwrite without --force


@pytest.mark.skipif(not NOTEBOOK.exists(), reason="notebooks/ is not part of the Kaggle code bundle")
def test_real_notebook_has_one_pinnable_fingerprint_line():
    lines = [line for c in json.loads(NOTEBOOK.read_text())["cells"] for line in c["source"]
             if line.startswith("EXPECTED_V2_FINGERPRINT =")]
    assert len(lines) == 1
    assert NOTEBOOK.read_text().count('EXPECTED_V2_FINGERPRINT = \\"') == 1
