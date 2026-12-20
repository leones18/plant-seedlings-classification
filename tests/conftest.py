from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from plant_seedlings.config import load_config
from plant_seedlings.data.synthetic import make_synthetic_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
# synthetic data never matches the pinned real split -> own config with expected_split_fingerprint: null
SYNTHETIC_CFG = REPO_ROOT / "tests" / "configs" / "synthetic_smoke.yaml"
PROTECTED_DIRS = ("configs", "splits")  # pinned production config and split - tests must never change them


def _protected_state() -> dict[str, str]:
    return {str(p.relative_to(REPO_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for d in PROTECTED_DIRS if (REPO_ROOT / d).is_dir()
            for p in sorted((REPO_ROOT / d).rglob("*")) if p.is_file() and p.name != ".DS_Store"}


@pytest.fixture(scope="session", autouse=True)
def pinned_files_unchanged():
    """Fails the session if any test modified configs/ or splits/ (e.g. the pinned fingerprint)."""
    before = _protected_state()
    yield
    after = _protected_state()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    assert not changed, f"tests modified protected production files: {changed}"
# imbalanced like the real data (min 221 / max 654), scaled down
COUNTS = [6, 10, 8, 12, 6, 9, 14, 6, 11, 6, 9, 8]


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    return make_synthetic_dataset(tmp_path_factory.mktemp("data"), images_per_class=COUNTS, size=40)


@pytest.fixture(scope="session")
def train_dir(synthetic_root) -> Path:
    return synthetic_root / "train"


@pytest.fixture
def isolated_discovery(tmp_path, monkeypatch) -> Path:
    """Hide the host's real data from the auto-detection.

    On Kaggle the real competition data is mounted under /kaggle/input, so
    tests that expect "nothing found" must not see it. Redirects KAGGLE_INPUT
    to an empty temporary folder and clears the env var. Returns that folder,
    so tests can build a fake Kaggle layout inside it.
    """
    from plant_seedlings.data import discovery

    fake_input = tmp_path / "kaggle_input"
    fake_input.mkdir()
    monkeypatch.setattr(discovery, "KAGGLE_INPUT", fake_input)
    monkeypatch.delenv(discovery.ENV_VAR, raising=False)
    return fake_input


@pytest.fixture
def smoke_cfg(train_dir, tmp_path) -> dict:
    cfg = load_config(SYNTHETIC_CFG)
    cfg["data"]["train_dir"] = str(train_dir)
    cfg["data"]["split_dir"] = str(tmp_path / "splits")
    cfg["data"]["require_existing_split"] = False  # tests create their own split
    cfg["data"]["image_size"] = 32
    cfg["data"]["max_samples_per_class"] = None
    cfg["output"]["root"] = str(tmp_path / "outputs")
    cfg["device"] = "cpu"
    return cfg
