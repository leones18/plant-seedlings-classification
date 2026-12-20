"""The generated extension notebooks (local check; skipped where the notebooks are not present, e.g. on Kaggle)."""
import base64
import hashlib
import io
import json
import re
import zipfile

import pytest

from plant_seedlings.extension import CRITERIA, EXT_SEEDS
from plant_seedlings.phase3 import ARCHITECTURES

from conftest import REPO_ROOT

DIR = REPO_ROOT / "notebooks" / "phase3" / "extension"
MODELS = list(ARCHITECTURES)
pytestmark = pytest.mark.skipif(not DIR.is_dir(), reason="extension notebooks not present")


def cells(path):
    nb = json.loads(path.read_text())
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def load(model):
    return cells(DIR / f"kaggle_phase3_ext_{model}_seeds3-9.ipynb")


def overlay(all_cells):
    src = "\n".join(s for _, s in all_cells)
    raw = base64.b64decode(re.search(r'PATCH_B64 = "([A-Za-z0-9+/=]+)"', src)[1])
    assert hashlib.sha256(raw).hexdigest() == re.search(r'PATCH_SHA256 = "([0-9a-f]{64})"', src)[1]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {n: z.read(n) for n in z.namelist()}


@pytest.mark.parametrize("model", MODELS)
def test_code_cells_compile_and_are_unexecuted(model):
    nb = json.loads((DIR / f"kaggle_phase3_ext_{model}_seeds3-9.ipynb").read_text())
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), model, "exec")
            assert c["outputs"] == [] and c["execution_count"] is None


@pytest.mark.parametrize("model", MODELS)
def test_configuration_cell(model):
    spec = ARCHITECTURES[model]
    ns = {}
    exec(load(model)[1][1], ns)
    assert (ns["MODEL"], ns["BASELINE"], ns["LR"]) == (model, spec["baseline"], spec["lr"])
    assert ns["SEEDS"] == list(EXT_SEEDS) and ns["DEVICE"] == "cuda"
    assert ns["BUDGET_HOURS"] <= 11 and ns["TIMEOUT_MINUTES"] > ns["ESTIMATE_MINUTES"] >= 20
    assert ns["CRITERIA_SHA256"] == hashlib.sha256((REPO_ROOT / CRITERIA).read_bytes()).hexdigest()
    assert ns["PROJECT"].startswith("/kaggle/tmp/") and ns["OUT"].startswith("/kaggle/working/")
    runs = REPO_ROOT / "results/kaggle_backup/phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
    if runs.is_dir():
        for s, f1 in ns["EXPECTED_BASELINE_F1"].items():
            assert json.loads((runs / model / f"lr{spec['lr']:g}_seed{s}/metrics.json").read_text())["val_macro_f1"] == f1


@pytest.mark.parametrize("model", MODELS)
def test_no_rehearsal_switch_no_submission_and_gates_before_training(model):
    code = [s for k, s in load(model) if k == "code"]
    text = "\n".join(s for s in code if "PATCH_B64" not in s[:600])
    assert "--report-only" not in text and "competitions submit" not in text and "kernels push" not in text
    assert re.findall(r"--set (\S+)", text) == ["data.num_workers=4\")"]
    gate = next(i for i, s in enumerate(code) if "phase3_ext.py gates" in s)
    run = next(i for i, s in enumerate(code) if "phase3_ext.py run" in s)
    tests = next(i for i, s in enumerate(code) if "-m pytest" in s)
    assert tests < gate < run
    assert "check=False" not in code[gate] and "check=False" not in code[tests]  # any failed check stops before training
    after = "\n".join(code[run:])
    assert after.count("check=False") == 2 and "assert " not in after and "raise " not in after  # the session ends normally
    assert "--resume-search /kaggle/input" in code[run] and "--budget-hours {BUDGET_HOURS}" in code[run]


PHASE4C_ARCHIVE = REPO_ROOT / "results/phase4_do/preparation/code_before_phase4c"


def archived_before_phase4c(name: str, data: bytes) -> bool:
    """Phase 4c changed src/plant_seedlings/models/factory.py on purpose (validated classifier dropout); executed notebooks must then
    carry the copy archived before that change (byte-identical to the Phase-4b pre-run snapshot), never anything else."""
    p = PHASE4C_ARCHIVE / name
    return name == "src/plant_seedlings/models/factory.py" and p.is_file() and p.read_bytes() == data

def test_both_notebooks_carry_the_repository_code():
    a, b = overlay(load(MODELS[0])), overlay(load(MODELS[1]))
    assert a == b
    # Phase 4 changed three of these files on purpose (optional MixUp / CutMix hooks); the executed notebooks must then equal
    # the copy archived before that change, never anything else
    archive = REPO_ROOT / "results/phase4/preparation/code_before_phase4"
    stale = [n for n, data in a.items() if (REPO_ROOT / n).read_bytes() != data
             and not ((archive / n).is_file() and (archive / n).read_bytes() == data) and not archived_before_phase4c(n, data)]
    assert not stale, f"notebooks are older than these files: {stale}"
    for needed in ("scripts/phase3_ext.py", "src/plant_seedlings/extension.py", CRITERIA, CRITERIA.replace(".yaml", ".sha256"),
                   "tests/test_phase3_extension.py", "configs/phase3/reference/C0_seed0.yaml", "scripts/phase3_preflight.py"):
        assert needed in a, needed


def test_training_code_and_configs_equal_the_executed_phase3_notebooks():
    new = overlay(load(MODELS[0]))
    for name in ("kaggle_phase3_efficientnet_b0_full.ipynb", "kaggle_phase3_convnext_tiny_full.ipynb"):
        path = REPO_ROOT / "notebooks" / "phase3" / name
        if not path.is_file():
            pytest.skip("executed notebooks not present")
        old = overlay(cells(path))
        changed = [n for n, data in old.items() if new.get(n) != data]
        assert not changed, f"{name}: changed since the executed run: {changed}"
        added = sorted(set(new) - set(old))
        assert not [n for n in added if n.startswith(("src/plant_seedlings/training/", "src/plant_seedlings/data/",
                                                      "src/plant_seedlings/models/"))], added
