"""The generated Phase-4 notebooks (local check; skipped where the notebooks are not present, e.g. on Kaggle)."""
import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import pytest

from plant_seedlings import phase4 as p4
from plant_seedlings.phase3 import ARCHITECTURES

from conftest import REPO_ROOT

DIR = REPO_ROOT / "notebooks" / "phase4"
MODELS = list(ARCHITECTURES)
pytestmark = pytest.mark.skipif(not DIR.is_dir(), reason="Phase-4 notebooks not present")


def cells(path):
    nb = json.loads(path.read_text())
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def load(model):
    return cells(DIR / f"kaggle_phase4_{model}_mixup_cutmix.ipynb")


def overlay(all_cells):
    src = "\n".join(s for _, s in all_cells)
    raw = base64.b64decode(re.search(r'PATCH_B64 = "([A-Za-z0-9+/=]+)"', src)[1])
    assert hashlib.sha256(raw).hexdigest() == re.search(r'PATCH_SHA256 = "([0-9a-f]{64})"', src)[1]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {n: z.read(n) for n in z.namelist()}


@pytest.mark.parametrize("model", MODELS)
def test_code_cells_compile_and_are_unexecuted(model):
    nb = json.loads((DIR / f"kaggle_phase4_{model}_mixup_cutmix.ipynb").read_text())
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
    assert ns["ARMS"] == p4.arms_of(model) and ns["SEEDS"] == list(range(10)) and ns["DEVICE"] == "cuda"
    assert ns["BUDGET_HOURS"] <= 11 and ns["TIMEOUT_MINUTES"] > ns["ESTIMATE_MINUTES"] >= 20
    assert ns["CRITERIA_SHA256"] == hashlib.sha256((REPO_ROOT / p4.CRITERIA).read_bytes()).hexdigest()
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
    gate = next(i for i, s in enumerate(code) if "phase4_run.py gates" in s)
    run = next(i for i, s in enumerate(code) if "phase4_run.py run" in s)
    tests = next(i for i, s in enumerate(code) if "-m pytest" in s)
    assert tests < gate < run and "phase4_preflight.py" in code[gate]
    assert "check=False" not in code[gate] and "check=False" not in code[tests]  # any failed check stops before training
    after = "\n".join(code[run:])
    assert after.count("check=False") == 2 and "assert " not in after and "raise " not in after  # the session ends normally
    assert "--resume-search /kaggle/input" in code[run] and "--budget-hours {BUDGET_HOURS}" in code[run]
    assert "ALL 20 RUNS COMPLETE AND VERIFIED" in after and "outputs_p4" in code[0]


PHASE4C_ARCHIVE = REPO_ROOT / "results/phase4_do/preparation/code_before_phase4c"


def archived_before_phase4c(name: str, data: bytes) -> bool:
    """Phase 4c changed src/plant_seedlings/models/factory.py on purpose (validated classifier dropout); executed notebooks must then
    carry the copy archived before that change (byte-identical to the Phase-4b pre-run snapshot), never anything else."""
    p = PHASE4C_ARCHIVE / name
    return name == "src/plant_seedlings/models/factory.py" and p.is_file() and p.read_bytes() == data

def test_both_notebooks_carry_the_repository_code():
    a, b = overlay(load(MODELS[0])), overlay(load(MODELS[1]))
    assert a == b
    # Phase 4b changed four of these files on purpose (label smoothing with mixing, logits output); the executed Phase-4 notebooks must
    # then equal the copy archived before that change (byte-identical to the pre-run snapshot), never anything else
    archive = REPO_ROOT / "results/phase4_ls/preparation/code_before_phase4b"
    old = lambda n: archive / ("training" if "/training/" in n else "tests") / Path(n).name  # noqa: E731
    archived = lambda n, data: ("src/plant_seedlings/training/" in n or n == "tests/test_mixing.py") and old(n).is_file() and old(n).read_bytes() == data  # noqa: E731
    stale = [n for n, data in a.items() if (REPO_ROOT / n).read_bytes() != data and not archived(n, data) and not archived_before_phase4c(n, data)]
    assert not stale, f"notebooks are older than these files: {stale}"
    for needed in ("scripts/phase4_run.py", "scripts/phase4_preflight.py", "scripts/phase3_ext.py", "src/plant_seedlings/phase4.py",
                   "src/plant_seedlings/training/mixing.py", "configs/phase4/selection_criteria.yaml", "configs/phase4/a1_efficientnet_b0_mixup.yaml",
                   "configs/phase4/a4_convnext_tiny_cutmix.yaml", "configs/phase3/reference/C0_seed0.yaml", "tests/test_mixing.py", "tests/test_phase4.py"):
        assert needed in a, needed


def test_training_code_outside_the_mixing_hooks_equals_the_executed_extension_notebooks():
    """Only the three files with the optional hooks differ from the code the extension notebooks ran; models, data, configs do not."""
    new = overlay(load(MODELS[0]))
    for name in ("kaggle_phase3_ext_efficientnet_b0_seeds3-9.ipynb", "kaggle_phase3_ext_convnext_tiny_seeds3-9.ipynb"):
        path = REPO_ROOT / "notebooks" / "phase3" / "extension" / name
        if not path.is_file():
            pytest.skip("extension notebooks not present")
        old = overlay(cells(path))
        changed = sorted(n for n, data in old.items() if new.get(n) != data)
        assert changed == ["src/plant_seedlings/extension.py", "src/plant_seedlings/training/engine.py", "src/plant_seedlings/training/trainer.py"] \
            or set(changed) <= {"src/plant_seedlings/extension.py", "src/plant_seedlings/training/engine.py", "src/plant_seedlings/training/trainer.py",
                                "tests/test_phase3_ext_notebooks.py"}, changed
        assert not [n for n in changed if n.startswith(("src/plant_seedlings/data/", "src/plant_seedlings/models/", "configs/"))]
