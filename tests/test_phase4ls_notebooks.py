"""The generated Phase-4b notebooks (local check; skipped where the notebooks are not present, e.g. on Kaggle)."""
import base64
import hashlib
import io
import json
import re
import zipfile

import pytest

from plant_seedlings import phase4ls as p4ls
from plant_seedlings.phase3 import ARCHITECTURES

from conftest import REPO_ROOT

DIR = REPO_ROOT / "notebooks" / "phase4_ls"
LAUNCH = REPO_ROOT / "results" / "phase4_ls" / "launch"
MODELS = list(ARCHITECTURES)
NAMES = {"efficientnet_b0": "kaggle_phase4ls_efficientnet_b0_cutmix_ls.ipynb", "convnext_tiny": "kaggle_phase4ls_convnext_tiny_ls.ipynb"}
pytestmark = pytest.mark.skipif(not DIR.is_dir(), reason="Phase-4b notebooks not present")


def cells(path):
    nb = json.loads(path.read_text())
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def load(model):
    return cells(DIR / NAMES[model])


def overlay(all_cells):
    src = "\n".join(s for _, s in all_cells)
    raw = base64.b64decode(re.search(r'PATCH_B64 = "([A-Za-z0-9+/=]+)"', src)[1])
    assert hashlib.sha256(raw).hexdigest() == re.search(r'PATCH_SHA256 = "([0-9a-f]{64})"', src)[1]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {n: z.read(n) for n in z.namelist()}


@pytest.mark.parametrize("model", MODELS)
def test_code_cells_compile_and_are_unexecuted(model):
    nb = json.loads((DIR / NAMES[model]).read_text())
    assert len(nb["cells"]) == 9 and [c["id"] for c in nb["cells"]] == [f"p4ls-{i:02d}" for i in range(9)]
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), model, "exec")
            assert c["outputs"] == [] and c["execution_count"] is None


@pytest.mark.parametrize("model", MODELS)
def test_configuration_cell(model):
    spec = ARCHITECTURES[model]
    ns = {}
    exec(load(model)[1][1], ns)
    assert (ns["MODEL"], ns["BASELINE"], ns["REFERENCE"], ns["LR"]) == (model, spec["baseline"], p4ls.reference_of(model), spec["lr"])
    assert ns["ARMS"] == p4ls.arms_of(model) and ns["SEEDS"] == list(range(10)) and ns["DEVICE"] == "cuda"
    assert ns["BUDGET_HOURS"] <= 11 and ns["TIMEOUT_MINUTES"] > ns["ESTIMATE_MINUTES"] >= 20
    assert ns["CRITERIA_SHA256"] == hashlib.sha256((REPO_ROOT / p4ls.CRITERIA).read_bytes()).hexdigest()
    assert ns["PROJECT"].startswith("/kaggle/tmp/") and ns["OUT"] == "/kaggle/working/outputs_p4ls"
    runs = REPO_ROOT / "results/kaggle_backup/phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
    if runs.is_dir():
        for s, f1 in ns["EXPECTED_BASELINE_F1"].items():
            assert json.loads((runs / model / f"lr{spec['lr']:g}_seed{s}/metrics.json").read_text())["val_macro_f1"] == f1


@pytest.mark.parametrize("model", MODELS)
def test_header_names_the_epsilons_and_the_unretrained_reference(model):
    header = " ".join(load(model)[0][1].split())
    a1, a2 = p4ls.arms_of(model)
    assert f"**{a1}** (label smoothing epsilon = {p4ls.EPSILONS[a1]:g})" in header and f"**{a2}** (epsilon = {p4ls.EPSILONS[a2]:g})" in header
    assert p4ls.reference_of(model) in header and "**not retrained**" in header and "20 runs" in header


@pytest.mark.parametrize("model", MODELS)
def test_no_rehearsal_switch_no_submission_gates_before_training(model):
    code = [s for k, s in load(model) if k == "code"]
    text = "\n".join(s for s in code if "PATCH_B64" not in s[:600])
    assert "--report-only" not in text and "competitions submit" not in text and "kernels push" not in text
    assert re.findall(r"--set (\S+)", text) == ["data.num_workers=4\")"]
    gate = next(i for i, s in enumerate(code) if "phase4ls_run.py gates" in s)
    run = next(i for i, s in enumerate(code) if "phase4ls_run.py run" in s)
    tests = next(i for i, s in enumerate(code) if "-m pytest" in s)
    assert tests < gate < run
    g = code[gate]
    assert g.index("phase4ls_run.py gates") < g.index("phase4ls_preflight.py") < g.index("phase4ls_run.py reflogits")
    assert "check=False" not in g and "check=False" not in code[tests]  # any failed check stops before training
    assert "test_label_smoothing.py" in code[tests] and "test_calibration.py" in code[tests] and "test_phase4ls.py" in code[tests]
    assert "--reference-search /kaggle/input" in g
    after = "\n".join(code[run:])
    assert after.count("check=False") == 2 and "assert " not in after and "raise " not in after  # the session ends normally
    assert "--resume-search /kaggle/input" in code[run] and "--budget-hours {BUDGET_HOURS}" in code[run]
    assert "ALL 20 RUNS COMPLETE AND VERIFIED" in after and "outputs_p4ls" in after + code[0] and "phase4ls_{MODEL}_results.zip" in after
    assert "phase3_ext.py" not in after and "phase4_run.py" not in after


PHASE4C_ARCHIVE = REPO_ROOT / "results/phase4_do/preparation/code_before_phase4c"


def archived_before_phase4c(name: str, data: bytes) -> bool:
    """Phase 4c changed src/plant_seedlings/models/factory.py on purpose (validated classifier dropout); executed notebooks must then
    carry the copy archived before that change (byte-identical to the Phase-4b pre-run snapshot), never anything else."""
    p = PHASE4C_ARCHIVE / name
    return name == "src/plant_seedlings/models/factory.py" and p.is_file() and p.read_bytes() == data

def test_both_notebooks_carry_the_repository_code():
    a, b = overlay(load(MODELS[0])), overlay(load(MODELS[1]))
    assert a == b
    stale = [n for n, data in a.items() if (REPO_ROOT / n).read_bytes() != data and not archived_before_phase4c(n, data)]
    assert not stale, f"notebooks are older than these files: {stale}"
    for needed in ("scripts/phase4ls_run.py", "scripts/phase4ls_preflight.py", "scripts/phase4_preflight.py", "scripts/phase3_ext.py", "src/plant_seedlings/phase4ls.py",
                   "src/plant_seedlings/phase4ls_reference.py", "src/plant_seedlings/calibration.py", "src/plant_seedlings/training/mixing.py",
                   "configs/phase4_ls/selection_criteria.yaml", "configs/phase4_ls/l1_efficientnet_b0_cutmix_ls005.yaml",
                   "configs/phase4_ls/l4_convnext_tiny_ls010.yaml", "configs/phase4/a2_efficientnet_b0_cutmix.yaml", "configs/phase3/reference/C0_seed0.yaml",
                   "tests/test_label_smoothing.py", "tests/test_phase4ls.py"):
        assert needed in a, needed


def test_data_models_and_earlier_configs_equal_the_executed_phase4_notebooks():
    """Against the code of the executed Phase-4 notebooks only the label-smoothing hooks, the new modules and the new files differ."""
    new = overlay(load(MODELS[0]))
    path = REPO_ROOT / "notebooks" / "phase4" / "kaggle_phase4_efficientnet_b0_mixup_cutmix.ipynb"
    if not path.is_file():
        pytest.skip("Phase-4 notebooks not present")
    src = "\n".join(s for _, s in cells(path))
    raw = base64.b64decode(re.search(r'PATCH_B64 = "([A-Za-z0-9+/=]+)"', src)[1])
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        old = {n: z.read(n) for n in z.namelist()}
    changed = sorted(n for n, data in old.items() if new.get(n) != data)
    assert not [n for n in changed if n.startswith(("src/plant_seedlings/data/", "src/plant_seedlings/models/", "configs/"))], changed
    assert set(changed) <= {"src/plant_seedlings/training/mixing.py", "src/plant_seedlings/training/engine.py", "src/plant_seedlings/training/trainer.py",
                            "src/plant_seedlings/extension.py", "tests/test_mixing.py", "tests/test_phase4.py", "tests/test_phase4_notebooks.py",
                            "scripts/phase4_run.py"}, changed  # phase4_run.py: not needed by Phase 4b


@pytest.mark.parametrize("model", MODELS)
def test_launch_folder(model):
    meta = json.loads((LAUNCH / model / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["code_file"] == NAMES[model] and (LAUNCH / model / NAMES[model]).read_bytes() == (DIR / NAMES[model]).read_bytes()
    assert meta["id"].startswith("leonhirschpeck/psc-p4ls-") and meta["dataset_sources"] == ["leonhirschpeck/plant-seedlings-code"]
    assert "leonhirschpeck/notebook428cc7fd3f" in meta["kernel_sources"] and meta["competition_sources"] == ["plant-seedlings-classification"]
    assert meta["docker_image"].endswith("fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf")
    want = "psc-p4-efficientnet-b0-mixup-cutmix" if model == "efficientnet_b0" else "psc-p3ext-convnext-tiny-seeds-3-9"
    assert f"leonhirschpeck/{want}" in meta["kernel_sources"]
    assert not any(k in json.dumps(meta).lower() for k in ("token", "password", "key\":"))


def test_the_notebooks_of_the_two_architectures_differ_only_where_they_must():
    a, b = load(MODELS[0]), load(MODELS[1])
    assert a[3] == b[3] and a[2] == b[2]  # overlay cell, patch cell
    assert a[5] == b[5] and a[6] == b[6] and a[7] == b[7] and a[8] == b[8]  # gates, run, verify, finish are generic over MODEL
    assert a[1] != b[1] and a[0] != b[0]
