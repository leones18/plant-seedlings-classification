"""The generated Phase-4c notebooks (local check; skipped where the notebooks are not present, e.g. on Kaggle)."""
import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile

import pytest

from plant_seedlings import phase4do as p4do
from plant_seedlings.phase3 import ARCHITECTURES

from conftest import REPO_ROOT

DIR = REPO_ROOT / "notebooks" / "phase4_do"
LAUNCH = REPO_ROOT / "results" / "phase4_do" / "launch"
BASE = REPO_ROOT / "results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/plant-seedlings-ml-project"
MODELS = list(ARCHITECTURES)
NAMES = {"efficientnet_b0": "kaggle_phase4do_efficientnet_b0_cutmix_dropout.ipynb", "convnext_tiny": "kaggle_phase4do_convnext_tiny_dropout.ipynb"}
pytestmark = pytest.mark.skipif(not DIR.is_dir(), reason="Phase-4c notebooks not present")


def cells(path):
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(path.read_text())["cells"]]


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
    assert len(nb["cells"]) == 9 and [c["id"] for c in nb["cells"]] == [f"p4do-{i:02d}" for i in range(9)]
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), model, "exec")
            assert c["outputs"] == [] and c["execution_count"] is None


@pytest.mark.parametrize("model", MODELS)
def test_configuration_cell(model):
    spec = ARCHITECTURES[model]
    ns = {}
    exec(load(model)[1][1], ns)
    assert (ns["MODEL"], ns["BASELINE"], ns["REFERENCE"], ns["LR"]) == (model, spec["baseline"], p4do.reference_of(model), spec["lr"])
    assert ns["ARMS"] == p4do.arms_of(model) and ns["SEEDS"] == list(range(10)) and ns["DEVICE"] == "cuda"
    assert ns["BUDGET_HOURS"] <= 11 and ns["TIMEOUT_MINUTES"] > ns["ESTIMATE_MINUTES"] >= 20
    assert ns["CRITERIA_SHA256"] == hashlib.sha256((REPO_ROOT / p4do.CRITERIA).read_bytes()).hexdigest()
    assert ns["PROJECT"].startswith("/kaggle/tmp/") and ns["OUT"] == "/kaggle/working/outputs_p4do"
    runs = REPO_ROOT / "results/kaggle_backup/phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
    if runs.is_dir():
        for s, f1 in ns["EXPECTED_BASELINE_F1"].items():
            assert json.loads((runs / model / f"lr{spec['lr']:g}_seed{s}/metrics.json").read_text())["val_macro_f1"] == f1


@pytest.mark.parametrize("model", MODELS)
def test_header_names_the_probabilities_the_placement_and_the_unretrained_reference(model):
    header = " ".join(load(model)[0][1].split())
    a1, a2 = p4do.arms_of(model)
    assert f"**{a1}** (classifier dropout p = {p4do.DROPOUT[a1]:g})" in header and f"**{a2}** (p = {p4do.DROPOUT[a2]:g})" in header
    assert p4do.reference_of(model) in header and "**not retrained**" in header and "20 runs" in header
    assert ("head.drop" in header) == (model == "convnext_tiny") and "no MC dropout" in header and "stochastic depth stays 0" in header


@pytest.mark.parametrize("model", MODELS)
def test_no_rehearsal_switch_no_submission_gates_before_training_no_reference_recovery(model):
    code = [s for k, s in load(model) if k == "code"]
    text = "\n".join(s for s in code if "PATCH_B64" not in s)
    assert "--report-only" not in text and "competitions submit" not in text and "kernels push" not in text
    assert "reflogits" not in text and "--reference-search" not in text and "phase4ls_" not in text
    assert re.findall(r"--set (\S+)", text) == ["data.num_workers=4\")"]
    gate = next(i for i, s in enumerate(code) if "phase4do_run.py gates" in s)
    run = next(i for i, s in enumerate(code) if "phase4do_run.py run" in s)
    tests = next(i for i, s in enumerate(code) if "-m pytest" in s)
    assert tests < gate < run
    g = code[gate]
    assert g.index("phase4do_run.py gates") < g.index("phase4do_preflight.py")
    assert "check=False" not in g and "check=False" not in code[tests]
    assert "test_dropout.py" in code[tests] and "test_phase4do.py" in code[tests] and "configs/phase4_do/selection_criteria.yaml" in code[tests]
    after = "\n".join(code[run:])
    assert after.count("check=False") == 2 and "assert " not in after and "raise " not in after
    assert "--resume-search /kaggle/input" in code[run] and "--budget-hours {BUDGET_HOURS}" in code[run]
    assert "ALL 20 RUNS COMPLETE AND VERIFIED" in after and "outputs_p4do" in after + code[0] and "phase4do_{MODEL}_results.zip" in after


def test_both_notebooks_carry_the_repository_code():
    a, b = overlay(load(MODELS[0])), overlay(load(MODELS[1]))
    assert a == b
    stale = [n for n, data in a.items() if (REPO_ROOT / n).read_bytes() != data]
    assert not stale, f"notebooks are older than these files: {stale}"
    for needed in ("scripts/phase4do_run.py", "scripts/phase4do_preflight.py", "scripts/phase4_preflight.py", "scripts/phase3_ext.py",
                   "src/plant_seedlings/phase4do.py", "src/plant_seedlings/phase4ls.py", "src/plant_seedlings/models/factory.py",
                   "configs/phase4_do/selection_criteria.yaml", "configs/phase4_do/d1_efficientnet_b0_cutmix_do020.yaml",
                   "configs/phase4_do/d4_convnext_tiny_do040.yaml", "configs/phase4/a2_efficientnet_b0_cutmix.yaml", "configs/phase3/reference/C0_seed0.yaml",
                   "configs/phase4_ls/selection_criteria.yaml", "tests/test_dropout.py", "tests/test_phase4do.py"):
        assert needed in a, needed


def test_against_the_phase4b_notebooks_only_the_factory_and_new_files_differ():
    new = overlay(load(MODELS[0]))
    path = REPO_ROOT / "notebooks/phase4_ls/kaggle_phase4ls_efficientnet_b0_cutmix_ls.ipynb"
    if not path.is_file():
        pytest.skip("Phase-4b notebooks not present")
    old = overlay(cells(path))
    changed = sorted(n for n, data in old.items() if n in new and new[n] != data)
    assert {n for n in old if n not in new} <= {"scripts/phase4ls_run.py", "scripts/phase4ls_preflight.py", "tests/test_label_smoothing.py",
                                                "tests/test_phase4ls.py", "src/plant_seedlings/phase4ls_reference.py"}  # Phase-4b only
    assert "src/plant_seedlings/models/factory.py" in changed and set(changed) <= {
        "src/plant_seedlings/models/factory.py", "tests/test_phase3_ext_notebooks.py", "tests/test_phase4_notebooks.py",
        "tests/test_phase4ls_notebooks.py"}, changed  # the factory and the archive-aware historical notebook tests only
    assert not [n for n in changed if n.startswith(("src/plant_seedlings/data/", "src/plant_seedlings/training/", "configs/"))], changed


@pytest.mark.parametrize("model", MODELS)
def test_launch_folder(model):
    meta = json.loads((LAUNCH / model / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["code_file"] == NAMES[model] and (LAUNCH / model / NAMES[model]).read_bytes() == (DIR / NAMES[model]).read_bytes()
    slug = "psc-p4do-efficientnet-b0-cutmix-dropout" if model == "efficientnet_b0" else "psc-p4do-convnext-tiny-dropout"
    assert meta["id"] == f"leonhirschpeck/{slug}" and meta["dataset_sources"] == ["leonhirschpeck/plant-seedlings-code"]
    assert meta["kernel_sources"] == ["leonhirschpeck/notebook428cc7fd3f"] and meta["competition_sources"] == ["plant-seedlings-classification"]
    assert meta["docker_image"].endswith("fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf")
    assert not any(k in json.dumps(meta).lower() for k in ("token", "password", "key\":"))
    assert (LAUNCH / "README.md").is_file() and "NOT pushed" in (LAUNCH / "README.md").read_text()


def test_the_notebooks_of_the_two_architectures_differ_only_where_they_must():
    a, b = load(MODELS[0]), load(MODELS[1])
    assert a[2] == b[2] and a[3] == b[3] and a[4] == b[4] and a[5] == b[5] and a[6] == b[6] and a[7] == b[7] and a[8] == b[8]
    assert a[1] != b[1] and a[0] != b[0]


@pytest.mark.skipif(not BASE.is_dir(), reason="dataset copy not present")
def test_the_builder_is_deterministic(tmp_path):
    # the overlay collects src/plant_seedlings/**/*.py, so files added by a later phase would enter a rebuild: build from the files
    # that existed when the notebooks were made (the Phase-4c pre-run snapshot), with their present content
    snapshot = json.loads((REPO_ROOT / "results/phase4_do/preparation/files_before_the_runs_sha256.json").read_text())
    for rel in snapshot:
        if rel.split("/")[0] in ("src", "configs", "scripts", "tests", "notebooks"):
            (tmp_path / "repo" / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "repo" / rel).write_bytes((REPO_ROOT / rel).read_bytes())
    (tmp_path / "repo/results").symlink_to(REPO_ROOT / "results")  # read only: notebook sources of the earlier Kaggle versions
    subprocess.run([sys.executable, "scripts/build_phase4do_notebook.py", "--base", str(BASE.resolve()), "--out-dir", str(tmp_path / "nb"),
                    "--launch-dir", str(tmp_path / "launch")], cwd=tmp_path / "repo", check=True, capture_output=True)
    for model, name in NAMES.items():
        assert (tmp_path / "nb" / name).read_bytes() == (DIR / name).read_bytes()
        assert (tmp_path / "launch" / model / "kernel-metadata.json").read_bytes() == (LAUNCH / model / "kernel-metadata.json").read_bytes()
