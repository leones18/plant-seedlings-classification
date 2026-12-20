"""Phase-1 verification logic with controlled (mocked) CPU and GPU hosts.

The real hardware never matters here: environment_info() is called with
torch.cuda mocked, and all other inputs are small synthetic files.
"""
import json

import pytest
import torch

from plant_seedlings.utils.env import environment_info
from plant_seedlings.verification import junit_summary, overall_status, run_checks, write_report

V1, V2 = "a" * 64, "b" * 64
PER_CLASS = [{"label": "Maize", "train": 8, "val": 2}]


@pytest.fixture
def mock_host(monkeypatch):
    def apply(gpu: bool):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2 if gpu else 0)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Tesla T4")
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91000 if gpu else None)
        return environment_info()
    return apply


def write_inputs(tmp_path, env: dict, smoke_device: str, failing_test: bool = False):
    out, splits = tmp_path / "outputs", tmp_path / "splits"

    def dump(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    dump(out / "environment_check.json", {"environment": env, "n_train_images": 10, "classes_match_expected": True})
    dump(splits / "v1" / "split_manifest.json",
         {"fingerprint_sha256": V1, "n_train": 8, "n_val": 2, "per_class": PER_CLASS})
    dump(splits / "v2_grouped" / "split_manifest.json",
         {"fingerprint_sha256": V2, "n_train": 8, "n_val": 2, "per_class": PER_CLASS,
          "n_groups_crossing_before": 1, "n_groups_crossing_after": 0, "n_images_changed_side": 2})
    dup = {"train_val_exact_file_pairs": 0, "train_val_exact_pixel_pairs": 0, "train_val_near_pairs": 0,
           "val_images_with_near_duplicate_in_train": 0, "train_val_near_pairs_with_different_label": 0}
    dump(out / "duplicates_v1" / "summary.json", dup | {"train_val_near_pairs": 1})
    dump(out / "duplicates_v2" / "summary.json", dup)
    dump(out / "duplicate_review" / "summary.json",
         {"n_candidate_pairs": 1, "n_groups_size_gt1": 1, "n_images_in_groups": 2, "auto_verdicts": {},
          "label_conflicts": []})
    dump(out / "leakage" / "summary.json",
         {"size_shortcut": {"val_accuracy_from_size_only": 0.2, "val_accuracy_majority_baseline": 0.1},
          "embeddings": "skipped"})
    failure = '<failure message="x"/>' if failing_test else ""
    (out / "pytest.xml").write_text(
        f'<testsuites><testsuite tests="2" failures="{int(failing_test)}" errors="0" skipped="0">'
        f'<testcase classname="t" name="a">{failure}</testcase><testcase classname="t" name="b"/>'
        "</testsuite></testsuites>")
    dump(out / "smoke" / "run1" / "metrics.json",
         {"val_loss": 1.0, "val_accuracy": 0.5, "val_macro_f1": 0.4, "train_seconds": 3.0, "device": smoke_device,
          "split_fingerprint": V2, "n_train": 8, "n_val": 2, "epochs_run": 2})
    return out, splits


def statuses(out, splits, v2=V2):
    return {c["check"]: c["status"] for c in run_checks(out, splits, V1, v2)}


@pytest.mark.parametrize(
    "gpu, smoke_device, expected_gpu, expected_smoke",
    [
        (True, "cuda:0 (Tesla T4)", "PASS", "PASS"),  # Kaggle T4 host
        (False, "cpu", "FAIL", "FAIL"),  # laptop without CUDA
        (True, "cpu", "PASS", "FAIL"),  # GPU present but smoke forced onto CPU
    ],
)
def test_hardware_checks(tmp_path, mock_host, gpu, smoke_device, expected_gpu, expected_smoke):
    env = mock_host(gpu)
    assert env["cuda_available"] is gpu and bool(env["gpus"]) is gpu
    out, splits = write_inputs(tmp_path, env, smoke_device)
    st = statuses(out, splits)
    assert st["GPU available"] == expected_gpu
    assert st["GPU smoke test (pipeline only, NOT a result)"] == expected_smoke
    # hardware-independent checks are unaffected by the host
    assert st["Base split v1 reproduced"] == "PASS"
    assert st["v2 fingerprint pinned"] == "PASS"
    assert st["Duplicate check v2: train/val free of candidates"] == "PASS"


def test_overall_pass_on_gpu_host_and_report_files(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0 (Tesla T4)")
    checks = run_checks(out, splits, V1, V2)
    # embeddings skipped -> PENDING, everything else PASS/INFO
    assert overall_status(checks) == "PENDING"
    report = write_report(checks, out)
    assert (out / "phase1_verification.md").exists()
    assert json.loads((out / "phase1_verification.json").read_text())["overall"] == report["overall"]


def test_unpinned_fingerprint_is_pending(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    assert statuses(out, splits, v2=None)["v2 fingerprint pinned"] == "PENDING"
    assert statuses(out, splits, v2="c" * 64)["v2 fingerprint pinned"] == "FAIL"


def test_failing_unit_test_is_reported(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0", failing_test=True)
    assert statuses(out, splits)["Unit tests on Kaggle"] == "FAIL"
    s = junit_summary(out / "pytest.xml")
    assert s["passed"] == 1 and s["failed_tests"] == ["t::a"]


def test_missing_inputs_fail(tmp_path):
    st = statuses(tmp_path / "nothing", tmp_path / "nothing")
    assert st["Environment check"] == "FAIL" and st["Unit tests on Kaggle"] == "FAIL"


def test_strict_subset_must_belong_to_v2(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    meta = {"split_fingerprint": V2, "threshold": 0.95, "n_val": 2, "n_strict": 1}
    (out / "leakage" / "val_strict.json").write_text(json.dumps(meta))
    assert statuses(out, splits)["Strict val subset (no train NN above threshold)"] == "INFO"
    (out / "leakage" / "val_strict.json").write_text(json.dumps(meta | {"split_fingerprint": V1}))
    assert statuses(out, splits)["Strict val subset (no train NN above threshold)"] == "FAIL"


# --- manual verdicts in the v2 duplicate check -------------------------------------------------------
A, B, C, D = "Maize/a.png", "Maize/b.png", "Maize/c.png", "Maize/d.png"  # A, C in train; B, D in val
DUP_CHECK = "Duplicate check v2: train/val free of candidates"
ONE_SIDE = "v2: reviewed duplicates / repeat recordings on one side"


def write_v2_review(out, splits, near_pairs, reviewed, exact_file=0, label_conflicts=()):
    """near_pairs: crossing dHash pairs found in v2; reviewed: (a, b, manual_verdict) rows of the pinned list."""
    for split, files in (("train", (A, C)), ("val", (B, D))):
        rows = "".join(f"{f},Maize,0,{split}\n" for f in files)
        (splits / "v2_grouped" / f"{split}.csv").write_text("filepath,label,label_idx,split\n" + rows)
    summary = json.loads((out / "duplicates_v2" / "summary.json").read_text())
    summary |= {"train_val_near_pairs": len(near_pairs), "train_val_exact_file_pairs": exact_file}
    (out / "duplicates_v2" / "summary.json").write_text(json.dumps(summary))
    (out / "duplicates_v2" / "train_val_near.csv").write_text(
        "query_filepath,query_label,ref_filepath,ref_label,hamming\n"
        + "".join(f"{q},Maize,{r},Maize,3\n" for q, r in near_pairs))
    rev = json.loads((out / "duplicate_review" / "summary.json").read_text())
    rev["label_conflicts"] = [{"filepath_a": a, "label_a": "Maize", "filepath_b": b, "label_b": "Charlock",
                               "auto_verdict": "uncertain", "ncc": 0.5} for a, b in label_conflicts]
    (out / "duplicate_review" / "summary.json").write_text(json.dumps(rev))
    path = out.parent / "duplicate_pairs.csv"
    path.write_text("filepath_a,filepath_b,manual_verdict\n" + "".join(f"{a},{b},{v}\n" for a, b, v in reviewed))
    return path


def reviewed_statuses(out, splits, pinned):
    checks = run_checks(out, splits, V1, V2, reviewed_pairs=pinned)
    return {c["check"]: c["status"] for c in checks}, checks


def test_reviewed_not_duplicate_pair_is_exempt(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    pinned = write_v2_review(out, splits, [(B, A)], [(A, B, "not_duplicate")])  # order of the pair is irrelevant
    st, checks = reviewed_statuses(out, splits, pinned)
    assert st[DUP_CHECK] == "PASS" and st[ONE_SIDE] == "PASS"
    info = next(c for c in checks if c["check"] == "Duplicate check v2: reviewed non-duplicates across train/val")
    assert info["status"] == "INFO" and A in info["detail"] and B in info["detail"]


@pytest.mark.parametrize("verdict", ["", "duplicate", "same_scene", "unsure"])
def test_crossing_pair_without_not_duplicate_still_fails(tmp_path, mock_host, verdict):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    pinned = write_v2_review(out, splits, [(A, B)], [(A, B, verdict)])
    st, _ = reviewed_statuses(out, splits, pinned)
    assert st[DUP_CHECK] == "FAIL" and st[ONE_SIDE] == "FAIL"


def test_exemption_is_specific_to_the_reviewed_image_pair(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    # A~D is reviewed as not_duplicate, but the near pair A~B (same image A) is not
    pinned = write_v2_review(out, splits, [(A, B), (A, D)], [(A, D, "not_duplicate")])
    st, checks = reviewed_statuses(out, splits, pinned)
    assert st[DUP_CHECK] == "FAIL"
    assert "exempt as manually reviewed not_duplicate: 1, remaining: 1" in \
        next(c["detail"] for c in checks if c["check"] == DUP_CHECK)


def test_exact_duplicates_are_never_exempt(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    pinned = write_v2_review(out, splits, [(A, B)], [(A, B, "not_duplicate")], exact_file=1)
    assert reviewed_statuses(out, splits, pinned)[0][DUP_CHECK] == "FAIL"


@pytest.mark.parametrize("verdict", ["duplicate", "same_scene", "unsure", ""])
def test_repeat_recording_found_by_embeddings_must_not_cross(tmp_path, mock_host, verdict):
    # not a dHash candidate (no near pair) - only the reviewed list knows about it
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    pinned = write_v2_review(out, splits, [], [(C, D, verdict), (A, C, "duplicate")])
    st, _ = reviewed_statuses(out, splits, pinned)
    assert st[DUP_CHECK] == "PASS" and st[ONE_SIDE] == "FAIL"
    pinned = write_v2_review(out, splits, [], [(A, C, verdict)])  # same side -> fine
    assert reviewed_statuses(out, splits, pinned)[0][ONE_SIDE] == "PASS"


def test_without_reviewed_pairs_every_crossing_candidate_fails(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    write_v2_review(out, splits, [(A, B)], [(A, B, "not_duplicate")])
    st = statuses(out, splits)
    assert st[DUP_CHECK] == "FAIL" and ONE_SIDE not in st


def test_missing_or_inconsistent_review_inputs_fail(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    pinned = write_v2_review(out, splits, [(A, B)], [(A, B, "not_duplicate")])
    assert reviewed_statuses(out, splits, tmp_path / "missing.csv")[0]["Reviewed duplicate pairs"] == "FAIL"
    summary = json.loads((out / "duplicates_v2" / "summary.json").read_text())
    (out / "duplicates_v2" / "summary.json").write_text(json.dumps(summary | {"train_val_near_pairs": 2}))
    assert reviewed_statuses(out, splits, pinned)[0][DUP_CHECK] == "FAIL"


def test_label_conflicts_pass_only_when_every_pair_has_a_verdict(tmp_path, mock_host):
    out, splits = write_inputs(tmp_path, mock_host(True), "cuda:0")
    name = "Label-conflict pairs reviewed visually"
    pinned = write_v2_review(out, splits, [], [(A, C, "not_duplicate"), (B, D, "")], label_conflicts=[(A, C), (B, D)])
    assert statuses(out, splits)[name] == "PENDING"
    assert reviewed_statuses(out, splits, pinned)[0][name] == "PENDING"
    pinned = write_v2_review(out, splits, [], [(A, C, "not_duplicate"), (B, D, "unsure")],
                             label_conflicts=[(A, C), (B, D)])
    assert reviewed_statuses(out, splits, pinned)[0][name] == "PASS"
