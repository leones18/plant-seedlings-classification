"""Phase-1 verification checks over the outputs of the Kaggle notebook.

Every check is PASS / FAIL / PENDING / INFO; nothing is inferred - a missing
input file is reported as FAIL. Used by scripts/phase1_verification.py.

With `reviewed_pairs` (the pinned configs/duplicate_pairs.csv) the manual verdicts are taken into
account: a near-duplicate pair that crosses train/val is exempt only if exactly this unordered image
pair carries `manual_verdict = not_duplicate` - never by a similarity threshold, and exact file /
exact pixel duplicates are never exempt. Every other reviewed pair (duplicate, same_scene, unsure or
unreviewed) must lie on one side of the v2 split.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def junit_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    total = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    failed = [f"{c.get('classname')}::{c.get('name')}" for s in suites for c in s.iter("testcase")
              if c.find("failure") is not None or c.find("error") is not None]
    total["passed"] = total["tests"] - total["failures"] - total["errors"] - total["skipped"]
    total["failed_tests"] = failed
    return total


def read_rows(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def reviewed_verdicts(path: str | Path) -> dict[frozenset, str]:
    """Manual verdict per unordered image pair of a reviewed candidate_pairs.csv ('' = not reviewed)."""
    return {frozenset((r["filepath_a"], r["filepath_b"])): (r.get("manual_verdict") or "").strip().lower()
            for r in read_rows(Path(path)) or []}


def run_checks(root: str | Path, splits: str | Path, expected_base_fingerprint: str,
               expected_split_fingerprint: str | None = None,
               reviewed_pairs: str | Path | None = None) -> list[dict]:
    root, splits = Path(root), Path(splits)
    checks: list[dict] = []
    verdicts = None
    if reviewed_pairs is not None:
        verdicts = reviewed_verdicts(reviewed_pairs) if Path(reviewed_pairs).exists() else None
        if verdicts is None:
            checks.append({"check": "Reviewed duplicate pairs", "status": "FAIL",
                           "detail": f"{reviewed_pairs} missing"})

    def check(name, status, detail=""):
        checks.append({"check": name, "status": status, "detail": str(detail)})

    env = load_json(root / "environment_check.json")
    if env:
        e = env["environment"]
        check("GPU available", "PASS" if e["cuda_available"] and e["gpus"] else "FAIL",
              f"{e['gpus']} | torch {e['torch']} | torchvision {e['torchvision']} | timm {e['timm']}")
        check("Training images / classes", "PASS" if env.get("n_train_images") and env.get("classes_match_expected")
              else "FAIL", f"{env.get('n_train_images')} images, classes match: {env.get('classes_match_expected')}")
    else:
        check("Environment check", "FAIL", "environment_check.json missing")

    v1 = load_json(splits / "v1" / "split_manifest.json")
    if v1:
        ok = v1["fingerprint_sha256"] == expected_base_fingerprint
        check("Base split v1 reproduced", "PASS" if ok else "FAIL",
              f"{v1['fingerprint_sha256']} (train {v1['n_train']} / val {v1['n_val']})")
    else:
        check("Base split v1", "FAIL", "manifest missing")

    v2 = load_json(splits / "v2_grouped" / "split_manifest.json")
    if v2:
        check("v2: no duplicate group crosses train/val", "PASS" if v2["n_groups_crossing_after"] == 0 else "FAIL",
              f"{v2['n_groups_crossing_before']} crossing groups before -> {v2['n_groups_crossing_after']} after")
        if v1:
            same = v2["n_train"] == v1["n_train"] and v2["n_val"] == v1["n_val"] and \
                [(r["label"], r["train"], r["val"]) for r in v1["per_class"]] == \
                [(r["label"], r["train"], r["val"]) for r in v2["per_class"]]
            check("v2: sizes and per-class counts equal v1", "PASS" if same else "FAIL",
                  f"train {v2['n_train']} / val {v2['n_val']}, {v2['n_images_changed_side']} images changed side, "
                  f"{v2.get('n_swap_exclusions', 0)} swap exclusions")
        if expected_split_fingerprint:
            ok = v2["fingerprint_sha256"] == expected_split_fingerprint
            check("v2 fingerprint pinned", "PASS" if ok else "FAIL", v2["fingerprint_sha256"])
        else:
            check("v2 fingerprint pinned", "PENDING", f"new fingerprint {v2['fingerprint_sha256']} - pin it")
    else:
        check("Grouped split v2", "FAIL", "manifest missing")

    for name, sub in (("v1", "duplicates_v1"), ("v2", "duplicates_v2")):
        d = load_json(root / sub / "summary.json")
        if d is None:
            check(f"Duplicate check {name}", "FAIL", "summary missing")
            continue
        n = d["train_val_exact_file_pairs"] + d["train_val_exact_pixel_pairs"] + d["train_val_near_pairs"]
        detail = (f"exact file {d['train_val_exact_file_pairs']}, exact pixel {d['train_val_exact_pixel_pairs']}, "
                  f"near {d['train_val_near_pairs']} (val images {d['val_images_with_near_duplicate_in_train']}, "
                  f"label conflicts {d['train_val_near_pairs_with_different_label']})")
        if name == "v1":
            check("Duplicate check v1 (reference)", "INFO", detail)
            continue
        exempt = []
        if verdicts is not None and d["train_val_near_pairs"]:
            near = read_rows(root / sub / "train_val_near.csv")
            if near is None or len(near) != d["train_val_near_pairs"]:
                check("Duplicate check v2: train/val free of candidates", "FAIL",
                      f"{detail}; train_val_near.csv missing or inconsistent with summary.json")
                continue
            exempt = sorted(tuple(sorted((r["query_filepath"], r["ref_filepath"]))) for r in near
                            if verdicts.get(frozenset((r["query_filepath"], r["ref_filepath"]))) == "not_duplicate")
        remaining = n - len(exempt)
        check("Duplicate check v2: train/val free of candidates", "PASS" if remaining == 0 else "FAIL",
              f"{detail}; exempt as manually reviewed not_duplicate: {len(exempt)}, remaining: {remaining}")
        if exempt:
            check("Duplicate check v2: reviewed non-duplicates across train/val", "INFO",
                  "; ".join(f"{a} ~ {b}" for a, b in exempt))

    if verdicts is not None:
        v2_rows = [r for s in ("train", "val") for r in (read_rows(splits / "v2_grouped" / f"{s}.csv") or [])]
        side = {r["filepath"]: r["split"] for r in v2_rows}
        grouped = [tuple(sorted(p)) for p, v in verdicts.items() if v != "not_duplicate"]
        unknown = [p for p in grouped if not set(p) <= set(side)]
        crossing = [p for p in grouped if set(p) <= set(side) and side[p[0]] != side[p[1]]]
        ok = bool(v2_rows) and not unknown and not crossing
        check("v2: reviewed duplicates / repeat recordings on one side", "PASS" if ok else "FAIL",
              f"{len(grouped)} grouped pairs (duplicate, same_scene, unsure, unreviewed), "
              f"{len(verdicts) - len(grouped)} not_duplicate; crossing: {crossing[:5] or 'none'}"
              + (f"; not in split: {unknown[:5]}" if unknown else "")
              + ("" if v2_rows else "; v2 split CSVs missing"))

    rev = load_json(root / "duplicate_review" / "summary.json")
    if rev:
        check("Duplicate review", "INFO",
              f"{rev['n_candidate_pairs']} candidate pairs, {rev['n_groups_size_gt1']} groups / "
              f"{rev['n_images_in_groups']} images, auto verdicts {rev['auto_verdicts']}")
        conf = rev["label_conflicts"]
        decided = {} if verdicts is None else {
            i: verdicts.get(frozenset((c["filepath_a"], c["filepath_b"])), "") for i, c in enumerate(conf)}
        open_ = [c for i, c in enumerate(conf) if not decided.get(i)]
        check("Label-conflict pairs reviewed visually", "PENDING" if open_ else "PASS",
              "; ".join(f"{c['filepath_a']} ({c['label_a']}) ~ {c['filepath_b']} ({c['label_b']}): "
                        + (f"manual {decided[i]}" if decided.get(i) else f"{c['auto_verdict']}, ncc={c['ncc']:.2f}")
                        for i, c in enumerate(conf)) or "none")
    else:
        check("Duplicate review", "FAIL", "summary missing")

    leak = load_json(root / "leakage" / "summary.json")
    if leak:
        s = leak["size_shortcut"]
        check("Size-shortcut diagnostic", "INFO",
              f"val acc from image size only {s['val_accuracy_from_size_only']:.3f} vs. majority "
              f"{s['val_accuracy_majority_baseline']:.3f}")
        emb = leak["embeddings"]
        if isinstance(emb, dict):
            rows = {r["threshold"]: r for r in emb["thresholds"]}
            check("Same-plant diagnostic (embeddings)", "INFO",
                  f"{emb['model']}: val images with train NN cos>=0.90: "
                  f"{rows[0.9]['val_images_with_train_nn_above']}; cos>=0.95: "
                  f"{rows[0.95]['val_images_with_train_nn_above']} - visual inspection required")
        else:
            check("Same-plant diagnostic (embeddings)", "PENDING", "skipped (Internet off?)")
        strict = load_json(root / "leakage" / "val_strict.json")
        if strict:
            same = v2 is not None and strict["split_fingerprint"] == v2["fingerprint_sha256"]
            check("Strict val subset (no train NN above threshold)", "INFO" if same else "FAIL",
                  f"{strict['n_strict']}/{strict['n_val']} val images at cos < {strict['threshold']}, "
                  f"computed on v2: {same}")
    else:
        check("Leakage diagnostics", "FAIL", "summary missing")

    tests = junit_summary(root / "pytest.xml")
    if tests:
        ok = tests["failures"] == 0 and tests["errors"] == 0 and tests["tests"] > 0
        check("Unit tests on Kaggle", "PASS" if ok else "FAIL",
              f"{tests['passed']}/{tests['tests']} passed, {tests['failures']} failed, {tests['errors']} errors, "
              f"{tests['skipped']} skipped {tests['failed_tests'] or ''}")
    else:
        check("Unit tests on Kaggle", "FAIL", "pytest.xml missing")

    smoke_runs = sorted(glob.glob(str(root / "smoke" / "*" / "metrics.json")))
    if smoke_runs:
        m = json.loads(Path(smoke_runs[-1]).read_text())
        finite = all(isinstance(m[k], (int, float)) and math.isfinite(m[k])
                     for k in ("val_loss", "val_accuracy", "val_macro_f1", "train_seconds"))
        on_gpu = m["device"].startswith("cuda")
        same_split = v2 is not None and m["split_fingerprint"] == v2["fingerprint_sha256"]
        check("GPU smoke test (pipeline only, NOT a result)", "PASS" if finite and on_gpu and same_split else "FAIL",
              f"device {m['device']}, train {m['n_train']} / val {m['n_val']}, epochs {m['epochs_run']}, "
              f"uses v2 split: {same_split}")
    else:
        check("GPU smoke test", "FAIL", "no smoke metrics.json")
    return checks


def overall_status(checks: list[dict]) -> str:
    if any(c["status"] == "FAIL" for c in checks):
        return "FAIL"
    return "PENDING" if any(c["status"] == "PENDING" for c in checks) else "PASS"


def write_report(checks: list[dict], root: str | Path) -> dict:
    root = Path(root)
    report = {"checks": checks, "overall": overall_status(checks)}
    (root / "phase1_verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    lines = ["# Phase 1 verification", "", f"Overall: **{report['overall']}**", "",
             "| Status | Check | Detail |", "|---|---|---|"]
    lines += [f"| {c['status']} | {c['check']} | {c['detail'].replace('|', '/')} |" for c in checks]
    (root / "phase1_verification.md").write_text("\n".join(lines) + "\n")
    return report
