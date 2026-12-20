"""Phase 4b (label smoothing): gates, reference-logit recovery, resumable runs and verification of one architecture (20 new runs).

    python scripts/phase4ls_run.py gates     --model M --baseline-runs DIR --out OUT [--reference-search /kaggle/input]
    python scripts/phase4ls_run.py reflogits --model M --baseline-runs DIR --out OUT [--reference-search /kaggle/input]
    python scripts/phase4ls_run.py run       --model M --baseline-runs DIR --out OUT [--resume-search /kaggle/input]
    python scripts/phase4ls_run.py verify    --model M --baseline-runs DIR --out OUT

--baseline-runs is the output of the original Phase-2 notebook (runs/, seeds 0-2); it is only read. The reference runs (A2 / C0, seeds
0-9) are only read as well: they are NOT retrained, `reflogits` recovers their validation logits by deterministic inference.
gates exits 1 if any precondition fails; reflogits 1 if a recovery check fails; run and verify exit 3 if not all 20 runs are complete and verified.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from plant_seedlings import extension as ext
from plant_seedlings import phase4ls as p4ls
from plant_seedlings import phase4ls_reference as ref
from plant_seedlings.phase2 import overall, verify_runs
from plant_seedlings.phase3 import ARCHITECTURES
from plant_seedlings.utils.env import environment_info

spec = importlib.util.spec_from_file_location("p3ext_script", Path(__file__).with_name("phase3_ext.py"))
P3X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P3X)  # reference_env() and show() of the verified extension runner


def search_roots(args) -> list[Path]:
    return [Path(args.reference_search)] if args.reference_search else []


def gates(args) -> int:
    repo, out = _bootstrap.REPO_ROOT, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = environment_info()
    extra_info = {}
    for name in ("PIL", "huggingface_hub", "safetensors"):
        try:
            extra_info[name] = __import__(name).__version__
        except Exception as e:  # noqa: BLE001 - informational only
            extra_info[name] = f"unavailable ({type(e).__name__})"
    checks = [p4ls.criteria_gate(repo), ext.gpu_gate(info), ext.library_gate(P3X.reference_env(args), info)]
    checks += p4ls.config_gate(repo, args.model, args.device, args.set)
    checks += ext.original_baseline_gate(repo, args.model, args.baseline_runs, args.device, args.set)
    try:
        import timm
        from huggingface_hub import constants

        cfg = p4ls.resolved_config(repo, args.model, p4ls.arms_of(args.model)[0], 0, args.device, args.set)["model"]
        if cfg.get("pretrained"):
            timm.create_model(cfg["timm_name"], pretrained=True, num_classes=12)
            checks += ext.weights_gate(args.model, args.hf_cache or constants.HF_HUB_CACHE)
        else:
            checks.append(ext.check("pretrained weights requested by the configuration", False, "model.pretrained is false"))
    except Exception as e:  # noqa: BLE001
        checks.append(ext.check("pretrained weights can be loaded", False, f"{type(e).__name__}: {e}"))
    try:
        checks += ext.reeval_gate(repo, args.model, args.baseline_runs, args.device, args.set)
    except Exception as e:  # noqa: BLE001
        checks.append(ext.check("original baseline checkpoints can be re-evaluated", False, f"{type(e).__name__}: {e}"))
    checks += ref.reference_gate(repo, args.model, search_roots(args), args.baseline_runs, args.device, args.set, fingerprint=args.fingerprint)
    status = P3X.show(checks)
    (out / "gates.json").write_text(json.dumps({"overall": status, "report_only": args.report_only, "checks": checks,
                                                "environment": info, "other_versions": extra_info}, indent=2, default=str))
    print("other versions (recorded, not judged):", extra_info)
    return 0 if status == "PASS" or args.report_only else 1


def reflogits(args) -> int:
    result = ref.recover_logits(_bootstrap.REPO_ROOT, args.model, search_roots(args), args.baseline_runs, args.out, args.device, args.set)
    status = P3X.show(result["checks"])
    print("reference logits:", "RECOVERED AND CONSISTENT WITH THE SAVED PREDICTIONS" if result["manifest"]["all_ok"] else "INCONSISTENT")
    return 0 if status == "PASS" and result["manifest"]["all_ok"] else 1


def run(args) -> int:
    roots = sorted({m.parent for m in Path(args.resume_search).rglob(ext.MARKER)}) if args.resume_search else []
    print(f"completed runs found in attached inputs: {len(roots)}")
    state = p4ls.execute(_bootstrap.REPO_ROOT, args.model, args.out, P3X.reference_env(args), resume_roots=roots, seeds=args.seeds,
                         device=args.device, extra=args.set, budget_seconds=args.budget_hours * 3600,
                         started_at=args.started_at or time.time(), estimate_seconds=args.estimate_minutes * 60,
                         timeout_seconds=args.timeout_minutes * 60, fingerprint=args.fingerprint, n_train=args.n_train,
                         n_val=args.n_val, subset=args.subset)
    print("job states:", state["summary"], "| all jobs complete:", state["complete"])
    return 0 if state["complete"] else 3


def verify(args) -> int:
    repo, out = _bootstrap.REPO_ROOT, Path(args.out)
    env = P3X.reference_env(args)
    subset = Path(args.subset or repo / "configs" / "val_strict_subset.csv")
    train_csv = Path(args.split_dir or repo / "splits" / "v2_grouped") / "train.csv"
    done: dict[str, list[int]] = {}
    checks, rows = [], []
    for arm, seed in p4ls.jobs(args.model, args.seeds):
        path = ext.run_dir(out, args.model, arm, seed)
        if not (path / ext.MARKER).is_file():
            continue
        expected = p4ls.resolved_config(repo, args.model, arm, seed, args.device, args.set)
        bad = ext.verify_marker(path, args.model, arm, seed) or p4ls.run_problems(
            path, args.model, arm, seed, expected, env, args.fingerprint, args.n_train, args.n_val)
        checks.append(ext.check(f"{arm} seed {seed}: marker, files, configuration, libraries, predictions, checkpoint, smoothing records, logits",
                                not bad, bad or "ok"))
        if not bad:
            done.setdefault(arm, []).append(seed)
            m = json.loads((path / "metrics.json").read_text())
            rows.append({"arm": arm, "seed": seed, "val_accuracy": m["val_accuracy"], "val_macro_f1": m["val_macro_f1"],
                         "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "train_seconds": round(m["train_seconds"])})
    for arm, seeds in done.items():
        result = verify_runs(out / "runs" / arm, args.fingerprint, subset, n_train=args.n_train, n_val=args.n_val,
                             expected_models=[args.model], expected_seeds=seeds, split_dir=train_csv.parent)
        (out / f"verify_{arm}.json").write_text(json.dumps({"overall": overall(result), "checks": result}, indent=2))
        checks.append(ext.check(f"{arm}: verification of the {len(seeds)} completed runs", overall(result) == "PASS",
                                f"{sum(c['status'] == 'PASS' for c in result)}/{len(result)}"))
    manifest = out / "reference_logits_manifest.json"
    if manifest.is_file():
        m = json.loads(manifest.read_text())
        checks.append(ext.check("reference logits recovered for seeds 0-9 and consistent with the saved predictions",
                                m["all_ok"] and len(m["runs"]) == len(p4ls.SEEDS), f"{len(m['runs'])} runs"))
    else:
        checks.append(ext.check("reference logits recovered for seeds 0-9 and consistent with the saved predictions", False, "no manifest"))
    missing = [f"{a} seed {s}" for a, s in p4ls.jobs(args.model, args.seeds) if s not in done.get(a, [])]
    status = overall(checks) if checks else "FAIL"
    if rows:
        table = pd.DataFrame(rows).sort_values(["seed", "arm"])
        table.to_csv(out / "runs.csv", index=False)
        print(table.to_string(index=False))
    P3X.show(checks)
    complete = status == "PASS" and not missing
    (out / "verification.json").write_text(json.dumps({"overall": status, "complete": complete, "missing": missing, "checks": checks}, indent=2))
    print("RUN STATUS:", f"COMPLETE AND VERIFIED ({len(rows)} runs)" if complete else
          f"INCOMPLETE OR NOT VERIFIED - {len(rows)} verified runs, missing: {missing}")
    print("No comparison or selection is made here: it is computed locally against the reference runs of all ten seeds.")
    return 0 if complete else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("gates", "reflogits", "run", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--model", choices=list(ARCHITECTURES), required=True)
        p.add_argument("--baseline-runs", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="local rehearsal only")
    for name in ("gates", "reflogits"):
        sub.choices[name].add_argument("--reference-search", default=None, help="folder searched for the reference runs (/kaggle/input)")
    sub.choices["gates"].add_argument("--report-only", action="store_true", help="local rehearsal only: never fail")
    sub.choices["gates"].add_argument("--hf-cache", default=None)
    sub.choices["gates"].add_argument("--fingerprint", default=ext.FINGERPRINT)
    for name in ("run", "verify"):
        p = sub.choices[name]
        p.add_argument("--seeds", nargs="+", type=int, default=list(p4ls.SEEDS))
        p.add_argument("--fingerprint", default=ext.FINGERPRINT)
        p.add_argument("--n-train", type=int, default=3800)
        p.add_argument("--n-val", type=int, default=950)
        p.add_argument("--subset", default=None)
    sub.choices["run"].add_argument("--resume-search", default=None)
    sub.choices["run"].add_argument("--budget-hours", type=float, default=11.0)
    sub.choices["run"].add_argument("--started-at", type=float, default=None)
    sub.choices["run"].add_argument("--estimate-minutes", type=float, default=25.0)
    sub.choices["run"].add_argument("--timeout-minutes", type=float, default=45.0)
    sub.choices["verify"].add_argument("--split-dir", default=None)
    args = ap.parse_args()
    return {"gates": gates, "reflogits": reflogits, "run": run, "verify": verify}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
