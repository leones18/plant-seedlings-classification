"""Phase-3 extension (seeds 3-9): gates, resumable runs and verification of one architecture.

    python scripts/phase3_ext.py gates  --model M --baseline-runs DIR --out OUT
    python scripts/phase3_ext.py run    --model M --baseline-runs DIR --out OUT [--resume-search /kaggle/input]
    python scripts/phase3_ext.py verify --model M --baseline-runs DIR --out OUT

--baseline-runs is the output of the original Phase-2 notebook (runs/ with seeds 0-2); it is only read.
gates exits 1 if any precondition fails. run and verify exit 3 if not all 21 runs are complete and verified.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from plant_seedlings import extension as ext
from plant_seedlings.phase2 import overall, verify_runs
from plant_seedlings.phase3 import ARCHITECTURES, check_conditions, collect
from plant_seedlings.utils.env import environment_info


def reference_env(args) -> dict:
    lr = ARCHITECTURES[args.model]["lr"]
    envs = [json.loads((Path(args.baseline_runs) / args.model / f"lr{lr:g}_seed{s}" / "environment.json").read_text())
            for s in ext.ORIGINAL_SEEDS]
    if any({k: e.get(k) for k in ext.LIB_KEYS} != {k: envs[0].get(k) for k in ext.LIB_KEYS} for e in envs):
        raise SystemExit("the original baseline runs disagree about the library versions")
    return envs[0]


def show(checks: list[dict]) -> str:
    for c in checks:
        print(f"[{c['status']}] {c['check']}: {c['detail'][:300]}")
    status = overall(checks)
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} checks PASS -> {status}")
    return status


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
    checks = [ext.criteria_gate(repo), ext.gpu_gate(info), ext.library_gate(reference_env(args), info)]
    checks += ext.config_gate(repo, args.model, args.device, args.set)
    checks += ext.original_baseline_gate(repo, args.model, args.baseline_runs, args.device, args.set)
    try:
        import timm
        from huggingface_hub import constants

        cfg = ext.resolved_config(repo, args.model, ext.arms_of(args.model)[0], ext.EXT_SEEDS[0], args.device, args.set)["model"]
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
    status = show(checks)
    (out / "gates.json").write_text(json.dumps({"overall": status, "report_only": args.report_only, "checks": checks,
                                                "environment": info, "other_versions": extra_info}, indent=2, default=str))
    print("other versions (recorded, not judged):", extra_info)
    return 0 if status == "PASS" or args.report_only else 1


def run(args) -> int:
    roots = sorted({m.parent for m in Path(args.resume_search).rglob(ext.MARKER)}) if args.resume_search else []
    print(f"completed runs found in attached inputs: {len(roots)}")
    state = ext.execute(_bootstrap.REPO_ROOT, args.model, args.out, reference_env(args), resume_roots=roots, seeds=args.seeds,
                        device=args.device, extra=args.set, budget_seconds=args.budget_hours * 3600,
                        started_at=args.started_at or time.time(), estimate_seconds=args.estimate_minutes * 60,
                        timeout_seconds=args.timeout_minutes * 60, fingerprint=args.fingerprint, n_train=args.n_train,
                        n_val=args.n_val, subset=args.subset)
    print("job states:", state["summary"], "| all jobs complete:", state["complete"])
    return 0 if state["complete"] else 3


def verify(args) -> int:
    repo, out = _bootstrap.REPO_ROOT, Path(args.out)
    env, spec = reference_env(args), ARCHITECTURES[args.model]
    subset = Path(args.subset or repo / "configs" / "val_strict_subset.csv")
    train_csv = Path(args.split_dir or repo / "splits" / "v2_grouped") / "train.csv"
    done: dict[str, list[int]] = {}
    checks: list[dict] = []
    rows = []
    for arm, seed in ext.jobs(args.model, args.seeds):
        path = ext.run_dir(out, args.model, arm, seed)
        if not (path / ext.MARKER).is_file():
            continue
        expected = ext.resolved_config(repo, args.model, arm, seed, args.device, args.set)
        bad = ext.verify_marker(path, args.model, arm, seed) or ext.run_problems(
            path, args.model, arm, seed, expected, env, args.fingerprint, args.n_train, args.n_val)
        checks.append(ext.check(f"{arm} seed {seed}: marker, files, configuration, libraries, predictions, checkpoint", not bad, bad or "ok"))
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
    arms = ext.arms_of(args.model)
    paired = sorted(set.intersection(*(set(done.get(a, [])) for a in arms)))
    if paired:
        table = collect({a: [ext.run_dir(out, args.model, a, s) for s in paired] for a in arms}, subset, train_csv)
        conditions = check_conditions(table, train_csv)
        (out / "conditions.json").write_text(json.dumps({"overall": overall(conditions), "checks": conditions}, indent=2))
        checks.append(ext.check(f"comparison conditions against the baseline for the {len(paired)} paired seeds",
                                overall(conditions) == "PASS", f"{sum(c['status'] == 'PASS' for c in conditions)}/{len(conditions)}"))
    missing = [f"{a} seed {s}" for a, s in ext.jobs(args.model, args.seeds) if s not in done.get(a, [])]
    status = overall(checks) if checks else "FAIL"
    if rows:
        pd.DataFrame(rows).sort_values(["seed", "arm"]).to_csv(out / "runs.csv", index=False)
        print(pd.DataFrame(rows).sort_values(["seed", "arm"]).to_string(index=False))
    show(checks)
    complete = status == "PASS" and not missing
    (out / "verification.json").write_text(json.dumps({"overall": status, "complete": complete, "missing": missing,
                                                       "paired_seeds": paired, "checks": checks}, indent=2))
    print("RUN STATUS:", f"COMPLETE AND VERIFIED ({len(rows)} runs)" if complete else
          f"INCOMPLETE OR NOT VERIFIED - {len(rows)} verified runs, missing: {missing}")
    print("No comparison or selection is made here: that happens once all ten seeds of all arms exist.")
    return 0 if complete else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name in ("gates", "run", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--model", choices=list(ARCHITECTURES), required=True)
        p.add_argument("--baseline-runs", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="local rehearsal only")
    sub.choices["gates"].add_argument("--report-only", action="store_true", help="local rehearsal only: never fail")
    sub.choices["gates"].add_argument("--hf-cache", default=None)
    for name in ("run", "verify"):
        p = sub.choices[name]
        p.add_argument("--seeds", nargs="+", type=int, default=list(ext.EXT_SEEDS))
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
    return {"gates": gates, "run": run, "verify": verify}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
