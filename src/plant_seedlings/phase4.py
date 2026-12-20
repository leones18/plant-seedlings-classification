"""Phase 4 (MixUp and CutMix): plan, gates, checks of finished runs and the pre-defined analysis.

Training is done by the UNCHANGED `scripts/train.py` (one subprocess per run, the overrides of the Phase-2/3 notebooks);
the orchestration is that of the verified Phase-3 extension (`extension.execute`, completion markers, resume, failure
isolation). Only the plan (arms A1-A4, seeds 0-9), the configuration gate and the run checks are new. The unbalanced
baselines B0 / C0 (seeds 0-9, 20 runs) are not retrained: they are read from the Phase-2 notebook output and from the
Phase-3 extension notebooks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from . import extension as ext
from .config import apply_overrides, load_config
from .ext_stats import ASSUMPTIONS, describe, paired_interval
from .phase3 import ARCHITECTURES, SCALAR_METRICS, apply_selection, collect, config_differences, summarize

SEEDS = tuple(range(10))
# fixed before any run (docs/phase4_plan.md): alpha of Beta(alpha, alpha) and the probability that a batch is mixed
PARAMS = {"mixup": {"alpha": 0.2, "prob": 1.0}, "cutmix": {"alpha": 1.0, "prob": 0.5}}
ARMS = {"A1": ("efficientnet_b0", "mixup", "configs/phase4/a1_efficientnet_b0_mixup.yaml"),
        "A2": ("efficientnet_b0", "cutmix", "configs/phase4/a2_efficientnet_b0_cutmix.yaml"),
        "A3": ("convnext_tiny", "mixup", "configs/phase4/a3_convnext_tiny_mixup.yaml"),
        "A4": ("convnext_tiny", "cutmix", "configs/phase4/a4_convnext_tiny_cutmix.yaml")}
CRITERIA = "configs/phase4/selection_criteria.yaml"
BATCH_SIZE = 32
INTERVAL_METRICS = [m for m in SCALAR_METRICS if m not in ("best_epoch", "epochs_run", "train_seconds")]


def arms_of(model: str) -> list[str]:
    return [a for a, (m, _, _) in ARMS.items() if m == model]


def baseline_of(model: str) -> str:
    return ARCHITECTURES[model]["baseline"]


def method_of(arm: str) -> str:
    return ARMS[arm][1]


def check_seeds(seeds) -> list[int]:
    seeds = [int(s) for s in seeds]
    if any(s not in SEEDS for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be distinct values of {list(SEEDS)}; got {seeds}")
    return seeds


def jobs(model: str, seeds=SEEDS) -> list[tuple[str, int]]:
    """Interleaved by seed: an interrupted session leaves complete, paired seeds."""
    return [(arm, seed) for seed in check_seeds(seeds) for arm in arms_of(model)]


def train_command(model: str, arm: str, seed: int, target, device: str = "cuda", extra=()) -> list[str]:
    cmd = [ext.sys.executable, "scripts/train.py", "--config", ARMS[arm][2]]
    for item in ext.overrides(model, seed, device, extra):
        cmd += ["--set", item]
    return [*cmd, "--run-dir", str(target)]


def resolved_config(repo, model: str, arm: str, seed: int, device: str = "cuda", extra=()) -> dict:
    assert ARMS[arm][0] == model, (arm, model)
    return apply_overrides(load_config(Path(repo) / ARMS[arm][2]), ext.overrides(model, seed, device, extra))


# ------------------------------------------------------------------------------------------------ gates
def config_gate(repo, model: str, device: str = "cuda", extra=(), seeds=SEEDS) -> list[dict]:
    """Every run must equal the original seed-0 run of the baseline except the seed, the name and the mixing section."""
    ref = yaml.safe_load((Path(repo) / "configs/phase3/reference" / f"{baseline_of(model)}_seed0.yaml").read_text())
    out = []
    for arm in arms_of(model):
        method = method_of(arm)
        bad = {}
        for seed in seeds:
            want = {**({"seed": (seed, 0)} if seed != 0 else {}), "experiment_name": (ARMS[arm][2].split("/")[-1][:-5], ref["experiment_name"]),
                    **{f"mixing.{k}": (v, None) for k, v in {"method": method, **PARAMS[method]}.items()}}
            diff = ext.differences(resolved_config(repo, model, arm, seed, device, extra), ref)
            if diff != want:
                bad[seed] = diff
        out.append(ext.check(f"{arm}: configuration = original {baseline_of(model)} seed 0 except seed, name and the {method} section "
                             f"(alpha {PARAMS[method]['alpha']:g}, probability {PARAMS[method]['prob']:g})", not bad, bad or "only these differ"))
    return out


def criteria_gate(repo) -> dict:
    locked = (Path(repo) / CRITERIA.replace(".yaml", ".sha256")).read_text().split()[0]
    now = ext.sha256(Path(repo) / CRITERIA)
    return ext.check("Phase-4 selection criteria unchanged since they were fixed", now == locked, f"{now[:16]} (locked {locked[:16]})")


# ------------------------------------------------------------------------------------------------ finished runs
def mixing_problems(path, arm: str, expected_config: dict, n_train: int = 3800) -> list[str]:
    path, method = Path(path), method_of(arm)
    problems = []
    try:
        info = json.loads((path / "mixing.json").read_text())
        want = {"method": method, **PARAMS[method]}
        if {k: info.get(k) for k in want} != want or expected_config.get("mixing") != want:
            problems.append(f"mixing record {info} / config {expected_config.get('mixing')} differ from {want}")
        if json.loads((path / "metrics.json").read_text()).get("mixing") != method:
            problems.append("metrics.json does not name the mixing method")
        t, h = pd.read_csv(path / "train_mixing.csv"), pd.read_csv(path / "history.csv")
        steps = math.ceil(n_train / expected_config["train"]["batch_size"])
        if list(t["epoch"]) != list(h["epoch"]):
            problems.append("train_mixing.csv does not have one row per trained epoch")
        if not (t["batches"] == steps).all():
            problems.append(f"every epoch must have {steps} batches")
        if not ((t["mixed_batches"] >= 0) & (t["mixed_batches"] <= t["batches"])).all():
            problems.append("more mixed than total batches")
        prob, n, mixed = PARAMS[method]["prob"], int(t["batches"].sum()), int(t["mixed_batches"].sum())
        if prob == 1.0 and mixed != n:
            problems.append("with probability 1 every batch must be mixed")
        if prob < 1.0 and n >= 600 and abs(mixed / n - prob) > 0.15:
            problems.append(f"{mixed} of {n} batches mixed, expected about {prob:g}")
        lam = t["mean_lambda"].dropna()
        if len(lam) and not ((lam > 0) & (lam < 1)).all():
            problems.append("mean lambda outside (0, 1)")
        if (path / "balancing.json").exists():
            problems.append("balancing record present in a mixing run")
    except Exception as e:  # noqa: BLE001
        problems.append(f"mixing records unreadable: {type(e).__name__}: {e}")
    return problems


def run_problems(path, model: str, arm: str, seed: int, expected_config: dict, reference_env: dict,
                 fingerprint: str = ext.FINGERPRINT, n_train: int = 3800, n_val: int = 950) -> list[str]:
    """Everything that disqualifies a finished run: the generic checks of the extension (called with the baseline arm
    name, which means "no balancing record") plus the mixing records."""
    generic = ext.run_problems(path, model, baseline_of(model), seed, expected_config, reference_env, fingerprint, n_train, n_val)
    return generic or mixing_problems(path, arm, expected_config, n_train)


def execute(repo, model: str, out, reference_env: dict, seeds=SEEDS, device: str = "cuda", extra=(), command=None, expected=None, **kw) -> dict:
    command = command or (lambda arm, seed, target: train_command(model, arm, seed, target, device, extra))
    expected = expected or (lambda arm, seed: resolved_config(repo, model, arm, seed, device, extra))
    return ext.execute(repo, model, out, reference_env, seeds=(), device=device, extra=extra, command=command, expected=expected,
                       plan=jobs(model, seeds), problems_fn=run_problems, **kw)


def conditions(rows: list[dict], train_csv) -> list[dict]:
    """Local comparison conditions: every mixing run against the baseline run of the same seed (rows from `collect`)."""
    out = []
    by = {(r["arm"], r["seed"]): Path(r["run_dir"]) for r in rows}
    labels = pd.read_csv(train_csv)["label"]
    for (arm, seed), run in sorted(by.items()):
        if arm not in ARMS:
            continue
        model, method, _ = ARMS[arm]
        base = by.get((baseline_of(model), seed))
        tag = f"{arm} seed {seed}"
        out.append(ext.check(f"{tag}: baseline run of the same seed present", base is not None))
        if base is None:
            continue
        cfg, ref = (yaml.safe_load((p / "config.yaml").read_text()) for p in (run, base))
        diff = config_differences(cfg, ref, {("mixing",)})
        out.append(ext.check(f"{tag}: config equals {baseline_of(model)} except name and mixing", not diff, diff or "no other difference"))
        out.append(ext.check(f"{tag}: no class balancing, no label smoothing, mixing = {method} with the fixed parameters",
                             cfg.get("mixing") == {"method": method, **PARAMS[method]} and not cfg.get("balancing") and cfg["train"]["label_smoothing"] == 0,
                             cfg.get("mixing")))
        p, q = pd.read_csv(run / "val_predictions.csv"), pd.read_csv(base / "val_predictions.csv")
        out.append(ext.check(f"{tag}: validation images, order and labels identical to {baseline_of(model)}",
                             p[["filepath", "true"]].equals(q[["filepath", "true"]]), f"{len(p)} images"))
        t = pd.read_csv(run / "train_mixing.csv")
        out.append(ext.check(f"{tag}: mixing records cover every epoch with {math.ceil(len(labels) / cfg['train']['batch_size'])} batches",
                             (t["batches"] == math.ceil(len(labels) / cfg["train"]["batch_size"])).all() and len(t) == len(pd.read_csv(run / "history.csv"))))
    return out


# ------------------------------------------------------------------------------------------------ analysis
def criteria_for(criteria: dict, model: str) -> dict:
    return {**criteria, "baseline": baseline_of(model), "preference": arms_of(model)}


def analyse(runs: dict, subset_csv, train_csv, criteria: dict, require_complete: bool = True) -> dict:
    """runs[model][arm][seed] = run directory (baseline included). Descriptive statistics, paired differences with 95 %
    intervals, the pre-defined decision per architecture and the pre-declared sensitivity (median, leave-one-seed-out)."""
    seeds = list(criteria["seeds"])
    missing = [f"{m} {a} seed {s}" for m, arms in runs.items() for a in [baseline_of(m), *arms_of(m)] for s in seeds if s not in arms.get(a, {})]
    if missing and require_complete:
        raise ValueError(f"{len(missing)} runs missing: {missing}")
    desc, paired, intervals, sens, decisions, per_run = [], [], [], [], [], []
    for model, arms in runs.items():
        base, names = baseline_of(model), [baseline_of(model), *arms_of(model)]
        rows = collect({a: [arms[a][s] for s in seeds if s in arms.get(a, {})] for a in names}, subset_csv, train_csv)
        per_run += [{"model": model, "arm": r["arm"], "seed": r["seed"], **{m: r[m] for m in SCALAR_METRICS}} for r in rows]
        by = {(r["arm"], r["seed"]): r for r in rows}
        for arm in names:
            have = [s for s in seeds if (arm, s) in by]
            for m in SCALAR_METRICS:
                desc.append({"model": model, "arm": arm, "metric": m, **describe(by[(arm, s)][m] for s in have)})
            if arm == base:
                continue
            common = [s for s in have if (base, s) in by]
            for m in INTERVAL_METRICS:
                d = np.array([by[(arm, s)][m] - by[(base, s)][m] for s in common])
                paired += [{"model": model, "arm": arm, "baseline": base, "metric": m, "seed": s, "difference": x} for s, x in zip(common, d)]
                if len(d) > 1:
                    intervals.append({"model": model, "arm": arm, "baseline": base, "metric": m, **paired_interval(d)})
                    loo = np.array([np.delete(d, i).mean() for i in range(len(d))])
                    sens.append({"model": model, "arm": arm, "metric": m, "mean": d.mean(), "median": float(np.median(d)),
                                 "leave_one_out_min": loo.min(), "leave_one_out_max": loo.max()})
        if not missing:
            summary, deltas = summarize(rows, base)
            result = apply_selection(summary, deltas, criteria_for(criteria, model))
            for arm, v in result["verdicts"].items():
                s = next(x for x in sens if x["model"] == model and x["arm"] == arm and x["metric"] == criteria["primary_metric"])
                v["fragile"] = bool(v["qualifies"] and s["leave_one_out_min"] < criteria["min_mean_gain"])
            decisions.append({"model": model, "decided": True, "selected": result["selected"], "verdicts": result["verdicts"]})
        else:
            decisions.append({"model": model, "decided": False, "reason": "incomplete seeds"})
    return {"per_run": pd.DataFrame(per_run), "descriptive": pd.DataFrame(desc), "paired_differences": pd.DataFrame(paired),
            "intervals": pd.DataFrame(intervals), "sensitivity": pd.DataFrame(sens), "decisions": decisions, "missing": missing,
            "assumptions": ASSUMPTIONS}


def load_criteria(repo) -> dict:
    return yaml.safe_load((Path(repo) / CRITERIA).read_text())
