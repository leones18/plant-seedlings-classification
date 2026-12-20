"""Phase 4b (label smoothing): plan, gates, checks of finished runs and the pre-defined analysis.

Training is done by the UNCHANGED `scripts/train.py` (one subprocess per run); the orchestration is that of Phases 3 / 4
(`extension.execute`, completion markers, resume, failure isolation). New here: the plan (arms L1-L4, seeds 0-9), the configuration
gate, the run checks (including the validation logits that the calibration analysis needs) and the analysis against the REFERENCE
arm of each architecture: A2 (EfficientNet-B0 + CutMix) and C0 (ConvNeXt-Tiny baseline). The 20 reference runs are not retrained.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import extension as ext
from . import phase4 as p4
from .calibration import negative_log_likelihood, softmax64
from .config import apply_overrides, load_config
from .ext_stats import ASSUMPTIONS, paired_interval
from .phase3 import ARCHITECTURES, SCALAR_METRICS, apply_selection, collect, summarize
from .ext_stats import describe

SEEDS = p4.SEEDS
EPSILONS = {"L1": 0.05, "L2": 0.10, "L3": 0.05, "L4": 0.10}  # fixed before any run (docs/phase4_label_smoothing_plan.md)
ARMS = {"L1": ("efficientnet_b0", "configs/phase4_ls/l1_efficientnet_b0_cutmix_ls005.yaml"),
        "L2": ("efficientnet_b0", "configs/phase4_ls/l2_efficientnet_b0_cutmix_ls010.yaml"),
        "L3": ("convnext_tiny", "configs/phase4_ls/l3_convnext_tiny_ls005.yaml"),
        "L4": ("convnext_tiny", "configs/phase4_ls/l4_convnext_tiny_ls010.yaml")}
# the reference arm of each architecture = its currently selected configuration (A2: CutMix, C0: baseline)
REFERENCE = {"efficientnet_b0": "A2", "convnext_tiny": "C0"}
REFERENCE_MIXING = {"efficientnet_b0": {"method": "cutmix", **p4.PARAMS["cutmix"]}, "convnext_tiny": None}
CRITERIA = "configs/phase4_ls/selection_criteria.yaml"
NUM_CLASSES = 12
INTERVAL_METRICS = p4.INTERVAL_METRICS


def arms_of(model: str) -> list[str]:
    return [a for a, (m, _) in ARMS.items() if m == model]


def reference_of(model: str) -> str:
    return REFERENCE[model]


def original_baseline_of(model: str) -> str:
    return ARCHITECTURES[model]["baseline"]  # B0 / C0: the arm whose seed-0 config file is the root of every comparison


def jobs(model: str, seeds=SEEDS) -> list[tuple[str, int]]:
    """Interleaved by seed: an interrupted session leaves complete, paired seeds."""
    return [(arm, seed) for seed in p4.check_seeds(seeds) for arm in arms_of(model)]


def train_command(model: str, arm: str, seed: int, target, device: str = "cuda", extra=()) -> list[str]:
    cmd = [ext.sys.executable, "scripts/train.py", "--config", ARMS[arm][1]]
    for item in ext.overrides(model, seed, device, extra):
        cmd += ["--set", item]
    return [*cmd, "--run-dir", str(target)]


def resolved_config(repo, model: str, arm: str, seed: int, device: str = "cuda", extra=()) -> dict:
    assert ARMS[arm][0] == model, (arm, model)
    return apply_overrides(load_config(Path(repo) / ARMS[arm][1]), ext.overrides(model, seed, device, extra))


def expected_differences(arm: str, seed: int) -> dict:
    """Allowed differences of a resolved Phase-4b config against the ORIGINAL baseline config (B0 / C0 seed 0) as (new, original)."""
    model = ARMS[arm][0]
    want = {"experiment_name": (Path(ARMS[arm][1]).stem, f"{'e3_efficientnet_b0' if model == 'efficientnet_b0' else 'e4_convnext_tiny'}"),
            "train.label_smoothing": (EPSILONS[arm], 0.0), "output.save_val_logits": (True, None)}
    if seed != 0:
        want["seed"] = (seed, 0)
    mixing = REFERENCE_MIXING[model]
    if mixing:
        want.update({f"mixing.{k}": (v, None) for k, v in mixing.items()})
    return want


# ------------------------------------------------------------------------------------------------ gates
def config_gate(repo, model: str, device: str = "cuda", extra=(), seeds=SEEDS) -> list[dict]:
    """Every run must equal the original seed-0 baseline run except seed, name, label smoothing, the logits flag and (EfficientNet-B0)
    the CutMix section of the selected reference A2 - so the reference arm and the new arms differ ONLY in epsilon (and the flag)."""
    ref = yaml.safe_load((Path(repo) / "configs/phase3/reference" / f"{original_baseline_of(model)}_seed0.yaml").read_text())
    ref_name = ref["experiment_name"]
    out = []
    for arm in arms_of(model):
        bad = {}
        for seed in seeds:
            want = expected_differences(arm, seed)
            want["experiment_name"] = (want["experiment_name"][0], ref_name)
            diff = ext.differences(resolved_config(repo, model, arm, seed, device, extra), ref)
            if diff != want:
                bad[seed] = diff
        mix = REFERENCE_MIXING[model]
        what = f"the CutMix section of {reference_of(model)} (alpha {mix['alpha']:g}, probability {mix['prob']:g}), " if mix else ""
        out.append(ext.check(f"{arm}: configuration = original {original_baseline_of(model)} seed 0 except seed, name, {what}"
                             f"label smoothing {EPSILONS[arm]:g} and the validation-logits flag", not bad, bad or "only these differ"))
    return out


def criteria_gate(repo) -> dict:
    locked = (Path(repo) / CRITERIA.replace(".yaml", ".sha256")).read_text().split()[0]
    now = ext.sha256(Path(repo) / CRITERIA)
    return ext.check("Phase-4b selection criteria unchanged since they were fixed", now == locked, f"{now[:16]} (locked {locked[:16]})")


# ------------------------------------------------------------------------------------------------ finished runs
def smoothing_problems(path, model: str, arm: str, expected_config: dict, n_val: int = 950, n_train: int = 3800) -> list[str]:
    path, eps = Path(path), EPSILONS[arm]
    problems = []
    try:
        cfg = yaml.safe_load((path / "config.yaml").read_text())
        m = ext.json.loads((path / "metrics.json").read_text())
        if cfg["train"].get("label_smoothing") != eps or expected_config["train"].get("label_smoothing") != eps or m.get("label_smoothing") != eps:
            problems.append(f"label smoothing is not {eps} in config / expected config / metrics.json")
        if not cfg["output"].get("save_val_logits"):
            problems.append("config does not request the validation logits")
        mix = REFERENCE_MIXING[model]
        if mix:
            bad = p4.mixing_problems(path, "A2", expected_config, n_train)
            info = ext.json.loads((path / "mixing.json").read_text()) if (path / "mixing.json").is_file() else {}
            if info.get("label_smoothing") != eps:
                bad.append("mixing.json does not record the label smoothing")
            problems += bad
        elif cfg.get("mixing") or any((path / f).exists() for f in ("mixing.json", "train_mixing.csv")) or "mixing" in m:
            problems.append("mixing record or section present in a run without mixing")
        if (path / "balancing.json").exists():
            problems.append("balancing record present")
        logits = np.load(path / "val_logits.npy")
        if logits.dtype != np.float32 or logits.shape != (n_val, NUM_CLASSES) or not np.isfinite(logits).all():
            problems.append(f"val_logits.npy has dtype {logits.dtype}, shape {logits.shape} or non-finite values")
        else:
            import torch  # the class order of the run is stored in its checkpoint
            classes = torch.load(path / "best.pt", map_location="cpu", weights_only=True)["class_names"]
            pred = pd.read_csv(path / "val_predictions.csv")
            labels = np.array([classes.index(t) for t in pred["true"]])
            if not np.array_equal(logits.argmax(1), [classes.index(p) for p in pred["pred"]]):
                problems.append("val_logits.npy does not reproduce the saved predictions")
            if abs(negative_log_likelihood(logits, labels) - m["val_loss"]) > 1e-4:
                problems.append("hard-label NLL of the logits differs from the (unsmoothed) validation loss of metrics.json")
            if np.abs(softmax64(logits).max(1) - pred["prob_max"].to_numpy()).max() > 1e-4:
                problems.append("val_logits.npy does not reproduce prob_max of val_predictions.csv")
    except Exception as e:  # noqa: BLE001
        problems.append(f"label-smoothing records unreadable: {type(e).__name__}: {e}")
    return problems


def run_problems(path, model: str, arm: str, seed: int, expected_config: dict, reference_env: dict,
                 fingerprint: str = ext.FINGERPRINT, n_train: int = 3800, n_val: int = 950) -> list[str]:
    """The generic checks of the extension (called with the baseline arm name = no balancing record) plus the smoothing checks."""
    generic = ext.run_problems(path, model, original_baseline_of(model), seed, expected_config, reference_env, fingerprint, n_train, n_val)
    return generic or smoothing_problems(path, model, arm, expected_config, n_val, n_train)


def execute(repo, model: str, out, reference_env: dict, seeds=SEEDS, device: str = "cuda", extra=(), command=None, expected=None, **kw) -> dict:
    command = command or (lambda arm, seed, target: train_command(model, arm, seed, target, device, extra))
    expected = expected or (lambda arm, seed: resolved_config(repo, model, arm, seed, device, extra))
    return ext.execute(repo, model, out, reference_env, seeds=(), device=device, extra=extra, command=command, expected=expected,
                       plan=jobs(model, seeds), problems_fn=run_problems, **kw)


# ------------------------------------------------------------------------------------------------ analysis
def criteria_for(criteria: dict, model: str) -> dict:
    return {**criteria, "baseline": reference_of(model), "preference": arms_of(model)}


def analyse(runs: dict, subset_csv, train_csv, criteria: dict, require_complete: bool = True) -> dict:
    """runs[model][arm][seed] = run directory (the reference arm included). Descriptive statistics, paired differences against the
    reference with 95 % intervals, the pre-defined decision per architecture and the pre-declared sensitivity."""
    seeds = list(criteria["seeds"])
    missing = [f"{m} {a} seed {s}" for m, arms in runs.items() for a in [reference_of(m), *arms_of(m)] for s in seeds if s not in arms.get(a, {})]
    if missing and require_complete:
        raise ValueError(f"{len(missing)} runs missing: {missing}")
    desc, paired, intervals, sens, decisions, per_run = [], [], [], [], [], []
    for model, arms in runs.items():
        base, names = reference_of(model), [reference_of(model), *arms_of(model)]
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
