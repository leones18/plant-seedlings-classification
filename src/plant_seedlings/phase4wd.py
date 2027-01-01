"""Phase 4d (weight decay): plan, gates, checks of finished runs and the pre-defined analysis.

Training is done by the UNCHANGED `scripts/train.py` and the UNCHANGED optimiser code (`training/trainer.py: build_optimizer`): one AdamW
parameter group with ALL trainable parameters (weights, biases, normalisation parameters, ConvNeXt layer scale), decoupled weight decay
theta <- theta - lr_t * wd * theta before every Adam update, lr_t from the per-epoch cosine schedule. The only treatment is the value of
`train.weight_decay`. The references are the selected configurations A2 (EfficientNet-B0 + CutMix) and C0 (ConvNeXt-Tiny baseline), both
trained with weight_decay 1e-4; their 20 runs are not retrained and their validation logits are the ones recovered in Phase 4b (reused
locally, no new inference). The orchestration is that of Phases 3 / 4 / 4b / 4c (`extension.execute`, completion markers, resume).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import extension as ext
from . import phase4 as p4
from . import phase4ls as p4ls
from .calibration import negative_log_likelihood, softmax64
from .config import apply_overrides, load_config
from .ext_stats import ASSUMPTIONS, describe, paired_interval
from .phase3 import ARCHITECTURES, SCALAR_METRICS, apply_selection, collect, summarize

SEEDS = p4.SEEDS
# fixed before any run (docs/phase4_weight_decay_plan.md); matched treatment strength: initial lr * wd = 5e-5 (W1, W3) and 5e-4 (W2, W4)
WEIGHT_DECAY = {"W1": 0.05, "W2": 0.5, "W3": 0.5, "W4": 5.0}
REFERENCE_WEIGHT_DECAY = {"efficientnet_b0": 1e-4, "convnext_tiny": 1e-4}  # what A2 and C0 actually used (configs of all 20 runs)
ARMS = {"W1": ("efficientnet_b0", "configs/phase4_wd/w1_efficientnet_b0_cutmix_wd005.yaml"),
        "W2": ("efficientnet_b0", "configs/phase4_wd/w2_efficientnet_b0_cutmix_wd050.yaml"),
        "W3": ("convnext_tiny", "configs/phase4_wd/w3_convnext_tiny_wd050.yaml"),
        "W4": ("convnext_tiny", "configs/phase4_wd/w4_convnext_tiny_wd500.yaml")}
REFERENCE = p4ls.REFERENCE                  # A2 / C0
REFERENCE_MIXING = p4ls.REFERENCE_MIXING    # CutMix (alpha 1.0, probability 0.5) for EfficientNet-B0, none for ConvNeXt-Tiny
CRITERIA = "configs/phase4_wd/selection_criteria.yaml"
NUM_CLASSES = p4ls.NUM_CLASSES
INTERVAL_METRICS = p4.INTERVAL_METRICS
OUTPUT = "outputs_p4wd"
EPOCHS, BATCH_SIZE = 30, 32


def arms_of(model: str) -> list[str]:
    return [a for a, (m, _) in ARMS.items() if m == model]


reference_of = p4ls.reference_of
original_baseline_of = p4ls.original_baseline_of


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
    """Allowed differences of a resolved Phase-4d config against the ORIGINAL baseline config (B0 / C0 seed 0) as (new, original)."""
    model = ARMS[arm][0]
    want = {"experiment_name": (Path(ARMS[arm][1]).stem, "e3_efficientnet_b0" if model == "efficientnet_b0" else "e4_convnext_tiny"),
            "train.weight_decay": (WEIGHT_DECAY[arm], REFERENCE_WEIGHT_DECAY[model]), "output.save_val_logits": (True, None)}
    if seed != 0:
        want["seed"] = (seed, 0)
    mixing = REFERENCE_MIXING[model]
    if mixing:
        want.update({f"mixing.{k}": (v, None) for k, v in mixing.items()})
    return want


# ------------------------------------------------------------------------------------------------ gates
def config_gate(repo, model: str, device: str = "cuda", extra=(), seeds=SEEDS) -> list[dict]:
    """Every run must equal the original seed-0 baseline run except seed, name, the weight decay, the logits flag and
    (EfficientNet-B0) the CutMix section of A2 - so the reference arm and the new arms differ ONLY in the weight decay (and the flag)."""
    ref = yaml.safe_load((Path(repo) / "configs/phase3/reference" / f"{original_baseline_of(model)}_seed0.yaml").read_text())
    out = []
    for arm in arms_of(model):
        bad = {}
        for seed in seeds:
            want = expected_differences(arm, seed)
            want["experiment_name"] = (want["experiment_name"][0], ref["experiment_name"])
            cfg = resolved_config(repo, model, arm, seed, device, extra)
            diff = ext.differences(cfg, ref)
            value = cfg["train"].get("weight_decay")
            valid = type(value) is float and math.isfinite(value) and value == WEIGHT_DECAY[arm] and cfg["train"]["optimizer"] == "adamw"
            if diff != want or not valid:
                bad[seed] = diff
        mix = REFERENCE_MIXING[model]
        what = f"the CutMix section of {reference_of(model)} (alpha {mix['alpha']:g}, probability {mix['prob']:g}), " if mix else ""
        out.append(ext.check(f"{arm}: configuration = original {original_baseline_of(model)} seed 0 except seed, name, {what}"
                             f"weight decay {WEIGHT_DECAY[arm]:g} (reference {REFERENCE_WEIGHT_DECAY[model]:g}) and the validation-logits flag",
                             not bad, bad or "only these differ"))
    return out


def criteria_gate(repo) -> dict:
    locked = (Path(repo) / CRITERIA.replace(".yaml", ".sha256")).read_text().split()[0]
    now = ext.sha256(Path(repo) / CRITERIA)
    return ext.check("Phase-4d selection criteria unchanged since they were fixed", now == locked, f"{now[:16]} (locked {locked[:16]})")


# ------------------------------------------------------------------------------------------------ weight decay as implemented
def cosine_lr(epoch: int, lr: float, epochs: int = EPOCHS) -> float:
    """Learning rate of epoch 1..epochs: closed form of CosineAnnealingLR(T_max=epochs, eta_min=0), stepped once per epoch."""
    return 0.5 * lr * (1 + math.cos(math.pi * (epoch - 1) / epochs))


def log_shrinkage(lrs, weight_decay: float, steps_per_epoch: int) -> float:
    """-log of the factor by which the decay ALONE would multiply every parameter: sum over steps of -log(1 - lr_t * wd).

    `lrs` are the learning rates of the epochs actually run (or up to the best epoch). Gradient updates are ignored: the number describes
    the strength of the treatment, not the norm of the trained weights. Steps skipped by the gradient scaler are not known and counted."""
    return float(-steps_per_epoch * sum(math.log1p(-float(lr) * weight_decay) for lr in lrs))


def optimizer_problems(model, optimizer, weight_decay: float, lr: float) -> list[str]:
    """The optimiser is one decoupled AdamW group that holds every trainable parameter exactly once with the given decay."""
    import torch
    problems = []
    if type(optimizer) is not torch.optim.AdamW:
        problems.append(f"optimiser is {type(optimizer).__name__}, not AdamW")
    if optimizer.defaults.get("decoupled_weight_decay", True) is not True:
        problems.append("weight decay is not decoupled")
    if len(optimizer.param_groups) != 1:
        problems.append(f"{len(optimizer.param_groups)} parameter groups instead of 1")
    for g in optimizer.param_groups:
        got = {k: g.get(k) for k in ("weight_decay", "lr", "betas", "eps", "amsgrad")}
        if got != {"weight_decay": weight_decay, "lr": lr, "betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False}:
            problems.append(f"group settings {got}")
    have = [id(p) for g in optimizer.param_groups for p in g["params"]]
    want = [id(p) for p in model.parameters() if p.requires_grad]
    if sorted(have) != sorted(want) or len(set(have)) != len(have):
        problems.append(f"{len(have)} parameters in the optimiser, {len(want)} trainable parameters in the model")
    return problems


# ------------------------------------------------------------------------------------------------ finished runs
def logits_problems(path, m: dict, n_val: int = 950) -> list[str]:
    """val_logits.npy: float32 [n_val, K], finite, argmax = saved predictions, softmax max = prob_max, hard-label NLL = val_loss."""
    import torch  # the class order of the run is stored in its checkpoint
    path, problems = Path(path), []
    logits = np.load(path / "val_logits.npy")
    if logits.dtype != np.float32 or logits.shape != (n_val, NUM_CLASSES) or not np.isfinite(logits).all():
        return [f"val_logits.npy has dtype {logits.dtype}, shape {logits.shape} or non-finite values"]
    classes = torch.load(path / "best.pt", map_location="cpu", weights_only=True)["class_names"]
    pred = pd.read_csv(path / "val_predictions.csv")
    labels = np.array([classes.index(t) for t in pred["true"]])
    if not np.array_equal(logits.argmax(1), [classes.index(p) for p in pred["pred"]]):
        problems.append("val_logits.npy does not reproduce the saved predictions")
    if abs(negative_log_likelihood(logits, labels) - m["val_loss"]) > 1e-4:
        problems.append("hard-label NLL of the logits differs from the validation loss of metrics.json")
    if np.abs(softmax64(logits).max(1) - pred["prob_max"].to_numpy()).max() > 1e-4:
        problems.append("val_logits.npy does not reproduce prob_max of val_predictions.csv")
    return problems


def decay_problems(path, model: str, arm: str, expected_config: dict, n_val: int = 950, n_train: int = 3800) -> list[str]:
    path, wd = Path(path), WEIGHT_DECAY[arm]
    problems = []
    try:
        cfg = yaml.safe_load((path / "config.yaml").read_text())
        m = ext.json.loads((path / "metrics.json").read_text())
        h = pd.read_csv(path / "history.csv")
        if cfg["train"].get("weight_decay") != wd or expected_config["train"].get("weight_decay") != wd:
            problems.append(f"weight decay is not {wd} in config / expected config")
        if cfg["train"].get("optimizer") != "adamw" or cfg["train"].get("scheduler") != "cosine":
            problems.append("optimiser is not adamw or scheduler is not cosine")
        want_lr = [cosine_lr(int(e), cfg["train"]["lr"], cfg["train"]["epochs"]) for e in h["epoch"]]
        if len(h) != m["epochs_run"] or not np.allclose(h["lr"], want_lr, rtol=1e-9, atol=1e-15):
            problems.append("learning rates of history.csv are not the cosine schedule")
        if cfg["model"].get("dropout", 0.0) != 0.0 or any("drop_path" in k for k in cfg["model"]):
            problems.append("a dropout or drop-path (stochastic depth) setting is active")
        if cfg["train"].get("label_smoothing", 0.0) != 0.0 or "label_smoothing" in m:
            problems.append("label smoothing is not 0")
        if not cfg["output"].get("save_val_logits"):
            problems.append("config does not request the validation logits")
        if REFERENCE_MIXING[model]:
            problems += p4.mixing_problems(path, "A2", expected_config, n_train)
            info = ext.json.loads((path / "mixing.json").read_text()) if (path / "mixing.json").is_file() else {}
            if "label_smoothing" in info:
                problems.append("mixing.json records label smoothing")
        elif cfg.get("mixing") or any((path / f).exists() for f in ("mixing.json", "train_mixing.csv")) or "mixing" in m:
            problems.append("mixing record or section present in a run without mixing")
        if (path / "balancing.json").exists():
            problems.append("balancing record present")
        problems += logits_problems(path, m, n_val)
    except Exception as e:  # noqa: BLE001
        problems.append(f"weight-decay records unreadable: {type(e).__name__}: {e}")
    return problems


def run_problems(path, model: str, arm: str, seed: int, expected_config: dict, reference_env: dict,
                 fingerprint: str = ext.FINGERPRINT, n_train: int = 3800, n_val: int = 950) -> list[str]:
    """The generic checks of the extension (called with the baseline arm name = no balancing record) plus the weight-decay checks."""
    generic = ext.run_problems(path, model, original_baseline_of(model), seed, expected_config, reference_env, fingerprint, n_train, n_val)
    return generic or decay_problems(path, model, arm, expected_config, n_val, n_train)


def execute(repo, model: str, out, reference_env: dict, seeds=SEEDS, device: str = "cuda", extra=(), command=None, expected=None, **kw) -> dict:
    command = command or (lambda arm, seed, target: train_command(model, arm, seed, target, device, extra))
    expected = expected or (lambda arm, seed: resolved_config(repo, model, arm, seed, device, extra))
    return ext.execute(repo, model, out, reference_env, seeds=(), device=device, extra=extra, command=command, expected=expected,
                       plan=jobs(model, seeds), problems_fn=run_problems, **kw)


# ------------------------------------------------------------------------------------------------ analysis
def criteria_for(criteria: dict, model: str) -> dict:
    return {**criteria, "baseline": reference_of(model), "preference": arms_of(model)}


def analyse(runs: dict, subset_csv, train_csv, criteria: dict, require_complete: bool = True) -> dict:
    """runs[model][arm][seed] = run directory (the reference arm included). Same statistics and rule as Phases 4b / 4c
    (`phase4ls.analyse`), with the arms W1-W4."""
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
