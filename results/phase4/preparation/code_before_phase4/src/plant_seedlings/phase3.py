"""Phase 3 (class balancing): evaluate the balanced arms of each architecture against that architecture's existing
Phase-2 baseline (B1/B2 vs. B0 for EfficientNet-B0, B3/B4 vs. C0 for ConvNeXt-Tiny) and apply the pre-defined selection
criteria separately per architecture. Reads only the artifacts that `fit()` wrote; never trains and never writes into a
run directory.

Run layout: <root>/<arm>/<model>/lr<lr>_seed<seed>/ for the balanced arms; the baselines live in the Phase-2 notebook
output (<root>/<model>/lr<lr>_seed<seed>/).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data.balancing import get_strategy, inverse_frequency_weights
from .phase2 import REQUIRED_FILES, RUN_SPECIFIC, _config_without
from .training.subset_eval import class_names_of, load_subset, manual_metrics

# the experiment matrix: per architecture the baseline, the two balanced arms (weighted loss, weighted sampler), the
# learning rate selected in Phase 2 and the config of every arm
ARCHITECTURES = {
    "efficientnet_b0": {"label": "EfficientNet-B0", "baseline": "B0", "arms": ("B1", "B2"), "lr": 0.001, "configs": {
        "B0": "configs/phase2/e3_efficientnet_b0.yaml",
        "B1": "configs/phase3/b1_efficientnet_b0_weighted_loss.yaml",
        "B2": "configs/phase3/b2_efficientnet_b0_weighted_sampler.yaml"}},
    "convnext_tiny": {"label": "ConvNeXt-Tiny", "baseline": "C0", "arms": ("B3", "B4"), "lr": 0.0001, "configs": {
        "C0": "configs/phase2/e4_convnext_tiny.yaml",
        "B3": "configs/phase3/b3_convnext_tiny_weighted_loss.yaml",
        "B4": "configs/phase3/b4_convnext_tiny_weighted_sampler.yaml"}},
}
ARM_STRATEGY = {a: s for spec in ARCHITECTURES.values()
                for a, s in zip((spec["baseline"], *spec["arms"]), ("none", "weighted_loss", "weighted_sampler"))}
BASELINE_OF = {a: spec["baseline"] for spec in ARCHITECTURES.values() for a in spec["arms"]}
# files every finished balanced run must have (strict_metrics.json is written by the run verification)
RUN_ARTIFACTS = (*REQUIRED_FILES, "balancing.json", "train_class_counts.csv", "strict_metrics.json")
FOCUS, CONFUSER = "Black-grass", "Loose Silky-bent"
# analysed per seed next to the decision (not decisive)
SECONDARY = [("minority_recall", "Minority-class recall"), ("black_grass_recall", "Black-grass recall"),
             ("black_grass_precision", "Black-grass precision"), ("black_grass_f1", "Black-grass F1")]
SCALAR_METRICS = ["val_accuracy", "val_macro_f1", "val_balanced_accuracy", "strict_accuracy", "strict_macro_f1",
                  "strict_balanced_accuracy", "minority_recall", "black_grass_recall", "black_grass_precision",
                  "black_grass_f1", "bg_as_lsb", "lsb_as_bg", "best_epoch", "epochs_run", "train_seconds"]
# config keys in which a balanced run may differ from the baseline run of the same seed
ALLOWED_DIFFERENCES = (RUN_SPECIFIC - {("seed",), ("train", "lr")}) | {("experiment_name",), ("balancing",)}


def config_differences(cfg: dict, ref: dict, extra_allowed: set = frozenset()) -> dict:
    """{key: (cfg value, ref value)} for every key in which a run may not differ from its baseline run."""
    allowed = ALLOWED_DIFFERENCES | set(extra_allowed)
    a, b = _config_without(cfg, allowed), _config_without(ref, allowed)
    return {".".join(k): (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def criteria_for(criteria: dict, model: str) -> dict:
    """The approved criteria applied to one architecture: only the arm names change, never a threshold."""
    spec = ARCHITECTURES[model]
    return {**criteria, "baseline": spec["baseline"], "preference": list(spec["arms"])}


def missing_artifacts(run: str | Path) -> list[str]:
    return [f for f in RUN_ARTIFACTS if not (Path(run) / f).is_file()]


def _scores(y_true, y_pred, n: int) -> dict:
    m = manual_metrics(y_true, y_pred, n)
    cm = m["confusion"].astype(float)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    recall = np.divide(tp, support, out=np.zeros(n), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(n), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n), where=precision + recall > 0)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "balanced_accuracy": float(recall[support > 0].mean()),
            "precision": precision, "recall": recall, "f1": f1, "support": support.astype(int), "confusion": m["confusion"]}


def minority_classes(train_counts: dict) -> list[str]:
    """Classes with fewer training images than the mean class size N / C (fixed by the training partition)."""
    mean = sum(train_counts.values()) / len(train_counts)
    return [c for c, n in train_counts.items() if n < mean]


def evaluate(run: str | Path, subset: set[str], minority: list[str]) -> dict:
    run = Path(run)
    metrics = json.loads((run / "metrics.json").read_text())
    names = class_names_of(run)
    idx = {c: i for i, c in enumerate(names)}
    pred = pd.read_csv(run / "val_predictions.csv")
    strict = pred[pred["filepath"].isin(subset)]
    if len(strict) != len(subset):
        raise ValueError(f"{run}: {len(subset) - len(strict)} strict images missing in the predictions")
    full = _scores(pred["true"].map(idx), pred["pred"].map(idx), len(names))
    st = _scores(strict["true"].map(idx), strict["pred"].map(idx), len(names))
    for key in ("accuracy", "macro_f1"):
        if not math.isclose(full[key], metrics[f"val_{key}"], abs_tol=1e-9):
            raise ValueError(f"{run}: recomputed {key} {full[key]} differs from metrics.json {metrics[f'val_{key}']}")
    bg, lsb = idx[FOCUS], idx[CONFUSER]
    return {"run_dir": str(run), "model": metrics["model"], "lr": metrics["lr"], "seed": metrics["seed"],
            "balancing": metrics.get("balancing", "none"), "val_accuracy": full["accuracy"],
            "val_macro_f1": full["macro_f1"], "val_balanced_accuracy": full["balanced_accuracy"],
            "strict_accuracy": st["accuracy"], "strict_macro_f1": st["macro_f1"],
            "strict_balanced_accuracy": st["balanced_accuracy"],
            "minority_recall": float(np.mean([full["recall"][idx[c]] for c in minority])),
            "black_grass_recall": float(full["recall"][bg]), "black_grass_precision": float(full["precision"][bg]),
            "black_grass_f1": float(full["f1"][bg]), "bg_as_lsb": int(full["confusion"][bg, lsb]),
            "lsb_as_bg": int(full["confusion"][lsb, bg]), "best_epoch": metrics["best_epoch"],
            "epochs_run": metrics["epochs_run"], "train_seconds": metrics["train_seconds"],
            "class_names": names, "per_class": {k: full[k] for k in ("precision", "recall", "f1", "support")},
            "confusion": full["confusion"]}


def arm_dirs(root: str | Path, model: str, lr: float, seeds: list[int]) -> list[Path]:
    return [Path(root) / model / f"lr{lr:g}_seed{s}" for s in seeds]


def collect(arms: dict[str, list[Path]], subset_csv: str | Path, train_csv: str | Path) -> list[dict]:
    subset = load_subset(subset_csv)
    train = pd.read_csv(train_csv)
    minority = minority_classes(train["label"].value_counts().sort_index().to_dict())
    rows = []
    for arm, dirs in arms.items():
        for run in dirs:
            if not (run / "metrics.json").is_file():
                raise FileNotFoundError(f"{arm}: run not finished: {run}")
            rows.append({"arm": arm, **evaluate(run, subset, minority)})
    return rows


def summarize(rows: list[dict], baseline: str = "B0") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(mean / sample SD per arm, paired per-seed differences to the baseline arm)."""
    df = pd.DataFrame([{k: r[k] for k in ["arm", "seed", *SCALAR_METRICS]} for r in rows])
    agg = df.groupby("arm")[SCALAR_METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "n_seeds", df.groupby("arm")["seed"].nunique())
    base = df[df.arm == baseline].set_index("seed")[SCALAR_METRICS]
    deltas = []
    for r in df[df.arm != baseline].itertuples():
        if r.seed in base.index:
            deltas.append({"arm": r.arm, "seed": r.seed,
                           **{m: getattr(r, m) - base.loc[r.seed, m] for m in SCALAR_METRICS}})
    return agg.reset_index(), pd.DataFrame(deltas, columns=["arm", "seed", *SCALAR_METRICS])


def apply_selection(summary: pd.DataFrame, deltas: pd.DataFrame, criteria: dict) -> dict:
    """The pre-defined rule of configs/phase3/selection_criteria.yaml. Refuses to decide on incomplete seeds."""
    s = summary.set_index("arm")
    base, seeds, metric = criteria["baseline"], set(criteria["seeds"]), criteria["primary_metric"]
    candidates = [a for a in criteria["preference"] if a in s.index]
    for arm in [base, *candidates]:
        if arm not in s.index or s.loc[arm, "n_seeds"] != len(seeds):
            raise ValueError(f"selection needs all seeds {sorted(seeds)} for {arm}")
    if not candidates:
        raise ValueError("no balanced arm to evaluate")
    eps = 1e-12
    verdicts = {}
    for arm in candidates:
        d = deltas[deltas.arm == arm]
        if set(d.seed) != seeds:
            raise ValueError(f"{arm}: paired seeds {sorted(set(d.seed))} != {sorted(seeds)}")
        gain = float(d[metric].mean())
        tests = {"mean_gain": gain >= criteria["min_mean_gain"] - eps,
                 "positive_seeds": int((d[metric] > eps).sum()) >= criteria["min_positive_seeds"],
                 "accuracy_guard": float(d["val_accuracy"].mean()) >= -criteria["max_accuracy_drop"] - eps,
                 "strict_guard": float(d["strict_macro_f1"].mean()) >= criteria["min_strict_gain"] - eps}
        verdicts[arm] = {"mean_gain": gain, "gain_per_seed": {int(r.seed): float(getattr(r, metric)) for r in d.itertuples()},
                         "tests": tests, "qualifies": all(tests.values())}
    ok = [a for a in candidates if verdicts[a]["qualifies"]]
    winner = None
    if ok:
        best = max(s.loc[a, f"{metric}_mean"] for a in ok)
        close = [a for a in ok if best - s.loc[a, f"{metric}_mean"] < criteria["min_mean_gain"]]
        winner = max(close, key=lambda a: (round(s.loc[a, f"{criteria['tie_metric']}_mean"], 12), -candidates.index(a)))
    return {"criteria": criteria, "verdicts": verdicts, "selected": winner, "propose_b3": winner is not None}


def check_conditions(rows: list[dict], train_csv: str | Path, smoke: bool = False) -> list[dict]:
    """Checks that the arms differ only by the balancing strategy and that it was computed from the training split.
    `smoke=True` additionally tolerates a different number of epochs (1-epoch smoke runs against the full baseline runs)."""
    checks: list[dict] = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})

    extra = {("train", "epochs")} if smoke else set()
    train = pd.read_csv(train_csv)
    by_run = {(r["arm"], r["seed"]): Path(r["run_dir"]) for r in rows}
    for (arm, seed), run in sorted(by_run.items()):
        tag = f"{arm} seed {seed}"
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        strategy = get_strategy(cfg)
        add(f"{tag}: balancing strategy = {ARM_STRATEGY[arm]}", strategy == ARM_STRATEGY[arm], strategy)
        if arm not in BASELINE_OF:
            continue
        base_arm = BASELINE_OF[arm]
        base = by_run.get((base_arm, seed))
        add(f"{tag}: baseline run {base_arm} of the same seed present", base is not None)
        if base is not None:
            ref = yaml.safe_load((base / "config.yaml").read_text())
            diff = config_differences(cfg, ref, extra)
            add(f"{tag}: config equals {base_arm} except the balancing strategy", not diff, diff or "no other difference")
            p, q = pd.read_csv(run / "val_predictions.csv"), pd.read_csv(base / "val_predictions.csv")
            add(f"{tag}: validation images, order and labels identical to {base_arm}",
                p[["filepath", "true"]].equals(q[["filepath", "true"]]), f"{len(p)} images")
        info = json.loads((run / "balancing.json").read_text())
        names = class_names_of(run)
        counts = train["label"].value_counts()
        add(f"{tag}: class counts = pinned training partition",
            info["class_counts"] == {c: int(counts[c]) for c in names}, f"n_train {info['n_train']}")
        epochs = pd.read_csv(run / "train_class_counts.csv").set_index("epoch")[names]
        add(f"{tag}: every epoch draws {len(train)} images", bool((epochs.sum(axis=1) == len(train)).all()), f"{len(epochs)} epochs")
        expected = np.array([counts[c] for c in names])
        if strategy == "weighted_loss":
            w = np.array([info["class_weights"][c] for c in names])
            add(f"{tag}: class weights = N / (C * n_c)", np.allclose(w, inverse_frequency_weights(expected)), "")
            add(f"{tag}: sampling unchanged (every training image once per epoch)", bool((epochs == expected).all().all()), "")
        else:
            mean = len(train) / len(names)
            sd = math.sqrt(len(train) * (1 / len(names)) * (1 - 1 / len(names)))
            worst = float((epochs - mean).abs().max().max())
            add(f"{tag}: sampled class counts within 5 SD of N / C = {mean:.1f}", worst <= 5 * sd,
                f"max deviation {worst:.1f}, 5 SD = {5 * sd:.1f}")
            add(f"{tag}: sampler active (no epoch draws exactly the training counts)", bool((epochs != expected).any(axis=1).all()), "")
            add(f"{tag}: no class weights in the loss", "class_weights" not in info, "")
    return checks


def write_report(rows: list[dict], out: str | Path, criteria: dict | None = None) -> Path:
    """CSV tables, Markdown summary and confusion matrices. With `criteria` the selection rule is applied."""
    from .utils.plotting import plot_confusion_matrix

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    present = sorted({r["arm"] for r in rows})
    baselines = [a for a in present if ARM_STRATEGY[a] == "none"]
    if len(baselines) != 1 or any(BASELINE_OF.get(a, baselines[0]) != baselines[0] for a in present):
        raise ValueError(f"one report compares one architecture with its own baseline, got arms {present}")
    baseline = baselines[0]
    summary, deltas = summarize(rows, baseline)
    summary.to_csv(out / "summary_by_arm.csv", index=False)
    deltas.to_csv(out / f"paired_deltas_vs_{baseline.lower()}.csv", index=False)
    pd.DataFrame([{k: r[k] for k in ["arm", "model", "lr", "balancing", "seed", *SCALAR_METRICS]} for r in rows]
                 ).to_csv(out / "runs.csv", index=False)
    names = rows[0]["class_names"]
    pc = pd.DataFrame([{"arm": r["arm"], "seed": r["seed"], "class": c,
                        **{k: r["per_class"][k][i] for k in ("precision", "recall", "f1", "support")}}
                       for r in rows for i, c in enumerate(names)])
    pcm = pc.groupby(["arm", "class"])[["precision", "recall", "f1"]].agg(["mean", "std"])
    pcm.columns = [f"{m}_{s}" for m, s in pcm.columns]
    pcm.to_csv(out / "per_class.csv")
    arms = [baseline, *[a for a in summary["arm"] if a != baseline]]
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        cm = sum(r["confusion"] for r in sub)
        pd.DataFrame(cm, index=names, columns=names).to_csv(out / f"confusion_{arm}_sum_over_seeds.csv")
        plot_confusion_matrix(cm, names, out / f"confusion_{arm}.png",
                              title=f"{arm} ({ARM_STRATEGY[arm]}), {len(sub)} seed(s) summed")

    s = summary.set_index("arm")

    def cell(arm, m, scale=100, nd=2):
        mu, sd = s.loc[arm, f"{m}_mean"] * scale, s.loc[arm, f"{m}_std"] * scale
        return f"{mu:.{nd}f}" + ("" if math.isnan(sd) else f" ± {sd:.{nd}f}")

    head = "| Metric | " + " | ".join(f"{a} ({ARM_STRATEGY[a]})" for a in arms) + " |"
    model = rows[0]["model"]
    label = ARCHITECTURES.get(model, {}).get("label", model)
    lines = [f"# Phase 3 – class balancing, {label} (validation results)", "",
             f"Pinned split v2d. Mean ± SD (n−1) over seeds; {baseline} = unchanged Phase-2 runs. Validation set reused for "
             "checkpoint selection and comparison; no test-set result, no significance claim.", "",
             f"Seeds per arm: " + ", ".join(f"{a}: {s.loc[a, 'n_seeds']}" for a in arms), "", head,
             "|---|" + "---|" * len(arms)]
    labels = [("val_macro_f1", "Macro-F1 (%) – primary"), ("val_accuracy", "Accuracy (%)"),
              ("val_balanced_accuracy", "Balanced accuracy (%)"), ("strict_macro_f1", "Strict macro-F1 (%)"),
              ("strict_accuracy", "Strict accuracy (%)"), ("strict_balanced_accuracy", "Strict balanced acc. (%)"),
              ("minority_recall", "Mean minority-class recall (%)"), ("black_grass_recall", "Black-grass recall (%)"),
              ("black_grass_precision", "Black-grass precision (%)"), ("black_grass_f1", "Black-grass F1 (%)")]
    lines += [f"| {label} | " + " | ".join(cell(a, m) for a in arms) + " |" for m, label in labels]
    lines += [f"| {label} | " + " | ".join(cell(a, m, 1, nd) for a in arms) + " |" for m, label, nd in (
        ("bg_as_lsb", "Black-grass → Loose Silky-bent (images/run)", 1), ("lsb_as_bg", "Loose Silky-bent → Black-grass", 1),
        ("best_epoch", "Best epoch", 1), ("train_seconds", "Training time (s)", 0))]
    if len(deltas):
        lines += ["", f"## Minority classes and Black-grass: paired differences to {baseline} (points)", "",
                  "| Arm | Metric | " + " | ".join(f"seed {x}" for x in sorted(deltas.seed.unique())) + " | mean | seeds improved |",
                  "|---|---|" + "---|" * (deltas.seed.nunique() + 2)]
        for arm in [a for a in arms if a != baseline]:
            d = deltas[deltas.arm == arm].sort_values("seed")
            for key, title in SECONDARY:
                lines.append(f"| {arm} | {title} | " + " | ".join(f"{v * 100:+.2f}" for v in d[key])
                             + f" | {d[key].mean() * 100:+.2f} | {int((d[key] > 1e-12).sum())}/{len(d)} |")
    lines += ["", "## Per-class F1 (%) – mean over seeds", "", "| Class | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    lines += [f"| {c} | " + " | ".join(f"{pcm.loc[(a, c), 'f1_mean'] * 100:.1f}" for a in arms) + " |" for c in names]
    lines += ["", "Per-class precision and recall with SD: `per_class.csv`."]
    if criteria is not None:
        decision = apply_selection(summary, deltas, criteria)
        (out / "selection.json").write_text(json.dumps(decision, indent=2))
        lines += ["", "## Pre-defined selection rule (practical criteria, not a significance test)", ""]
        for arm, v in decision["verdicts"].items():
            lines.append(f"- {arm}: mean paired gain {v['mean_gain'] * 100:+.2f} points; "
                         + ", ".join(f"{k} {'pass' if ok else 'fail'}" for k, ok in v["tests"].items())
                         + f" → {'qualifies' if v['qualifies'] else 'does not qualify'}")
        lines.append(f"- Selected for {label}: **{decision['selected'] or f'none (keep {baseline})'}**")
    md = out / "summary.md"
    md.write_text("\n".join(lines) + "\n")
    return md
