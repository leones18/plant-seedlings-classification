"""Phase-3 extension: statistics over ten seeds (supplementary analysis, defined before any run with seeds 3-9).

Per-run metrics come from `phase3.evaluate` (recomputed from val_predictions.csv); this module adds descriptive
statistics, paired per-seed differences with t-based 95 % intervals, per-class summaries, the original three-seed rule
and the extended ten-seed rule. Nothing here trains or modifies a run directory.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from .extension import EXT_SEEDS, ORIGINAL_SEEDS, arms_of, find_candidates, run_dir, sha256, verify_marker
from .phase3 import ARCHITECTURES, SCALAR_METRICS, apply_selection, collect, criteria_for, summarize

SEED_SETS = {"original_0-2": list(ORIGINAL_SEEDS), "new_3-9": list(EXT_SEEDS), "all_0-9": [*ORIGINAL_SEEDS, *EXT_SEEDS]}
# training time and epoch counts are described but get no interval: sessions differ and they are not outcomes
INTERVAL_METRICS = [m for m in SCALAR_METRICS if m not in ("best_epoch", "epochs_run", "train_seconds")]
ASSUMPTIONS = (
    "95 % interval of the mean paired difference: mean +/- t(0.975, n-1) * s / sqrt(n). It assumes that the per-seed "
    "differences are independent and approximately normally distributed (not testable with so few values). A seed only "
    "varies head initialisation, data order or sampling, augmentation and GPU non-determinism; the split and the 950 "
    "validation images are fixed, so the interval says nothing about new images. It is not adjusted for the many "
    "metrics and arms compared. The extension was decided after seeds 0-2 had been observed (supplementary, not "
    "preregistered; the interval for the new seeds 3-9 alone is shown as a sensitivity analysis). Checkpoints were "
    "selected on the same validation set. For seeds 0-2 the baselines come from an earlier Kaggle session than the "
    "balanced runs; for seeds 3-9 they share one session. Pairing is tighter for weighted loss (same sample order as "
    "the baseline of the seed) than for weighted sampling.")


def describe(values) -> dict:
    v = np.asarray(list(values), dtype=float)
    return {"n": len(v), "mean": math.fsum(v) / len(v), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def paired_interval(differences, level: float = 0.95) -> dict:
    d = np.asarray(list(differences), dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("an interval needs at least two paired differences")
    mean, sd = math.fsum(d) / n, float(d.std(ddof=1))
    t = float(stats.t.ppf(0.5 + level / 2, n - 1))
    half = t * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "se": sd / math.sqrt(n), "t": t, "low": mean - half, "high": mean + half,
            "median": float(np.median(d)), "min": float(d.min()), "max": float(d.max()),
            "seeds_up": int((d > 1e-12).sum()), "seeds_down": int((d < -1e-12).sum())}


def original_dirs(backup: str | Path, model: str) -> dict[str, dict[int, Path]]:
    """The verified runs of seeds 0-2: baselines from the Phase-2 backup, balanced arms from the Phase-3 backups."""
    backup = Path(backup)
    spec = ARCHITECTURES[model]
    base = backup / "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs"
    folder = {"efficientnet_b0": "phase3_efficientnet_b0_notebookd88e9f6b27_v1",
              "convnext_tiny": "phase3_convnext_tiny_notebook65ee84282e_v1"}[model]
    out = {spec["baseline"]: {s: base / model / f"lr{spec['lr']:g}_seed{s}" for s in ORIGINAL_SEEDS}}
    for arm in spec["arms"]:
        out[arm] = {s: run_dir(backup / folder / "kaggle_output/outputs_p3", model, arm, s) for s in ORIGINAL_SEEDS}
    return out


def extension_dirs(roots, model: str) -> dict[str, dict[int, Path]]:
    """Completed and unchanged runs of seeds 3-9 below the given output folders (identified by their markers)."""
    out: dict[str, dict[int, Path]] = {a: {} for a in arms_of(model)}
    for arm in arms_of(model):
        for seed in EXT_SEEDS:
            good = [c for c in find_candidates(roots, model, arm, seed) if not verify_marker(c, model, arm, seed)]
            digests = {sha256(c / "best.pt") + sha256(c / "val_predictions.csv") for c in good}
            if len(digests) > 1:
                raise ValueError(f"{arm} seed {seed}: several different completed runs: {[str(c) for c in good]}")
            if good:
                out[arm][seed] = good[0]
    return out


def analyse(runs: dict[str, dict[str, dict[int, Path]]], subset_csv, train_csv, criteria_original: dict,
            criteria_extension: dict, seed_sets: dict | None = None, require_complete: bool = True) -> dict:
    """runs[model][arm][seed] = run directory. Returns tables and decisions; no decision on incomplete seeds."""
    seed_sets = seed_sets or SEED_SETS
    every = sorted({s for v in seed_sets.values() for s in v})
    missing = [f"{model} {arm} seed {s}" for model, arms in runs.items() for arm in arms_of(model) for s in every
               if s not in arms.get(arm, {})]
    if missing and require_complete:
        raise ValueError(f"{len(missing)} runs missing: {missing}")
    desc, paired, intervals, per_class, per_run, decisions = [], [], [], [], [], []
    for model, arms in runs.items():
        spec = ARCHITECTURES[model]
        base = spec["baseline"]
        rows = collect({a: [arms[a][s] for s in every if s in arms.get(a, {})] for a in arms_of(model)}, subset_csv, train_csv)
        for r in rows:
            per_run.append({"model": model, "arm": r["arm"], "seed": r["seed"], **{m: r[m] for m in SCALAR_METRICS}})
        names = rows[0]["class_names"]
        for set_name, seeds in seed_sets.items():
            sub = [r for r in rows if r["seed"] in seeds]
            by = {(r["arm"], r["seed"]): r for r in sub}
            for arm in arms_of(model):
                have = [s for s in seeds if (arm, s) in by]
                if not have:
                    continue
                for m in SCALAR_METRICS:
                    desc.append({"model": model, "arm": arm, "seed_set": set_name, "metric": m, **describe(by[(arm, s)][m] for s in have)})
                for q in ("precision", "recall", "f1"):
                    values = np.array([by[(arm, s)]["per_class"][q] for s in have])
                    per_class += [{"model": model, "arm": arm, "seed_set": set_name, "class": c, "metric": q,
                                   **describe(values[:, i])} for i, c in enumerate(names)]
                if arm == base:
                    continue
                common = [s for s in have if (base, s) in by]
                for m in INTERVAL_METRICS:
                    d = [by[(arm, s)][m] - by[(base, s)][m] for s in common]
                    paired += [{"model": model, "arm": arm, "baseline": base, "seed_set": set_name, "metric": m, "seed": s,
                                "difference": x} for s, x in zip(common, d)]
                    if len(d) > 1:
                        intervals.append({"model": model, "arm": arm, "baseline": base, "seed_set": set_name, "metric": m,
                                          **paired_interval(d)})
        for set_name, criteria in (("original_0-2", criteria_original), ("all_0-9", criteria_extension)):
            seeds = seed_sets.get(set_name)
            if seeds is None:
                continue
            sub = [r for r in rows if r["seed"] in seeds]
            complete = all(sum(r["arm"] == a for r in sub) == len(seeds) for a in arms_of(model))
            if not complete or sorted(criteria["seeds"]) != sorted(seeds):
                decisions.append({"model": model, "seed_set": set_name, "decided": False, "reason": "incomplete seeds"})
                continue
            summary, deltas = summarize(sub, base)
            result = apply_selection(summary, deltas, criteria_for(criteria, model))
            decisions.append({"model": model, "seed_set": set_name, "decided": True, "selected": result["selected"],
                              "verdicts": result["verdicts"], "criteria": result["criteria"]})
    return {"per_run": pd.DataFrame(per_run), "descriptive": pd.DataFrame(desc), "paired_differences": pd.DataFrame(paired),
            "intervals": pd.DataFrame(intervals), "per_class": pd.DataFrame(per_class), "decisions": decisions,
            "missing": missing}


def comparison_table(result: dict) -> pd.DataFrame:
    """Original three-seed analysis next to the ten-seed extension, per balanced arm and key metric."""
    iv = result["intervals"]
    keys = ["model", "arm", "metric"]
    parts = []
    for set_name, tag in (("original_0-2", "3"), ("new_3-9", "new7"), ("all_0-9", "10")):
        sub = iv[iv.seed_set == set_name].set_index(keys)[["n", "mean", "low", "high", "seeds_up"]]
        parts.append(sub.add_suffix(f"_{tag}"))
    table = parts[0].join(parts[1:], how="outer").reset_index()
    qualifies = {(d["seed_set"], a): v["qualifies"] for d in result["decisions"] if d["decided"] for a, v in d["verdicts"].items()}
    table["qualifies_3"] = [qualifies.get(("original_0-2", a)) for a in table.arm]
    table["qualifies_10"] = [qualifies.get(("all_0-9", a)) for a in table.arm]
    return table


def markdown(result: dict) -> str:
    lines = ["# Phase 3 extension – ten seeds (supplementary analysis, validation only)", "",
             "Decided after the three-seed results were known; not preregistered, not confirmatory. No test-set result.", ""]
    if result["missing"]:
        lines += [f"**INCOMPLETE: {len(result['missing'])} runs missing – descriptive only, no extended decision.**", ""]
    desc = result["descriptive"]
    pct = lambda x: f"{x * 100:.2f}"  # noqa: E731
    for model, spec in ARCHITECTURES.items():
        d = desc[(desc.model == model) & (desc.seed_set == "all_0-9")]
        if d.empty:
            continue
        lines += [f"## {spec['label']}", "", "| Arm | Metric | n | Mean | SD | Median | Min | Max |", "|---|---|---|---|---|---|---|---|"]
        for arm in arms_of(model):
            for m in ("val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"):
                r = d[(d.arm == arm) & (d.metric == m)].iloc[0]
                lines.append(f"| {arm} | {m} | {r.n} | {pct(r['mean'])} | {pct(r.sd)} | {pct(r['median'])} | {pct(r['min'])} | {pct(r['max'])} |")
        lines += ["", "| Arm | Metric | Seed set | Mean difference (points) | 95 % interval | Seeds up |", "|---|---|---|---|---|---|"]
        iv = result["intervals"]
        for r in iv[(iv.model == model) & iv.metric.isin(["val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"])].itertuples():
            lines.append(f"| {r.arm} − {r.baseline} | {r.metric} | {r.seed_set} | {r.mean * 100:+.2f} | "
                         f"[{r.low * 100:+.2f}, {r.high * 100:+.2f}] | {r.seeds_up}/{r.n} |")
        lines.append("")
    lines += ["## Decisions", ""]
    for d in result["decisions"]:
        label = ARCHITECTURES[d["model"]]["label"]
        if not d["decided"]:
            lines.append(f"- {label}, {d['seed_set']}: no decision ({d['reason']})")
            continue
        verdicts = "; ".join(f"{a}: " + ", ".join(f"{k} {'pass' if v else 'fail'}" for k, v in x["tests"].items())
                             for a, x in d["verdicts"].items())
        lines.append(f"- {label}, {d['seed_set']}: **{d['selected'] or 'none (keep ' + ARCHITECTURES[d['model']]['baseline'] + ')'}** — {verdicts}")
    lines += ["", "## Assumptions and limitations of the intervals", "", ASSUMPTIONS, ""]
    return "\n".join(lines)


def load_criteria(repo: str | Path) -> tuple[dict, dict]:
    repo = Path(repo)
    return (yaml.safe_load((repo / "configs/phase3/selection_criteria.yaml").read_text()),
            yaml.safe_load((repo / "configs/phase3/selection_criteria_extension.yaml").read_text()))
