"""Publication assets of Phase 4 (MixUp / CutMix): tables 33-48 and figures 29-42, from the 60 verified runs.

    .venv/bin/python -I scripts/build_phase4_assets.py

Run after scripts/phase4_analysis.py and scripts/verify_phase4_results.py (whose loaders and aggregates are reused; its result must
be PASS). Writes new files only (tables/table33..48_p4_*, figures/fig29..42_p4_*, captions_phase4.md, README_phase4.md); earlier
assets are not renumbered or touched. --replace-own rewrites the files of this script only; --dry-run DIR is a code test on a
stand-in tree (never for results).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V4 = load_module("verify_p4", "verify_phase4_results.py")
B = load_module("assets_p3b", "build_phase3_assets.py")
V = V4.V
ARMS = ["B0", "A1", "A2", "C0", "A3", "A4"]
NEWARMS = ["A1", "A2", "A3", "A4"]
SEEDS, ORIG = V4.SEEDS, V4.ORIG
MODEL_OF, METHOD = V4.MODEL_OF, V4.METHOD
BASE_OF = {a: V4.BASE[MODEL_OF[a]] for a in ARMS}
KIND = {**{b: "none" for b in V4.BASE.values()}, **METHOD}
COLOR = {"none": "#2a78d6", "mixup": "#eb6834", "cutmix": "#1baf7a"}
MARKER = {"none": "o", "mixup": "s", "cutmix": "D"}
KLABEL = {"none": "baseline (no mixing)", "mixup": "MixUp", "cutmix": "CutMix"}
SHORT = {"efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
INK, INK2, GRID = B.INK, B.INK2, B.GRID
METRIC_LABEL = B.METRIC_LABEL
IV_METRICS = [m for m in V.METRICS if m not in ("best_epoch", "epochs_run", "train_seconds")]
COUNTS = ("bg_as_lsb", "lsb_as_bg")
BG, LSB = V.BG, V.LSB
scale = lambda m: 1 if m in COUNTS else 100  # noqa: E731


def hand(seedsets=True):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], ls="", marker=MARKER[k], ms=6, color=COLOR[k], mec="white", label=KLABEL[k]) for k in COLOR]
    if seedsets:
        h += [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, label="seed 0–2"), Line2D([], [], ls="", marker="o", ms=5, mfc=INK2, mec=INK2, label="seed 3–9")]
    return h


def pts(ax, x, y, arm, size=12):
    c, mk = COLOR[KIND[arm]], MARKER[KIND[arm]]
    for idx, face in ((slice(0, 3), "white"), (slice(3, 10), c)):
        ax.scatter(np.asarray(x)[idx], np.asarray(y)[idx], s=size, marker=mk, facecolors=face, edgecolors=c, linewidths=0.8, zorder=4)


def values(runs, arm, m):
    return np.array([runs[(arm, s)]["values"][m] for s in SEEDS], float)


def image_level(runs, ref):
    base = runs[("B0", 0)]["pred"][["filepath", "true"]].reset_index(drop=True)
    truth = base["true"].to_numpy()
    preds = {k: r["pred"].set_index("filepath").loc[base.filepath, "pred"].to_numpy() for k, r in runs.items()}
    probs = {k: r["pred"].set_index("filepath").loc[base.filepath, "prob_max"].to_numpy() for k, r in runs.items()}
    changes = []
    for arm in NEWARMS:
        for k in SEEDS:
            ca, cb = preds[(arm, k)] == truth, preds[(BASE_OF[arm], k)] == truth
            fixed, broken = ca & ~cb, cb & ~ca
            pair = np.isin(truth, [BG, LSB])
            changes.append({"arm": arm, "baseline": BASE_OF[arm], "seed": k, "correct_baseline": int(cb.sum()), "correct_arm": int(ca.sum()), "fixed": int(fixed.sum()),
                            "broken": int(broken.sum()), "net": int(ca.sum() - cb.sum()), "prediction_changed": int((preds[(arm, k)] != preds[(BASE_OF[arm], k)]).sum()),
                            "fixed_bg_or_lsb": int((fixed & pair).sum()), "broken_bg_or_lsb": int((broken & pair).sum())})
    keys = list(runs)
    wrong = np.array([preds[k] != truth for k in keys])
    per = base.copy()
    for arm in ARMS:
        per[f"wrong_{arm}_of_10"] = np.sum([preds[(arm, k)] != truth for k in SEEDS], axis=0)
    per["wrong_of_60_runs"] = wrong.sum(0)
    per["strict_subset"] = per.filepath.isin(ref["strict"])
    stack, pm = np.array([preds[k] for k in keys]), np.array([probs[k] for k in keys])
    modal, modal_n, conf = [], [], []
    for i, t in enumerate(truth):
        w = pd.Series(stack[:, i][stack[:, i] != t])
        if len(w):
            c = w.value_counts()
            modal.append(sorted(c[c == c.max()].index)[0]); modal_n.append(int(c.max())); conf.append(float(pm[:, i][stack[:, i] != t].mean()))
        else:
            modal.append(""); modal_n.append(0); conf.append(float("nan"))
    per["most_frequent_wrong_prediction"], per["runs_with_that_prediction"], per["mean_top_probability_when_wrong"] = modal, modal_n, conf
    errors = per[per.wrong_of_60_runs > 0].sort_values(["wrong_of_60_runs", "filepath"], ascending=[False, True]).reset_index(drop=True)
    return pd.DataFrame(changes), errors


def tables(runs, ref, agg, decisions, an, changes, errors, ver, manifest, write):
    names, val_n = ref["names"], ref["val"].label.value_counts()
    write(pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "treatment": KIND[a], "seed": s, "seed_set": "original_0-2" if s < 3 else "new_3-9", **runs[(a, s)]["values"]}
                        for a in ARMS for s in SEEDS]), "table33_p4_all_runs")
    write(pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "treatment": KIND[a], "metric": m, "label": METRIC_LABEL[m], **agg["desc"][(a, m)]} for a in ARMS for m in V.METRICS]), "table34_p4_summary_by_arm")
    write(pd.DataFrame([{"arm": a, "baseline": BASE_OF[a], "seed": s, "metric": m, "difference": agg["paired"][(a, m)][s], "difference_points": agg["paired"][(a, m)][s] * scale(m),
                         "unit": "images" if m in COUNTS else "percentage points"} for a in NEWARMS for m in IV_METRICS for s in SEEDS]), "table35_p4_paired_differences")
    iv = an["intervals_by_seed_set"]
    rows = []
    for r in iv.itertuples():
        f = scale(r.metric)
        rows.append({"arm": r.arm, "baseline": r.baseline, "seed_set": r.seed_set, "metric": r.metric, "label": METRIC_LABEL[r.metric], "n": r.n, "mean_difference": r.mean * f,
                     "sd": r.sd * f, "ci95_low": r.low * f, "ci95_high": r.high * f, "seeds_higher": r.seeds_up, "seeds_equal": r.n - r.seeds_up - r.seeds_down, "seeds_lower": r.seeds_down,
                     "unit": "images" if r.metric in COUNTS else "percentage points"})
    write(pd.DataFrame(rows), "table36_p4_intervals_by_seed_set")
    rows = []
    for a in NEWARMS:
        for m in ("val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"):
            d = np.array([agg["paired"][(a, m)][s] for s in SEEDS]) * 100
            loo = np.array([np.delete(d, i).mean() for i in range(10)])
            i = int(np.argmax(np.abs(loo - d.mean())))
            rows.append({"arm": a, "baseline": BASE_OF[a], "metric": m, "label": METRIC_LABEL[m], "mean_difference": d.mean(), "median_difference": float(np.median(d)),
                         "leave_one_out_min": loo.min(), "leave_one_out_max": loo.max(), "most_influential_seed": SEEDS[i], "difference_of_that_seed": d[i],
                         "mean_without_that_seed": loo[i], "unit": "percentage points"})
    write(pd.DataFrame(rows), "table37_p4_sensitivity")
    crit = yaml.safe_load((REPO / "configs/phase4/selection_criteria.yaml").read_text())
    rows = []
    for a in NEWARMS:
        v = decisions[MODEL_OF[a]]["verdicts"][a]
        d = lambda m: list(agg["paired"][(a, m)].values())  # noqa: E731
        for name, observed, threshold in (("mean_gain", math.fsum(d("val_macro_f1")) / 10, f">= {crit['min_mean_gain']}"), ("positive_seeds", sum(x > 1e-12 for x in d("val_macro_f1")), f">= {crit['min_positive_seeds']} of 10"),
                                          ("accuracy_guard", math.fsum(d("val_accuracy")) / 10, f">= -{crit['max_accuracy_drop']}"), ("strict_guard", math.fsum(d("strict_macro_f1")) / 10, f">= {crit['min_strict_gain']}")):
            rows.append({"arm": a, "baseline": BASE_OF[a], "criterion": name, "observed": observed, "threshold": threshold, "passed": v["tests"][name], "arm_qualifies": v["qualifies"],
                         "fragile": v["fragile"], "selected_for_architecture": decisions[MODEL_OF[a]]["selected"] or "none (keep baseline)"})
    write(pd.DataFrame(rows), "table38_p4_selection")
    pc = an["per_class"]
    pc = pc.assign(minority_class=pc["class"].isin(ref["minority"]), support=pc["class"].map(lambda c: int(val_n[c])))
    write(pc, "table39_p4_per_class")
    rows = []
    for a in ARMS:
        for c in [*ref["minority"], "mean over the 7 minority classes"]:
            v = values(runs, a, "minority_recall") if c not in names else np.array([runs[(a, s)]["full"]["recall"][names.index(c)] for s in SEEDS])
            b = values(runs, BASE_OF[a], "minority_recall") if c not in names else np.array([runs[(BASE_OF[a], s)]["full"]["recall"][names.index(c)] for s in SEEDS])
            rows.append({"arm": a, "class": c, "mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v), "min": v.min(), "max": v.max(), "delta_to_baseline": v.mean() - b.mean()})
    write(pd.DataFrame(rows), "table40_p4_minority_recall")
    rows = []
    for a in ARMS:
        cm = sum(runs[(a, s)]["full"]["cm"] for s in SEEDS)
        off = sorted(((int(cm[i, j]), names[i], names[j]) for i in range(12) for j in range(12) if i != j and cm[i, j]), key=lambda x: (-x[0], x[1], x[2]))
        total, bi, li = sum(x[0] for x in off), names.index(BG), names.index(LSB)
        pair = int(cm[bi, li] + cm[li, bi])
        for rank, (c, t, p) in enumerate(off, 1):
            rows.append({"arm": a, "rank": rank, "true_class": t, "predicted_class": p, "count_10_seeds": c, "total_errors_10_seeds": total, "bg_lsb_pair_errors": pair, "bg_lsb_pair_share": pair / total})
    write(pd.DataFrame(rows), "table41_p4_confusions")
    write(changes, "table42_p4_image_changes")
    write(errors, "table43_p4_error_images")
    dyn = an["dynamics"]
    g = dyn.groupby("arm")
    rows = []
    for a in ARMS:
        x = dyn[dyn.arm == a]
        rows.append({"arm": a, "model": MODEL_OF[a], "treatment": KIND[a], "runs": len(x), "epochs_run_mean": x.epochs_run.mean(), "epochs_run_median": x.epochs_run.median(),
                     "runs_ended_before_epoch_30": int(x.ended_before_epoch_30.sum()), "runs_reaching_epoch_30": int((~x.ended_before_epoch_30).sum()), "best_epoch_mean": x.best_epoch.mean(),
                     "best_epoch_median": x.best_epoch.median(), "runs_best_in_last_3_epochs": int(x.best_in_last_3_epochs.sum()), "epochs_to_99pct_of_best_mean": x.epochs_to_99pct_of_best.mean(),
                     "val_loss_at_best_mean": x.val_loss_at_best.mean(), "val_macro_f1_last_epoch_mean": x.val_macro_f1_last_epoch.mean(), "train_seconds_mean": x.train_seconds.mean()})
    write(pd.DataFrame(rows), "table44_p4_training_dynamics")
    rows = []
    for a in NEWARMS:
        for key, name in (("ended_before_epoch_30", "method run ended before epoch 30"), ("best_in_last_3_epochs", "method run's best epoch in its last 3 epochs")):
            x, b = dyn[dyn.arm == a].set_index("seed"), dyn[dyn.arm == BASE_OF[a]].set_index("seed")
            d = (x.val_macro_f1_best - b.val_macro_f1_best) * 100
            for flag in (True, False):
                sel = x[key] == flag
                rows.append({"arm": a, "baseline": BASE_OF[a], "split": name, "value": flag, "runs": int(sel.sum()), "mean_difference_points": float(d[sel].mean()) if sel.any() else float("nan"),
                             "median_difference_points": float(d[sel].median()) if sel.any() else float("nan"), "seeds_higher": int((d[sel] > 1e-9).sum())})
    write(pd.DataFrame(rows), "table45_p4_early_stopping_split")
    mix = dyn[dyn.arm.isin(NEWARMS)][["model", "arm", "seed", "mixed_batch_fraction", "mean_lambda", "mean_min_lambda"]].copy()
    mix["method"] = mix.arm.map(METHOD)
    mix["replaced_pixel_fraction_cutmix"] = np.where(mix.method == "cutmix", 1 - mix.mean_lambda, np.nan)
    write(mix, "table46_p4_mixing_statistics")
    rows = [{"item": f"independent verification: {x['group']}", "passed": x["passed"], "total": x["total"]} for x in ver.get("groups", [])]
    if manifest:
        rows += [{"item": k, "passed": v[0], "total": v[1]} for k, v in manifest["summary_counts"].items()]
    write(pd.DataFrame(rows, columns=["item", "passed", "total"]), "table47_p4_verification")
    rows = []
    for a in ARMS:
        r = {"configuration": a, "architecture": SHORT[MODEL_OF[a]], "treatment": KLABEL[KIND[a]], "seeds": 10}
        for m in ("val_accuracy", "val_macro_f1", "strict_macro_f1", "minority_recall", "black_grass_f1"):
            d = agg["desc"][(a, m)]
            r[m] = f"{d['mean'] * 100:.2f} ± {d['sd'] * 100:.2f}"
        if a in NEWARMS:
            q = agg["intervals"][(a, "val_macro_f1")]
            r["delta_macro_f1_points_95ci"] = f"{q['mean'] * 100:+.2f} [{q['low'] * 100:+.2f}, {q['high'] * 100:+.2f}]"
            r["seeds_higher"] = f"{q['seeds_up']}/10"
        else:
            r["delta_macro_f1_points_95ci"], r["seeds_higher"] = "baseline", "–"
        rows.append(r)
    write(pd.DataFrame(rows), "table48_p4_paper_main")


def figures(runs, ref, agg, decisions, an, errors, fig_dir, written):
    plt = B.setup_mpl()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D

    names = ref["names"]
    save = lambda fig, name, data: B.save(fig, fig_dir, name, data, written)  # noqa: E731
    long = lambda metrics: pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "metric": m, "seed": s, "value": runs[(a, s)]["values"][m]} for a in ARMS for m in metrics for s in SEEDS])  # noqa: E731
    note = lambda fig, text, y=-0.01: fig.text(0.01, y, text, fontsize=6.6, color=INK2, va="top")  # noqa: E731
    dyn, curves = an["dynamics"], an["curves"]

    # F29 main results
    metrics = ["val_macro_f1", "val_accuracy", "minority_recall"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.1), sharey=True)
    order = ARMS[::-1]
    for ax, m in zip(axes, metrics):
        for y, arm in enumerate(order):
            v = values(runs, arm, m) * 100
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1), fmt=MARKER[KIND[arm]], color=COLOR[KIND[arm]], ms=7, mec=INK, mew=0.7, capsize=3, zorder=5)
            pts(ax, v, y + 0.2 + np.linspace(0, 0.22, 10), arm)
            ax.text(v.mean(), y - 0.2, f"{v.mean():.2f} ± {v.std(ddof=1):.2f}", ha="center", va="top", fontsize=6.3, color=INK2, zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        for model in V4.BASE:
            base = values(runs, V4.BASE[model], m).mean() * 100
            ys = [order.index(a) for a in V4.arms_all(model)]
            ax.plot([base, base], [min(ys) - 0.45, max(ys) + 0.5], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axhline(2.58, color=GRID, lw=1.2)
        allv = np.concatenate([values(runs, a, m) for a in ARMS]) * 100
        pad = (allv.max() - allv.min()) * 0.08
        ax.set(xlim=(allv.min() - pad, allv.max() + pad), ylim=(-0.65, 5.6))
        ax.set_title(f"{METRIC_LABEL[m]} (%)", loc="left")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes[0].set_yticks(range(6), [f"{a}  {SHORT[MODEL_OF[a]].replace('EfficientNet-B0', 'EffNet-B0')}" for a in order])
    fig.legend(handles=hand() + [Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="baseline mean")], loc="upper center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.55, 1.09))
    fig.tight_layout()
    save(fig, "fig29_p4_main_results", long(metrics))

    # F30 distributions
    metrics = ["val_macro_f1", "val_accuracy"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharey="row")
    for r_, m in enumerate(metrics):
        for c_, model in enumerate(V4.BASE):
            ax = axes[r_, c_]
            for x, arm in enumerate(V4.arms_all(model)):
                v, col = values(runs, arm, m) * 100, COLOR[KIND[arm]]
                ax.boxplot(v, positions=[x - 0.12], widths=0.22, showfliers=False, medianprops={"color": col, "lw": 1.8}, boxprops={"color": col}, whiskerprops={"color": col}, capprops={"color": col}, manage_ticks=False)
                pts(ax, x + 0.1 + np.linspace(0, 0.12, 10), v, arm)
                ax.errorbar(x + 0.34, v.mean(), yerr=v.std(ddof=1), fmt="_", color=INK, ms=9, mew=1.6, capsize=2.5, lw=1)
            ax.set_xticks(range(3), [f"{a}\n{KLABEL[KIND[a]].replace(' (no mixing)', '')}" for a in V4.arms_all(model)], fontsize=6.8)
            ax.set_xlim(-0.45, 2.55)
            ax.set_title(f"{SHORT[model]}: {METRIC_LABEL[m]} (%)", loc="left")
            ax.grid(axis="x", visible=False)
    fig.legend(handles=hand() + [Line2D([], [], color=INK, marker="_", ls="", ms=9, mew=1.6, label="mean ± SD")], loc="upper center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, 1.08))
    note(fig, "Box: quartiles and median of ten seeds, whiskers 1.5 × IQR. Points: single seeds. Axes do not start at zero.")
    fig.tight_layout()
    save(fig, "fig30_p4_distributions", long(metrics))

    # F31 paired differences with 95 % intervals
    metrics = ["val_macro_f1", "val_accuracy", "val_balanced_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"]
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 7.4), sharex=True)
    rows = []
    for ax, m in zip(axes.ravel(), metrics):
        for x, arm in enumerate(NEWARMS):
            d = np.array([agg["paired"][(arm, m)][s] for s in SEEDS]) * 100
            q = agg["intervals"][(arm, m)]
            pts(ax, x - 0.26 + np.linspace(0, 0.24, 10), d, arm)
            ax.errorbar(x + 0.14, q["mean"] * 100, yerr=[[(q["mean"] - q["low"]) * 100], [(q["high"] - q["mean"]) * 100]], fmt=MARKER[KIND[arm]], color=COLOR[KIND[arm]], ms=6.5, mec=INK, mew=0.7, capsize=3, zorder=5)
            ax.text(x + 0.25, q["mean"] * 100, f"{q['mean'] * 100:+.2f}".replace("-", "−"), fontsize=6.5, va="center", color=INK, zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.9})
            rows.append({"arm": arm, "baseline": BASE_OF[arm], "metric": m, "mean": q["mean"], "ci95_low": q["low"], "ci95_high": q["high"], **{f"seed{s}": agg["paired"][(arm, m)][s] for s in SEEDS}})
        ax.axhline(0, color=INK, lw=0.8)
        if m == "val_macro_f1":
            ax.axhline(0.25, color=INK2, lw=0.9, ls=(0, (3, 2)))
            ax.text(3.6, 0.27, "required +0.25", fontsize=6.2, color=INK2, va="bottom", ha="right")
        ax.set_title(f"Δ {METRIC_LABEL[m]} (points)", loc="left")
        ax.axvline(1.5, color=GRID, lw=1.2)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.45, 3.65)
    for ax in axes[-1]:
        ax.set_xticks(range(4), [f"{a}−{BASE_OF[a]}\n{KLABEL[KIND[a]]}\n{SHORT[MODEL_OF[a]].replace('EfficientNet-B0', 'EffNet-B0').replace('ConvNeXt-Tiny', 'ConvNeXt')}" for a in NEWARMS], fontsize=6.6)
    fig.legend(handles=hand()[1:], loc="upper center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, 1.05))
    note(fig, "Small markers: paired difference per seed. Large marker and bar: mean of ten differences and its t-based 95 % interval (training variability on the fixed\nvalidation split; not adjusted for multiple comparisons).")
    fig.tight_layout()
    save(fig, "fig31_p4_paired_intervals", pd.DataFrame(rows))

    # F32 seed sets
    iv = an["intervals_by_seed_set"]
    metrics = ["val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"]
    styles = {"original_0-2": (0.24, "white", "seeds 0–2"), "new_3-9": (0.0, "#c9c8c3", "seeds 3–9"), "all_0-9": (-0.24, None, "seeds 0–9")}
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 4.4), sharey=True)
    for ax, m in zip(axes, metrics):
        for y, arm in enumerate(NEWARMS[::-1]):
            col = COLOR[KIND[arm]]
            for st, (off, face, _) in styles.items():
                q = iv[(iv.arm == arm) & (iv.seed_set == st) & (iv.metric == m)].iloc[0]
                ax.errorbar(q["mean"] * 100, y + off, xerr=[[(q["mean"] - q["low"]) * 100], [(q["high"] - q["mean"]) * 100]], fmt=MARKER[KIND[arm]], color=col, ms=5.5, mfc=face or col, mec=col, mew=1.1, capsize=2, lw=1.2, ls="")
        ax.axvline(0, color=INK, lw=0.8)
        ax.axhline(1.5, color=GRID, lw=1.2)
        ax.set_title(METRIC_LABEL[m].replace("Minority-class recall", "Minority recall").replace("Black-grass F1", "BG F1"), loc="left", fontsize=7.6)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=6.5)
    axes[0].set_yticks(range(4), [f"{a}−{BASE_OF[a]}" for a in NEWARMS[::-1]])
    sh = [Line2D([], [], ls="", marker="o", ms=6, mfc=f or INK2, mec=INK2, label=l) for _, (_, f, l) in styles.items()]
    fig.legend(handles=hand(False)[1:] + sh, loc="upper center", ncol=5, fontsize=6.6, bbox_to_anchor=(0.53, 1.07))
    fig.supxlabel("Mean paired difference to the baseline (percentage points) with 95 % interval", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig32_p4_seed_sets", iv[iv.metric.isin(metrics)])

    # F33 leave-one-seed-out
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=False)
    rows = []
    for ax, m in zip(axes, ["val_macro_f1", "val_accuracy", "black_grass_f1"]):
        for x, arm in enumerate(NEWARMS):
            s_, q = agg["sens"][(arm, m)], agg["intervals"][(arm, m)]
            ax.plot([x, x], [s_["leave_one_out_min"] * 100, s_["leave_one_out_max"] * 100], color=COLOR[KIND[arm]], lw=5, alpha=0.45, solid_capstyle="butt")
            ax.scatter([x], [q["mean"] * 100], s=30, marker=MARKER[KIND[arm]], color=COLOR[KIND[arm]], edgecolors=INK, linewidths=0.6, zorder=4)
            ax.scatter([x + 0.18], [s_["median"] * 100], s=22, marker="x", color=INK, zorder=5)
            rows.append({"arm": arm, "metric": m, "mean": q["mean"], "median": s_["median"], "leave_one_out_min": s_["leave_one_out_min"], "leave_one_out_max": s_["leave_one_out_max"]})
        ax.axhline(0, color=INK, lw=0.8)
        if m == "val_macro_f1":
            ax.axhline(0.25, color=INK2, lw=0.9, ls=(0, (3, 2)))
        ax.set_xticks(range(4), NEWARMS)
        ax.set_xlim(-0.5, 3.6)
        ax.set_title(f"Δ {METRIC_LABEL[m]} (points)", loc="left", fontsize=8)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=[Line2D([], [], color=INK2, lw=5, alpha=0.45, label="range of the mean when one seed is left out"), Line2D([], [], ls="", marker="o", color=INK2, label="mean of ten"),
                        Line2D([], [], ls="", marker="x", color=INK, label="median")], loc="upper center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig33_p4_leave_one_out", pd.DataFrame(rows))

    # F34 per-class F1 (absolute) and F35 per-class change
    pc = an["per_class"]
    seq = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#2a78d6", "#0f3c70"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2), sharey=True, layout="constrained")
    rows = []
    for ax, q in zip(axes, ("recall", "f1")):
        mat = np.array([[pc[(pc.arm == a) & (pc["class"] == c) & (pc.metric == q)]["mean"].iloc[0] for a in ARMS] for c in names]) * 100
        im = ax.imshow(mat, cmap=seq, vmin=80, vmax=100, aspect="auto")
        for i in range(12):
            for j in range(6):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.4, color="white" if mat[i, j] > 87 else INK)
                rows.append({"arm": ARMS[j], "class": names[i], "metric": q, "mean": mat[i, j] / 100})
        ax.set_xticks(range(6), ARMS)
        ax.set_yticks(range(12), [n + (" *" if n in ref["minority"] else "") for n in names])
        ax.axvline(2.5, color="white", lw=3)
        ax.set_title("Recall (%)" if q == "recall" else "F1 (%)", loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.75).set_label("%")
    note(fig, "* minority class. Mean of ten seeds. Colour scale starts at 80 %.", y=-0.005)
    save(fig, "fig34_p4_per_class_heatmap", pd.DataFrame(rows))
    div = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f0efec", "#2a78d6"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.0), sharey=True, layout="constrained")
    rows = []
    for ax, q in zip(axes, ("precision", "recall", "f1")):
        get = lambda a, c: pc[(pc.arm == a) & (pc["class"] == c) & (pc.metric == q)]["mean"].iloc[0]  # noqa: E731
        mat = np.array([[get(a, c) - get(BASE_OF[a], c) for a in NEWARMS] for c in names]) * 100
        im = ax.imshow(mat, cmap=div, norm=TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4), aspect="auto")
        for i in range(12):
            for j in range(4):
                ax.text(j, i, "0" if abs(mat[i, j]) < 5e-13 else ("0.0" if abs(mat[i, j]) < 0.05 else f"{mat[i, j]:+.1f}"), ha="center", va="center", fontsize=6.2, color="white" if abs(mat[i, j]) > 2.6 else INK)
                rows.append({"arm": NEWARMS[j], "class": names[i], "metric": q, "delta": mat[i, j] / 100})
        ax.set_xticks(range(4), [f"{a}−{BASE_OF[a]}" for a in NEWARMS], fontsize=6.2)
        ax.set_yticks(range(12), [n + (" *" if n in ref["minority"] else "") for n in names])
        ax.axvline(1.5, color="white", lw=3)
        ax.set_title(f"Δ {'F1' if q == 'f1' else q} (points)", loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.75, label="points (red: lower, blue: higher; clipped at ±4)")
    save(fig, "fig35_p4_per_class_delta", pd.DataFrame(rows))

    # F36 minority-class recall, F37 Black-grass
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    rows, lo = [], 100.0
    support = ref["val"].label.value_counts()
    for ax, model in zip(axes, V4.BASE):
        for j, arm in enumerate(V4.arms_all(model)):
            for x, c in enumerate(ref["minority"]):
                v = np.array([runs[(arm, s)]["full"]["recall"][names.index(c)] for s in SEEDS]) * 100
                ax.errorbar(x + (j - 1) * 0.24, v.mean(), yerr=v.std(ddof=1), fmt=MARKER[KIND[arm]], color=COLOR[KIND[arm]], ms=6, mec="white", mew=0.8, capsize=2.5)
                lo = min(lo, v.mean() - v.std(ddof=1))
                rows.append({"arm": arm, "class": c, "mean": v.mean() / 100, "sd": v.std(ddof=1) / 100})
        ax.set_title(f"{SHORT[model]}: recall of the minority classes (%), mean ± SD over 10 seeds", loc="left")
        ax.grid(axis="x", visible=False)
    for ax in axes:
        ax.set_ylim(math.floor(lo - 1), 101)
    axes[-1].set_xticks(range(7), [f"{c.replace(' ', chr(10), 1)}\n(n={support[c]})" for c in ref["minority"]], fontsize=6.8)
    fig.legend(handles=hand(False), loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.045))
    fig.tight_layout()
    save(fig, "fig36_p4_minority_recall", pd.DataFrame(rows))
    panels = [("black_grass_recall", "Recall (%)"), ("black_grass_precision", "Precision (%)"), ("black_grass_f1", "F1 (%)"), ("bg_as_lsb", "BG → LSB (images/run)"), ("lsb_as_bg", "LSB → BG (images/run)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8))
    top = max(max(values(runs, a, m).max() for a in ARMS) for m in COUNTS)
    for ax, (m, title) in zip(axes.ravel(), panels):
        for x, arm in enumerate(ARMS):
            v, xx = values(runs, arm, m) * scale(m), x + (0.5 if x >= 3 else 0)
            ax.errorbar(xx - 0.1, v.mean(), yerr=v.std(ddof=1), fmt=MARKER[KIND[arm]], color=COLOR[KIND[arm]], ms=6.5, mec=INK, mew=0.7, capsize=2.5, zorder=5)
            pts(ax, xx + 0.14 + np.linspace(0, 0.26, 10), v, arm, size=8)
        ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], ARMS)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if m in COUNTS:
            ax.set_ylim(0, top + 1.5)
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles=hand(), loc="upper left", fontsize=7)
    axes[1, 2].text(0.02, 0.0, f"{support[BG]} Black-grass, {support[LSB]} Loose Silky-bent\nvalidation images\nB0, A1, A2: EfficientNet-B0\nC0, A3, A4: ConvNeXt-Tiny", fontsize=6.8, color=INK2, transform=axes[1, 2].transAxes)
    fig.tight_layout()
    save(fig, "fig37_p4_black_grass", long([m for m, _ in panels]))

    # F38 confusion matrices
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 9.0), layout="constrained")
    rows = []
    for ax, arm in zip(axes.ravel(), ["B0", "C0", "A1", "A3", "A2", "A4"]):
        cm = sum(runs[(arm, k)]["full"]["cm"] for k in SEEDS)
        norm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        for i in range(12):
            for j in range(12):
                if cm[i, j]:
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=4.6 if cm[i, j] > 999 else 5.2, color="white" if norm[i, j] > 60 else INK)
                rows.append({"arm": arm, "true": names[i], "pred": names[j], "count_10_seeds": int(cm[i, j]), "row_percent": norm[i, j]})
        left = arm in ("B0", "A1", "A2")
        ax.set_xticks(range(12), [str(i + 1) for i in range(12)], fontsize=6)
        ax.set_yticks(range(12), [f"{n} {i + 1}" if left else str(i + 1) for i, n in enumerate(names)], fontsize=6)
        ax.set_title(f"{arm}: {SHORT[MODEL_OF[arm]]}, {KLABEL[KIND[arm]]}", loc="left", fontsize=7.4)
        ax.tick_params(length=1.5)
        ax.grid(False)
    fig.supxlabel("Predicted class (numbers as in the row labels); counts summed over 10 seeds, shading = share of the true class", fontsize=7)
    fig.supylabel("True class", fontsize=7.5)
    save(fig, "fig38_p4_confusion_matrices", pd.DataFrame(rows))

    # F39 learning curves (mean over the runs still training) and F40 training dynamics
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8), sharex=True)
    for r_, model in enumerate(V4.BASE):
        for arm in V4.arms_all(model):
            c = curves[(curves.arm == arm)].sort_values("epoch")
            col = COLOR[KIND[arm]]
            ls = {"none": "-", "mixup": (0, (4, 1.5)), "cutmix": (0, (1, 1))}[KIND[arm]]
            ok = c.runs_alive >= 5
            axes[r_, 0].plot(c.epoch[ok], c.mean_val_macro_f1[ok] * 100, color=col, lw=1.6, ls=ls)
            axes[r_, 1].plot(c.epoch[ok], c.mean_val_loss[ok], color=col, lw=1.6, ls=ls)
            axes[r_, 2].plot(c.epoch, c.runs_alive, color=col, lw=1.6, ls=ls)
        axes[r_, 0].set(ylim=(90, 99), ylabel=f"{SHORT[model]}\n")
        axes[r_, 1].set(ylim=(0.04, 0.3))
        axes[r_, 2].set(ylim=(0, 10.5))
    for ax, t in zip(axes[0], ("Validation macro-F1 (%)\nmean of the runs still training", "Validation loss\n(unmixed, unweighted)", "Runs still training (of 10)")):
        ax.set_title(t, loc="left", fontsize=7.2)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(handles=[Line2D([], [], color=COLOR[k], lw=1.6, ls={"none": "-", "mixup": (0, (4, 1.5)), "cutmix": (0, (1, 1))}[k], label=KLABEL[k]) for k in COLOR], loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.05))
    note(fig, "Means are drawn while at least 5 of 10 runs are still training; the right column shows how many runs early stopping had not yet ended.\nThe training loss of mixed batches is not comparable with the baseline and is not shown.")
    fig.tight_layout()
    save(fig, "fig39_p4_learning_curves", curves)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
    for ax, (col, title) in zip(axes.ravel(), (("epochs_run", "Epochs run"), ("best_epoch", "Best epoch (checkpoint)"), ("epochs_to_99pct_of_best", "Epochs to reach 99 % of the best macro-F1"), ("val_loss_at_best", "Validation loss at the best epoch"))):
        for x, arm in enumerate(ARMS):
            v = dyn[dyn.arm == arm].sort_values("seed")[col].to_numpy(float)
            xx = x + (0.5 if x >= 3 else 0)
            pts(ax, xx + np.linspace(-0.2, 0.2, len(v)), v, arm, size=14)
            ax.scatter([xx + 0.32], [v.mean()], marker="_", s=120, color=INK, zorder=6)
        ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], ARMS)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if col != "val_loss_at_best":
            ax.axhline(30, color=INK2, lw=0.8, ls=(0, (3, 2)))
    fig.legend(handles=hand(), loc="upper center", ncol=5, fontsize=6.8, bbox_to_anchor=(0.5, 1.05))
    note(fig, "Dashed line: epoch budget of 30. Dark dash: mean. A run that stops before epoch 30 was ended by early stopping (patience 7).")
    fig.tight_layout()
    save(fig, "fig40_p4_training_dynamics", dyn)

    # F41 realised mixing
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    mix = dyn[dyn.arm.isin(NEWARMS)]
    theory = {"mixup": 0.10, "cutmix": 0.316}
    for ax, (what, title) in zip(axes, (("mean_min_lambda", "MixUp: mean of min(λ, 1−λ)"), ("mixed_batch_fraction", "CutMix: batches mixed"), ("replaced", "CutMix: mean fraction of pixels replaced"))):
        shown = [a for a in NEWARMS if (what == "mean_min_lambda") == (METHOD[a] == "mixup")]
        for x, arm in enumerate(shown):
            d = mix[mix.arm == arm].sort_values("seed")
            v = (1 - d.mean_lambda.to_numpy()) if what == "replaced" else d[what].to_numpy(float)
            pts(ax, x + np.linspace(-0.2, 0.2, len(v)), v, arm, size=14)
        ax.axhline({"mean_min_lambda": 0.10, "mixed_batch_fraction": 0.5, "replaced": 0.316}[what], color=INK2, lw=0.9, ls=(0, (3, 2)))
        ax.set_xticks(range(len(shown)), shown)
        ax.set_xlim(-0.6, len(shown) - 0.4)
        ax.set_title(title, loc="left", fontsize=7.8)
        ax.grid(axis="x", visible=False)
    note(fig, "One point per run (average over its epochs). Dashed line: expectation of the specified distribution (MixUp alpha 0.2: 0.10; CutMix probability 0.5; CutMix alpha 1: 0.316).")
    fig.tight_layout()
    save(fig, "fig41_p4_realised_mixing", mix)

    # F42 persistent errors
    top = errors.head(30)
    fig = plt.figure(figsize=(7.0, 8.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.4], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    hist = errors.wrong_of_60_runs.value_counts().reindex(range(1, 61), fill_value=0)
    ax.bar(hist.index, hist.values, color="#2a78d6", width=0.8)
    for x, v in hist.items():
        if v and x in (1, 60):
            ax.text(x, v, str(v), ha="center", va="bottom", fontsize=6.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set(xlabel="Number of the 60 runs that misclassify the image", ylabel="Validation images", xlim=(0, 61))
    ax.set_title(f"{len(errors)} of 950 validation images are misclassified by at least one run", loc="left")
    ax.grid(axis="x", visible=False)
    ax2 = fig.add_subplot(gs[1])
    mat = top[[f"wrong_{a}_of_10" for a in ARMS]].to_numpy()
    ax2.imshow(mat, cmap=seq, vmin=0, vmax=10, aspect="auto")
    for i in range(len(top)):
        for j in range(6):
            ax2.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=6.2, color="white" if mat[i, j] > 5 else INK)
    ax2.set_xticks(range(6), ARMS)
    ax2.set_yticks(range(len(top)), [f"{r.true} → {r.most_frequent_wrong_prediction}  {Path(r.filepath).stem}" for r in top.itertuples()], fontsize=5.9)
    ax2.axvline(2.5, color="white", lw=3)
    ax2.set_title(f"The {len(top)} most frequently misclassified images: wrong seeds out of 10 per configuration", loc="left")
    ax2.grid(False)
    note(fig, "Row label: true class → most frequent wrong prediction, image id.", y=0.075)
    save(fig, "fig42_p4_persistent_errors", errors)


CAPTIONS = {
    "table33_p4_all_runs": "All 60 runs (20 reused baseline runs, 40 new MixUp / CutMix runs): metrics, best epoch, epochs, training time (unrounded fractions).",
    "table34_p4_summary_by_arm": "Mean, sample SD, median, minimum and maximum per configuration over seeds 0–9.",
    "table35_p4_paired_differences": "Per-seed paired differences to the baseline of the same architecture.",
    "table36_p4_intervals_by_seed_set": "Mean paired differences with t-based 95 % intervals and numbers of seeds higher / equal / lower for seeds 0–2 (Phase-2 baselines), 3–9 (extension baselines) and 0–9.",
    "table37_p4_sensitivity": "Pre-declared sensitivity: median paired difference and range of the mean when one seed is left out.",
    "table38_p4_selection": "The pre-defined decision rule criterion by criterion, with the fragility flag.",
    "table39_p4_per_class": "Per-class precision, recall and F1 per configuration (mean, SD, median, minimum, maximum over ten seeds).",
    "table40_p4_minority_recall": "Recall of the seven minority classes and their mean.",
    "table41_p4_confusions": "Ranked error pairs per configuration, summed over ten seeds, with the Black-grass / Loose Silky-bent share.",
    "table42_p4_image_changes": "Per seed: validation images fixed and broken by each method relative to its baseline.",
    "table43_p4_error_images": "Every misclassified validation image with the number of wrong runs per configuration (of 10) and overall (of 60).",
    "table44_p4_training_dynamics": "Epochs, early stopping, best epoch, epochs to 99 % of the best macro-F1 and validation loss at the best epoch per configuration.",
    "table45_p4_early_stopping_split": "Paired macro-F1 differences split by whether the method run was ended by early stopping or had its best epoch in the last three epochs (descriptive, not causal).",
    "table46_p4_mixing_statistics": "Realised mixing of every new run: fraction of mixed batches, mean mixing coefficient lambda, mean of min(lambda, 1 − lambda); for CutMix the fraction of pixels replaced is 1 − lambda.",
    "table47_p4_verification": "Counts of passed verification and backup checks.",
    "table48_p4_paper_main": "Compact main table for the paper: mean ± SD over ten seeds (percent) and paired macro-F1 difference with 95 % interval.",
    "fig29_p4_main_results": "Macro-F1, accuracy and minority-class recall of all six configurations: mean ± SD and the ten seeds.",
    "fig30_p4_distributions": "Distributions of macro-F1 and accuracy over ten seeds.",
    "fig31_p4_paired_intervals": "Paired differences to the baseline for six metrics: single seeds, mean and 95 % interval.",
    "fig32_p4_seed_sets": "Mean paired differences with 95 % intervals for seeds 0–2, 3–9 and 0–9.",
    "fig33_p4_leave_one_out": "Mean, median and leave-one-seed-out range of the paired differences.",
    "fig34_p4_per_class_heatmap": "Per-class recall and F1, mean over ten seeds.",
    "fig35_p4_per_class_delta": "Change of per-class precision, recall and F1 against the baseline.",
    "fig36_p4_minority_recall": "Recall of the seven minority classes, mean ± SD over ten seeds.",
    "fig37_p4_black_grass": "Black-grass recall, precision, F1 and the two directions of confusion with Loose Silky-bent.",
    "fig38_p4_confusion_matrices": "Confusion matrices summed over ten seeds.",
    "fig39_p4_learning_curves": "Mean validation macro-F1 and validation loss by epoch and the number of runs still training.",
    "fig40_p4_training_dynamics": "Epochs run, best epoch, epochs to 99 % of the best macro-F1 and validation loss at the best epoch per run.",
    "fig41_p4_realised_mixing": "Realised mixing statistics of the 40 new runs against the expectation of the specified distributions.",
    "fig42_p4_persistent_errors": "How often each validation image is misclassified across the 60 runs, and the most frequently misclassified images.",
}


def captions() -> str:
    head = ["# Captions and data sources – Phase 4 (MixUp and CutMix)", "",
            "All numbers are **validation** results on the pinned grouped split v2d (3,800 / 950 images; strict subset 896). **No independent test result exists.** "
            "The study compares two specific fixed configurations (MixUp alpha 0.2, probability 1; CutMix alpha 1, probability 0.5) with the unmixed baselines; it makes no claim about "
            "MixUp or CutMix in general. 95 % intervals (mean ± t(0.975, 9)·s/√10 of paired differences) describe training variability on the fixed validation split, are not adjusted for "
            "multiple comparisons and carry no significance claim. MixUp interpolates pixel values with the mixing coefficient lambda; CutMix replaces a patch, and 1 − lambda is the fraction "
            "of pixels replaced. Generated by `scripts/build_phase4_assets.py` after `scripts/verify_phase4_results.py` passed. Seeds 0–2 of the baselines: `results/kaggle_backup/`; seeds 3–9: "
            "`results/kaggle_backup_phase3_extension/`; new runs: `results/kaggle_backup_phase4/`.", "", "## Tables", ""]
    tabs = [f"**Table {k.split('_')[0][5:]}.** {v} *File:* `tables/{k}.csv`.\n" for k, v in CAPTIONS.items() if k.startswith("table")]
    figs = [f"**Figure {k.split('_')[0][3:]}.** {v} *Files:* `figures/{k}.svg`, `.pdf`, `.png` (300 dpi), data `{k}_data.csv`.\n" for k, v in CAPTIONS.items() if k.startswith("fig")]
    return "\n".join(head + tabs + ["## Figures", ""] + figs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verification", default=str(REPO / "results/phase4/verification/verification_60_runs.json"))
    ap.add_argument("--analysis", default=str(REPO / "results/phase4/analysis"))
    ap.add_argument("--out", default=str(REPO / "paper_assets"))
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--dry-run")
    ap.add_argument("--p4-root", default=None)
    args = ap.parse_args()
    out = Path(args.dry_run or args.out)
    tab, fig_dir = out / "tables", out / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    existing = [*tab.glob("table*_p4_*"), *fig_dir.glob("fig*_p4_*")]
    if existing and not (args.replace_own or args.dry_run):
        raise SystemExit(f"{len(existing)} Phase-4 assets exist already - use --replace-own to rebuild them")
    if args.p4_root:
        V4.P4 = Path(args.p4_root)
    ver, manifest = {"groups": []}, None
    if not args.dry_run:
        ver = json.loads(Path(args.verification).read_text())
        if ver["passed"] != ver["total"]:
            raise SystemExit("verification is not PASS - resolve the findings before building assets")
        mf = V4.P4 / "MANIFEST_PHASE4.json"
        manifest = json.loads(mf.read_text()) if mf.is_file() else None
    ck = V.Checks()
    ref = V.load_reference(REPO / "results/kaggle_backup", ck)
    backup, ext3 = REPO / "results/kaggle_backup", REPO / "results/kaggle_backup_phase3_extension"
    runs = {(a, s): V.load_run(V4.run_path(a, s, backup, ext3), a, MODEL_OF[a], s, ref, ck) for m in V4.BASE for a in V4.arms_all(m) for s in SEEDS}
    if any(r["status"] != "PASS" for r in ck.rows):
        raise SystemExit("per-run checks failed while loading")
    A = Path(args.analysis)
    an = {"intervals_by_seed_set": pd.read_csv(A / "intervals_by_seed_set.csv"), "per_class": pd.read_csv(A / "per_class.csv"), "dynamics": pd.read_csv(A / "training_dynamics.csv"),
          "curves": pd.read_csv(A / "curves_by_epoch.csv")}
    agg = V4.aggregate(runs, ref)
    decisions = V4.decide(agg, yaml.safe_load((REPO / "configs/phase4/selection_criteria.yaml").read_text()))
    written: list[str] = []

    def write(df: pd.DataFrame, name: str):
        df.to_csv(tab / f"{name}.csv", index=False)
        written.append(f"tables/{name}.csv")

    changes, errors = image_level(runs, ref)
    tables(runs, ref, agg, decisions, an, changes, errors, ver, manifest, write)
    figures(runs, ref, agg, decisions, an, errors, fig_dir, written)
    (out / "captions_phase4.md").write_text(captions() + "\n")
    made = {Path(w).stem.replace("_data", "") for w in written}
    if set(CAPTIONS) != made:
        raise SystemExit(f"assets differ from the caption list: {set(CAPTIONS) ^ made}")
    (out / "README_phase4.md").write_text("# Phase 4 assets (tables 33–48, figures 29–42)\n\nSee `captions_phase4.md`. Rebuild with\n\n```bash\n.venv/bin/python -I scripts/build_phase4_assets.py --replace-own\n```\n\n"
                                          "Earlier assets (tables 1–32, figures 1–28) are unchanged.\n\n" + "\n".join(f"- `{w}`" for w in written) + "\n")
    print(f"wrote {len(written)} files into {out}; error images {len(errors)}; selection { {m: d['selected'] for m, d in decisions.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
