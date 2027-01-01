"""Publication assets of Phase 4d (weight decay): tables from 86 and figures from 64, from the 60 verified runs.

    .venv/bin/python -I scripts/build_phase4wd_assets.py

Adapted from scripts/build_phase4do_assets.py. Run after scripts/phase4wd_analysis.py and scripts/verify_phase4wd_results.py (whose loaders
and aggregates are reused; its result must be PASS). Writes new files only (paper_assets/tables/table86.._p4wd_*, figures/fig64.._p4wd_*,
captions_phase4wd.md, README_phase4wd.md); earlier assets (tables 1-85, figures 1-63) are neither renumbered nor touched, and the script refuses to run if a
number it would use is taken. --replace-own rewrites the files of this script only; --dry-run DIR is a code test on a stand-in tree
(never for results).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
FIRST_TABLE, FIRST_FIGURE = 86, 64


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PL = load_module("verify_p4wd", "verify_phase4wd_results.py")
B = load_module("assets_p3b", "build_phase3_assets.py")
V = PL.V
SEEDS, WD, REF, NEW, MODEL_OF, SHORT = PL.SEEDS, PL.WD, PL.REF, PL.NEWARMS, PL.MODEL_OF, {"efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
ARMS = ["A2", "W1", "W2", "C0", "W3", "W4"]
NEWARMS = ["W1", "W2", "W3", "W4"]
BASE_OF = {a: REF[MODEL_OF[a]] for a in ARMS}
DECAY = {a: WD.get(a, PL.REF_WD[MODEL_OF[a]]) for a in ARMS}
# the levels are matched by treatment strength (initial lr x weight decay), not by the nominal value
LEVEL = {"A2": "ref", "C0": "ref", "W1": "moderate", "W3": "moderate", "W2": "strong", "W4": "strong"}
COLOR = {"ref": "#2a78d6", "moderate": "#eb6834", "strong": "#1baf7a"}
MARKER = {"ref": "o", "moderate": "s", "strong": "D"}
ELABEL = {"ref": "reference, weight decay 0.0001", "moderate": "moderate decay (lr × wd = 5e-5): W1 0.05, W3 0.5", "strong": "strong decay (lr × wd = 5e-4): W2 0.5, W4 5.0"}
LSTYLE = {"ref": "-", "moderate": (0, (4, 1.5)), "strong": (0, (1, 1))}
INK, INK2, GRID, METRIC_LABEL = B.INK, B.INK2, B.GRID, B.METRIC_LABEL
IV_METRICS = [m for m in V.METRICS if m not in ("best_epoch", "epochs_run", "train_seconds")]
COUNTS = ("bg_as_lsb", "lsb_as_bg")
CAL = ["ece", "nll", "brier", "mean_confidence", "confidence_correct", "confidence_wrong"]
CAL_LABEL = {"ece": "ECE (15 bins)", "nll": "NLL", "brier": "Brier score", "mean_confidence": "Mean confidence", "confidence_correct": "Confidence, correct",
             "confidence_wrong": "Confidence, wrong"}
scale = lambda m: 1 if m in COUNTS else 100  # noqa: E731
col = lambda a: COLOR[LEVEL[a]]  # noqa: E731
mark = lambda a: MARKER[LEVEL[a]]  # noqa: E731


def hand(seedsets=False):
    from matplotlib.lines import Line2D

    return [Line2D([], [], ls="", marker=MARKER[e], ms=6, color=COLOR[e], mec="white", label=ELABEL[e]) for e in COLOR]


def pts(ax, x, y, arm, size=12):
    ax.scatter(np.asarray(x), np.asarray(y), s=size, marker=mark(arm), facecolors=col(arm), edgecolors="white", linewidths=0.5, zorder=4)


def values(runs, arm, m):
    return np.array([runs[(arm, s)]["values"][m] for s in SEEDS], float)


def xpos(i):  # a gap between the two architectures
    return i + (0.5 if i >= 3 else 0)


def confusion_counts(ctx, names):
    """Validation images per true and predicted class, summed over the ten seeds of each configuration."""
    rows = []
    for a in ARMS:
        p = pd.concat([pd.read_csv(PL.run_path(a, s, ctx) / "val_predictions.csv")[["true", "pred"]] for s in SEEDS])
        cm = pd.crosstab(p["true"], p["pred"]).reindex(index=names, columns=names, fill_value=0)
        rows += [{"model": MODEL_OF[a], "arm": a, "true": t, "predicted": q, "count_10_seeds": int(cm.loc[t, q])} for t in names for q in names]
    return pd.DataFrame(rows)


def tables(runs, ref, agg, decisions, an, ver, manifest, write, cal_per_run, ctx):
    crit = yaml.safe_load((REPO / "configs/phase4_wd/selection_criteria.yaml").read_text())
    t = iter(range(FIRST_TABLE, 200))
    name = lambda tag: f"table{next(t)}_p4wd_{tag}"  # noqa: E731
    write(pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "weight_decay": DECAY[a], "seed": s, "seed_set": "original_0-2" if s < 3 else "new_3-9", **runs[(a, s)]["values"],
                         **{k: cal_per_run.get((a, s), {}).get(k) for k in CAL}} for a in ARMS for s in SEEDS]), name("all_runs"))
    write(pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "weight_decay": DECAY[a], "metric": m, "label": METRIC_LABEL[m], **agg["desc"][(a, m)]} for a in ARMS for m in V.METRICS]), name("summary_by_arm"))
    write(pd.DataFrame([{"arm": a, "baseline": BASE_OF[a], "seed": s, "metric": m, "difference": agg["paired"][(a, m)][s], "difference_points": agg["paired"][(a, m)][s] * scale(m),
                         "unit": "images" if m in COUNTS else "percentage points"} for a in NEWARMS for m in IV_METRICS for s in SEEDS]), name("paired_differences"))
    rows = []
    for r in an["intervals_by_seed_set"].itertuples():
        f = scale(r.metric)
        rows.append({"arm": r.arm, "baseline": r.baseline, "seed_set": r.seed_set, "metric": r.metric, "label": METRIC_LABEL[r.metric], "n": r.n, "mean_difference": r.mean * f, "sd": r.sd * f,
                     "ci95_low": r.low * f, "ci95_high": r.high * f, "seeds_higher": r.seeds_up, "seeds_equal": r.n - r.seeds_up - r.seeds_down, "seeds_lower": r.seeds_down,
                     "unit": "images" if r.metric in COUNTS else "percentage points"})
    write(pd.DataFrame(rows), name("intervals_by_seed_set"))
    rows = []
    for a in NEWARMS:
        for m in ("val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"):
            d = np.array([agg["paired"][(a, m)][s] for s in SEEDS]) * 100
            loo = np.array([np.delete(d, i).mean() for i in range(10)])
            i = int(np.argmax(np.abs(loo - d.mean())))
            rows.append({"arm": a, "baseline": BASE_OF[a], "metric": m, "label": METRIC_LABEL[m], "mean_difference": d.mean(), "median_difference": float(np.median(d)), "leave_one_out_min": loo.min(),
                         "leave_one_out_max": loo.max(), "most_influential_seed": SEEDS[i], "difference_of_that_seed": d[i], "mean_without_that_seed": loo[i], "unit": "percentage points"})
    write(pd.DataFrame(rows), name("sensitivity"))
    rows = []
    for a in NEWARMS:
        v = decisions[MODEL_OF[a]]["verdicts"][a]
        d = lambda m: list(agg["paired"][(a, m)].values())  # noqa: E731
        for cname, observed, threshold in (("mean_gain", math.fsum(d("val_macro_f1")) / 10, f">= {crit['min_mean_gain']}"), ("positive_seeds", sum(x > 1e-12 for x in d("val_macro_f1")), f">= {crit['min_positive_seeds']} of 10"),
                                           ("accuracy_guard", math.fsum(d("val_accuracy")) / 10, f">= -{crit['max_accuracy_drop']}"), ("strict_guard", math.fsum(d("strict_macro_f1")) / 10, f">= {crit['min_strict_gain']}")):
            rows.append({"arm": a, "baseline": BASE_OF[a], "criterion": cname, "observed": observed, "threshold": threshold, "passed": v["tests"][cname], "arm_qualifies": v["qualifies"], "fragile": v["fragile"],
                         "selected_for_architecture": decisions[MODEL_OF[a]]["selected"] or "none (keep reference)"})
    write(pd.DataFrame(rows), name("selection"))
    pc = an["per_class"]
    val_n = ref["val"].label.value_counts()
    write(pc.assign(minority_class=pc["class"].isin(ref["minority"]), support=pc["class"].map(lambda c: int(val_n[c]))), name("per_class"))
    names, rows = ref["names"], []
    for a in ARMS:
        for c in [*ref["minority"], "mean over the 7 minority classes"]:
            v = values(runs, a, "minority_recall") if c not in names else np.array([runs[(a, s)]["full"]["recall"][names.index(c)] for s in SEEDS])
            b = values(runs, BASE_OF[a], "minority_recall") if c not in names else np.array([runs[(BASE_OF[a], s)]["full"]["recall"][names.index(c)] for s in SEEDS])
            rows.append({"arm": a, "class": c, "mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v), "min": v.min(), "max": v.max(), "delta_to_reference": v.mean() - b.mean()})
    write(pd.DataFrame(rows), name("minority_recall"))
    write(an["image_changes"], name("image_changes"))
    write(an["misclassified"], name("error_images"))
    dyn = an["dynamics"]
    rows = []
    for a in ARMS:
        x = dyn[dyn.arm == a]
        rows.append({"arm": a, "model": MODEL_OF[a], "weight_decay": DECAY[a], "runs": len(x), "epochs_run_mean": x.epochs_run.mean(), "epochs_run_median": x.epochs_run.median(),
                     "runs_ended_before_epoch_30": int(x.ended_before_epoch_30.sum()), "best_epoch_mean": x.best_epoch.mean(), "best_epoch_median": x.best_epoch.median(),
                     "runs_best_in_last_3_epochs": int(x.best_in_last_3_epochs.sum()), "epochs_to_99pct_of_best_mean": x.epochs_to_99pct_of_best.mean(), "val_loss_at_best_mean": x.val_loss_at_best.mean(),
                     "train_seconds_mean": x.train_seconds.mean()})
    write(pd.DataFrame(rows), name("training_dynamics"))
    write(an["cal_per_run"], name("calibration_per_run"))
    write(an["cal_descriptive"], name("calibration_summary_by_arm"))
    ci = an["cal_intervals"].copy()
    write(ci, name("calibration_paired_intervals"))
    write(an["cal_reliability"], name("calibration_reliability_bins"))
    rows = [{"item": f"independent verification: {x['group']}", "passed": x["passed"], "total": x["total"]} for x in ver.get("groups", [])]
    if manifest:
        rows += [{"item": k, "passed": v[0], "total": v[1]} for k, v in manifest["summary_counts"].items()]
    write(pd.DataFrame(rows, columns=["item", "passed", "total"]), name("verification"))
    rows = []
    cd = an["cal_descriptive"].set_index(["arm", "metric"])
    for a in ARMS:
        r = {"configuration": a, "architecture": SHORT[MODEL_OF[a]], "weight_decay": DECAY[a], "seeds": 10}
        for m in ("val_accuracy", "val_macro_f1", "strict_macro_f1", "minority_recall"):
            d = agg["desc"][(a, m)]
            r[m] = f"{d['mean'] * 100:.2f} ± {d['sd'] * 100:.2f}"
        for m in ("ece", "nll", "brier"):
            r[m] = f"{cd.loc[(a, m), 'mean']:.4f} ± {cd.loc[(a, m), 'sd']:.4f}"
        if a in NEWARMS:
            q = agg["intervals"][(a, "val_macro_f1")]
            r["delta_macro_f1_points_95ci"], r["seeds_higher"] = f"{q['mean'] * 100:+.2f} [{q['low'] * 100:+.2f}, {q['high'] * 100:+.2f}]", f"{q['seeds_up']}/10"
        else:
            r["delta_macro_f1_points_95ci"], r["seeds_higher"] = "reference", "–"
        rows.append(r)
    write(pd.DataFrame(rows), name("paper_main"))
    write(an["fitting_per_run"], name("fitting_per_run"))
    write(an["fitting_intervals"], name("fitting_paired_intervals"))
    write(an["fitting_verdicts"], name("fitting_verdicts"))
    write(an["treatment_per_run"], name("treatment_per_run"))
    write(an["treatment_intervals"], name("treatment_norm_intervals"))
    write(confusion_counts(ctx, ref["names"]), name("confusion_counts"))
    return t


def figures(runs, ref, agg, decisions, an, fig_dir, written, ctx):
    plt = B.setup_mpl()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D

    names = ref["names"]
    save = lambda fig, n, data: B.save(fig, fig_dir, n, data, written)  # noqa: E731
    f = iter(range(FIRST_FIGURE, 200))
    name = lambda tag: f"fig{next(f)}_p4wd_{tag}"  # noqa: E731
    note = lambda fig, text, y=-0.01: fig.text(0.01, y, text, fontsize=6.6, color=INK2, va="top")  # noqa: E731
    long = lambda metrics: pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "metric": m, "seed": s, "value": runs[(a, s)]["values"][m]} for a in ARMS for m in metrics for s in SEEDS])  # noqa: E731
    dyn, curves, calpr = an["dynamics"], an["curves"], an["cal_per_run"]

    metrics = ["val_macro_f1", "val_accuracy", "minority_recall"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.1), sharey=True)
    order = ARMS[::-1]
    for ax, m in zip(axes, metrics):
        for y, arm in enumerate(order):
            v = values(runs, arm, m) * 100
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1), fmt=mark(arm), color=col(arm), ms=7, mec=INK, mew=0.7, capsize=3, zorder=5)
            pts(ax, v, y + 0.2 + np.linspace(0, 0.22, 10), arm)
            ax.text(v.mean(), y - 0.2, f"{v.mean():.2f} ± {v.std(ddof=1):.2f}", ha="center", va="top", fontsize=6.3, color=INK2, zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        for model in PL.NEWARMS:
            base = values(runs, REF[model], m).mean() * 100
            ys = [order.index(a) for a in PL.arms_all(model)]
            ax.plot([base, base], [min(ys) - 0.45, max(ys) + 0.5], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axhline(2.58, color=GRID, lw=1.2)
        allv = np.concatenate([values(runs, a, m) for a in ARMS]) * 100
        pad = (allv.max() - allv.min()) * 0.08
        ax.set(xlim=(allv.min() - pad, allv.max() + pad), ylim=(-0.65, 5.6))
        ax.set_title(f"{METRIC_LABEL[m]} (%)", loc="left")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes[0].set_yticks(range(6), [f"{a}  {SHORT[MODEL_OF[a]].replace('EfficientNet-B0', 'EffNet-B0 + CutMix').replace('ConvNeXt-Tiny', 'ConvNeXt')}" for a in order], fontsize=6.6)
    fig.legend(handles=hand() + [Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="reference mean")], loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.55, 1.12))
    fig.tight_layout()
    save(fig, name("main_results"), long(metrics))

    metrics = ["val_macro_f1", "val_accuracy", "val_balanced_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"]
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 7.4), sharex=True)
    rows = []
    for ax, m in zip(axes.ravel(), metrics):
        for x, arm in enumerate(NEWARMS):
            d = np.array([agg["paired"][(arm, m)][s] for s in SEEDS]) * 100
            q = agg["intervals"][(arm, m)]
            pts(ax, x - 0.26 + np.linspace(0, 0.24, 10), d, arm)
            ax.errorbar(x + 0.14, q["mean"] * 100, yerr=[[(q["mean"] - q["low"]) * 100], [(q["high"] - q["mean"]) * 100]], fmt=mark(arm), color=col(arm), ms=6.5, mec=INK, mew=0.7, capsize=3, zorder=5)
            ax.text(x + 0.25, q["mean"] * 100, f"{q['mean'] * 100:+.2f}".replace("-", "−"), fontsize=6.5, va="center", color=INK, zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.9})
            rows.append({"arm": arm, "baseline": BASE_OF[arm], "metric": m, "mean": q["mean"], "ci95_low": q["low"], "ci95_high": q["high"], **{f"seed{s}": agg["paired"][(arm, m)][s] for s in SEEDS}})
        ax.axhline(0, color=INK, lw=0.8)
        if m == "val_macro_f1":
            ax.axhline(0.25, color=INK2, lw=0.9, ls=(0, (3, 2)))
            ax.text(3.6, 0.27, "required +0.25", fontsize=6.2, color=INK2, va="bottom", ha="right", zorder=7, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.85})
        ax.set_title(f"Δ {METRIC_LABEL[m]} (points)", loc="left")
        ax.axvline(1.5, color=GRID, lw=1.2)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.45, 3.65)
    for ax in axes[-1]:
        ax.set_xticks(range(4), [f"{a}−{BASE_OF[a]}\nwd {DECAY[a]:g}\n{SHORT[MODEL_OF[a]].replace('EfficientNet-B0', 'EffNet+CutMix').replace('ConvNeXt-Tiny', 'ConvNeXt')}" for a in NEWARMS], fontsize=6.6)
    fig.legend(handles=hand()[1:], loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.045))
    note(fig, "Small markers: paired difference per seed. Large marker and bar: mean of ten differences and its t-based 95 % interval (training variability on the fixed\nvalidation split; not adjusted for multiple comparisons).")
    fig.tight_layout()
    save(fig, name("paired_intervals"), pd.DataFrame(rows))

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0))
    rows = []
    for ax, m in zip(axes, ["val_macro_f1", "val_accuracy", "black_grass_f1"]):
        for x, arm in enumerate(NEWARMS):
            s_, q = agg["sens"][(arm, m)], agg["intervals"][(arm, m)]
            ax.plot([x, x], [s_["leave_one_out_min"] * 100, s_["leave_one_out_max"] * 100], color=col(arm), lw=5, alpha=0.45, solid_capstyle="butt")
            ax.scatter([x], [q["mean"] * 100], s=30, marker=mark(arm), color=col(arm), edgecolors=INK, linewidths=0.6, zorder=4)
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
    save(fig, name("leave_one_out"), pd.DataFrame(rows))

    pc = an["per_class"]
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
    fig.colorbar(im, ax=axes, shrink=0.75, label="points (red: lower, blue: higher; clipped at ±4); * minority class")
    save(fig, name("per_class_delta"), pd.DataFrame(rows))

    # reliability diagrams of the pooled predictions (60 runs per architecture, 10 per arm)
    rel = an["cal_reliability"]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.9), sharex=True, sharey=True)
    for ax, arm in zip(axes.ravel(), ARMS):
        r = rel[rel.arm == arm].sort_values("bin")
        ok = r["count"] > 0
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.bar(r.lower[ok], r.accuracy[ok], width=1 / PL.N_BINS, align="edge", color=col(arm), alpha=0.75, edgecolor="white", lw=0.5)
        ax.plot(r.mean_confidence[ok], r.accuracy[ok], marker=mark(arm), ms=3.2, color=INK, lw=0.7)
        ece = an["cal_descriptive"].query("arm == @arm and metric == 'ece'")["mean"].iloc[0]
        ax.text(0.97, 0.05, f"{arm} (wd {DECAY[arm]:g})\nECE {ece:.4f}", transform=ax.transAxes, fontsize=7, va="bottom", ha="right")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_aspect("equal")
    for ax in axes[-1]:
        ax.set_xlabel("Confidence (15 equal-width bins)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy in the bin")
    note(fig, "Pooled over the ten seeds (9,500 validation predictions per configuration); hard labels, unmodified softmax of the logits. Bins without predictions are not drawn.\nDashed: perfect calibration. Line: mean confidence against accuracy. ECE in the panel = mean of the ten per-seed ECE values.", y=0.0)
    fig.tight_layout()
    save(fig, name("reliability_diagrams"), rel)

    # paired calibration differences
    ci, rows = an["cal_intervals"], []
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.2))
    for ax, m in zip(axes, ["ece", "nll", "brier"]):
        for x, arm in enumerate(NEWARMS):
            d = np.array([an["cal_paired"][(arm, m, s)] for s in SEEDS])
            q = ci[(ci.arm == arm) & (ci.metric == m)].iloc[0]
            pts(ax, x - 0.26 + np.linspace(0, 0.24, 10), d, arm)
            ax.errorbar(x + 0.14, q["mean"], yerr=[[q["mean"] - q["low"]], [q["high"] - q["mean"]]], fmt=mark(arm), color=col(arm), ms=6, mec=INK, mew=0.7, capsize=3, zorder=5)
            rows.append({"arm": arm, "metric": m, "mean": q["mean"], "ci95_low": q["low"], "ci95_high": q["high"], **{f"seed{s}": an["cal_paired"][(arm, m, s)] for s in SEEDS}})
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(1.5, color=GRID, lw=1.2)
        ax.set_xticks(range(4), [f"{a}−{BASE_OF[a]}" for a in NEWARMS], fontsize=6.6)
        ax.set_xlim(-0.45, 3.6)
        ax.set_title(f"Δ {CAL_LABEL[m]} (lower = better)", loc="left", fontsize=7.6)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=hand()[1:], loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.07))
    note(fig, "Secondary, descriptive analysis (hard labels, unmodified probabilities); never part of the selection rule. Interval: t-based 95 %, not adjusted for multiple comparisons.")
    fig.tight_layout()
    save(fig, name("calibration_paired"), pd.DataFrame(rows))

    # confidence of correct versus wrong predictions
    hist = an["cal_hist"]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True)
    for ax, arm in zip(axes.ravel(), ARMS):
        h = hist[hist.arm == arm]
        for correct, style in ((True, ("#2a78d6", "correct")), (False, ("#c0392b", "wrong"))):
            g = h[h.correct == correct].sort_values("lower")
            ax.step(np.r_[g.lower, g.upper.iloc[-1]], np.r_[g["count"], g["count"].iloc[-1]] + 0.5, where="post", color=style[0], lw=1.4, label=style[1])
        ax.set_yscale("log")
        ax.set_title(f"{arm}  (wd {DECAY[arm]:g})", loc="left", fontsize=7.6)
        ax.set_xlim(0, 1)
    for ax in axes[-1]:
        ax.set_xlabel("Confidence (top probability)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predictions (10 seeds; log)")
    axes[0, 0].legend(fontsize=6.6)
    note(fig, "Histogram of the confidence of correct and wrong predictions on the validation images, 20 bins; count + 0.5 on a logarithmic axis.")
    fig.tight_layout()
    save(fig, name("confidence_correct_vs_wrong"), hist)

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8), sharex=True)
    for r_, model in enumerate(PL.NEWARMS):
        for arm in PL.arms_all(model):
            c = curves[curves.arm == arm].sort_values("epoch")
            ok = c.runs_alive >= 5
            ls = LSTYLE[LEVEL[arm]]
            axes[r_, 0].plot(c.epoch[ok], c.mean_val_macro_f1[ok] * 100, color=col(arm), lw=1.6, ls=ls)
            axes[r_, 1].plot(c.epoch[ok], c.mean_val_loss[ok], color=col(arm), lw=1.6, ls=ls)
            axes[r_, 2].plot(c.epoch, c.runs_alive, color=col(arm), lw=1.6, ls=ls)
        axes[r_, 0].set(ylim=(90, 99), ylabel=f"{SHORT[model]}\n")
        axes[r_, 1].set(ylim=(0.04, 0.4))
        axes[r_, 2].set(ylim=(0, 10.5))
    for ax, t in zip(axes[0], ("Validation macro-F1 (%)\nmean of the runs still training", "Validation loss\n(eval mode)", "Runs still training (of 10)")):
        ax.set_title(t, loc="left", fontsize=7.2)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(handles=[Line2D([], [], color=COLOR[e], lw=1.6, ls=LSTYLE[e], label=ELABEL[e]) for e in COLOR], loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.05))
    note(fig, "Validation metrics are computed in eval mode and are comparable between arms. Training metrics (train mode; for EfficientNet-B0\nhalf of the batches CutMix-mixed) are shown in the fitting figure only. Means are drawn while at least 5 of 10 runs are still training.")
    fig.tight_layout()
    save(fig, name("learning_curves"), curves)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
    for ax, (c_, title) in zip(axes.ravel(), (("epochs_run", "Epochs run"), ("best_epoch", "Best epoch (checkpoint)"), ("epochs_to_99pct_of_best", "Epochs to reach 99 % of the best macro-F1"), ("val_loss_at_best", "Validation loss at the best epoch"))):
        for x, arm in enumerate(ARMS):
            v = dyn[dyn.arm == arm].sort_values("seed")[c_].to_numpy(float)
            pts(ax, xpos(x) + np.linspace(-0.2, 0.2, len(v)), v, arm, size=14)
            ax.scatter([xpos(x) + 0.32], [v.mean()], marker="_", s=120, color=INK, zorder=6)
        ax.set_xticks([xpos(i) for i in range(6)], ARMS)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if c_ != "val_loss_at_best":
            ax.axhline(30, color=INK2, lw=0.8, ls=(0, (3, 2)))
    fig.legend(handles=hand(), loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.07))
    note(fig, "Dashed line: epoch budget of 30. Dark dash: mean. A run that stops before epoch 30 was ended by early stopping (patience 7). Validation loss in eval mode.")
    fig.tight_layout()
    save(fig, name("training_dynamics"), dyn)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for ax, m in zip(axes, ("confidence_correct", "confidence_wrong")):
        for x, arm in enumerate(ARMS):
            v = np.array([calpr[(calpr.arm == arm) & (calpr.seed == s)][m].iloc[0] for s in SEEDS], float)
            v = v[np.isfinite(v)]
            pts(ax, xpos(x) + np.linspace(-0.2, 0.2, len(v)), v, arm, size=14)
            ax.scatter([xpos(x) + 0.32], [v.mean()], marker="_", s=120, color=INK, zorder=6)
        ax.set_xticks([xpos(i) for i in range(6)], ARMS)
        ax.set_title(CAL_LABEL[m].replace(",", " of the") + " predictions", loc="left", fontsize=7.8)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=hand(), loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, name("mean_confidence"), calpr[["model", "arm", "seed", "confidence_correct", "confidence_wrong", "mean_confidence"]])

    # fitting (descriptive): validation-loss rise after its minimum, and train-mode versus eval-mode curves
    fp = an["fitting_per_run"]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.0))
    for ax, (c_, title) in zip(axes[0], (("val_loss_rise", "Rise of the validation loss\n(last epoch minus minimum)"), ("val_loss_min", "Minimum validation loss"),
                                         ("val_macro_f1_best", "Best validation macro-F1 (%)"))):
        for x, arm in enumerate(ARMS):
            v = fp[fp.arm == arm].sort_values("seed")[c_].to_numpy(float) * (100 if c_ == "val_macro_f1_best" else 1)
            pts(ax, xpos(x) + np.linspace(-0.2, 0.2, len(v)), v, arm, size=13)
            ax.scatter([xpos(x) + 0.32], [v.mean()], marker="_", s=120, color=INK, zorder=6)
        ax.set_xticks([xpos(i) for i in range(6)], ARMS, fontsize=6.6)
        ax.set_title(title, loc="left", fontsize=7.4)
        ax.grid(axis="x", visible=False)
    for ax, model in zip(axes[1, :2], PL.NEWARMS):
        for arm in PL.arms_all(model):
            c = curves[curves.arm == arm].sort_values("epoch")
            ok = c.runs_alive >= 5
            ax.plot(c.epoch[ok], c.mean_train_accuracy[ok] * 100, color=col(arm), lw=1.3, ls=LSTYLE[LEVEL[arm]], alpha=0.55)
            ax.plot(c.epoch[ok], c.mean_val_accuracy[ok] * 100, color=col(arm), lw=1.6, ls=LSTYLE[LEVEL[arm]])
        ax.set_title(f"{SHORT[model]}: accuracy (%)\nthin: train mode, thick: validation", loc="left", fontsize=7.2)
        ax.set_xlabel("Epoch")
    ax = axes[1, 2]
    fi = an["fitting_intervals"]
    for x, arm in enumerate(NEWARMS):
        q = fi[(fi.arm == arm) & (fi.metric == "val_loss_rise")].iloc[0]
        ax.errorbar(x, q["mean"], yerr=[[q["mean"] - q["low"]], [q["high"] - q["mean"]]], fmt=mark(arm), color=col(arm), ms=6, mec=INK, mew=0.7, capsize=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(1.5, color=GRID, lw=1.2)
    ax.set_xticks(range(4), [f"{a}−{BASE_OF[a]}" for a in NEWARMS], fontsize=6.4)
    ax.set_title("Δ rise of the validation loss\n(paired, 95 % interval)", loc="left", fontsize=7.2)
    ax.grid(axis="x", visible=False)
    fig.legend(handles=hand(), loc="upper center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, 1.05))
    note(fig, "Descriptive. Training accuracy is measured in train mode (EfficientNet-B0: half of the batches CutMix-mixed, accuracy against the dominant label) and is\nnot a clean measure of fit; it is not compared with validation for EfficientNet-B0. Runs end by early stopping, so the rise is bounded by the patience of 7 epochs.")
    fig.tight_layout()
    save(fig, name("fitting"), fp)

    # treatment: pure-decay shrinkage and norms of the best checkpoint relative to the reference of the same seed
    tp, tv = an["treatment_per_run"], an["treatment_intervals"]
    kinds = [("weights", "backbone\nweights"), ("head", "classifier\nweights"), ("norm_scale", "norm.\nscales"), ("bias", "biases"), ("layer_scale", "layer\nscale")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.25, 1.45]})
    ax = axes[0]
    for x, arm in enumerate(NEWARMS):
        v = tp[tp.arm == arm].sort_values("seed").shrink_to_best_pct.to_numpy(float)
        pts(ax, x + np.linspace(-0.22, 0.22, len(v)), v, arm, size=14)
        ax.scatter([x + 0.34], [v.mean()], marker="_", s=90, color=INK, zorder=6)
    ax.set_xticks(range(4), NEWARMS)
    ax.set_ylim(0, 70)
    ax.set_title("Shrinkage by the decay alone\nup to the best epoch (%)", loc="left", fontsize=7.2)
    ax.grid(axis="x", visible=False)
    for ax, model in zip(axes[1:], PL.NEWARMS):
        use = [k for k in kinds if k[0] != "layer_scale" or model == "convnext_tiny"]
        for j, arm in enumerate(PL.NEWARMS[model]):
            for x, (k, _) in enumerate(use):
                q = tv[(tv.arm == arm) & (tv.metric == f"norm_{k}_change_pct")].iloc[0]
                xx = x + (j - 0.5) * 0.44
                ax.errorbar(xx, q["mean"], yerr=[[q["mean"] - q["low"]], [q["high"] - q["mean"]]], fmt=mark(arm), color=col(arm), ms=5.5, mec=INK, mew=0.6, capsize=2.5, zorder=5)
                ax.annotate(f"{q['mean']:+.1f}".replace("-", "−"), (xx, q["low"]), xytext=(0, -6), textcoords="offset points", ha="center", va="top", fontsize=5.6, color=INK2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(use)), [k[1] for k in use], fontsize=5.9)
        lo = tv[tv.model == model]["low"].min()
        ax.set_ylim(min(lo * 1.22, -6), max(5, tv[tv.model == model]["high"].max() * 1.15))
        ax.set_title(f"{SHORT[model]}: change of the L2 norm\nagainst the reference (%)", loc="left", fontsize=7.2)
        ax.grid(axis="x", visible=False)
    fig.legend(handles=hand()[1:], loc="upper center", ncol=2, fontsize=6.4, bbox_to_anchor=(0.5, 1.07))
    note(fig, "Left: product of (1 − lr × weight decay) over all optimiser steps up to the best epoch; gradient updates are not included. The references shrink by less than 0.02 %.\nRight: norms in the best checkpoint; mean of ten paired differences with t-based 95 % interval.")
    fig.tight_layout()
    save(fig, name("treatment"), tv)

    # confusion matrices, pooled over ten seeds: errors only (diagonal = recall, printed in grey), one sequential hue, shared scale
    cc = confusion_counts(ctx, names)
    seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9ec5f0", "#2a78d6", "#123f78"])
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.6), sharex=True, sharey=True, layout="constrained")
    vmax = 80
    for ax, a in zip(axes.flat, ARMS):
        m = cc[cc.arm == a].pivot(index="true", columns="predicted", values="count_10_seeds").loc[names, names].to_numpy()
        off = np.where(np.eye(12, dtype=bool), 0, m)
        im = ax.imshow(off, cmap=seq, vmin=0, vmax=vmax, aspect="auto")
        for i in range(12):
            for j in range(12):
                if i == j:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#e9e8e4", edgecolor="none"))
                    ax.text(j, i, f"{100 * m[i, i] / m[i].sum():.0f}", ha="center", va="center", fontsize=4.8, color=INK2)
                elif m[i, j]:
                    ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=5.2, color="white" if m[i, j] > 0.45 * vmax else INK)
        ax.set_xticks(range(12), names, rotation=90, fontsize=5.2)
        ax.set_yticks(range(12), names, fontsize=5.2)
        ax.set_title(f"{a}  (wd {DECAY[a]:g}), {int(off.sum())} errors", loc="left", fontsize=7.2)
        ax.grid(False)
    fig.supxlabel("Predicted class", fontsize=7)
    fig.supylabel("True class", fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.6, extend="max", label="errors in ten runs (grey diagonal: recall in %)")
    save(fig, name("confusion_matrices"), cc)
    return f


CAPTIONS_TEXT = {
    "all_runs": "All 60 runs (20 reused reference runs, 40 new weight-decay runs): primary metrics and the calibration metrics recomputed from the validation logits.",
    "summary_by_arm": "Mean, sample SD, median, minimum and maximum per configuration over seeds 0–9.",
    "paired_differences": "Per-seed paired differences to the reference of the same architecture (A2 for EfficientNet-B0 + CutMix, C0 for ConvNeXt-Tiny).",
    "intervals_by_seed_set": "Mean paired differences with t-based 95 % intervals and numbers of seeds higher / equal / lower for seeds 0–2, 3–9 and 0–9.",
    "sensitivity": "Pre-declared sensitivity: median paired difference and range of the mean when one seed is left out.",
    "selection": "The pre-defined decision rule criterion by criterion, with the fragility flag.",
    "per_class": "Per-class precision, recall and F1 per configuration (mean, SD, median, minimum, maximum over ten seeds).",
    "minority_recall": "Recall of the seven minority classes and their mean.",
    "image_changes": "Number of validation images with fewer / more errors than the reference (over ten seeds) and images wrong in all ten runs.",
    "error_images": "Every misclassified validation image with the number of wrong runs per configuration (of 10) and overall (of 60).",
    "training_dynamics": "Epochs, early stopping, best epoch, epochs to 99 % of the best macro-F1 and validation loss at the best epoch per configuration.",
    "calibration_per_run": "Secondary analysis: ECE (15 equal-width bins), NLL, multiclass Brier score, accuracy and mean confidence per run, with mean confidence of correct and wrong predictions (hard labels, unmodified probabilities).",
    "calibration_summary_by_arm": "Secondary analysis: mean, SD, median, minimum and maximum of the calibration metrics per configuration.",
    "calibration_paired_intervals": "Secondary analysis: paired differences of the calibration metrics to the reference with t-based 95 % intervals (descriptive; no decision rests on them).",
    "calibration_reliability_bins": "Secondary analysis: pooled reliability-diagram data (10 seeds per configuration): count, mean confidence and accuracy per confidence bin.",
    "verification": "Counts of passed verification and backup checks.",
    "paper_main": "Compact main table for the paper: mean ± SD over ten seeds (percent; calibration metrics unscaled) and paired macro-F1 difference with 95 % interval.",
    "main_results": "Macro-F1, accuracy and minority-class recall of all six configurations: mean ± SD and the ten seeds.",
    "paired_intervals": "Paired differences to the reference for six metrics: single seeds, mean and 95 % interval.",
    "leave_one_out": "Mean, median and leave-one-seed-out range of the paired differences.",
    "per_class_delta": "Change of per-class precision, recall and F1 against the reference.",
    "reliability_diagrams": "Reliability diagrams of the six configurations (pooled over ten seeds, 15 equal-width bins).",
    "calibration_paired": "Paired differences of ECE, NLL and Brier score to the reference: single seeds, mean and 95 % interval (secondary analysis).",
    "confidence_correct_vs_wrong": "Distribution of the confidence of correct and wrong predictions.",
    "learning_curves": "Mean validation macro-F1 and validation loss (eval mode) by epoch and the number of runs still training.",
    "training_dynamics_fig": "Epochs run, best epoch, epochs to 99 % of the best macro-F1 and validation loss at the best epoch per run.",
    "mean_confidence": "Mean confidence of the correct and of the wrong predictions per run.",
    "fitting_per_run": "Descriptive fitting analysis per run: minimum and last validation loss, their difference (rise), epoch of the minimum, best macro-F1, final training loss and accuracy (train mode), and for ConvNeXt-Tiny the train-minus-validation gap at the best epoch.",
    "fitting_paired_intervals": "Descriptive fitting analysis: paired differences to the reference with t-based 95 % intervals.",
    "fitting_verdicts": "Pre-declared descriptive fitting reading per arm (less / more overfitting, signs of underfitting); never part of the selection rule.",
    "treatment_per_run": "Treatment check per run: learning rate, weight decay, steps, shrinkage of a parameter by the decay alone up to the best and the last epoch, and L2 norms of the best checkpoint by parameter kind.",
    "treatment_norm_intervals": "Treatment check: paired percentage change of the weight norms against the reference with t-based 95 % intervals.",
    "treatment": "Treatment check: shrinkage by the decay alone up to the best epoch and change of the weight norms of the best checkpoint against the reference.",
    "confusion_counts": "Confusion matrices: validation images per true and predicted class, summed over ten seeds per configuration.",
    "confusion_matrices": "Confusion matrices of the six configurations, summed over ten seeds: number of errors per true and predicted class; grey diagonal: recall in percent.",
    "fitting": "Fitting (descriptive): rise of the validation loss after its minimum, minimum validation loss, best macro-F1, and train-mode versus validation accuracy curves.",
}


def captions(written: list[str]) -> str:
    head = ["# Captions and data sources – Phase 4d (weight decay)", "",
            "All numbers are **validation** results on the pinned grouped split v2d (3,800 / 950 images; strict subset 896). **No independent test result exists.** "
            "The study measures the effect of an effective decoupled weight decay (AdamW) on two selected configurations (EfficientNet-B0 + CutMix, ConvNeXt-Tiny baseline), whose references use 0.0001. "
            "The two levels are matched by the initial product of learning rate and weight decay (5e-5 and 5e-4 per step), so the nominal values differ between the architectures (0.05 / 0.5 and 0.5 / 5.0). "
            "The decay acts on all trainable parameters, including biases, normalisation scales and layer scale. No claim is made about weight decay in general. 95 % intervals "
            "(mean ± t(0.975, 9)·s/√10 of paired differences) describe training variability on the fixed validation split, are not adjusted for multiple comparisons and carry no "
            "significance claim. Calibration metrics are a secondary, descriptive analysis computed with hard labels from the unmodified softmax of the stored validation logits; "
            "the logits of the reference runs are the ones recovered in Phase 4b from the saved checkpoints and reused after a hash and consistency check. Generated by "
            "`scripts/build_phase4wd_assets.py` after `scripts/verify_phase4wd_results.py` passed.", ""]
    tabs = [w for w in written if w.startswith("tables/")]
    figs = [w for w in written if w.startswith("figures/") and w.endswith(".svg")]
    out = ["## Tables", ""]
    for w in tabs:
        stem = Path(w).stem
        tag = stem.split("_p4wd_", 1)[1]
        out.append(f"**Table {re.match(r'table(\d+)', stem)[1]}.** {CAPTIONS_TEXT[tag]} *File:* `{w}`.\n")
    out += ["## Figures", ""]
    for w in figs:
        stem = Path(w).stem
        tag = stem.split("_p4wd_", 1)[1]
        tag = "training_dynamics_fig" if tag == "training_dynamics" else tag
        out.append(f"**Figure {re.match(r'fig(\d+)', stem)[1]}.** {CAPTIONS_TEXT[tag]} *Files:* `{w}`, `.pdf`, `.png` (300 dpi), data `{stem}_data.csv`.\n")
    return "\n".join(head + out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verification", default=str(REPO / "results/phase4_wd/verification/verification_60_runs.json"))
    ap.add_argument("--analysis", default=str(REPO / "results/phase4_wd/analysis"))
    ap.add_argument("--out", default=str(REPO / "paper_assets"))
    ap.add_argument("--wd-root", default=str(REPO / "results/kaggle_backup_phase4wd"))
    ap.add_argument("--wd-folder", action="append", default=[], metavar="MODEL=FOLDER")
    ap.add_argument("--ls-root", default=str(REPO / "results/kaggle_backup_phase4ls"))
    ap.add_argument("--ls-folder", action="append", default=[], metavar="MODEL=FOLDER")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--dry-run", help="code test on a stand-in tree, written into this folder (never for results)")
    args = ap.parse_args()
    out = Path(args.dry_run or args.out)
    tab, fig_dir = out / "tables", out / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    own = [*tab.glob("table*_p4wd_*"), *fig_dir.glob("fig*_p4wd_*")]
    if own and not (args.replace_own or args.dry_run):
        raise SystemExit(f"{len(own)} Phase-4d assets exist already - use --replace-own to rebuild them")
    if not args.dry_run:  # the numbers must be free (this script's own files excepted)
        taken = [p.name for p in [*tab.glob("table*"), *fig_dir.glob("fig*")] if "_p4wd_" not in p.name and
                 (int(re.match(r"(?:table|fig)(\d+)", p.name)[1]) >= (FIRST_TABLE if p.name.startswith("table") else FIRST_FIGURE))]
        if taken:
            raise SystemExit(f"asset numbers of Phase 4d are taken by other files: {taken[:5]}")
    ver, manifest = {"groups": []}, None
    if not args.dry_run:
        ver = json.loads(Path(args.verification).read_text())
        if ver["passed"] != ver["total"] or ver.get("stand_in"):
            raise SystemExit("verification is not PASS (or is a stand-in) - resolve the findings before building assets")
        mf = Path(args.wd_root) / "MANIFEST_PHASE4WD.json"
        manifest = json.loads(mf.read_text()) if mf.is_file() else None
    ctx = {"backup": REPO / "results/kaggle_backup", "ext3": REPO / "results/kaggle_backup_phase3_extension", "p4": PL.P4_BACKUP, "root": Path(args.wd_root), "lsroot": Path(args.ls_root)}
    ctx["folders"] = PL.folders_of(ctx["root"], dict(x.split("=", 1) for x in args.wd_folder), "wd")
    ctx["lsfolders"] = PL.folders_of(ctx["lsroot"], dict(x.split("=", 1) for x in args.ls_folder), "ls")
    ck = V.Checks()
    ref = V.load_reference(ctx["backup"], ck)
    runs = {(a, s): V.load_run(PL.run_path(a, s, ctx), a, MODEL_OF[a], s, ref, ck) for m in NEW for a in PL.arms_all(m) for s in SEEDS}
    if any(r["status"] != "PASS" for r in ck.rows):
        raise SystemExit("per-run checks failed while loading")
    A = Path(args.analysis)
    rd = lambda n: pd.read_csv(A / f"{n}.csv")  # noqa: E731
    an = {"intervals_by_seed_set": rd("intervals_by_seed_set"), "per_class": rd("per_class"), "dynamics": rd("training_dynamics"), "curves": rd("curves_by_epoch"), "image_changes": rd("image_changes"),
          "misclassified": rd("misclassified_images"), "cal_per_run": rd("calibration_per_run"), "cal_descriptive": rd("calibration_descriptive"), "cal_intervals": rd("calibration_intervals"),
          "cal_reliability": rd("calibration_reliability"), "cal_hist": rd("calibration_confidence_hist"),
          "fitting_per_run": rd("fitting_per_run"), "fitting_intervals": rd("fitting_intervals"), "fitting_verdicts": rd("fitting_verdicts"),
          "treatment_per_run": rd("treatment_per_run"), "treatment_intervals": rd("treatment_intervals")}
    an["cal_paired"] = {(r.arm, r.metric, r.seed): r.difference for r in rd("calibration_paired_differences").itertuples()}
    cal_per_run = {(r.arm, r.seed): r._asdict() for r in an["cal_per_run"].itertuples()}
    agg = PL.aggregate(runs)
    decisions = PL.decide(agg, yaml.safe_load((REPO / "configs/phase4_wd/selection_criteria.yaml").read_text()))
    written: list[str] = []

    def write(df: pd.DataFrame, name: str):
        df.to_csv(tab / f"{name}.csv", index=False)
        written.append(f"tables/{name}.csv")

    tables(runs, ref, agg, decisions, an, ver, manifest, write, cal_per_run, ctx)
    figures(runs, ref, agg, decisions, an, fig_dir, written, ctx)
    (out / "captions_phase4wd.md").write_text(captions(written) + "\n")
    nt, nf = sum(w.startswith("tables/") for w in written), sum(w.endswith(".svg") for w in written)
    (out / "README_phase4wd.md").write_text(f"# Phase 4d assets (tables {FIRST_TABLE}–{FIRST_TABLE + nt - 1}, figures {FIRST_FIGURE}–{FIRST_FIGURE + nf - 1})\n\nSee `captions_phase4wd.md`. Rebuild with\n\n```bash\n.venv/bin/python -I scripts/build_phase4wd_assets.py --replace-own\n```\n\n"
                                            f"Earlier assets (tables 1–85, figures 1–63) are unchanged.\n\n" + "\n".join(f"- `{w}`" for w in written) + "\n")
    print(f"wrote {len(written)} files into {out} ({nt} tables, {nf} figures); selection { {m: d['selected'] for m, d in decisions.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
