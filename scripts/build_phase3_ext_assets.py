"""Publication assets of the Phase-3 EXTENSION (tables 19-32, figures 16-28), 60 runs, from the backed-up artifacts.

    .venv/bin/python -I scripts/build_phase3_ext_assets.py

Run after scripts/verify_phase3_ext_results.py (its loaders and aggregates are reused, and its result must be PASS).
Writes new files only (tables/table19..32_p3x_*, figures/fig16..28_p3x_*, captions_phase3_extended.md,
README_phase3_extended.md). Earlier assets are neither renumbered nor touched. --replace-own rewrites files of this
script only. --dry-run DIR is a code test on incomplete data (missing runs replaced by copies); never for results.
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


E = load_module("verify_ext", "verify_phase3_ext_results.py")
B = load_module("assets_p3", "build_phase3_assets.py")
V = E.V

ARMS, NEWARMS = B.ARMS, B.NEW
SEEDS, ORIG, NEW = E.SEEDS, E.ORIG, E.NEW
SETS = E.SEED_SETS
SETLABEL = {"original_0-2": "seeds 0–2", "new_3-9": "seeds 3–9", "all_0-9": "seeds 0–9"}
MODEL_OF, BASE_OF, COLOR, MARKER, INK, INK2, GRID = B.MODEL_OF, B.BASE_OF, B.COLOR, B.MARKER, B.INK, B.INK2, B.GRID
SHORT, SLABEL, METRIC_LABEL = B.SHORT, B.SLABEL, B.METRIC_LABEL
METRICS = V.METRICS
IV_METRICS = [m for m in METRICS if m not in ("best_epoch", "epochs_run", "train_seconds")]
COUNTS = ("bg_as_lsb", "lsb_as_bg")
strat = V.STRATEGY.__getitem__
scale = lambda m: 1 if m in COUNTS else 100  # noqa: E731


def load_all(backup: Path, ext: Path, dry: bool):
    ck = V.Checks()
    ref = V.load_reference(backup, ck)
    runs = {}
    for m in V.ARCH:
        for a in E.arms(m):
            for s in SEEDS:
                d = V.run_dir(backup, a, m, s) if s in ORIG else E.ext_run_dir(ext, a, m, s)
                if dry and not (d / "run_complete.json").is_file() and s not in ORIG:
                    d = V.run_dir(backup, a, m, s % 3)
                    r = V.load_run(d, a, m, s % 3, ref, ck)
                    runs[(a, s)] = {**r, "seed": s}
                    continue
                runs[(a, s)] = V.load_run(d, a, m, s, ref, ck)
    if any(r["status"] != "PASS" for r in ck.rows):
        raise SystemExit("per-run checks failed while loading")
    return runs, ref


def handles(extra=(), seedsets=True):
    from matplotlib.lines import Line2D

    h = B.strategy_handles()
    if seedsets:
        h += [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, label="seed 0–2 (original)"),
              Line2D([], [], ls="", marker="o", ms=5, mfc=INK2, mec=INK2, label="seed 3–9 (extension)")]
    return h + list(extra)


def points(ax, x, y, arm, horizontal=False, size=12):
    """Per-seed points: hollow = seeds 0-2, filled = seeds 3-9; marker shape and colour = strategy."""
    c, mk = COLOR[strat(arm)], MARKER[strat(arm)]
    for idx, face in ((slice(0, 3), "white"), (slice(3, 10), c)):
        a, b = np.asarray(x)[idx], np.asarray(y)[idx]
        ax.scatter(a, b, s=size, marker=mk, facecolors=face, edgecolors=c, linewidths=0.8, zorder=4)


def values(runs, arm, m, seeds=SEEDS):
    return np.array([runs[(arm, s)]["values"][m] for s in seeds], dtype=float)


def image_level(runs, ref):
    base = runs[("B0", 0)]["pred"][["filepath", "true"]].reset_index(drop=True)
    truth = base["true"].to_numpy()
    preds, probs = {}, {}
    for key, r in runs.items():
        p = r["pred"].set_index("filepath").loc[base.filepath]
        preds[key], probs[key] = p["pred"].to_numpy(), p["prob_max"].to_numpy()
    changes = []
    for arm in NEWARMS:
        for k in SEEDS:
            ca, cb = preds[(arm, k)] == truth, preds[(BASE_OF[arm], k)] == truth
            fixed, broken = ca & ~cb, cb & ~ca
            bg = truth == V.BG
            pair = np.isin(truth, [V.BG, V.LSB])
            changes.append({"arm": arm, "baseline": BASE_OF[arm], "seed": k, "seed_set": "original_0-2" if k < 3 else "new_3-9",
                            "correct_baseline": int(cb.sum()), "correct_arm": int(ca.sum()), "fixed": int(fixed.sum()),
                            "broken": int(broken.sum()), "net": int(ca.sum() - cb.sum()),
                            "prediction_changed": int((preds[(arm, k)] != preds[(BASE_OF[arm], k)]).sum()),
                            "fixed_black_grass": int((fixed & bg).sum()), "broken_black_grass": int((broken & bg).sum()),
                            "fixed_bg_or_lsb": int((fixed & pair).sum()), "broken_bg_or_lsb": int((broken & pair).sum())})
    per = base.copy()
    for arm in ARMS:
        per[f"wrong_{arm}_of_10"] = np.sum([preds[(arm, k)] != truth for k in SEEDS], axis=0)
    keys = [(a, k) for a in ARMS for k in SEEDS]
    wrong = np.array([preds[k] != truth for k in keys])
    per["wrong_of_60_runs"] = wrong.sum(0)
    per["wrong_of_18_runs_seeds_0_2"] = np.sum([preds[(a, k)] != truth for a in ARMS for k in ORIG], axis=0)
    per["wrong_of_42_runs_seeds_3_9"] = np.sum([preds[(a, k)] != truth for a in ARMS for k in NEW], axis=0)
    per["strict_subset"] = per.filepath.isin(ref["strict"])
    modal, modal_n, conf = [], [], []
    stack, pm = np.array([preds[k] for k in keys]), np.array([probs[k] for k in keys])
    for i, t in enumerate(truth):
        w = pd.Series(stack[:, i][stack[:, i] != t])
        if len(w):
            c = w.value_counts()
            top = sorted(c[c == c.max()].index)[0]
            modal.append(top)
            modal_n.append(int(c.max()))
            conf.append(float(pm[:, i][stack[:, i] != t].mean()))
        else:
            modal.append("")
            modal_n.append(0)
            conf.append(float("nan"))
    per["most_frequent_wrong_prediction"] = modal
    per["runs_with_that_prediction"] = modal_n
    per["mean_top_probability_when_wrong"] = conf
    errors = per[per.wrong_of_60_runs > 0].sort_values(["wrong_of_60_runs", "filepath"], ascending=[False, True])
    return pd.DataFrame(changes), errors.reset_index(drop=True)


def tables(runs, ref, agg, selection, crits, changes, errors, verification, manifest, write):
    names = ref["names"]
    val_n = ref["val"].label.value_counts()
    all_runs = pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "strategy": strat(a), "seed": s,
                              "seed_set": "original_0-2" if s < 3 else "new_3-9", **runs[(a, s)]["values"]}
                             for a in ARMS for s in SEEDS])
    write(all_runs, "table19_p3x_all_runs")
    write(pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "strategy": strat(a), "seed_set": st, "metric": m,
                         "label": METRIC_LABEL[m], **agg["desc"][(a, st, m)]} for a in ARMS for st in SETS for m in METRICS]),
          "table20_p3x_summary_by_arm")
    write(pd.DataFrame([{"arm": a, "baseline": BASE_OF[a], "seed": s, "seed_set": "original_0-2" if s < 3 else "new_3-9",
                         "metric": m, "difference": agg["paired"][(a, "all_0-9", m)][s],
                         "difference_points": agg["paired"][(a, "all_0-9", m)][s] * scale(m),
                         "unit": "images" if m in COUNTS else "percentage points"}
                        for a in NEWARMS for m in IV_METRICS for s in SEEDS]), "table21_p3x_paired_differences")
    rows = []
    for a in NEWARMS:
        for st in SETS:
            for m in IV_METRICS:
                iv = agg["intervals"][(a, st, m)]
                rows.append({"arm": a, "baseline": BASE_OF[a], "seed_set": st, "metric": m, "label": METRIC_LABEL[m], "n": iv["n"],
                             "unit": "images" if m in COUNTS else "percentage points", "mean_difference": iv["mean"] * scale(m),
                             "sd": iv["sd"] * scale(m), "ci95_low": iv["low"] * scale(m), "ci95_high": iv["high"] * scale(m),
                             "seeds_higher": iv["seeds_up"], "seeds_equal": iv["n"] - iv["seeds_up"] - iv["seeds_down"],
                             "seeds_lower": iv["seeds_down"], "higher_is_better": m not in COUNTS})
    write(pd.DataFrame(rows), "table22_p3x_intervals_3_7_10")
    rows = []
    for st, crit in crits.items():
        for a in NEWARMS:
            v = selection[st][MODEL_OF[a]]["verdicts"][a]
            d = lambda m: list(agg["paired"][(a, st, m)].values())  # noqa: E731
            for name, observed, threshold in (
                    ("mean_gain", math.fsum(d("val_macro_f1")) / len(d("val_macro_f1")), f">= {crit['min_mean_gain']}"),
                    ("positive_seeds", sum(x > 1e-12 for x in d("val_macro_f1")), f">= {crit['min_positive_seeds']} of {len(crit['seeds'])}"),
                    ("accuracy_guard", math.fsum(d("val_accuracy")) / len(d("val_accuracy")), f">= -{crit['max_accuracy_drop']}"),
                    ("strict_guard", math.fsum(d("strict_macro_f1")) / len(d("strict_macro_f1")), f">= {crit['min_strict_gain']}")):
                rows.append({"rule": "original (seeds 0-2)" if st == "original_0-2" else "extended (seeds 0-9)", "arm": a,
                             "baseline": BASE_OF[a], "criterion": name, "observed": observed, "threshold": threshold,
                             "passed": v["tests"][name], "arm_qualifies": v["qualifies"],
                             "selected_for_architecture": selection[st][MODEL_OF[a]]["selected"] or "none (keep baseline)"})
    write(pd.DataFrame(rows), "table23_p3x_selection")
    write(pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "seed_set": st, "class": c, "metric": q, "support": int(val_n[c]),
                         "minority_class": c in ref["minority"], **agg["per_class"][(a, st, c, q)]}
                        for a in ARMS for st in SETS for q in ("precision", "recall", "f1") for c in names]),
          "table24_p3x_per_class")
    rows = []
    for a in ARMS:
        for c in [*ref["minority"], "mean over the 7 minority classes"]:
            if c in names:
                v = np.array([runs[(a, s)]["full"]["recall"][names.index(c)] for s in SEEDS])
            else:
                v = values(runs, a, "minority_recall")
            rows.append({"arm": a, "class": c, "n_seeds": 10, "mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v),
                         "min": v.min(), "max": v.max(),
                         "delta_to_baseline": v.mean() - (np.mean([runs[(BASE_OF[a], s)]["full"]["recall"][names.index(c)] for s in SEEDS])
                                                          if c in names else values(runs, BASE_OF[a], "minority_recall").mean())})
    write(pd.DataFrame(rows), "table25_p3x_minority_recall")
    rows = []
    for a in ARMS:
        cm = sum(runs[(a, s)]["full"]["cm"] for s in SEEDS)
        off = sorted(((int(cm[i, j]), names[i], names[j]) for i in range(12) for j in range(12) if i != j and cm[i, j]),
                     key=lambda x: (-x[0], x[1], x[2]))
        total = sum(x[0] for x in off)
        bi, li = names.index(V.BG), names.index(V.LSB)
        pair = int(cm[bi, li] + cm[li, bi])
        for rank, (c, t, p) in enumerate(off, 1):
            rows.append({"arm": a, "rank": rank, "true_class": t, "predicted_class": p, "count_10_seeds": c,
                         "total_errors_10_seeds": total, "bg_lsb_pair_errors": pair, "bg_lsb_pair_share": pair / total})
    write(pd.DataFrame(rows), "table26_p3x_confusions")
    write(changes, "table27_p3x_image_changes")
    write(errors, "table28_p3x_error_images")
    rows = []
    for a in ARMS:
        for st, seeds in SETS.items():
            for m in ("train_seconds", "best_epoch", "epochs_run"):
                rows.append({"arm": a, "seed_set": st, "metric": m, **agg["desc"][(a, st, m)]})
            ep = values(runs, a, "epochs_run", seeds)
            rows.append({"arm": a, "seed_set": st, "metric": "runs_with_early_stop",
                         "n": len(seeds), "mean": float((ep < 30).sum())})
            t = values(runs, a, "train_seconds", seeds) / ep
            rows.append({"arm": a, "seed_set": st, "metric": "seconds_per_epoch", "n": len(seeds), "mean": t.mean(),
                         "sd": t.std(ddof=1), "median": np.median(t), "min": t.min(), "max": t.max()})
    write(pd.DataFrame(rows), "table29_p3x_training")
    rows = [{"item": f"independent verification: {g['group']}", "passed": g["passed"], "total": g["total"]}
            for g in verification.get("groups", [])]
    if manifest:
        rows += [{"item": k, "passed": v[0], "total": v[1]} for k, v in manifest["summary_counts"].items()]
    write(pd.DataFrame(rows, columns=["item", "passed", "total"]), "table30_p3x_verification")
    rows = []
    for a in ARMS:
        r = {"configuration": a, "architecture": SHORT[MODEL_OF[a]], "balancing": SLABEL[strat(a)], "seeds": 10}
        for m in ("val_accuracy", "val_macro_f1", "strict_macro_f1", "minority_recall", "black_grass_f1"):
            d = agg["desc"][(a, "all_0-9", m)]
            r[m] = f"{d['mean'] * 100:.2f} ± {d['sd'] * 100:.2f}"
        if a in NEWARMS:
            iv = agg["intervals"][(a, "all_0-9", "val_macro_f1")]
            r["delta_macro_f1_points_95ci"] = f"{iv['mean'] * 100:+.2f} [{iv['low'] * 100:+.2f}, {iv['high'] * 100:+.2f}]"
            r["seeds_higher"] = f"{iv['seeds_up']}/10"
        else:
            r["delta_macro_f1_points_95ci"], r["seeds_higher"] = "baseline", "–"
        rows.append(r)
    write(pd.DataFrame(rows), "table31_p3x_paper_main")
    # post-hoc sensitivity (not part of the pre-defined analysis): median and leave-one-seed-out of the paired differences
    rows = []
    for a in NEWARMS:
        for m in ("val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"):
            d = np.array([agg["paired"][(a, "all_0-9", m)][s] for s in SEEDS]) * 100
            loo = np.array([np.delete(d, i).mean() for i in range(len(d))])
            i = int(np.argmax(np.abs(loo - d.mean())))
            rows.append({"arm": a, "baseline": BASE_OF[a], "metric": m, "label": METRIC_LABEL[m], "mean_difference": d.mean(),
                         "median_difference": float(np.median(d)), "leave_one_out_min": loo.min(), "leave_one_out_max": loo.max(),
                         "most_influential_seed": SEEDS[i], "difference_of_that_seed": d[i], "mean_without_that_seed": loo[i],
                         "unit": "percentage points"})
    write(pd.DataFrame(rows), "table32_p3x_sensitivity")


def arm_ticks(arm):
    return f"{arm}−{BASE_OF[arm]}"


def figures(runs, ref, agg, selection, errors, fig_dir, written):
    plt = B.setup_mpl()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D

    names = ref["names"]
    save = lambda fig, name, data: B.save(fig, fig_dir, name, data, written)  # noqa: E731
    long = lambda metrics: pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "metric": m, "seed": s,  # noqa: E731
                                          "value": runs[(a, s)]["values"][m]} for a in ARMS for m in metrics for s in SEEDS])
    base_line = Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="baseline mean")
    note = lambda fig, text, y=-0.01: fig.text(0.01, y, text, fontsize=6.6, color=INK2, va="top")  # noqa: E731

    # F16 main comparison
    metrics = ["val_macro_f1", "val_accuracy", "minority_recall"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.1), sharey=True)
    order = ARMS[::-1]
    for ax, m in zip(axes, metrics):
        for y, arm in enumerate(order):
            v = values(runs, arm, m) * 100
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1), fmt=MARKER[strat(arm)], color=COLOR[strat(arm)], ms=7, mec=INK, mew=0.7,
                        capsize=3, zorder=5)
            points(ax, v, y + 0.2 + np.linspace(0, 0.22, 10), arm)
            ax.text(v.mean(), y - 0.2, f"{v.mean():.2f} ± {v.std(ddof=1):.2f}", ha="center", va="top", fontsize=6.3, color=INK2,
                    zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        for model, sp in V.ARCH.items():
            base = values(runs, sp["baseline"], m).mean() * 100
            ys = [order.index(a) for a in E.arms(model)]
            ax.plot([base, base], [min(ys) - 0.45, max(ys) + 0.5], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axhline(2.58, color=GRID, lw=1.2)
        allv = np.concatenate([values(runs, a, m) for a in ARMS]) * 100
        pad = (allv.max() - allv.min()) * 0.08
        ax.set_xlim(allv.min() - pad, allv.max() + pad)
        ax.set_ylim(-0.65, 5.6)
        ax.set_title(f"{METRIC_LABEL[m]} (%)", loc="left")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes[0].set_yticks(range(6), [f"{a}  {SHORT[MODEL_OF[a]].replace('EfficientNet-B0', 'EffNet-B0')}" for a in order])
    fig.legend(handles=handles([base_line]), loc="upper center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.55, 1.09))
    fig.tight_layout()
    save(fig, "fig16_p3x_main_results", long(metrics))

    # F17 distributions over ten seeds
    metrics = ["val_macro_f1", "val_accuracy"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharey="row")
    for r_, m in enumerate(metrics):
        for c_, (model, sp) in enumerate(V.ARCH.items()):
            ax = axes[r_, c_]
            for x, arm in enumerate(E.arms(model)):
                v = values(runs, arm, m) * 100
                col = COLOR[strat(arm)]
                ax.boxplot(v, positions=[x - 0.12], widths=0.22, showfliers=False, patch_artist=False,
                           medianprops={"color": col, "lw": 1.8}, boxprops={"color": col}, whiskerprops={"color": col},
                           capprops={"color": col}, manage_ticks=False)
                points(ax, x + 0.1 + np.linspace(0, 0.12, 10), v, arm)
                ax.errorbar(x + 0.34, v.mean(), yerr=v.std(ddof=1), fmt="_", color=INK, ms=9, mew=1.6, capsize=2.5, lw=1)
            ax.set_xticks(range(3), [f"{a}\n{SLABEL[strat(a)]}" for a in E.arms(model)], fontsize=6.8)
            ax.set_xlim(-0.45, 2.55)
            ax.set_title(f"{SHORT[model]}: {METRIC_LABEL[m]} (%)", loc="left")
            ax.grid(axis="x", visible=False)
    fig.legend(handles=handles([Line2D([], [], color=INK, marker="_", ls="", ms=9, mew=1.6, label="mean ± SD")]),
               loc="upper center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, 1.08))
    note(fig, "Box: quartiles and median of ten seeds, whiskers 1.5 × IQR. Points: single seeds. Axes do not start at zero.")
    fig.tight_layout()
    save(fig, "fig17_p3x_distributions", long(metrics))

    # F18 paired differences with 95 % intervals (ten seeds)
    metrics = ["val_macro_f1", "val_accuracy", "val_balanced_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"]
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 7.4), sharex=True)
    rows = []
    for ax, m in zip(axes.ravel(), metrics):
        for x, arm in enumerate(NEWARMS):
            col = COLOR[strat(arm)]
            d = np.array([agg["paired"][(arm, "all_0-9", m)][s] for s in SEEDS]) * 100
            iv = agg["intervals"][(arm, "all_0-9", m)]
            points(ax, x - 0.26 + np.linspace(0, 0.24, 10), d, arm)
            ax.errorbar(x + 0.14, iv["mean"] * 100, yerr=[[(iv["mean"] - iv["low"]) * 100], [(iv["high"] - iv["mean"]) * 100]],
                        fmt=MARKER[strat(arm)], color=col, ms=6.5, mec=INK, mew=0.7, capsize=3, zorder=5)
            ax.text(x + 0.25, iv["mean"] * 100, f"{iv['mean'] * 100:+.2f}".replace("-", "−"), fontsize=6.5, va="center", color=INK,
                    zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.9})
            rows.append({"arm": arm, "baseline": BASE_OF[arm], "metric": m, "mean": iv["mean"], "ci95_low": iv["low"],
                         "ci95_high": iv["high"], **{f"seed{s}": agg["paired"][(arm, "all_0-9", m)][s] for s in SEEDS}})
        ax.axhline(0, color=INK, lw=0.8)
        if m == "val_macro_f1":
            ax.axhline(0.25, color=INK2, lw=0.9, ls=(0, (3, 2)))
            ax.text(3.6, 0.27, "required +0.25", fontsize=6.2, color=INK2, va="bottom", ha="right")
        ax.set_title(f"Δ {METRIC_LABEL[m]} (points)", loc="left")
        ax.axvline(1.5, color=GRID, lw=1.2)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.45, 3.65)
    for ax in axes[-1]:
        ax.set_xticks(range(4), [f"{arm_ticks(a)}\n{SLABEL[strat(a)].replace('weighted ', 'w. ')}" for a in NEWARMS], fontsize=6.8)
    fig.legend(handles=handles()[1:], loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.05))
    note(fig, "Small markers: paired difference per seed to the baseline of the same architecture. Large marker and bar: mean of ten differences and its\n"
              "t-based 95 % interval (training variability on the fixed validation split; not adjusted for multiple comparisons).")
    fig.tight_layout()
    save(fig, "fig18_p3x_paired_intervals", pd.DataFrame(rows))

    # F19 three seeds vs seven new seeds vs ten seeds
    metrics = ["val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 4.4), sharey=True)
    rows = []
    styles = {"original_0-2": (0.24, "white"), "new_3-9": (0.0, "#c9c8c3"), "all_0-9": (-0.24, None)}
    for ax, m in zip(axes, metrics):
        for y, arm in enumerate(NEWARMS[::-1]):
            col = COLOR[strat(arm)]
            for st, (off, face) in styles.items():
                iv = agg["intervals"][(arm, st, m)]
                ax.errorbar(iv["mean"] * 100, y + off, xerr=[[(iv["mean"] - iv["low"]) * 100], [(iv["high"] - iv["mean"]) * 100]],
                            fmt=MARKER[strat(arm)], color=col, ms=5.5, mfc=face or col, mec=col if face != "#c9c8c3" else col,
                            mew=1.1, capsize=2, lw=1.2, ls="")
                rows.append({"arm": arm, "metric": m, "seed_set": st, "n": iv["n"], "mean": iv["mean"], "ci95_low": iv["low"],
                             "ci95_high": iv["high"]})
        ax.axvline(0, color=INK, lw=0.8)
        ax.axhline(1.5, color=GRID, lw=1.2)
        ax.set_title(METRIC_LABEL[m].replace("Minority-class recall", "Minority recall").replace("Black-grass F1", "BG F1"), loc="left", fontsize=7.6)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=6.5)
    axes[0].set_yticks(range(4), [arm_ticks(a) for a in NEWARMS[::-1]])
    seed_handles = [Line2D([], [], ls="", marker="o", ms=6, mfc=f or INK2, mec=INK2, label=SETLABEL[st] + f" (n = {len(SETS[st])})")
                    for st, (_, f) in styles.items()]
    fig.legend(handles=B.strategy_handles()[1:] + seed_handles, loc="upper center", ncol=5, fontsize=6.6, bbox_to_anchor=(0.53, 1.07))
    fig.supxlabel("Mean paired difference to the baseline (percentage points) with 95 % interval", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig19_p3x_three_vs_ten", pd.DataFrame(rows))

    # F20 training variability
    metrics = ["val_macro_f1", "val_accuracy", "minority_recall", "black_grass_f1"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.9))
    rows = []
    for ax, m in zip(axes, metrics):
        for x, arm in enumerate(ARMS):
            col = COLOR[strat(arm)]
            xx = x + (0.5 if x >= 3 else 0)
            for st, (off, face) in styles.items():
                v = agg["desc"][(arm, st, m)]["sd"] * 100
                ax.scatter(xx - off * 1.1, v, s=26, marker=MARKER[strat(arm)], facecolors=face or col, edgecolors=col, linewidths=1.1, zorder=3)
                rows.append({"arm": arm, "metric": m, "seed_set": st, "sd": agg["desc"][(arm, st, m)]["sd"]})
        ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], ARMS)
        ax.set_ylim(bottom=0)
        ax.set_title(METRIC_LABEL[m].replace("Minority-class recall", "Minority recall"), loc="left", fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Sample SD over seeds (points)")
    fig.legend(handles=seed_handles, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save(fig, "fig20_p3x_variability", pd.DataFrame(rows))

    # F21 per-class performance (absolute)
    seq = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#2a78d6", "#0f3c70"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2), sharey=True, layout="constrained")
    rows = []
    for ax, q in zip(axes, ("recall", "f1")):
        mat = np.array([[agg["per_class"][(a, "all_0-9", c, q)]["mean"] for a in ARMS] for c in names]) * 100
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
    cb = fig.colorbar(im, ax=axes, shrink=0.75, extend="min" if min(r["mean"] for r in rows) < 0.8 else "neither")
    cb.set_label("%")
    note(fig, "* minority class (fewer training images than N / C = 316.7). Colour scale starts at 80 %.", y=-0.005)
    save(fig, "fig21_p3x_per_class_heatmap", pd.DataFrame(rows))

    # F22 per-class change against the baseline
    div = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f0efec", "#2a78d6"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.0), sharey=True, layout="constrained")
    rows = []
    for ax, q in zip(axes, ("precision", "recall", "f1")):
        mat = np.array([[agg["per_class"][(a, "all_0-9", c, q)]["mean"] - agg["per_class"][(BASE_OF[a], "all_0-9", c, q)]["mean"]
                         for a in NEWARMS] for c in names]) * 100
        lim = 4
        im = ax.imshow(mat, cmap=div, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), aspect="auto")
        for i in range(12):
            for j in range(4):
                txt = "0" if abs(mat[i, j]) < 5e-13 else ("0.0" if abs(mat[i, j]) < 0.05 else f"{mat[i, j]:+.1f}")
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.2, color="white" if abs(mat[i, j]) > 2.6 else INK)
                rows.append({"arm": NEWARMS[j], "baseline": BASE_OF[NEWARMS[j]], "class": names[i], "metric": q, "delta": mat[i, j] / 100})
        ax.set_xticks(range(4), [arm_ticks(a) for a in NEWARMS], fontsize=6.2)
        ax.set_yticks(range(12), [n + (" *" if n in ref["minority"] else "") for n in names])
        ax.axvline(1.5, color="white", lw=3)
        ax.set_title(f"Δ {'F1' if q == 'f1' else q} (points)", loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.75, label="points (red: lower, blue: higher; clipped at ±4)")
    save(fig, "fig22_p3x_per_class_delta", pd.DataFrame(rows))

    # F23 minority-class recall
    minority = ref["minority"]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    rows = []
    lo = 100.0
    for ax, (model, sp) in zip(axes, V.ARCH.items()):
        for j, arm in enumerate(E.arms(model)):
            for x, c in enumerate(minority):
                v = np.array([runs[(arm, s)]["full"]["recall"][names.index(c)] for s in SEEDS]) * 100
                xx = x + (j - 1) * 0.24
                ax.errorbar(xx, v.mean(), yerr=v.std(ddof=1), fmt=MARKER[strat(arm)], color=COLOR[strat(arm)], ms=6, mec="white",
                            mew=0.8, capsize=2.5)
                lo = min(lo, v.mean() - v.std(ddof=1))
                rows.append({"arm": arm, "class": c, "mean": v.mean() / 100, "sd": v.std(ddof=1) / 100})
        ax.set_title(f"{SHORT[model]}: recall of the minority classes (%), mean ± SD over 10 seeds", loc="left")
        ax.grid(axis="x", visible=False)
    for ax in axes:
        ax.set_ylim(math.floor(lo - 1), 101)
    support = ref["val"].label.value_counts()
    axes[-1].set_xticks(range(len(minority)), [f"{c.replace(' ', chr(10), 1)}\n(n={support[c]})" for c in minority], fontsize=6.8)
    fig.legend(handles=B.strategy_handles(), loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.045))
    fig.tight_layout()
    save(fig, "fig23_p3x_minority_recall", pd.DataFrame(rows))

    # F24 Black-grass metrics
    panels = [("black_grass_recall", "Recall (%)"), ("black_grass_precision", "Precision (%)"), ("black_grass_f1", "F1 (%)"),
              ("bg_as_lsb", "BG → LSB (images/run)"), ("lsb_as_bg", "LSB → BG (images/run)")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8))
    top = max(max(values(runs, a, m).max() for a in ARMS) for m in COUNTS)
    for ax, (m, title) in zip(axes.ravel(), panels):
        for x, arm in enumerate(ARMS):
            v = values(runs, arm, m) * scale(m)
            xx = x + (0.5 if x >= 3 else 0)
            ax.errorbar(xx - 0.1, v.mean(), yerr=v.std(ddof=1), fmt=MARKER[strat(arm)], color=COLOR[strat(arm)], ms=6.5, mec=INK,
                        mew=0.7, capsize=2.5, zorder=5)
            points(ax, xx + 0.14 + np.linspace(0, 0.26, 10), v, arm, size=8)
        ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], ARMS)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if m in COUNTS:
            ax.set_ylim(0, top + 1.5)
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles=handles(), loc="upper left", fontsize=7)
    axes[1, 2].text(0.02, 0.0, f"{support[V.BG]} Black-grass, {support[V.LSB]} Loose Silky-bent\nvalidation images\n"
                    "B0–B2: EfficientNet-B0\nC0, B3, B4: ConvNeXt-Tiny", fontsize=6.8, color=INK2, transform=axes[1, 2].transAxes)
    fig.tight_layout()
    save(fig, "fig24_p3x_black_grass", long([m for m, _ in panels]))

    # F25 confusion matrices summed over ten seeds
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 9.0), layout="constrained")
    rows = []
    for ax, arm in zip(axes.ravel(), ["B0", "C0", "B1", "B3", "B2", "B4"]):
        cm = sum(runs[(arm, k)]["full"]["cm"] for k in SEEDS)
        norm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        for i in range(12):
            for j in range(12):
                if cm[i, j]:
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=4.6 if cm[i, j] > 999 else 5.2,
                            color="white" if norm[i, j] > 60 else INK)
                rows.append({"arm": arm, "true": names[i], "pred": names[j], "count_10_seeds": int(cm[i, j]), "row_percent": norm[i, j]})
        left = arm in ("B0", "B1", "B2")
        ax.set_xticks(range(12), [str(i + 1) for i in range(12)], fontsize=6)
        ax.set_yticks(range(12), [f"{n} {i + 1}" if left else str(i + 1) for i, n in enumerate(names)], fontsize=6)
        ax.set_title(f"{arm}: {SHORT[MODEL_OF[arm]]}, {SLABEL[strat(arm)]}", loc="left", fontsize=7.4)
        ax.tick_params(length=1.5)
        ax.grid(False)
    fig.supxlabel("Predicted class (numbers as in the row labels); counts summed over 10 seeds, shading = share of the true class", fontsize=7)
    fig.supylabel("True class", fontsize=7.5)
    save(fig, "fig25_p3x_confusion_matrices", pd.DataFrame(rows))

    # F26 Black-grass / Loose Silky-bent decomposition
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    rows = []
    for ax, true, other in ((axes[0], V.BG, V.LSB), (axes[1], V.LSB, V.BG)):
        ti, oi = names.index(true), names.index(other)
        for y, arm in enumerate(ARMS[::-1]):
            cm = sum(runs[(arm, k)]["full"]["cm"] for k in SEEDS)
            total = cm[ti].sum()
            as_other, rest = cm[ti, oi], total - cm[ti, ti] - cm[ti, oi]
            a, b = as_other / total * 100, rest / total * 100
            ax.barh(y, a, color="#c0392b", height=0.62)
            ax.barh(y, b, left=a + (0.15 if b else 0), color="#b9b8b3", height=0.62)
            ax.text(a + b + 0.4, y, f"{as_other} + {rest}", va="center", fontsize=6.5, color=INK2)
            rows.append({"arm": arm, "true_class": true, "n_predictions": int(total), "correct": int(cm[ti, ti]),
                         f"predicted_as_confusion_partner": int(as_other), "predicted_as_other_class": int(rest)})
        ax.set_yticks(range(6), ARMS[::-1])
        ax.set_title(f"Errors on true {true}", loc="left")
        ax.set_xlabel("% of predictions (10 seeds)")
        ax.grid(axis="y", visible=False)
    xmax = max((1 - r["correct"] / r["n_predictions"]) * 100 for r in rows)
    for ax in axes:
        ax.set_xlim(0, xmax * 1.25)
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color="#c0392b", label="predicted as the other of the two grasses"),
                        Patch(color="#b9b8b3", label="predicted as another class")], loc="upper center", ncol=2, fontsize=7,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig26_p3x_bg_lsb_errors", pd.DataFrame(rows))

    # F27 learning curves
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8), sharex=True)
    rows = []
    for r_, (model, sp) in enumerate(V.ARCH.items()):
        for arm in E.arms(model):
            s = strat(arm)
            hs = [runs[(arm, k)]["history"] for k in SEEDS]
            for k, h in zip(SEEDS, hs):
                for c_, col in enumerate(("val_macro_f1", "val_loss", "train_loss")):
                    axes[r_, c_].plot(h.epoch, h[col] * (100 if c_ == 0 else 1), color=COLOR[s], lw=0.5, alpha=0.28)
                rows.append(h.assign(arm=arm, model=model, seed=k))
            joined = pd.concat(hs).groupby("epoch")
            full = joined.size() >= 5
            for c_, col in enumerate(("val_macro_f1", "val_loss", "train_loss")):
                med = joined[col].median()[full]
                axes[r_, c_].plot(med.index, med * (100 if c_ == 0 else 1), color=COLOR[s], lw=1.7,
                                  ls={"none": "-", "weighted_loss": (0, (4, 1.5)), "weighted_sampler": (0, (1, 1))}[s])
        axes[r_, 0].set(ylim=(84, 100), ylabel=f"{SHORT[model]}\n")
        axes[r_, 1].set(ylim=(0, 0.5))
        axes[r_, 2].set_yscale("log")
    for ax, t in zip(axes[0], ("Validation macro-F1 (%)", "Validation loss (unweighted CE)", "Training loss (log scale)")):
        ax.set_title(t, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(handles=[Line2D([], [], color=COLOR[s], lw=1.7, label=SLABEL[s].replace("no balancing", "baseline (no balancing)"),
                               ls={"none": "-", "weighted_loss": (0, (4, 1.5)), "weighted_sampler": (0, (1, 1))}[s]) for s in COLOR],
               loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.05))
    note(fig, "Thin lines: the ten seeds. Thick lines: median over the runs still training at that epoch (drawn while at least 5 of 10 run).\n"
              "The training loss of weighted-loss runs is a weighted batch mean and not directly comparable; validation loss is unweighted for all.")
    fig.tight_layout()
    save(fig, "fig27_p3x_learning_curves", pd.concat(rows, ignore_index=True))

    # F28 persistent misclassifications
    top_n = 30
    fig = plt.figure(figsize=(7.0, 8.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.4], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    hist = errors.wrong_of_60_runs.value_counts().reindex(range(1, 61), fill_value=0)
    ax.bar(hist.index, hist.values, color="#2a78d6", width=0.8)
    for x, v in hist.items():
        if v and (x == 60 or x == 1):
            ax.text(x, v, str(v), ha="center", va="bottom", fontsize=6.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set(xlabel="Number of the 60 runs that misclassify the image", ylabel="Validation images", xlim=(0, 61))
    ax.set_title(f"{len(errors)} of 950 validation images are misclassified by at least one run", loc="left")
    ax.grid(axis="x", visible=False)
    sub = errors.head(top_n)
    mat = sub[[f"wrong_{a}_of_10" for a in ARMS]].to_numpy()
    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(mat, cmap=seq, vmin=0, vmax=10, aspect="auto")
    for i in range(len(sub)):
        for j in range(6):
            ax2.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=6.2, color="white" if mat[i, j] > 5 else INK)
    ax2.set_xticks(range(6), ARMS)
    ax2.set_yticks(range(len(sub)), [f"{r.true} → {r.most_frequent_wrong_prediction}  {Path(r.filepath).stem}"
                                     + ("" if r.strict_subset else " †") for r in sub.itertuples()], fontsize=5.9)
    ax2.axvline(2.5, color="white", lw=3)
    ax2.set_title(f"The {len(sub)} most frequently misclassified images: wrong seeds out of 10 per configuration", loc="left")
    ax2.grid(False)
    note(fig, "Row label: true class → most frequent wrong prediction, image id. † image outside the strict validation subset.", y=0.075)
    save(fig, "fig28_p3x_persistent_errors", errors)


CAPTIONS = {
    "table19_p3x_all_runs": "All 60 runs: validation and strict-subset metrics, minority-class recall, Black-grass scores, confusion counts, best epoch, epochs, training time (unrounded fractions).",
    "table20_p3x_summary_by_arm": "Mean, sample SD, median, minimum and maximum per configuration and seed set (0–2, 3–9, 0–9).",
    "table21_p3x_paired_differences": "Per-seed paired differences to the baseline of the same architecture.",
    "table22_p3x_intervals_3_7_10": "Mean paired differences with t-based 95 % intervals and numbers of seeds higher / equal / lower, for seeds 0–2, 3–9 and 0–9. For confusion counts lower is better.",
    "table23_p3x_selection": "The original three-seed rule and the extended ten-seed rule, criterion by criterion.",
    "table24_p3x_per_class": "Per-class precision, recall and F1 per configuration and seed set.",
    "table25_p3x_minority_recall": "Recall of the seven minority classes and their mean, ten seeds.",
    "table26_p3x_confusions": "Ranked error pairs per configuration, summed over ten seeds, with the Black-grass / Loose Silky-bent share.",
    "table27_p3x_image_changes": "Per seed: validation images fixed and broken by each balancing method relative to its baseline.",
    "table28_p3x_error_images": "Every misclassified validation image with the number of wrong runs per configuration (of 10) and overall (of 60).",
    "table29_p3x_training": "Training time, best epoch, epochs, runs ended before epoch 30 by early stopping (runs_with_early_stop) and seconds per epoch.",
    "table30_p3x_verification": "Counts of passed verification and backup checks.",
    "table31_p3x_paper_main": "Compact main table for the paper: mean ± SD over ten seeds (percent) and paired macro-F1 difference with 95 % interval.",
    "table32_p3x_sensitivity": "Post-hoc sensitivity analysis (added after seeing the results, not part of the decision rule): median paired difference, range of the mean when one seed is left out, and the most influential seed.",
    "fig16_p3x_main_results": "Macro-F1, accuracy and minority-class recall of all six configurations: mean ± SD and the ten seeds; dashed lines mark the baseline means.",
    "fig17_p3x_distributions": "Distributions of macro-F1 and accuracy over ten seeds (box plot, single seeds, mean ± SD).",
    "fig18_p3x_paired_intervals": "Paired differences to the baseline for six metrics: single seeds, mean and 95 % interval (training variability only).",
    "fig19_p3x_three_vs_ten": "Mean paired differences with 95 % intervals for the original seeds 0–2, the added seeds 3–9 and all ten seeds.",
    "fig20_p3x_variability": "Sample standard deviation across seeds for the three seed sets.",
    "fig21_p3x_per_class_heatmap": "Per-class recall and F1, mean over ten seeds (* minority class).",
    "fig22_p3x_per_class_delta": "Change of per-class precision, recall and F1 against the baseline of the same architecture, mean over ten seeds (0: exactly unchanged; 0.0: rounds to zero).",
    "fig23_p3x_minority_recall": "Recall of the seven minority classes, mean ± SD over ten seeds.",
    "fig24_p3x_black_grass": "Black-grass recall, precision, F1 and the two directions of confusion with Loose Silky-bent.",
    "fig25_p3x_confusion_matrices": "Confusion matrices summed over ten seeds.",
    "fig26_p3x_bg_lsb_errors": "Share of Black-grass and Loose Silky-bent predictions that go to the other grass or to another class (counts: partner + other).",
    "fig27_p3x_learning_curves": "Learning curves of all 60 runs with the median per configuration.",
    "fig28_p3x_persistent_errors": "How often each validation image is misclassified across the 60 runs, and the most frequently misclassified images.",
}


def captions(out: Path) -> str:
    head = ["# Captions and data sources – Phase 3 extension (ten seeds)", "",
            "All numbers are **validation** results on the pinned grouped split v2d (fingerprint `d98495d8…5fd1`; 3,800 training / "
            "950 validation images; strict subset 896). **No independent test result exists.** The extension from three to ten seeds "
            "was decided after the three-seed results were known: it is a supplementary analysis, **not preregistered and not "
            "confirmatory**, and no statistical significance is claimed. 95 % intervals (mean ± t(0.975, n−1)·s/√n of paired "
            "differences) describe training variability on the fixed validation split, not uncertainty for new images.", "",
            "B0 / C0 = unbalanced baselines (EfficientNet-B0 / ConvNeXt-Tiny), B1 / B3 = inverse-frequency weighted cross-entropy, "
            "B2 / B4 = inverse-frequency weighted random sampling. Generated by `scripts/build_phase3_ext_assets.py` after "
            "`scripts/verify_phase3_ext_results.py` passed. Seeds 0–2: `results/kaggle_backup/`; seeds 3–9: "
            "`results/kaggle_backup_phase3_extension/`.", "", "## Tables", ""]
    tabs = [f"**Table {k.split('_')[0][5:]}.** {v} *File:* `tables/{k}.csv`.\n" for k, v in CAPTIONS.items() if k.startswith("table")]
    figs = [f"**Figure {k.split('_')[0][3:]}.** {v} *Files:* `figures/{k}.svg`, `.pdf`, `.png` (300 dpi), data `{k}_data.csv`.\n"
            for k, v in CAPTIONS.items() if k.startswith("fig")]
    return "\n".join(head + tabs + ["## Figures", ""] + figs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup", default=str(REPO / "results/kaggle_backup"))
    ap.add_argument("--ext", default=str(REPO / "results/kaggle_backup_phase3_extension"))
    ap.add_argument("--verification", default=str(REPO / "results/phase3_extension/verification/verification_60_runs.json"))
    ap.add_argument("--out", default=str(REPO / "paper_assets"))
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--dry-run")
    args = ap.parse_args()
    backup, ext = Path(args.backup), Path(args.ext)
    out = Path(args.dry_run or args.out)
    tab, fig_dir = out / "tables", out / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in [*tab.glob("table*_p3x_*"), *fig_dir.glob("fig*_p3x_*")]]
    if existing and not (args.replace_own or args.dry_run):
        raise SystemExit(f"{len(existing)} extension assets exist already - use --replace-own to rebuild them")
    if args.dry_run:
        verification, manifest = {"groups": []}, None
    else:
        verification = json.loads(Path(args.verification).read_text())
        if verification["passed"] != verification["total"]:
            raise SystemExit("verification is not PASS - resolve the findings before building assets")
        mf = ext / "MANIFEST_PHASE3_EXT.json"
        manifest = json.loads(mf.read_text()) if mf.is_file() else None
    runs, ref = load_all(backup, ext, bool(args.dry_run))
    crits = {"original_0-2": yaml.safe_load((REPO / "configs/phase3/selection_criteria.yaml").read_text()),
             "all_0-9": yaml.safe_load((REPO / E.V_CRIT).read_text())}
    agg = E.aggregate(runs, ref)
    selection = {st: E.select(agg, c, st) for st, c in crits.items()}
    written: list[str] = []

    def write(df: pd.DataFrame, name: str):
        df.to_csv(tab / f"{name}.csv", index=False)
        written.append(f"tables/{name}.csv")

    changes, errors = image_level(runs, ref)
    tables(runs, ref, agg, selection, crits, changes, errors, verification, manifest, write)
    figures(runs, ref, agg, selection, errors, fig_dir, written)
    (out / "captions_phase3_extended.md").write_text(captions(out) + "\n")
    expected = {k for k in CAPTIONS}
    made = {Path(w).stem.replace("_data", "") for w in written}
    if expected != made:
        raise SystemExit(f"assets differ from the caption list: {expected ^ made}")
    (out / "README_phase3_extended.md").write_text(
        "# Phase 3 extension assets (tables 19–32, figures 16–28)\n\nSee `captions_phase3_extended.md`. Rebuild with\n\n"
        "```bash\n.venv/bin/python -I scripts/build_phase3_ext_assets.py --replace-own\n```\n\n"
        "Earlier assets (tables 1–18, figures 1–15) are unchanged.\n\n" + "\n".join(f"- `{w}`" for w in written) + "\n")
    print(f"wrote {len(written)} files into {out}; error images {len(errors)}; selection "
          f"{ {st: {m: s['selected'] for m, s in v.items()} for st, v in selection.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
