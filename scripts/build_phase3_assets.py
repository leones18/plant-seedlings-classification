"""Publication assets (tables 9-18, figures 9-16) for Phase 3, computed from the ORIGINAL Kaggle outputs.

    .venv/bin/python -I scripts/build_phase3_assets.py [--backup results/kaggle_backup] [--out paper_assets]

Run after scripts/verify_phase3_results.py (whose loaders and metric functions are reused here, and whose result must be
PASS). Reads only the backed-up artifacts; writes new files only (tables/table9..18_p3_*, figures/fig9..16_p3_*).
Existing Phase-1/2 assets are not touched.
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
spec = importlib.util.spec_from_file_location("verify_p3", REPO / "scripts" / "verify_phase3_results.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

ARMS = ["B0", "B1", "B2", "C0", "B3", "B4"]
NEW = ["B1", "B2", "B3", "B4"]
SHORT = {"efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
MODEL_OF = {a: m for m, s in V.ARCH.items() for a in [s["baseline"], *s["arms"]]}
BASE_OF = {a: V.ARCH[MODEL_OF[a]]["baseline"] for a in ARMS}
SLABEL = {"none": "no balancing", "weighted_loss": "weighted loss", "weighted_sampler": "weighted sampler"}
ARMLABEL = {a: f"{a} ({SLABEL[V.STRATEGY[a]]})" for a in ARMS}
# reference categorical palette (dataviz skill, slots 1-3); identity = strategy, always with a marker and a text label
COLOR = {"none": "#2a78d6", "weighted_loss": "#eb6834", "weighted_sampler": "#1baf7a"}
MARKER = {"none": "o", "weighted_loss": "s", "weighted_sampler": "D"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
METRIC_LABEL = {"val_macro_f1": "Macro-F1", "val_accuracy": "Accuracy", "val_balanced_accuracy": "Balanced accuracy",
                "strict_macro_f1": "Strict macro-F1", "strict_accuracy": "Strict accuracy",
                "strict_balanced_accuracy": "Strict balanced accuracy", "minority_recall": "Minority-class recall",
                "black_grass_recall": "Black-grass recall", "black_grass_precision": "Black-grass precision",
                "black_grass_f1": "Black-grass F1", "bg_as_lsb": "Black-grass → Loose Silky-bent (images)",
                "lsb_as_bg": "Loose Silky-bent → Black-grass (images)", "best_epoch": "Best epoch",
                "epochs_run": "Epochs run", "train_seconds": "Training time (s)"}
PERCENT = [m for m in V.METRICS if m not in ("bg_as_lsb", "lsb_as_bg", "best_epoch", "epochs_run", "train_seconds")]


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "legend.frameon": False,
    })
    return plt


def save(fig, out: Path, name: str, data: pd.DataFrame, written: list):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None)
        written.append(f"figures/{name}.{ext}")
    data.to_csv(out / f"{name}_data.csv", index=False)
    written.append(f"figures/{name}_data.csv")
    import matplotlib.pyplot as plt

    plt.close(fig)


def strategy_handles(extra=()):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], ls="", marker=MARKER[s], ms=6, color=COLOR[s], mec="white", label=SLABEL[s].replace("no balancing", "baseline (no balancing)"))
         for s in COLOR]
    return h + list(extra)


def figures(runs, summary, deltas, ref, t_class, out: Path, written: list):
    plt = setup_mpl()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D

    names = ref["names"]

    # F9 class imbalance, weights and what the sampler draws
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.3), sharey=True, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    d = t_class.sort_values("train_images")
    y = np.arange(len(d))
    axes[0].barh(y, d.train_images, color=["#2a78d6" if m else "#b9b8b3" for m in d.minority_class], height=0.66)
    axes[0].axvline(3800 / 12, color=INK, lw=1, ls=(0, (3, 2)))
    for k, v in enumerate(d.train_images):
        axes[0].text(v + 6, k, str(v), va="center", fontsize=6.5, color=INK2)
    axes[0].set_yticks(y, d["class"])
    axes[0].set(xlabel="Training images", xlim=(0, 610))
    axes[0].set_title("Class counts (3,800)", loc="left")
    axes[1].barh(y, d.class_weight, color="#eb6834", height=0.66)
    axes[1].axvline(1, color=INK, lw=1, ls=(0, (3, 2)))
    for k, v in enumerate(d.class_weight):
        axes[1].text(v + 0.03, k, f"{v:.2f}", va="center", fontsize=6.5, color=INK2)
    axes[1].set(xlabel="Loss weight N / (C·n)", xlim=(0, 2.3))
    axes[1].set_title("B1 / B3 weights", loc="left")
    axes[2].barh(y, d.expected_unique_fraction * 100, color="#1baf7a", height=0.66)
    for k, v in enumerate(d.expected_unique_fraction * 100):
        axes[2].text(v + 1.5, k, f"{v:.0f}", va="center", fontsize=6.5, color=INK2)
    axes[2].set(xlabel="Distinct images seen\nper epoch, expected (%)", xlim=(0, 100))
    axes[2].set_title("B2 / B4 sampling", loc="left")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.03, "Dashed: mean class size N / C = 316.7 (left) and weight 1 (middle). Blue: the seven classes below the mean ('minority classes').",
             fontsize=6.6, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig9_p3_class_balance", d, written)

    # F10 main results: all arms, seeds, mean +- SD
    metrics = ["val_macro_f1", "val_accuracy", "minority_recall"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.7), sharey=True)
    order = ARMS[::-1]
    rows = []
    for ax, m in zip(axes, metrics):
        for y_, arm in enumerate(order):
            s = V.STRATEGY[arm]
            v = np.array([runs[(arm, k)]["values"][m] for k in V.SEEDS]) * 100
            ax.errorbar(v.mean(), y_, xerr=v.std(ddof=1), fmt=MARKER[s], color=COLOR[s], ms=6.5, mec="white", mew=1, capsize=3, zorder=3)
            ax.scatter(v, np.full_like(v, y_) + 0.24, s=13, facecolors="none", edgecolors=COLOR[s], linewidths=0.9)
            ax.text(v.mean(), y_ - 0.22, f"{v.mean():.2f} ± {v.std(ddof=1):.2f}", ha="center", va="top", fontsize=6.3, color=INK2,
                    zorder=4, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
            rows += [{"arm": arm, "model": MODEL_OF[arm], "metric": m, "seed": k, "value": runs[(arm, k)]["values"][m]} for k in V.SEEDS]
        for model, spec_ in V.ARCH.items():
            base = summary[spec_["baseline"]][m][0] * 100
            ys = [order.index(a) for a in [spec_["baseline"], *spec_["arms"]]]
            ax.plot([base, base], [min(ys) - 0.45, max(ys) + 0.45], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axhline(2.5, color=GRID, lw=1.2)
        ax.set_title(f"{METRIC_LABEL[m]} (%)", loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.65, 5.5)
    axes[0].set_yticks(range(6), [f"{a}  {SHORT[MODEL_OF[a]].replace('EfficientNet-B0', 'EffNet-B0')}" for a in order])
    for ax, lim in zip(axes, ((97.0, 99.1), (97.4, 99.0), (95.2, 98.9))):
        ax.set_xlim(*lim)
    fig.legend(handles=strategy_handles([Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="baseline mean")]),
               loc="upper center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.55, 1.07))
    fig.tight_layout()
    save(fig, out, "fig10_p3_main_results", pd.DataFrame(rows), written)

    # F11 paired per-seed differences to the baseline of the same architecture
    metrics = ["val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(7.0, 6.6), sharex=True)
    rows = []
    for ax, m in zip(axes, metrics):
        for x, arm in enumerate(NEW):
            s = V.STRATEGY[arm]
            v = np.array(deltas[arm][m]) * 100
            ax.scatter(x + np.array([-0.14, 0.0, 0.14]), v, s=24, facecolors="white", edgecolors=COLOR[s], linewidths=1.3, zorder=3)
            for k, val in enumerate(v):
                ax.annotate(str(k), (x + (k - 1) * 0.14, val), xytext=(4.5, 2.5), textcoords="offset points", fontsize=5.6, color=INK2, zorder=4)
                rows.append({"arm": arm, "baseline": BASE_OF[arm], "metric": m, "seed": k, "delta": deltas[arm][m][k]})
            ax.plot([x - 0.27, x + 0.27], [v.mean()] * 2, color=COLOR[s], lw=3, solid_capstyle="butt", zorder=2)
            ax.text(x + 0.31, v.mean(), f"{v.mean():+.2f}", fontsize=6.8, va="center", color=INK)
        ax.axhline(0, color=INK, lw=0.8)
        if m == "val_macro_f1":
            ax.axhline(0.25, color=INK2, lw=0.9, ls=(0, (3, 2)))
            ax.text(1.43, 0.265, "required mean +0.25", fontsize=6.4, color=INK2, va="bottom", ha="right")
        ax.set_ylabel("points", fontsize=7)
        ax.set_title(f"Δ {METRIC_LABEL[m]}", loc="left")
        ax.grid(axis="x", visible=False)
        ax.axvline(1.5, color=GRID, lw=1.2)
        lim = max(abs(np.array([deltas[a][m] for a in NEW]).ravel() * 100)) * 1.18
        ax.set_ylim(-max(lim, 0.45), max(lim, 0.45))
    axes[-1].set_xticks(range(4), [f"{a} − {BASE_OF[a]}\n{SLABEL[V.STRATEGY[a]]}\n{SHORT[MODEL_OF[a]]}" for a in NEW], fontsize=7)
    axes[-1].set_xlim(-0.45, 3.65)
    fig.text(0.01, -0.01, "Hollow markers: paired difference per seed (number = seed); thick bar and value: mean of the three differences.",
             fontsize=6.6, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig11_p3_paired_deltas", pd.DataFrame(rows), written)

    # F12 per-class change of recall and F1 against the baseline (mean over seeds)
    cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f0efec", "#2a78d6"])
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
    for ax, q, title in zip(axes, ("recall", "f1"), ("Δ recall (points)", "Δ F1 (points)")):
        mat = np.zeros((len(names), len(NEW)))
        for j, arm in enumerate(NEW):
            a = np.mean([runs[(arm, k)]["full"][q] for k in V.SEEDS], axis=0)
            b = np.mean([runs[(BASE_OF[arm], k)]["full"][q] for k in V.SEEDS], axis=0)
            mat[:, j] = (a - b) * 100
            rows += [{"arm": arm, "baseline": BASE_OF[arm], "class": c, "metric": q, "baseline_mean": b[i], "arm_mean": a[i],
                      "delta": a[i] - b[i]} for i, c in enumerate(names)]
        im = ax.imshow(mat, cmap=cmap, norm=TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4), aspect="auto")
        for i in range(len(names)):
            for j in range(len(NEW)):
                txt = "0" if abs(mat[i, j]) < 5e-13 else ("0.0" if abs(mat[i, j]) < 0.05 else f"{mat[i, j]:+.1f}")
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.6, color="white" if abs(mat[i, j]) > 2.6 else INK)
        ax.set_xticks(range(len(NEW)), [f"{a}−{BASE_OF[a]}" for a in NEW])
        ax.set_yticks(range(len(names)), names)
        ax.axvline(1.5, color="white", lw=3)
        ax.set_title(title, loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.75, label="points (red: worse, blue: better; clipped at ±4)")
    save(fig, out, "fig12_p3_per_class_delta", pd.DataFrame(rows), written)

    # F13 Black-grass and its confusion with Loose Silky-bent
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4))
    panels = [("black_grass_recall", "Recall (%)", 100), ("black_grass_precision", "Precision (%)", 100), ("black_grass_f1", "F1 (%)", 100),
              ("bg_as_lsb", "BG → LSB (images/run)", 1), ("lsb_as_bg", "LSB → BG (images/run)", 1)]
    rows = []
    for ax, (m, title, scale) in zip(axes.ravel(), panels):
        for x, arm in enumerate(ARMS):
            s = V.STRATEGY[arm]
            v = np.array([runs[(arm, k)]["values"][m] for k in V.SEEDS]) * scale
            xx = x + (0.5 if x >= 3 else 0)
            ax.errorbar(xx, v.mean(), yerr=v.std(ddof=1), fmt=MARKER[s], color=COLOR[s], ms=6, mec="white", mew=1, capsize=2.5, zorder=3)
            ax.scatter(np.full_like(v, xx) + 0.28, v, s=10, facecolors="none", edgecolors=COLOR[s], linewidths=0.9)
            rows += [{"arm": arm, "metric": m, "seed": k, "value": runs[(arm, k)]["values"][m]} for k in V.SEEDS]
        ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], ARMS)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if scale == 1:
            ax.set_ylim(0, 9.5)
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles=strategy_handles(), loc="upper left", fontsize=7)
    axes[1, 2].text(0.02, 0.02, "53 Black-grass validation images\n(1 image = 1.9 points of recall)\nB0–B2: EfficientNet-B0\nC0, B3, B4: ConvNeXt-Tiny",
                    fontsize=6.8, color=INK2, transform=axes[1, 2].transAxes)
    fig.tight_layout()
    save(fig, out, "fig13_p3_black_grass", pd.DataFrame(rows), written)

    # F14 confusion matrices summed over seeds (left: EfficientNet-B0, right: ConvNeXt-Tiny; rows: strategy)
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 9.0), layout="constrained")
    rows = []
    for ax, arm in zip(axes.ravel(), ["B0", "C0", "B1", "B3", "B2", "B4"]):
        cm = sum(runs[(arm, k)]["full"]["cm"] for k in V.SEEDS)
        norm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(names)):
            for j in range(len(names)):
                if cm[i, j]:
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=5.6, color="white" if norm[i, j] > 60 else INK)
                rows.append({"arm": arm, "true": names[i], "pred": names[j], "count_3_seeds": int(cm[i, j]), "row_percent": norm[i, j]})
        left = arm in ("B0", "B1", "B2")
        ax.set_xticks(range(12), [str(i + 1) for i in range(12)], fontsize=6)
        ax.set_yticks(range(12), [f"{n} {i + 1}" if left else str(i + 1) for i, n in enumerate(names)], fontsize=6)
        ax.set_title(f"{arm}: {SHORT[MODEL_OF[arm]]}, {SLABEL[V.STRATEGY[arm]]}", loc="left", fontsize=7.4)
        ax.tick_params(length=1.5)
        ax.grid(False)
    fig.supxlabel("Predicted class (numbers as in the row labels)", fontsize=7.5)
    fig.supylabel("True class", fontsize=7.5)
    save(fig, out, "fig14_p3_confusion_matrices", pd.DataFrame(rows), written)

    # F15 learning curves
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True)
    rows = []
    for r_, (model, spec_) in enumerate(V.ARCH.items()):
        for arm in [spec_["baseline"], *spec_["arms"]]:
            s = V.STRATEGY[arm]
            for k in V.SEEDS:
                h = runs[(arm, k)]["history"]
                axes[r_, 0].plot(h.epoch, h.val_macro_f1 * 100, color=COLOR[s], lw=0.9, alpha=0.85)
                axes[r_, 1].plot(h.epoch, h.val_loss, color=COLOR[s], lw=0.9, alpha=0.85)
                axes[r_, 2].plot(h.epoch, h.train_loss, color=COLOR[s], lw=0.9, alpha=0.85)
                last = h.iloc[-1]
                axes[r_, 0].scatter([h.epoch[h.val_macro_f1.idxmax()]], [h.val_macro_f1.max() * 100], s=14, marker=MARKER[s],
                                    color=COLOR[s], edgecolors="white", linewidths=0.5, zorder=4)
                rows.append(h.assign(arm=arm, model=model, seed=k))
        axes[r_, 0].set(ylim=(84, 100), ylabel=f"{SHORT[model]}\n")
        axes[r_, 1].set(ylim=(0, 0.5))
        axes[r_, 2].set_yscale("log")
    for ax, t in zip(axes[0], ("Validation macro-F1 (%)", "Validation loss (unweighted CE)", "Training loss (log scale)")):
        ax.set_title(t, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(handles=strategy_handles(), loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.01, -0.045, "Three seeds per arm; markers: best epoch (checkpoint). Training loss of weighted-loss runs is the weighted batch mean and is not "
             "directly comparable;\nvalidation loss is unweighted cross-entropy for every arm.", fontsize=6.6, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig15_p3_learning_curves", pd.concat(rows, ignore_index=True), written)


def image_level(runs, ref):
    """Which validation images change between baseline and arm, and which are wrong in many runs."""
    changes = []
    for arm in NEW:
        for k in V.SEEDS:
            a, b = runs[(arm, k)]["pred"], runs[(BASE_OF[arm], k)]["pred"]
            ca, cb = a["true"].to_numpy() == a["pred"].to_numpy(), b["true"].to_numpy() == b["pred"].to_numpy()
            fixed, broken = ca & ~cb, cb & ~ca
            bg = a["true"].to_numpy() == V.BG
            pair = a["true"].isin([V.BG, V.LSB]).to_numpy()
            changes.append({"arm": arm, "baseline": BASE_OF[arm], "seed": k, "correct_baseline": int(cb.sum()), "correct_arm": int(ca.sum()),
                            "fixed": int(fixed.sum()), "broken": int(broken.sum()), "net": int(ca.sum() - cb.sum()),
                            "prediction_changed": int((a["pred"].to_numpy() != b["pred"].to_numpy()).sum()),
                            "fixed_black_grass": int((fixed & bg).sum()), "broken_black_grass": int((broken & bg).sum()),
                            "fixed_bg_or_lsb": int((fixed & pair).sum()), "broken_bg_or_lsb": int((broken & pair).sum())})
    base = runs[("B0", 0)]["pred"][["filepath", "true"]].reset_index(drop=True)
    per = base.copy()
    for arm in ARMS:
        wrong = []
        for k in V.SEEDS:
            p = runs[(arm, k)]["pred"].set_index("filepath").loc[base.filepath]
            wrong.append((p["pred"].to_numpy() != base["true"].to_numpy()).astype(int))
        per[f"wrong_{arm}"] = np.sum(wrong, axis=0)
    per["wrong_of_18_runs"] = per[[f"wrong_{a}" for a in ARMS]].sum(axis=1)
    per["strict_subset"] = per.filepath.isin(ref["strict"])
    preds = pd.concat([runs[(a, k)]["pred"].set_index("filepath").loc[base.filepath, "pred"].reset_index(drop=True) for a in ARMS for k in V.SEEDS], axis=1)
    modal = []
    for i, t in enumerate(base["true"]):
        w = preds.iloc[i][preds.iloc[i] != t]
        modal.append(w.mode().iloc[0] if len(w) else "")
    per["most_frequent_wrong_prediction"] = modal
    errors = per[per.wrong_of_18_runs > 0].sort_values(["wrong_of_18_runs", "filepath"], ascending=[False, True])
    return pd.DataFrame(changes), errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup", default=str(REPO / "results/kaggle_backup"))
    ap.add_argument("--out", default=str(REPO / "paper_assets"))
    args = ap.parse_args()
    backup, out = Path(args.backup), Path(args.out)
    tab, fig_dir = out / "tables", out / "figures"
    cross = json.loads((out / "crosscheck_phase3.json").read_text())
    if cross["passed"] != cross["total"]:
        raise SystemExit("verification is not PASS - resolve the findings before building assets")
    ck = V.Checks()
    ref = V.load_reference(backup, ck)
    runs = {(arm, s): V.load_run(V.run_dir(backup, arm, model, s), arm, model, s, ref, ck)
            for model, sp in V.ARCH.items() for arm in [sp["baseline"], *sp["arms"]] for s in V.SEEDS}
    crit = yaml.safe_load((REPO / "configs/phase3/selection_criteria.yaml").read_text())
    table, summary, deltas = V.aggregate(runs)
    selection = V.select(deltas, summary, crit)
    assert all(r["status"] == "PASS" for r in ck.rows)
    names, written = ref["names"], []

    def write(df: pd.DataFrame, name: str):
        df.to_csv(tab / f"{name}.csv", index=False)
        written.append(f"tables/{name}.csv")

    # T9 class balance
    n = ref["counts"][names].to_numpy()
    val_n = ref["val"].label.value_counts()
    t9 = pd.DataFrame({"class": names, "train_images": n, "val_images": [int(val_n[c]) for c in names],
                       "train_share": n / n.sum(), "minority_class": [c in ref["minority"] for c in names],
                       "class_weight": 3800 / (12 * n), "sample_probability": 1 / (12 * n),
                       "expected_draws_per_epoch": 3800 / 12, "expected_unique_fraction": 1 - (1 - 1 / (12 * n)) ** 3800})
    for arm in NEW:
        ep = pd.concat([pd.read_csv(runs[(arm, k)]["dir"] / "train_class_counts.csv") for k in V.SEEDS])
        t9[f"mean_draws_per_epoch_{arm}"] = [ep[c].mean() for c in names]
    for model, sp in V.ARCH.items():
        for q in ("recall", "precision", "f1"):
            t9[f"{sp['baseline']}_{q}_mean"] = np.mean([runs[(sp["baseline"], k)]["full"][q] for k in V.SEEDS], axis=0)
    write(t9, "table9_p3_class_balance")

    # T10 all runs
    write(table, "table10_p3_all_runs")
    # T11 summary
    write(pd.DataFrame([{"arm": a, "model": MODEL_OF[a], "strategy": V.STRATEGY[a], "metric": m, "label": METRIC_LABEL[m],
                         "mean": summary[a][m][0], "sd": summary[a][m][1]} for a in ARMS for m in V.METRICS]), "table11_p3_summary_by_arm")
    # T12 paired differences
    write(pd.DataFrame([{"arm": a, "baseline": BASE_OF[a], "metric": m, "label": METRIC_LABEL[m],
                         **{f"seed{k}": deltas[a][m][k] for k in V.SEEDS}, "mean": math.fsum(deltas[a][m]) / 3,
                         "seeds_up": sum(x > 1e-12 for x in deltas[a][m]), "seeds_down": sum(x < -1e-12 for x in deltas[a][m])}
                        for a in NEW for m in V.METRICS]), "table12_p3_paired_deltas")
    # T13 selection
    rows = []
    for a in NEW:
        v = selection[MODEL_OF[a]]["verdicts"][a]
        d = deltas[a]
        for crit_name, observed, threshold in (
                ("mean_gain", math.fsum(d["val_macro_f1"]) / 3, f">= {crit['min_mean_gain']}"),
                ("positive_seeds", sum(x > 1e-12 for x in d["val_macro_f1"]), f">= {crit['min_positive_seeds']}"),
                ("accuracy_guard", math.fsum(d["val_accuracy"]) / 3, f">= -{crit['max_accuracy_drop']}"),
                ("strict_guard", math.fsum(d["strict_macro_f1"]) / 3, f">= {crit['min_strict_gain']}")):
            rows.append({"arm": a, "baseline": BASE_OF[a], "criterion": crit_name, "observed": observed, "threshold": threshold,
                         "passed": v["tests"][crit_name], "arm_qualifies": v["qualifies"],
                         "selected_for_architecture": selection[MODEL_OF[a]]["selected"] or "none (keep baseline)"})
    write(pd.DataFrame(rows), "table13_p3_selection")
    # T14 per class
    rows = []
    for a in ARMS:
        for q in ("precision", "recall", "f1"):
            m = np.array([runs[(a, k)]["full"][q] for k in V.SEEDS])
            rows += [{"arm": a, "model": MODEL_OF[a], "class": c, "metric": q, "mean": m[:, i].mean(), "sd": m[:, i].std(ddof=1),
                      "seed0": m[0, i], "seed1": m[1, i], "seed2": m[2, i], "support": int(val_n[c])} for i, c in enumerate(names)]
    write(pd.DataFrame(rows), "table14_p3_per_class")
    # T15 confusions
    rows = []
    for a in ARMS:
        cm = sum(runs[(a, k)]["full"]["cm"] for k in V.SEEDS)
        off = sorted(((int(cm[i, j]), names[i], names[j]) for i in range(12) for j in range(12) if i != j and cm[i, j]),
                     key=lambda x: (-x[0], x[1], x[2]))
        total = sum(x[0] for x in off)
        pair = int(cm[names.index(V.BG), names.index(V.LSB)] + cm[names.index(V.LSB), names.index(V.BG)])
        for rank, (c, t, p) in enumerate(off, 1):
            rows.append({"arm": a, "rank": rank, "true_class": t, "predicted_class": p, "count_3_seeds": c,
                         "total_errors_3_seeds": total, "bg_lsb_pair_errors": pair})
    write(pd.DataFrame(rows), "table15_p3_confusions")
    changes, errors = image_level(runs, ref)
    write(changes, "table16_p3_image_changes")
    write(errors, "table17_p3_error_images")
    # T18 verification and backup
    man = json.loads((backup / "MANIFEST_PHASE3.json").read_text())
    rows = [{"item": f"cross-check: {g['group']}", "passed": g["passed"], "total": g["total"]} for g in cross["groups"]]
    loads = [x for x in man["checkpoint_loads"]]
    rows += [{"item": "backup files readable", "passed": sum(f["check"].startswith(("ok", "not opened")) for f in man["files"]), "total": len(man["files"])},
             {"item": "new full-run checkpoints loaded into their architecture",
              "passed": sum(x["kind"] == "new run" and not x["problems"] for x in loads), "total": sum(x["kind"] == "new run" for x in loads)},
             {"item": "all best.pt checkpoints loaded into their architecture", "passed": sum(not x["problems"] for x in loads), "total": len(loads)},
             {"item": "Phase-1/2 backup files unchanged", "passed": man["phase12_manifest_reverified"]["unchanged"],
              "total": man["phase12_manifest_reverified"]["files"]}]
    write(pd.DataFrame(rows), "table18_p3_verification")

    figures(runs, summary, deltas, ref, t9, fig_dir, written)
    print(f"wrote {len(written)} files; error images {len(errors)}; selection "
          f"{ {m: s['selected'] for m, s in selection.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
