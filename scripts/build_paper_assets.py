"""Publication assets (tables, figures, captions) for Phase 1-2, computed from the ORIGINAL Kaggle outputs.

    .venv/bin/python -I scripts/build_paper_assets.py [--backup results/kaggle_backup] [--out paper_assets]

Reads only the backed-up Kaggle artifacts (results/kaggle_backup, see MANIFEST.csv). Every number is recomputed
independently from the per-run files (val_predictions.csv, history.csv, metrics.json) and cross-checked against the
aggregates the Kaggle notebooks wrote (comparison_all_four/*.csv, strict_metrics.json, confusion_matrix.csv,
per_class_report.csv). Any mismatch is written to crosscheck_report.md and makes the script exit with code 1.
Nothing is trained, nothing in the backup is modified.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EXPECTED_FP = "d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1"
P1 = "phase1_final_notebookaaee266647_v2/kaggle_output"
P2A = "phase2a_e1_e2_notebooke07d2b60b8_v1/kaggle_output"
P2B = "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output"
MODELS = {  # key -> (label, experiment, run root inside the backup, Kaggle notebook)
    "simple_cnn": ("Simple CNN (E1)", "E1", f"{P2A}/outputs/runs", "notebooke07d2b60b8 v1"),
    "resnet18": ("ResNet18 (E2)", "E2", f"{P2A}/outputs/runs", "notebooke07d2b60b8 v1"),
    "efficientnet_b0": ("EfficientNet-B0 (E3)", "E3", f"{P2B}/outputs_e3_e4/runs", "notebook428cc7fd3f v1"),
    "convnext_tiny": ("ConvNeXt-Tiny (E4)", "E4", f"{P2B}/outputs_e3_e4/runs", "notebook428cc7fd3f v1"),
}
SHORT = {"simple_cnn": "Simple CNN", "resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
# reference categorical palette (dataviz skill, slots 1-4, validated adjacent pairs; scatter uses markers + direct labels)
COLOR = {"simple_cnn": "#2a78d6", "resnet18": "#eb6834", "efficientnet_b0": "#1baf7a", "convnext_tiny": "#eda100"}
MARKER = {"simple_cnn": "o", "resnet18": "s", "efficientnet_b0": "D", "convnext_tiny": "^"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
SWEEP_SEED = 0
TOL = 1e-9


# ------------------------------------------------------------------------------------------------ loading
def manual(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> dict:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    col, row = cm.sum(0), cm.sum(1)
    prec = np.divide(tp, col, out=np.zeros(k), where=col > 0)
    rec = np.divide(tp, row, out=np.zeros(k), where=row > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return {"cm": cm, "acc": tp.sum() / cm.sum(), "macro_f1": f1.mean(), "precision": prec, "recall": rec, "f1": f1}


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, what, ok, detail=""):
        self.rows.append({"check": what, "status": "PASS" if ok else "FAIL", "detail": str(detail)})
        return ok

    def close(self, a, b, what, tol=TOL):
        return self.add(what, abs(float(a) - float(b)) <= tol, f"{float(a):.12g} vs {float(b):.12g}")


def load_runs(backup: Path, strict: set[str], val_files: set[str], ck: Checks) -> tuple[pd.DataFrame, dict]:
    rows, per_run = [], {}
    for model, (_, _, root, _) in MODELS.items():
        for d in sorted((backup / root / model).glob("lr*_seed*")):
            m = json.loads((d / "metrics.json").read_text())
            man = json.loads((d / "split_manifest.json").read_text())
            names = [c for c, _ in sorted(man["class_to_idx"].items(), key=lambda kv: kv[1])]
            idx = {c: i for i, c in enumerate(names)}
            pred = pd.read_csv(d / "val_predictions.csv")
            yt, yp = pred["true"].map(idx).to_numpy(), pred["pred"].map(idx).to_numpy()
            full = manual(yt, yp, len(names))
            sm = pred["filepath"].isin(strict).to_numpy()
            st = manual(yt[sm], yp[sm], len(names))
            tag = f"{model}/{d.name}"
            # cross-checks against the files written on Kaggle
            ck.add(f"{tag}: split fingerprint = pinned v2d", m["split_fingerprint"] == man["fingerprint_sha256"] == EXPECTED_FP)
            ck.add(f"{tag}: 3800 train / 950 val", m["n_train"] == 3800 and m["n_val"] == 950)
            ck.add(f"{tag}: predictions = pinned val set (950, no test images)", set(pred["filepath"]) == val_files and len(pred) == 950)
            ck.close(full["acc"], m["val_accuracy"], f"{tag}: accuracy recomputed = metrics.json")
            ck.close(full["macro_f1"], m["val_macro_f1"], f"{tag}: macro-F1 recomputed = metrics.json")
            cm_k = pd.read_csv(d / "confusion_matrix.csv", index_col=0)
            ck.add(f"{tag}: confusion matrix recomputed = confusion_matrix.csv",
                   list(cm_k.index) == names and np.array_equal(cm_k.to_numpy(), full["cm"]))
            rep = pd.read_csv(d / "per_class_report.csv", index_col=0).loc[names]
            ck.add(f"{tag}: per-class P/R/F1 recomputed = per_class_report.csv",
                   np.allclose(rep["precision"], full["precision"], atol=TOL) and np.allclose(rep["recall"], full["recall"], atol=TOL)
                   and np.allclose(rep["f1-score"], full["f1"], atol=TOL))
            sj = json.loads((d / "strict_metrics.json").read_text())
            ck.add(f"{tag}: strict subset n = 896", int(sm.sum()) == 896 == sj["strict"]["n"])
            ck.close(st["acc"], sj["strict"]["accuracy"], f"{tag}: strict accuracy recomputed = strict_metrics.json")
            ck.close(st["macro_f1"], sj["strict"]["macro_f1"], f"{tag}: strict macro-F1 recomputed = strict_metrics.json")
            hist = pd.read_csv(d / "history.csv")
            best = hist.loc[hist["val_macro_f1"].idxmax()]
            ck.add(f"{tag}: best epoch = argmax val macro-F1 in history.csv, no NaN",
                   int(best["epoch"]) == m["best_epoch"] and len(hist) == m["epochs_run"]
                   and np.isfinite(hist.select_dtypes("number").to_numpy()).all())
            rows.append({"model": model, "lr": m["lr"], "seed": m["seed"], "run_dir": str(d.relative_to(backup)),
                         "val_accuracy": full["acc"], "val_macro_f1": full["macro_f1"], "strict_accuracy": st["acc"],
                         "strict_macro_f1": st["macro_f1"], "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                         "early_stopped": m["early_stopped"], "train_seconds": m["train_seconds"],
                         "mean_epoch_seconds": m["mean_epoch_seconds"], "val_inference_seconds": m["val_inference_seconds"],
                         "num_parameters": m["num_parameters"], "pretrained_source": m.get("pretrained_source") or "none (random init)",
                         "device": m["device"]})
            per_run[(model, m["lr"], m["seed"])] = {"names": names, "full": full, "strict": st, "hist": hist}
    return pd.DataFrame(rows), per_run


def select_lr(runs: pd.DataFrame) -> dict[str, float]:
    out = {}
    for model in MODELS:
        s = runs[(runs.model == model) & (runs.seed == SWEEP_SEED)].sort_values(["val_macro_f1", "lr"], ascending=[False, True])
        out[model] = float(s.iloc[0]["lr"])
    return out


def chosen(runs, sel, model):
    return runs[(runs.model == model) & np.isclose(runs.lr, sel[model])].sort_values("seed")


# ------------------------------------------------------------------------------------------------ figures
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


def save(fig, out: Path, name: str, written: list):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None)
        written.append(f"figures/{name}.{ext}")
    import matplotlib.pyplot as plt

    plt.close(fig)


def dot_panel(ax, df, col, title, xlim, fmt="{:.2f}"):
    """Horizontal dot plot: mean (large marker) +- 1 SD, individual seeds as small hollow markers."""
    order = list(MODELS)[::-1]
    for y, model in enumerate(order):
        v = df[df.model == model][col].to_numpy() * 100
        mu, sd = v.mean(), v.std(ddof=1)
        ax.errorbar(mu, y, xerr=sd, fmt=MARKER[model], color=COLOR[model], ms=7, mec="white", mew=1.2, elinewidth=1.6, capsize=3, zorder=3)
        ax.scatter(v, np.full_like(v, y) + 0.22, s=14, facecolors="none", edgecolors=COLOR[model], linewidths=1, zorder=2)
        ax.text(mu, y - 0.34, fmt.format(mu) + " ± " + fmt.format(sd), ha="center", va="top", fontsize=7, color=INK2)
    ax.set_yticks(range(len(order)), [SHORT[m] for m in order])
    ax.set_ylim(-0.75, len(order) - 0.45)
    ax.set_xlim(*xlim)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)


def figures(runs, sel, per_run, conf_bg, out: Path, plt) -> tuple[list, dict]:
    written, data = [], {}
    sel_runs = pd.concat([chosen(runs, sel, m) for m in MODELS])

    # F1 main comparison
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    dot_panel(axes[0], sel_runs, "val_accuracy", "Validation accuracy (%)", (91.5, 99.5))
    dot_panel(axes[1], sel_runs, "val_macro_f1", "Validation macro-F1 (%)", (90.5, 99.5))
    fig.text(0.01, -0.04, "Large marker: mean over seeds 0-2 at the selected learning rate; bar: ±1 SD (n−1); hollow: individual seeds.",
             fontsize=6.8, color=INK2)
    save(fig, out, "fig1_main_accuracy_macro_f1", written)
    data["fig1_main_accuracy_macro_f1"] = sel_runs[["model", "lr", "seed", "val_accuracy", "val_macro_f1"]]

    # F2 LR sweep
    sw = runs[runs.seed == SWEEP_SEED].sort_values(["model", "lr"])
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for model in MODELS:
        s = sw[sw.model == model]
        ax.plot(s.lr, s.val_macro_f1 * 100, marker=MARKER[model], color=COLOR[model], ms=6, mec="white", mew=1, label=SHORT[model])
        r = s[np.isclose(s.lr, sel[model])].iloc[0]
        ax.scatter([r.lr], [r.val_macro_f1 * 100], s=140, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks([1e-4, 3e-4, 1e-3], ["1e-4", "3e-4", "1e-3"])
    ax.minorticks_off()
    ax.set(xlabel="Learning rate (AdamW, cosine schedule)", ylabel="Validation macro-F1 (%), seed 0", ylim=(78, 100))
    ax.legend(loc="lower right", ncol=1, title="ring = selected LR", title_fontsize=6.8)
    save(fig, out, "fig2_lr_sweep", written)
    data["fig2_lr_sweep"] = sw[["model", "lr", "seed", "val_macro_f1", "val_accuracy", "best_epoch", "epochs_run", "early_stopped"]]

    # F3 per-class precision / recall heatmaps
    names = per_run[next(iter(per_run))]["names"]
    pc_rows = []
    for model in MODELS:
        for _, r in chosen(runs, sel, model).iterrows():
            f = per_run[(model, r.lr, r.seed)]["full"]
            for i, c in enumerate(names):
                pc_rows.append({"model": model, "seed": r.seed, "class": c, "precision": f["precision"][i], "recall": f["recall"][i], "f1": f["f1"][i]})
    pc = pd.DataFrame(pc_rows)
    pcm = pc.groupby(["class", "model"])[["precision", "recall", "f1"]].agg(["mean", "std"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
    for ax, metric in zip(axes, ("recall", "precision")):
        mat = np.array([[pcm.loc[(c, m), (metric, "mean")] * 100 for m in MODELS] for c in names])
        im = ax.imshow(mat, cmap="Blues", vmin=60, vmax=100, aspect="auto")
        for i in range(len(names)):
            for j in range(len(MODELS)):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.8, color="white" if mat[i, j] > 88 else INK)
        ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS], rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_title(f"Per-class {metric} (%)", loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="% (colour scale clipped at 60)")
    save(fig, out, "fig3_per_class_recall_precision", written)
    data["fig3_per_class_recall_precision"] = pc

    # F4 confusion matrices (summed over the three seeds, row-normalised)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 7.0))
    cm_rows = []
    for ax, model in zip(axes.ravel(), MODELS):
        cm = sum(per_run[(model, r.lr, r.seed)]["full"]["cm"] for _, r in chosen(runs, sel, model).iterrows())
        norm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(names)):
            for j in range(len(names)):
                if cm[i, j]:
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=5.6, color="white" if norm[i, j] > 60 else INK)
                cm_rows.append({"model": model, "true": names[i], "pred": names[j], "count_3_seeds": int(cm[i, j]), "row_percent": norm[i, j]})
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(names)), names, fontsize=6)
        ax.set_title(f"{SHORT[model]} (lr {sel[model]:g}, seeds 0-2)", loc="left")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.grid(False)
    fig.tight_layout()
    save(fig, out, "fig4_confusion_matrices", written)
    data["fig4_confusion_matrices"] = pd.DataFrame(cm_rows)

    # F5 learning curves (all three seeds at the selected LR)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    lc_rows = []
    for model in MODELS:
        for k, (_, r) in enumerate(chosen(runs, sel, model).iterrows()):
            h = per_run[(model, r.lr, r.seed)]["hist"]
            lab = SHORT[model] if k == 0 else None
            axes[0].plot(h.epoch, h.val_macro_f1 * 100, color=COLOR[model], lw=1.1, alpha=0.85, label=lab)
            axes[1].plot(h.epoch, h.train_loss, color=COLOR[model], lw=1.1, alpha=0.85)
            axes[2].plot(h.epoch, h.val_loss, color=COLOR[model], lw=1.1, alpha=0.85)
            lc_rows.append(h.assign(model=model, lr=r.lr, seed=r.seed))
    axes[0].set(ylim=(50, 100), ylabel="Validation macro-F1 (%)")
    axes[1].set(ylabel="Training loss (cross-entropy)")
    axes[2].set(ylabel="Validation loss (cross-entropy)")
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    save(fig, out, "fig5_learning_curves", written)
    data["fig5_learning_curves"] = pd.concat(lc_rows, ignore_index=True)

    # F6 efficiency: parameters vs macro-F1, training time per run
    agg = sel_runs.groupby("model").agg(params=("num_parameters", "first"), f1=("val_macro_f1", "mean"), f1_sd=("val_macro_f1", "std"),
                                        t=("train_seconds", "mean"), t_sd=("train_seconds", "std"),
                                        ep=("mean_epoch_seconds", "mean"), inf=("val_inference_seconds", "mean")).reindex(list(MODELS))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for model, r in agg.iterrows():
        axes[0].errorbar(r.params / 1e6, r.f1 * 100, yerr=r.f1_sd * 100, fmt=MARKER[model], color=COLOR[model], ms=8, mec="white", mew=1.2, capsize=3)
        axes[0].annotate(SHORT[model], (r.params / 1e6, r.f1 * 100), xytext=(6, -10 if model == "convnext_tiny" else 4),
                         textcoords="offset points", fontsize=7, color=INK)
    axes[0].set_xscale("log")
    axes[0].set(xlabel="Trainable parameters (millions, log scale)", ylabel="Validation macro-F1 (%)", ylim=(90.5, 99.5), xlim=(0.8, 60))
    axes[0].set_title("Accuracy vs. model size", loc="left")
    order = list(MODELS)[::-1]
    for y, model in enumerate(order):
        r = agg.loc[model]
        v = sel_runs[sel_runs.model == model].train_seconds.to_numpy() / 60
        axes[1].errorbar(r.t / 60, y, xerr=r.t_sd / 60, fmt=MARKER[model], color=COLOR[model], ms=7, mec="white", mew=1.2, capsize=3)
        axes[1].scatter(v, np.full_like(v, y) + 0.22, s=14, facecolors="none", edgecolors=COLOR[model], linewidths=1)
        axes[1].text(r.t / 60, y - 0.32, f"{r.t / 60:.1f} min ({r.ep:.0f} s/epoch)", ha="center", va="top", fontsize=6.8, color=INK2)
    axes[1].set_yticks(range(len(order)), [SHORT[m] for m in order])
    axes[1].set(xlabel="Training time per run (min), Tesla T4, AMP", xlim=(10, 17), ylim=(-0.75, len(order) - 0.45))
    axes[1].set_title("Wall-clock training time per run", loc="left")
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "fig6_efficiency", written)
    data["fig6_efficiency"] = agg.reset_index().rename(columns={"index": "model"})

    # F7 strict vs full validation
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    sf_rows = []
    for ax, (full_c, st_c, title, xl) in zip(axes, (("val_accuracy", "strict_accuracy", "Accuracy (%)", (91.5, 99.5)),
                                                    ("val_macro_f1", "strict_macro_f1", "Macro-F1 (%)", (90.5, 99.5)))):
        for y, model in enumerate(order):
            s = sel_runs[sel_runs.model == model]
            a, b = s[full_c].mean() * 100, s[st_c].mean() * 100
            ax.plot([b, a], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            ax.scatter([a], [y], marker=MARKER[model], s=48, color=COLOR[model], edgecolors="white", linewidths=1, zorder=3)
            ax.scatter([b], [y], marker=MARKER[model], s=48, facecolors="white", edgecolors=COLOR[model], linewidths=1.3, zorder=3)
            ax.text(max(a, b) + 0.25, y, f"Δ {a - b:+.2f}", va="center", fontsize=6.8, color=INK2)
            sf_rows.append({"model": model, "metric": full_c.replace("val_", ""), "full_mean": a / 100, "strict_mean": b / 100, "gap": (a - b) / 100})
        ax.set_yticks(range(len(order)), [SHORT[m] for m in order])
        ax.set_xlim(*xl)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=INK2, mec="white", label="full validation set (950)"),
               Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=INK2, mew=1.3, label="strict subset (896)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, out, "fig7_strict_vs_full_validation", written)
    data["fig7_strict_vs_full_validation"] = pd.DataFrame(sf_rows)

    # F8 Black-grass
    bg = pc[pc["class"] == "Black-grass"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    metrics = ("recall", "precision", "f1")
    for j, metric in enumerate(metrics):
        for i, model in enumerate(MODELS):
            v = bg[bg.model == model][metric].to_numpy() * 100
            x = j * 5 + i
            axes[0].errorbar(x, v.mean(), yerr=v.std(ddof=1), fmt=MARKER[model], color=COLOR[model], ms=6, mec="white", mew=1, capsize=2.5,
                             label=SHORT[model] if j == 0 else None)
            axes[0].scatter(np.full_like(v, x) + 0.3, v, s=10, facecolors="none", edgecolors=COLOR[model], linewidths=0.9)
    axes[0].set_xticks([1.5, 6.5, 11.5], ["Recall", "Precision", "F1"])
    axes[0].set(ylabel="Black-grass, validation (%)", ylim=(55, 100))
    axes[0].grid(axis="x", visible=False)
    axes[0].legend(loc="lower right", ncol=2, fontsize=6.5)
    axes[0].set_title("Black-grass (53 validation images)", loc="left")
    bl = conf_bg
    for y, model in enumerate(order):
        r = bl[bl.model == model].iloc[0]
        axes[1].barh(y, r.bg_to_lsb_mean, color=COLOR[model], height=0.6)
        axes[1].scatter(r.bg_to_lsb_seeds, [y] * 3, s=12, facecolors="white", edgecolors=INK, linewidths=0.7, zorder=3)
        axes[1].text(max(max(r.bg_to_lsb_seeds), r.bg_to_lsb_mean) + 0.7, y, f"mean {r.bg_to_lsb_mean:.1f}", va="center", fontsize=6.8, color=INK2)
    axes[1].set_yticks(range(len(order)), [SHORT[m] for m in order])
    axes[1].set(xlabel="Black-grass images predicted as\nLoose Silky-bent (per run)", xlim=(0, 29))
    axes[1].grid(axis="y", visible=False)
    axes[1].set_title("Dominant error", loc="left")
    fig.tight_layout()
    save(fig, out, "fig8_black_grass", written)
    data["fig8_black_grass"] = pd.concat([bg, ], ignore_index=True)
    data["fig8_black_grass_confusion"] = bl.drop(columns=["bg_to_lsb_seeds"]).assign(
        bg_to_lsb_seeds=[";".join(map(str, s)) for s in bl.bg_to_lsb_seeds])
    return written, data


# ------------------------------------------------------------------------------------------------ main
def fmt_pm(mu, sd, scale=100, nd=2):
    return f"{mu * scale:.{nd}f} ± {sd * scale:.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup", default=str(REPO / "results" / "kaggle_backup"))
    ap.add_argument("--out", default=str(REPO / "paper_assets"))
    args = ap.parse_args()
    backup, out = Path(args.backup), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    ck = Checks()

    # ---- dataset (Phase 1 outputs)
    strict_df = pd.read_csv(backup / P1 / "plant-seedlings-ml-project/configs/val_strict_subset.csv")
    strict = set(strict_df[strict_df["strict"].astype(str).str.lower() == "true"]["filepath"])
    train = pd.read_csv(backup / P1 / "splits/v2_grouped/train.csv")
    val = pd.read_csv(backup / P1 / "splits/v2_grouped/val.csv")
    man = json.loads((backup / P1 / "splits/v2_grouped/split_manifest.json").read_text())
    ck.add("Phase 1: split manifest fingerprint = pinned v2d", man["fingerprint_sha256"] == EXPECTED_FP, man["fingerprint_sha256"][:16])
    ck.add("Phase 1: 3800 train / 950 val / 896 strict, disjoint", len(train) == 3800 and len(val) == 950 and len(strict) == 896
           and not set(train.filepath) & set(val.filepath) and strict <= set(val.filepath))
    p1v = json.loads((backup / P1 / "outputs/phase1_verification.json").read_text())
    ck.add("Phase 1: Kaggle verification overall PASS", str(p1v.get("overall", "")).upper() == "PASS", p1v.get("overall"))
    dist = pd.DataFrame({"train": train.label.value_counts(), "validation": val.label.value_counts(),
                         "strict_validation": val[val.filepath.isin(strict)].label.value_counts()}).sort_index()
    dist["total"] = dist.train + dist.validation
    dist["val_share_percent"] = (dist.validation / dist.total * 100).round(1)
    dist.loc["All classes"] = [dist.train.sum(), dist.validation.sum(), dist.strict_validation.sum(), dist.total.sum(),
                               round(dist.validation.sum() / dist.total.sum() * 100, 1)]
    dist.index.name = "class"
    dist.to_csv(out / "tables/table1_dataset_split.csv")

    # ---- runs
    runs, per_run = load_runs(backup, strict, set(val.filepath), ck)
    ck.add("20 runs found (5 per model)", len(runs) == 20 and runs.groupby("model").size().eq(5).all(), len(runs))
    sel = select_lr(runs)
    sel_k = {**json.loads((backup / P2A / "outputs/selected_lr.json").read_text()),
             **json.loads((backup / P2B / "outputs_e3_e4/selected_lr.json").read_text())}
    ck.add("LR selection recomputed = selected_lr.json (Kaggle)", all(math.isclose(sel[m], sel_k[m]) for m in MODELS), sel)

    # ---- aggregates vs. the Kaggle four-model summary
    ref = pd.read_csv(backup / P2B / "outputs_e3_e4/comparison_all_four/summary_by_model.csv").set_index("model")
    ref2a = pd.read_csv(backup / P2A / "outputs/comparison/summary_by_model.csv").set_index("model")
    main_rows, cols = [], ["val_accuracy", "val_macro_f1", "strict_accuracy", "strict_macro_f1", "best_epoch", "train_seconds"]
    for model in MODELS:
        s = chosen(runs, sel, model)
        ck.add(f"{model}: three seeds 0, 1, 2 at the selected LR", list(s.seed) == [0, 1, 2])
        for c in cols:
            ck.close(s[c].mean(), ref.loc[model, f"{c}_mean"], f"{model}: mean {c} = comparison_all_four/summary_by_model.csv", tol=1e-9)
            ck.close(s[c].std(ddof=1), ref.loc[model, f"{c}_std"], f"{model}: SD {c} = comparison_all_four/summary_by_model.csv", tol=1e-9)
            if model in ref2a.index:
                ck.close(s[c].mean(), ref2a.loc[model, f"{c}_mean"], f"{model}: mean {c} = Phase-2a comparison/summary_by_model.csv", tol=1e-9)
        gap_f1 = s.val_macro_f1 - s.strict_macro_f1
        gap_acc = s.val_accuracy - s.strict_accuracy
        main_rows.append({
            "Experiment": MODELS[model][1], "Model": SHORT[model], "Pretraining": "none" if model == "simple_cnn" else "ImageNet-1k",
            "Parameters (M)": f"{s.num_parameters.iloc[0] / 1e6:.2f}", "Selected LR": f"{sel[model]:g}",
            "Val. accuracy (%)": fmt_pm(s.val_accuracy.mean(), s.val_accuracy.std(ddof=1)),
            "Val. macro-F1 (%)": fmt_pm(s.val_macro_f1.mean(), s.val_macro_f1.std(ddof=1)),
            "Strict accuracy (%)": fmt_pm(s.strict_accuracy.mean(), s.strict_accuracy.std(ddof=1)),
            "Strict macro-F1 (%)": fmt_pm(s.strict_macro_f1.mean(), s.strict_macro_f1.std(ddof=1)),
            "Gap acc. (pp)": f"{gap_acc.mean() * 100:.2f}", "Gap macro-F1 (pp)": f"{gap_f1.mean() * 100:.2f}",
            "Best epoch (mean)": f"{s.best_epoch.mean():.1f}", "Train time / run (s)": f"{s.train_seconds.mean():.0f}",
        })
    main_t = pd.DataFrame(main_rows)
    main_t.to_csv(out / "tables/table2_main_results.csv", index=False)

    # numeric version of the main table (for re-plotting)
    num = []
    for model in MODELS:
        s = chosen(runs, sel, model)
        row = {"model": model, "experiment": MODELS[model][1], "selected_lr": sel[model], "n_seeds": len(s), "num_parameters": int(s.num_parameters.iloc[0])}
        for c in cols + ["mean_epoch_seconds", "val_inference_seconds", "epochs_run"]:
            row[f"{c}_mean"], row[f"{c}_std"] = s[c].mean(), s[c].std(ddof=1)
        row["gap_accuracy_mean"] = (s.val_accuracy - s.strict_accuracy).mean()
        row["gap_macro_f1_mean"] = (s.val_macro_f1 - s.strict_macro_f1).mean()
        num.append(row)
    pd.DataFrame(num).to_csv(out / "tables/table2_main_results_numeric.csv", index=False)

    # ---- LR sweep, all runs
    sw = runs[runs.seed == SWEEP_SEED].sort_values(["model", "lr"]).copy()
    sw["selected"] = [math.isclose(r.lr, sel[r.model]) for r in sw.itertuples()]
    sw[["model", "lr", "val_macro_f1", "val_accuracy", "best_epoch", "epochs_run", "early_stopped", "train_seconds", "selected"]] \
        .to_csv(out / "tables/table3_lr_sweep.csv", index=False)
    ref_sw = pd.read_csv(backup / P2B / "outputs_e3_e4/comparison_all_four/lr_sweep.csv")
    mrg = sw.merge(ref_sw, on=["model", "lr"], suffixes=("", "_k"))
    ck.add("LR sweep recomputed = comparison_all_four/lr_sweep.csv", len(mrg) == 12 and np.allclose(mrg.val_macro_f1, mrg.val_macro_f1_k, atol=TOL)
           and np.allclose(mrg.val_accuracy, mrg.val_accuracy_k, atol=TOL))
    runs.drop(columns=["run_dir"]).sort_values(["model", "lr", "seed"]).assign(run_dir=runs.sort_values(["model", "lr", "seed"]).run_dir.values) \
        .to_csv(out / "tables/table7_all_runs.csv", index=False)
    ref_rt = pd.read_csv(backup / P2B / "outputs_e3_e4/comparison_all_four/runs_table.csv")
    mrg = runs.merge(ref_rt, on=["model", "lr", "seed"], suffixes=("", "_k"))
    ck.add("all 20 runs recomputed = comparison_all_four/runs_table.csv (acc, F1, strict acc, strict F1)", len(mrg) == 20 and all(
        np.allclose(mrg[c], mrg[f"{c}_k"], atol=TOL) for c in ("val_accuracy", "val_macro_f1", "strict_accuracy", "strict_macro_f1")))

    # ---- per class
    names = per_run[next(iter(per_run))]["names"]
    pcr = []
    for model in MODELS:
        s = chosen(runs, sel, model)
        P = np.array([per_run[(model, r.lr, r.seed)]["full"]["precision"] for _, r in s.iterrows()])
        R = np.array([per_run[(model, r.lr, r.seed)]["full"]["recall"] for _, r in s.iterrows()])
        F = np.array([per_run[(model, r.lr, r.seed)]["full"]["f1"] for _, r in s.iterrows()])
        for i, c in enumerate(names):
            pcr.append({"class": c, "model": model, "precision_mean": P[:, i].mean(), "precision_std": P[:, i].std(ddof=1),
                        "recall_mean": R[:, i].mean(), "recall_std": R[:, i].std(ddof=1), "f1_mean": F[:, i].mean(), "f1_std": F[:, i].std(ddof=1),
                        "support": int(dist.loc[c, "validation"])})
    pcr = pd.DataFrame(pcr)
    pcr.to_csv(out / "tables/table4_per_class_precision_recall_f1.csv", index=False)
    ref_r = pd.read_csv(backup / P2B / "outputs_e3_e4/comparison_all_four/per_class_recall.csv", header=[0, 1], index_col=0)
    ref_p = pd.read_csv(backup / P2B / "outputs_e3_e4/comparison_all_four/per_class_precision.csv", index_col=0)
    ok_r = all(math.isclose(pcr[(pcr["class"] == c) & (pcr.model == m)].recall_mean.iloc[0], ref_r.loc[c, (m, "full")], abs_tol=1e-9)
               for c in names for m in MODELS)
    ok_p = all(math.isclose(pcr[(pcr["class"] == c) & (pcr.model == m)].precision_mean.iloc[0], ref_p.loc[c, m], abs_tol=1e-9)
               for c in names for m in MODELS)
    ck.add("per-class recall recomputed = comparison_all_four/per_class_recall.csv", ok_r)
    ck.add("per-class precision recomputed = comparison_all_four/per_class_precision.csv", ok_p)

    # ---- confusions
    conf_rows, bg_rows = [], []
    for model in MODELS:
        s = chosen(runs, sel, model)
        cms = [per_run[(model, r.lr, r.seed)]["full"]["cm"] for _, r in s.iterrows()]
        cm = sum(cms)
        off = [(cm[i, j], names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if i != j and cm[i, j] > 0]
        for cnt, t, p in sorted(off, reverse=True)[:5]:
            conf_rows.append({"model": model, "true_class": t, "predicted_class": p, "count_3_seeds": int(cnt),
                              "mean_per_run": cnt / len(cms), "percent_of_true_class": cnt / cm[names.index(t)].sum() * 100})
        bi, li = names.index("Black-grass"), names.index("Loose Silky-bent")
        bg_rows.append({"model": model, "bg_to_lsb_mean": float(np.mean([c[bi, li] for c in cms])),
                        "bg_to_lsb_seeds": [int(c[bi, li]) for c in cms],
                        "lsb_to_bg_mean": float(np.mean([c[li, bi] for c in cms])),
                        "bg_errors_total_mean": float(np.mean([c[bi].sum() - c[bi, bi] for c in cms])),
                        "bg_support": int(cm[bi].sum() / len(cms))})
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out / "tables/table5_top_confusions.csv", index=False)
    conf_bg = pd.DataFrame(bg_rows)
    ref_tc = pd.read_csv(backup / P2B / "outputs_e3_e4/comparison_all_four/top_confusions.csv")
    tc = ref_tc[(ref_tc.cls == "Black-grass") & (ref_tc.direction == "true->pred") & (ref_tc.other_class == "Loose Silky-bent")].set_index("model")
    ck.add("Black-grass -> Loose Silky-bent counts = comparison_all_four/top_confusions.csv",
           all(math.isclose(conf_bg.set_index("model").loc[m, "bg_to_lsb_mean"], tc.loc[m, "mean_count"], abs_tol=1e-9) for m in MODELS))

    # ---- efficiency
    probe = {p["model"]: p for p in json.loads((backup / P2B / "outputs_e3_e4/probe.json").read_text())}
    eff = []
    for model in MODELS:
        s = chosen(runs, sel, model)
        eff.append({"Model": SHORT[model], "Parameters": int(s.num_parameters.iloc[0]),
                    "Train time / run (s), mean ± SD": f"{s.train_seconds.mean():.0f} ± {s.train_seconds.std(ddof=1):.0f}",
                    "Epochs run (mean)": f"{s.epochs_run.mean():.1f}", "Time / epoch (s)": f"{s.mean_epoch_seconds.mean():.1f}",
                    "Val. inference, 950 images (s)": f"{s.val_inference_seconds.mean():.2f}",
                    "Peak GPU memory, batch 32 (GB)": f"{probe[model]['peak_memory_gb']:.2f}" if model in probe else "not measured",
                    "Val. macro-F1 (%)": f"{s.val_macro_f1.mean() * 100:.2f}"})
    pd.DataFrame(eff).to_csv(out / "tables/table6_efficiency.csv", index=False)

    # ---- verification summary
    ver = [{"Notebook": "notebookaaee266647 v2 (Phase 1)", "Report": "outputs/phase1_verification.json", "Result": p1v.get("overall"),
            "Checks": f"{sum(c.get('status') == 'PASS' for c in p1v.get('checks', []))} PASS / {len(p1v.get('checks', []))} (rest INFO)"}]
    for nb, rel in (("notebooke07d2b60b8 v1 (E1/E2)", f"{P2A}/outputs/comparison/phase2_verification.json"),
                    ("notebook3ea7077983 v1 (E3/E4 smoke, E1/E2 reload)", "phase2b_smoke_notebook3ea7077983_v1/kaggle_output/outputs_e3_e4/smoke_comparison/phase2_verification.json"),
                    ("notebook428cc7fd3f v1 (E3/E4)", f"{P2B}/outputs_e3_e4/comparison_e3_e4/phase2_verification.json"),
                    ("notebook428cc7fd3f v1 (all four models)", f"{P2B}/outputs_e3_e4/comparison_all_four/phase2_verification.json")):
        v = json.loads((backup / rel).read_text())
        n_pass = sum(c["status"] == "PASS" for c in v["checks"])
        ver.append({"Notebook": nb, "Report": rel.split("kaggle_output/")[-1], "Result": v["overall"], "Checks": f"{n_pass}/{len(v['checks'])} PASS"})
    pd.DataFrame(ver).to_csv(out / "tables/table8_verification.csv", index=False)

    # ---- figures
    plt = setup_mpl()
    written, data = figures(runs, sel, per_run, conf_bg, out / "figures", plt)
    for k, df in data.items():
        df.to_csv(out / "figures" / f"{k}_data.csv", index=False)

    # ---- cross-check report
    n_fail = sum(r["status"] == "FAIL" for r in ck.rows)
    lines = [f"# Cross-check of paper assets against the original Kaggle outputs: {'PASS' if n_fail == 0 else 'FAIL'}", "",
             f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS. Source: `{backup.relative_to(REPO) if backup.is_relative_to(REPO) else backup}` "
             "(see MANIFEST.csv for SHA-256). Every metric is recomputed from `val_predictions.csv` / `history.csv` and compared "
             f"with the files written on Kaggle (tolerance {TOL:g}).", "", "| Status | Check | Detail |", "|---|---|---|"]
    lines += [f"| {r['status']} | {r['check']} | {r['detail'].replace('|', '/')} |" for r in ck.rows]
    (out / "crosscheck_report.md").write_text("\n".join(lines) + "\n")
    (out / "tables/table2_main_results.md").write_text(md_table(main_t) + "\n")
    print(f"{len(ck.rows) - n_fail}/{len(ck.rows)} cross-checks PASS; selected LR {sel}; {len(written)} figure files")
    for r in ck.rows:
        if r["status"] == "FAIL":
            print("FAIL:", r["check"], r["detail"])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
