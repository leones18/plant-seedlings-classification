"""Phase 2: collect finished runs, choose the learning rate, aggregate over seeds and verify the outputs.

Nothing here trains or touches data: every function reads the artifacts that `fit()` wrote
(metrics.json, history.csv, val_predictions.csv, confusion_matrix.csv, config.yaml, best.pt, ...).

Run layout (written by the Phase-2 notebook):  <root>/<model>/lr<lr>_seed<seed>/
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .training.subset_eval import STRICT_METRICS, class_names_of, evaluate_run, load_subset, manual_metrics

REQUIRED_FILES = ("config.yaml", "environment.json", "split_manifest.json", "history.csv", "best.pt", "metrics.json",
                  "per_class_report.csv", "confusion_matrix.csv", "confusion_matrix.png", "val_predictions.csv",
                  "curves.png")
# config keys that may differ between runs of the same model / between models (everything else must be equal)
RUN_SPECIFIC = {("seed",), ("train", "lr"), ("output", "root"), ("data", "train_dir"), ("data", "split_dir"),
                ("device",), ("data", "num_workers")}
MODEL_SPECIFIC = {("model",), ("experiment_name",)}


# --------------------------------------------------------------------------------------- collecting
def find_runs(root: str | Path) -> list[Path]:
    return sorted(p.parent for p in Path(root).rglob("metrics.json"))


def collect_runs(root: str | Path, subset_csv: str | Path) -> pd.DataFrame:
    """One row per run: full-val and strict-subset metrics, timing, best epoch."""
    rows = []
    for run in find_runs(root):
        m = json.loads((run / "metrics.json").read_text())
        sm = evaluate_run(run, subset_csv)
        rows.append({
            "run_dir": str(run), "model": m["model"], "experiment": m["experiment_name"], "lr": m["lr"],
            "seed": m["seed"], "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
            "early_stopped": m["early_stopped"], "val_loss": m["val_loss"], "val_accuracy": m["val_accuracy"],
            "val_macro_f1": m["val_macro_f1"], "strict_accuracy": sm["strict"]["accuracy"],
            "strict_macro_f1": sm["strict"]["macro_f1"], "gap_accuracy": sm["gap_accuracy"],
            "gap_macro_f1": sm["gap_macro_f1"], "n_strict": sm["strict"]["n"], "train_seconds": m["train_seconds"],
            "mean_epoch_seconds": m["mean_epoch_seconds"], "num_parameters": m["num_parameters"],
            "device": m["device"], "pretrained": m.get("pretrained"),
        })
    return pd.DataFrame(rows)


def select_lr(runs: pd.DataFrame, model: str, sweep_seed: int = 0) -> float:
    """Learning rate with the highest val macro-F1 among the sweep runs (seed `sweep_seed`) of `model`.
    Ties go to the smaller learning rate. Uses the validation set -> slightly optimistic, equal for all models."""
    sub = runs[(runs["model"] == model) & (runs["seed"] == sweep_seed)]
    if sub.empty:
        raise ValueError(f"no sweep runs for model {model!r} with seed {sweep_seed}")
    best = sub.sort_values(["val_macro_f1", "lr"], ascending=[False, True]).iloc[0]
    return float(best["lr"])


# --------------------------------------------------------------------------------------- aggregating
METRIC_COLS = ["val_accuracy", "val_macro_f1", "strict_accuracy", "strict_macro_f1", "gap_accuracy", "gap_macro_f1",
               "best_epoch", "train_seconds"]


def summarize(runs: pd.DataFrame, selected: dict[str, float]) -> pd.DataFrame:
    """Mean and sample standard deviation over the seeds of the selected learning rate, per model."""
    rows = []
    for model, lr in selected.items():
        sub = runs[(runs["model"] == model) & np.isclose(runs["lr"], lr)]
        row = {"model": model, "lr": lr, "n_seeds": int(sub["seed"].nunique()),
               "seeds": ",".join(map(str, sorted(sub["seed"].unique()))),
               "num_parameters": int(sub["num_parameters"].iloc[0]), "device": sub["device"].iloc[0]}
        for c in METRIC_COLS:
            row[f"{c}_mean"] = float(sub[c].mean())
            row[f"{c}_std"] = float(sub[c].std(ddof=1)) if len(sub) > 1 else float("nan")
        row["train_seconds_total"] = float(sub["train_seconds"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_recall(runs: pd.DataFrame, selected: dict[str, float]) -> pd.DataFrame:
    """Recall per class (mean over the seeds of the selected LR), full val and strict subset, per model."""
    out = {}
    for model, lr in selected.items():
        sub = runs[(runs["model"] == model) & np.isclose(runs["lr"], lr)]
        for part in ("full", "strict"):
            vals = [json.loads((Path(r) / STRICT_METRICS).read_text())[part]["recall_per_class"] for r in sub["run_dir"]]
            out[(model, part)] = pd.DataFrame(vals).mean()
    return pd.DataFrame(out)


def _seed_runs(runs: pd.DataFrame, selected: dict[str, float], model: str) -> list[Path]:
    sub = runs[(runs["model"] == model) & np.isclose(runs["lr"], selected[model])]
    return [Path(r) for r in sub["run_dir"]]


def per_class_precision(runs: pd.DataFrame, selected: dict[str, float]) -> pd.DataFrame:
    """Precision per class (mean over the seeds of the selected LR, full val), columns = models."""
    out = {}
    for model in selected:
        rep = [pd.read_csv(r / "per_class_report.csv", index_col=0) for r in _seed_runs(runs, selected, model)]
        out[model] = pd.concat([x["precision"] for x in rep], axis=1).mean(axis=1)
    classes = next(iter(out.values())).index
    keep = [c for c in classes if c not in ("accuracy", "macro avg", "weighted avg")]
    return pd.DataFrame(out).loc[keep]


def top_confusions(runs: pd.DataFrame, selected: dict[str, float], cls: str, k: int = 3) -> pd.DataFrame:
    """The k most frequent errors involving `cls` (confusion matrices summed over the seeds of the selected LR):
    images of `cls` predicted as another class, and images of another class predicted as `cls`."""
    rows = []
    for model in selected:
        cms = [pd.read_csv(r / "confusion_matrix.csv", index_col=0) for r in _seed_runs(runs, selected, model)]
        cm, n = sum(cms), len(cms)
        support = float(cm.loc[cls].sum()) / n
        for kind, series in (("true->pred", cm.loc[cls].drop(cls)), ("pred<-true", cm[cls].drop(cls))):
            for other, cnt in series.sort_values(ascending=False).head(k).items():
                if cnt > 0:
                    rows.append({"model": model, "cls": cls, "direction": kind, "other_class": other,
                                 "mean_count": cnt / n, "class_support": support})
    return pd.DataFrame(rows, columns=["model", "cls", "direction", "other_class", "mean_count", "class_support"])


def hard_classes(recall: pd.DataFrame, n: int = 3, always: str = "Black-grass") -> list[str]:
    """Black-grass plus the classes with the lowest recall averaged over models (full val)."""
    mean = recall.xs("full", axis=1, level=1).mean(axis=1).sort_values()
    out = [always] if always in mean.index else []
    return out + [c for c in mean.index if c not in out][: n - len(out) if out else n]


def _fmt(mean, std, pct=True):
    f = 100 if pct else 1
    return f"{mean * f:.2f}" + (f" ± {std * f:.2f}" if not math.isnan(std) else "")


def write_report(runs: pd.DataFrame, selected: dict[str, float], out: str | Path, sweep_seed: int = 0) -> Path:
    """Tables (CSV + Markdown) and figures comparing the models. Returns the Markdown path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summ = summarize(runs, selected)
    recall = per_class_recall(runs, selected)
    runs.drop(columns=["run_dir"]).sort_values(["model", "lr", "seed"]).to_csv(out / "runs_table.csv", index=False)
    sweep = runs[runs["seed"] == sweep_seed].sort_values(["model", "lr"])
    sweep[["model", "lr", "val_macro_f1", "val_accuracy", "best_epoch", "epochs_run"]].to_csv(out / "lr_sweep.csv", index=False)
    summ.to_csv(out / "summary_by_model.csv", index=False)
    recall.to_csv(out / "per_class_recall.csv")

    precision = per_class_precision(runs, selected)
    precision.to_csv(out / "per_class_precision.csv")
    hard = hard_classes(recall)
    conf = pd.concat([top_confusions(runs, selected, c) for c in hard], ignore_index=True)
    conf.to_csv(out / "top_confusions.csv", index=False)
    lines = ["# Phase 2 – Architekturvergleich: " + ", ".join(summ["model"]), "",
             "Pinned Split v2d (3800 / 950), Seeds und Learning Rate wie unten. Mittelwert ± Standardabweichung (n−1) "
             "über die Seeds der gewählten Learning Rate, Werte in Prozent.", "",
             "## Gesamtergebnis", "",
             "| Modell | LR | Seeds | Val-Accuracy | Val-Macro-F1 | Strikt-Accuracy | Strikt-Macro-F1 | Lücke Acc. (Pkt.) "
             "| Lücke F1 (Pkt.) | beste Epoche | Trainingszeit je Lauf (s) | Parameter |", "|" + "---|" * 12]
    for r in summ.itertuples(index=False):
        d = r._asdict()
        lines.append(
            f"| {d['model']} | {d['lr']:g} | {d['n_seeds']} | {_fmt(d['val_accuracy_mean'], d['val_accuracy_std'])} | "
            f"{_fmt(d['val_macro_f1_mean'], d['val_macro_f1_std'])} | {_fmt(d['strict_accuracy_mean'], d['strict_accuracy_std'])} | "
            f"{_fmt(d['strict_macro_f1_mean'], d['strict_macro_f1_std'])} | {_fmt(d['gap_accuracy_mean'], d['gap_accuracy_std'])} | "
            f"{_fmt(d['gap_macro_f1_mean'], d['gap_macro_f1_std'])} | {d['best_epoch_mean']:.1f} | "
            f"{d['train_seconds_mean']:.0f} | {d['num_parameters']:,} |")
    lines += ["", "Lücke = volle Val-Menge minus strikte Teilmenge (896 Bilder ohne Train-Nachbar bei cos ≥ 0,95). "
              "Eine positive Lücke heißt: Auf der strikten Teilmenge schneidet das Modell schlechter ab.", "",
              "## Learning-Rate-Sweep (Seed %d, Auswahl nach Val-Macro-F1)" % sweep_seed, "",
              "| Modell | LR | Val-Macro-F1 | Val-Accuracy | beste Epoche | Epochen |", "|---|---|---|---|---|---|"]
    for r in sweep.itertuples():
        mark = " ✔" if np.isclose(r.lr, selected.get(r.model, -1)) else ""
        lines.append(f"| {r.model} | {r.lr:g}{mark} | {r.val_macro_f1 * 100:.2f} | {r.val_accuracy * 100:.2f} | "
                     f"{r.best_epoch} | {r.epochs_run} |")
    lines += ["", "Die Auswahl nutzt das Validierungsset (ebenso wie Early Stopping und die Checkpoint-Wahl). "
              "Die Werte sind deshalb leicht optimistisch; die Verzerrung gilt für beide Modelle gleich.", "",
              "## Einzelläufe", "", "| Modell | LR | Seed | Val-Acc | Val-F1 | Strikt-Acc | Strikt-F1 | beste Epoche | Epochen "
              "| früh gestoppt | Zeit (s) |", "|" + "---|" * 11]
    for r in runs.sort_values(["model", "lr", "seed"]).itertuples():
        lines.append(f"| {r.model} | {r.lr:g} | {r.seed} | {r.val_accuracy * 100:.2f} | {r.val_macro_f1 * 100:.2f} | "
                     f"{r.strict_accuracy * 100:.2f} | {r.strict_macro_f1 * 100:.2f} | {r.best_epoch} | {r.epochs_run} | "
                     f"{r.early_stopped} | {r.train_seconds:.0f} |")
    lines += ["", "## Recall je Klasse (Mittel über die Seeds, volle Val-Menge)", "",
              "| Klasse | " + " | ".join(summ["model"]) + " |", "|---|" + "---|" * len(summ)]
    for cls in recall.index:
        lines.append(f"| {cls} | " + " | ".join(f"{recall.loc[cls, (m, 'full')] * 100:.1f}" for m in summ["model"]) + " |")
    lines += ["", "## Precision je Klasse (Mittel über die Seeds, volle Val-Menge)", "",
              "| Klasse | " + " | ".join(summ["model"]) + " |", "|---|" + "---|" * len(summ)]
    for cls in precision.index:
        lines.append(f"| {cls} | " + " | ".join(f"{precision.loc[cls, m] * 100:.1f}" for m in summ["model"]) + " |")
    lines += ["", "## Schwierige Klassen: häufigste Verwechslungen", "",
              "Black-grass und die Klassen mit dem niedrigsten mittleren Recall: " + ", ".join(hard) + ". "
              "`true->pred`: Bilder dieser Klasse, die als `other_class` vorhergesagt wurden; `pred<-true`: Bilder von "
              "`other_class`, die fälschlich als diese Klasse vorhergesagt wurden. Mittlere Anzahl pro Lauf (Val-Menge).", "",
              "| Klasse | Modell | Richtung | andere Klasse | Anzahl (Mittel) | Support der Klasse |", "|---|---|---|---|---|---|"]
    for r in conf.itertuples():
        lines.append(f"| {r.cls} | {r.model} | {r.direction} | {r.other_class} | {r.mean_count:.1f} | {r.class_support:.0f} |")
    md = out / "summary.md"
    md.write_text("\n".join(lines) + "\n")

    # figures: curves of the seed-`sweep_seed` run at the selected LR, per-class recall
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for model, lr in selected.items():
        r = runs[(runs["model"] == model) & np.isclose(runs["lr"], lr) & (runs["seed"] == sweep_seed)].iloc[0]
        h = pd.read_csv(Path(r["run_dir"]) / "history.csv")
        axes[0].plot(h["epoch"], h["val_macro_f1"], label=f"{model} (lr {lr:g})")
        axes[1].plot(h["epoch"], h["train_loss"], label=f"{model} train")
        axes[1].plot(h["epoch"], h["val_loss"], "--", label=f"{model} val")
    axes[0].set(xlabel="epoch", ylabel="val macro-F1", ylim=(0, 1), title=f"Val macro-F1 (seed {sweep_seed})")
    axes[1].set(xlabel="epoch", ylabel="cross-entropy", title="Train/Val-Loss")
    width = 0.8 / max(len(summ), 1)
    x = np.arange(len(recall.index))
    for i, model in enumerate(summ["model"]):
        axes[2].bar(x + i * width, recall[(model, "full")].to_numpy() * 100, width, label=model)
    axes[2].set_xticks(x + width * (len(summ) - 1) / 2, recall.index, rotation=60, ha="right", fontsize=7)
    axes[2].set(ylabel="recall (%)", title="Recall je Klasse (volle Val-Menge)", ylim=(0, 105))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    return md


# --------------------------------------------------------------------------------------- verification
def _flatten(d: dict, prefix=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flatten(v, prefix + (k,))
        else:
            yield prefix + (k,), v


def _config_without(cfg: dict, drop: set) -> dict:
    return {k: v for k, v in _flatten(cfg) if not any(k[:len(d)] == d for d in drop)}


def verify_runs(root: str | Path, expected_fingerprint: str, subset_csv: str | Path, n_train: int = 3800,
                n_val: int = 950, expected_models: list[str] | None = None, expected_seeds: list[int] | None = None,
                tol: float = 5e-3, split_dir: str | Path | None = None) -> list[dict]:
    """Checks every run below `root`. Returns [{check, status PASS/FAIL/INFO, detail}]."""
    import torch

    checks: list[dict] = []

    def add(name, ok, detail="", info=False):
        checks.append({"check": name, "status": "INFO" if info else ("PASS" if ok else "FAIL"), "detail": str(detail)})

    runs = find_runs(root)
    add("Läufe gefunden", len(runs) > 0, f"{len(runs)} Läufe unter {root}")
    strict_files = load_subset(subset_csv)
    pinned_train = pinned_val = None
    if split_dir is not None:
        pinned_train = set(pd.read_csv(Path(split_dir) / "train.csv")["filepath"])
        pinned_val = set(pd.read_csv(Path(split_dir) / "val.csv")["filepath"])
        add("Gepinnter Split: Größen und Teilmenge", len(pinned_train) == n_train and len(pinned_val) == n_val
            and strict_files <= pinned_val and not pinned_train & pinned_val,
            f"train {len(pinned_train)}, val {len(pinned_val)}, strikt {len(strict_files)} ⊂ val")
    configs: dict[Path, dict] = {}
    seen = set()
    for run in runs:
        tag = f"{run.parent.name}/{run.name}"
        missing = [f for f in REQUIRED_FILES if not (run / f).is_file()]
        add(f"{tag}: alle Artefakte vorhanden", not missing, f"fehlt: {missing}" if missing else f"{len(REQUIRED_FILES)} Dateien")
        if missing:
            continue
        m = json.loads((run / "metrics.json").read_text())
        manifest = json.loads((run / "split_manifest.json").read_text())
        add(f"{tag}: Split-Fingerprint = gepinnter v2d",
            m["split_fingerprint"] == manifest["fingerprint_sha256"] == expected_fingerprint, m["split_fingerprint"][:16])
        add(f"{tag}: volle Trainingsmenge ({n_train}) und Val ({n_val})", m["n_train"] == n_train and m["n_val"] == n_val,
            f"train {m['n_train']}, val {m['n_val']}")
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        configs[run] = cfg
        add(f"{tag}: kein max_samples_per_class (volles Training), Config-Fingerprint = gepinnt",
            cfg["data"].get("max_samples_per_class") is None
            and cfg["data"].get("expected_split_fingerprint") == expected_fingerprint, "")
        hist = pd.read_csv(run / "history.csv")
        finite = bool(np.isfinite(hist.select_dtypes("number").to_numpy()).all()) and all(
            math.isfinite(m[k]) for k in ("val_loss", "val_accuracy", "val_macro_f1", "train_seconds"))
        add(f"{tag}: keine NaN/Inf in History und Metriken", finite, f"{len(hist)} Epochen")
        add(f"{tag}: Epochenzahl = History, beste Epoche liegt in der History",
            len(hist) == m["epochs_run"] and m["best_epoch"] in set(hist["epoch"]), f"best {m['best_epoch']} / {m['epochs_run']}")
        best_row = hist[hist["epoch"] == m["best_epoch"]].iloc[0]
        add(f"{tag}: bester Epochen-Macro-F1 = höchster Wert der History",
            math.isclose(best_row["val_macro_f1"], hist["val_macro_f1"].max(), abs_tol=1e-12),
            f"{best_row['val_macro_f1']:.4f}")
        add(f"{tag}: Metriken des Checkpoints ≈ History der besten Epoche (Toleranz {tol})",
            abs(best_row["val_macro_f1"] - m["val_macro_f1"]) <= tol and abs(best_row["val_accuracy"] - m["val_accuracy"]) <= tol,
            f"F1 {best_row['val_macro_f1']:.4f} vs {m['val_macro_f1']:.4f}, Acc {best_row['val_accuracy']:.4f} vs {m['val_accuracy']:.4f}")
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        add(f"{tag}: best.pt lädt und gehört zur besten Epoche", ck["epoch"] == m["best_epoch"] and "model_state" in ck,
            f"{(run / 'best.pt').stat().st_size / 1e6:.1f} MB")
        pred = pd.read_csv(run / "val_predictions.csv")
        names = class_names_of(run)
        files = set(pred["filepath"])
        ok_files = len(pred) == n_val and len(files) == n_val and (pinned_val is None or files == pinned_val) \
            and not any(f.split("/")[0].lower().startswith("test") for f in files)
        add(f"{tag}: Vorhersagen = exakt die {n_val} gepinnten Val-Bilder, keine Testbilder", ok_files, f"{len(files)} Bilder")
        if pinned_train is not None:
            add(f"{tag}: keine Val-Bilder im Training (Val ∩ Train = ∅)", not (files & pinned_train), "")
        idx = {c: i for i, c in enumerate(names)}
        mm = manual_metrics(pred["true"].map(idx).to_numpy(), pred["pred"].map(idx).to_numpy(), len(names))
        add(f"{tag}: Accuracy und Macro-F1 unabhängig nachgerechnet (ohne scikit-learn)",
            math.isclose(mm["accuracy"], m["val_accuracy"], abs_tol=1e-9) and math.isclose(mm["macro_f1"], m["val_macro_f1"], abs_tol=1e-9),
            f"Acc {mm['accuracy']:.4f} / F1 {mm['macro_f1']:.4f}")
        cm = pd.read_csv(run / "confusion_matrix.csv", index_col=0).to_numpy()
        add(f"{tag}: Konfusionsmatrix = Vorhersagen (Summe {n_val})",
            np.array_equal(cm, mm["confusion"]) and cm.sum() == n_val, f"Spur {int(np.trace(cm))}")
        sm = json.loads((run / STRICT_METRICS).read_text()) if (run / STRICT_METRICS).is_file() else evaluate_run(run, subset_csv)
        add(f"{tag}: strikte Teilmenge separat ausgewertet ({len(strict_files)} Bilder)",
            sm["strict"]["n"] == len(strict_files) and sm["full"]["n"] == n_val,
            f"strikt Acc {sm['strict']['accuracy']:.4f} / F1 {sm['strict']['macro_f1']:.4f}")
        seen.add((m["model"], m["seed"]))
    # identical conditions: same config within a model except seed/lr; across models except model/name/lr
    by_model: dict[str, list[dict]] = {}
    for run, cfg in configs.items():
        by_model.setdefault(cfg["model"]["name"], []).append(_config_without(cfg, RUN_SPECIFIC))
    for model, cs in by_model.items():
        add(f"{model}: alle Läufe mit identischer Config (außer Seed und LR)", all(c == cs[0] for c in cs), f"{len(cs)} Läufe")
    if len(by_model) > 1:
        stripped = [_config_without(cfg, RUN_SPECIFIC | MODEL_SPECIFIC) for cfg in configs.values()]
        add("Alle Modelle: identische Bedingungen (Daten, Augmentation, Optimierer, Early Stopping)",
            all(s == stripped[0] for s in stripped), f"{len(by_model)} Modelle")
    if expected_models:
        add("Erwartete Modelle vorhanden", set(expected_models) <= set(by_model), f"{sorted(by_model)}")
    if expected_seeds:
        for model in expected_models or by_model:
            add(f"{model}: erwartete Seeds {expected_seeds} vorhanden", set(expected_seeds) <= {s for mdl, s in seen if mdl == model}, "")
    return checks


def overall(checks: list[dict]) -> str:
    return "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
