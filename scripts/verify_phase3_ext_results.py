"""Independent verification of all 60 Phase-3 runs (seeds 0-9) from the backed-up Kaggle artifacts.

    .venv/bin/python -I scripts/verify_phase3_ext_results.py --analysis results/phase3_extension/analysis \
        --out results/phase3_extension/verification

Imports nothing from plant_seedlings. The per-run recomputation (own implementation, cross-checked with scikit-learn)
is that of scripts/verify_phase3_results.py, which also imports nothing from the package; aggregates, paired intervals
and both selection rules are implemented here and compared with the files of scripts/phase3_ext_analysis.py.
Checkpoints are loaded with weights_only=True into freshly built timm models. Reads only; writes into --out (new).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("verify_phase3", REPO / "scripts" / "verify_phase3_results.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

ARCH, STRATEGY, METRICS, FP = V.ARCH, V.STRATEGY, V.METRICS, V.FP
SEEDS, ORIG, NEW = list(range(10)), [0, 1, 2], list(range(3, 10))
V.SEEDS = SEEDS
SEED_SETS = {"original_0-2": ORIG, "new_3-9": NEW, "all_0-9": SEEDS}
EXT = {"efficientnet_b0": ("efficientnet_b0_v2", "psc-p3ext-efficientnet-b0-seeds-3-9"),
       "convnext_tiny": ("convnext_tiny_v1", "psc-p3ext-convnext-tiny-seeds-3-9")}
CRITERIA_SHA = "5439ef94e0dedbc5f2c21a5050a5fe979ef7fec9b80abb92b1d6535a1900869b"
IMAGE = ("gcr.io/kaggle-private-byod/python@sha256:"
         "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf")
WEIGHTS = {"efficientnet_b0": ("1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a",
                               "d569899762ea9b1384ee07f4af64805cf8caa1c55f9253ebb1080dc40e87a2cd"),
           "convnext_tiny": ("b43a6303c9fcf176d2d707478a128c2c91e93528",
                             "08b9dc9c3a3a29421de7996761e176501896d1ae7fc3085cf56a643772329276")}
TIMM_NAME = {"efficientnet_b0": "efficientnet_b0", "convnext_tiny": "convnext_tiny"}
AGG_TOL = 1e-9


def ext_run_dir(ext: Path, arm: str, model: str, seed: int) -> Path:
    return ext / EXT[model][0] / "kaggle_output/outputs_p3ext/runs" / arm / model / f"lr{ARCH[model]['lr']:g}_seed{seed}"


def arms(model: str) -> list[str]:
    return [ARCH[model]["baseline"], *ARCH[model]["arms"]]


def model_of(arm: str) -> str:
    return next(m for m in ARCH if arm in arms(m))


def notebook_log(ext: Path, model: str) -> str:
    folder, slug = EXT[model]
    return "".join(r["data"] for r in json.loads((ext / folder / "kaggle_output" / f"{slug}.log").read_text()))


EPOCH = r"\[ep\s+(\d+)\] train_loss=([\d.]+) acc=([\d.]+) \| val_loss=([\d.]+) acc=([\d.]+) f1=([\d.]+)"


def log_matches(body: str, r: dict) -> tuple[bool, int]:
    rows = re.findall(EPOCH, body)
    h = r["history"]
    cols = ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1")
    ok = len(rows) == len(h) and all(
        int(x[0]) == row.epoch and all(abs(float(x[j]) - getattr(row, c)) <= 5.01e-5 for j, c in enumerate(cols, 1))
        for x, row in zip(rows, h.itertuples()))
    done = re.search(r"\[done\] best epoch (\d+): val_acc=([\d.]+) val_macro_f1=([\d.]+) train_time=([\d.]+)s", body)
    ok = ok and bool(done) and int(done[1]) == r["values"]["best_epoch"] \
        and abs(float(done[2]) - r["values"]["val_accuracy"]) <= 5.01e-5 \
        and abs(float(done[3]) - r["values"]["val_macro_f1"]) <= 5.01e-5 \
        and abs(float(done[4]) - r["values"]["train_seconds"]) <= 0.051
    return ok, len(rows)


def check_matrix(runs: dict, ext: Path, ck) -> None:
    g = "run matrix"
    ck.add(g, "exactly 60 runs: 6 configurations x seeds 0-9, each once", len(runs) == 60
           and set(runs) == {(a, s) for m in ARCH for a in arms(m) for s in SEEDS}, len(runs))
    for model, (folder, _) in EXT.items():
        root = ext / folder / "kaggle_output/outputs_p3ext"
        found = sorted(str(p.parent.relative_to(root)) for p in root.rglob("best.pt"))
        want = sorted(f"runs/{a}/{model}/lr{ARCH[model]['lr']:g}_seed{s}" for a in arms(model) for s in NEW)
        ck.add(g, f"{model}: output holds exactly the 21 new runs (no failed, duplicate or extra checkpoint)", found == want,
               sorted(set(found) ^ set(want)))
    for name in ("best.pt", "val_predictions.csv", "history.csv"):
        hashes = [V.sha(r["dir"] / name) for r in runs.values()]
        ck.add(g, f"60 different {name} files (no run copied or repeated)", len(set(hashes)) == 60, len(set(hashes)))


def check_integrity(runs: dict, ref: dict, ck) -> None:
    g = "integrity and identity"
    first = runs[("B0", 0)]
    fm = json.loads((first["dir"] / "split_manifest.json").read_text())
    base_files = first["pred"][["filepath", "true"]]
    val = ref["val"]
    for (arm, seed), r in runs.items():
        tag = f"{arm} seed {seed}"
        man = json.loads((r["dir"] / "split_manifest.json").read_text())
        ck.add(g, f"{tag}: class mapping, fingerprint and file list identical to B0 seed 0",
               man["class_to_idx"] == fm["class_to_idx"] and man["fingerprint_sha256"] == FP and r["names"] == first["names"])
        ck.add(g, f"{tag}: 950 validation samples identical and in the same order as in all runs",
               r["pred"][["filepath", "true"]].equals(base_files) and set(r["pred"].filepath) == set(val.filepath))
        p = r["pred"]["prob_max"].to_numpy()
        ck.add(g, f"{tag}: top-class probabilities finite and within [1/12, 1]",
               bool(np.isfinite(p).all() and (p >= 1 / 12 - 1e-6).all() and (p <= 1 + 1e-6).all()))
        if seed in ORIG:
            continue
        info = json.loads((r["dir"] / "run_complete.json").read_text())
        bad = [n for n, d in info["files"].items() if not (r["dir"] / n).is_file() or V.sha(r["dir"] / n) != d]
        ck.add(g, f"{tag}: all {len(info['files'])} files equal the SHA-256 recorded on Kaggle at completion",
               not bad and (info["model"], info["arm"], info["seed"]) == (r["model"], arm, seed) and
               {"best.pt", "val_predictions.csv", "metrics.json", "config.yaml"} <= set(info["files"]), bad)
        ref_run = runs[(arm, 0)]
        a, b = V.flat(r["config"]), V.flat(ref_run["config"])
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        ck.add(g, f"{tag}: saved configuration = original {arm} seed 0 except the seed", set(diff) == {"seed"}, diff)
        copy = REPO / "configs/phase3/reference" / f"{arm}_seed0.yaml"
        ck.add(g, f"{tag}: reference configuration in the repository = original {arm} seed 0 config",
               copy.read_bytes() == (ref_run["dir"] / "config.yaml").read_bytes())


def check_checkpoints(runs: dict, ck) -> dict:
    import timm
    import torch

    g, info = "checkpoints", {"timm_local": timm.__version__, "torch_local": torch.__version__, "loaded": 0}
    models = {m: timm.create_model(TIMM_NAME[m], pretrained=False, num_classes=12) for m in ARCH}
    for (arm, seed), r in runs.items():
        tag = f"{arm} seed {seed}"
        try:
            c = torch.load(r["dir"] / "best.pt", map_location="cpu", weights_only=True)
            state = c["model_state"]
            if all(k.startswith("backbone.") for k in state):
                state = {k[len("backbone."):]: v for k, v in state.items()}
            net = models[r["model"]]
            net.load_state_dict(state, strict=True)
            n = sum(p.numel() for p in net.parameters())
            finite = all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point())
            net.eval()
            torch.manual_seed(0)
            with torch.inference_mode():
                out = net(torch.randn(2, 3, 224, 224))
            ok = (finite and n == r["metrics"]["num_parameters"] and c["epoch"] == r["values"]["best_epoch"]
                  and list(c["class_names"]) == r["names"] and tuple(out.shape) == (2, 12) and bool(torch.isfinite(out).all())
                  and c["config"]["seed"] == seed and c["config"] == r["config"])
            info["loaded"] += ok
            ck.add(g, f"{tag}: strict load into {r['model']}, finite, parameters, best epoch, class order, embedded config", ok,
                   f"epoch {c['epoch']}, {n} parameters")
        except Exception as e:  # noqa: BLE001 - reported
            ck.add(g, f"{tag}: strict load", False, f"{type(e).__name__}: {e}"[:300])
    return info


def check_notebooks(runs: dict, ext: Path, ck) -> dict:
    info = {}
    crit_sha = hashlib.sha256((REPO / V_CRIT).read_bytes()).hexdigest()
    ck.add("criteria", "extended selection criteria file unchanged since fixed (2026-11-29, before any new run)",
           crit_sha == CRITERIA_SHA, crit_sha)
    for model, (folder, slug) in EXT.items():
        g = "Kaggle gates, logs and sources"
        base = ext / folder
        out = base / "kaggle_output/outputs_p3ext"
        gates = json.loads((out / "gates/gates.json").read_text())
        pre = json.loads((out / "preflight.json").read_text())
        cond = json.loads((out / "conditions.json").read_text())
        cond = cond["checks"] if isinstance(cond, dict) else cond
        npass = lambda rows: sum(c["status"] == "PASS" for c in rows)  # noqa: E731
        ck.add(g, f"{model}: start gates 14/14 PASS", gates["overall"] == "PASS" and npass(gates["checks"]) == len(gates["checks"]) == 14,
               f"{npass(gates['checks'])}/{len(gates['checks'])}")
        ck.add(g, f"{model}: pre-flight 41/41 PASS", pre["overall"] == "PASS" and npass(pre["checks"]) == len(pre["checks"]) == 41,
               f"{npass(pre['checks'])}/{len(pre['checks'])}")
        ck.add(g, f"{model}: comparison conditions of the notebook all PASS", bool(cond) and npass(cond) == len(cond),
               f"{npass(cond)}/{len(cond)}")
        text = " ".join(f"{c['check']} {c['detail']}" for c in gates["checks"])
        rev, digest = WEIGHTS[model]
        ck.add(g, f"{model}: gate record shows the recorded pretrained commit and weight SHA-256", rev in text and digest in text)
        ck.add(g, f"{model}: gate record shows the locked criteria hash", CRITERIA_SHA[:16] in text)
        reeval = [c for c in gates["checks"] if "re-evaluated original checkpoint" in c["check"]]
        info[f"{model}_reeval"] = [f"{c['check'].split(':')[0]}: {c['detail']}" for c in reeval]
        ck.add(g, f"{model}: 3 original baseline checkpoints re-evaluated on Kaggle and passed", len(reeval) == 3 and npass(reeval) == 3)
        log = notebook_log(ext, model)
        total = re.search(r"RUN STATUS: ALL 21 RUNS COMPLETE AND VERIFIED \| total ([\d.]+) h", log)
        ck.add(g, f"{model}: final line 'ALL 21 RUNS COMPLETE AND VERIFIED'", bool(total))
        bad = [x for x in ("[failed]", "[not_started]", "Traceback (most recent call last)") if x in log]
        ck.add(g, f"{model}: no failed or unstarted run and no traceback in the log", not bad, bad)
        tests = re.search(r"(\d+) passed(?:, (\d+) skipped)?", log)
        info[model] = {"session_hours": float(total[1]) if total else None,
                       "unit_tests": tests[0] if tests else None, "gate_minutes": None}
        gm = re.search(r"\[gates passed after ([\d.]+) min\]", log)
        info[model]["gate_minutes"] = float(gm[1]) if gm else None
        parts = re.split(r"===== (\w\d)\s+(\S+)\s+seed=(\d) =====", log)
        seen = []
        for i in range(1, len(parts), 4):
            arm, seed, body = parts[i], int(parts[i + 2]), parts[i + 3]
            ok, n = log_matches(body, runs[(arm, seed)])
            seen.append((arm, seed))
            ck.add(g, f"{arm} seed {seed}: notebook log epoch lines and final line = history.csv / metrics.json", ok, f"{n} epochs")
        ck.add(g, f"{model}: log has one block per new run", sorted(seen) == sorted((a, s) for a in arms(model) for s in NEW), len(seen))
        for a in arms(model):
            for s in NEW:
                ok, _ = log_matches((runs[(a, s)]["dir"] / "train.log").read_text(), runs[(a, s)])
                ck.add(g, f"{a} seed {s}: train.log = history.csv / metrics.json", ok)
        csv = pd.read_csv(out / "runs.csv")
        ok = len(csv) == 21 and all(
            abs(row.val_accuracy - runs[(row.arm, row.seed)]["values"]["val_accuracy"]) < 1e-12 and
            abs(row.val_macro_f1 - runs[(row.arm, row.seed)]["values"]["val_macro_f1"]) < 1e-12 and
            row.best_epoch == runs[(row.arm, row.seed)]["values"]["best_epoch"] for row in csv.itertuples())
        ck.add(g, f"{model}: runs.csv of the notebook = independently recomputed values", ok)
        meta = json.loads((base / "notebook_source/kernel-metadata.json").read_text())
        ck.add(g, f"{model}: notebook private, pinned Docker image, T4, original inputs",
               meta["is_private"] and meta["docker_image"] == IMAGE and meta["machine_shape"] == "NvidiaTeslaT4"
               and meta["dataset_sources"] == ["leonhirschpeck/plant-seedlings-code"]
               and meta["kernel_sources"] == ["leonhirschpeck/notebook428cc7fd3f"]
               and meta["competition_sources"] == ["plant-seedlings-classification"], meta["id"])
        local = REPO / "notebooks/phase3/extension" / f"kaggle_phase3_ext_{model}_seeds3-9.ipynb"
        pulled = next((base / "notebook_source").glob("*.ipynb"))
        ck.add(g, f"{model}: executed notebook source = prepared local notebook (all cells)", cells(pulled) == cells(local))
        files = V.overlay_files(ext, folder)
        differ = [n for n, b in files.items() if not (REPO / n).is_file() or (REPO / n).read_bytes() != b]
        ck.add(g, f"{model}: all {len(files)} code/config files embedded in the executed notebook = repository files",
               bool(files) and not differ, differ)
    return info


V_CRIT = "configs/phase3/selection_criteria_extension.yaml"


def cells(path: Path) -> list[tuple[str, str]]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in nb["cells"]:
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if src.strip():
            out.append((c["cell_type"], src.rstrip()))
    return out


def aggregate(runs: dict, ref: dict) -> dict:
    desc, per_class, paired, intervals = {}, {}, {}, {}
    for model, spec in ARCH.items():
        for set_name, seeds in SEED_SETS.items():
            for arm in arms(model):
                for m in METRICS:
                    v = np.array([runs[(arm, s)]["values"][m] for s in seeds], dtype=float)
                    desc[(arm, set_name, m)] = {"n": len(v), "mean": math.fsum(v) / len(v), "sd": float(v.std(ddof=1)),
                                                "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
                for q in ("precision", "recall", "f1"):
                    t = np.array([runs[(arm, s)]["full"][q] for s in seeds])
                    for i, c in enumerate(ref["names"]):
                        per_class[(arm, set_name, c, q)] = {"mean": float(t[:, i].mean()), "sd": float(t[:, i].std(ddof=1)),
                                                            "median": float(np.median(t[:, i])), "min": float(t[:, i].min()),
                                                            "max": float(t[:, i].max())}
                if arm == spec["baseline"]:
                    continue
                for m in METRICS:
                    d = np.array([runs[(arm, s)]["values"][m] - runs[(spec["baseline"], s)]["values"][m] for s in seeds], float)
                    paired[(arm, set_name, m)] = dict(zip(seeds, d.tolist()))
                    n, mean, sd = len(d), math.fsum(d) / len(d), float(d.std(ddof=1))
                    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
                    intervals[(arm, set_name, m)] = {"n": n, "mean": mean, "sd": sd, "low": mean - half, "high": mean + half,
                                                     "seeds_up": int((d > 1e-12).sum()), "seeds_down": int((d < -1e-12).sum())}
    return {"desc": desc, "per_class": per_class, "paired": paired, "intervals": intervals}


def select(agg: dict, crit: dict, set_name: str) -> dict:
    out = {}
    for model, spec in ARCH.items():
        verdicts = {}
        for arm in spec["arms"]:
            d = lambda m: list(agg["paired"][(arm, set_name, m)].values())  # noqa: E731
            n = len(d("val_macro_f1"))
            gain = math.fsum(d(crit["primary_metric"])) / n
            tests = {"mean_gain": gain >= crit["min_mean_gain"] - 1e-12,
                     "positive_seeds": sum(x > 1e-12 for x in d(crit["primary_metric"])) >= crit["min_positive_seeds"],
                     "accuracy_guard": math.fsum(d("val_accuracy")) / n >= -crit["max_accuracy_drop"] - 1e-12,
                     "strict_guard": math.fsum(d("strict_macro_f1")) / n >= crit["min_strict_gain"] - 1e-12}
            verdicts[arm] = {"mean_gain": gain, "seeds_up": sum(x > 1e-12 for x in d(crit["primary_metric"])), "tests": tests,
                             "qualifies": all(tests.values())}
        ok = [a for a in spec["arms"] if verdicts[a]["qualifies"]]
        winner = None
        if ok:
            mean = lambda a, m: agg["desc"][(a, set_name, m)]["mean"]  # noqa: E731
            best = max(mean(a, crit["primary_metric"]) for a in ok)
            close = [a for a in ok if best - mean(a, crit["primary_metric"]) < crit["min_mean_gain"]]
            winner = max(close, key=lambda a: (round(mean(a, crit["tie_metric"]), 12), -spec["arms"].index(a)))
        out[model] = {"verdicts": verdicts, "selected": winner}
    return out


def check_analysis(analysis: Path, runs, agg, selection, ck) -> None:
    g = "cross-check of the analysis files"
    per_run = pd.read_csv(analysis / "per_run.csv")
    bad = [(r.arm, r.seed, m) for r in per_run.itertuples() for m in METRICS
           if abs(getattr(r, m) - runs[(r.arm, r.seed)]["values"][m]) > 1e-12]
    ck.add(g, f"per_run.csv: 60 rows x {len(METRICS)} metrics", len(per_run) == 60 and not bad, bad[:5])

    def table(name, key, fields, source, expected):
        t = pd.read_csv(analysis / name)
        bad = []
        for r in t.to_dict("records"):
            k = key(r)
            for f in fields:
                if abs(r[f] - source[k][f]) > AGG_TOL:
                    bad.append((k, f, r[f], source[k][f]))
        ck.add(g, f"{name}: {len(t)} rows x {len(fields)} values", len(t) == expected and not bad, bad[:5] or len(t))

    table("descriptive.csv", lambda r: (r["arm"], r["seed_set"], r["metric"]), ["n", "mean", "sd", "median", "min", "max"],
          agg["desc"], 6 * 3 * len(METRICS))
    table("per_class.csv", lambda r: (r["arm"], r["seed_set"], r["class"], r["metric"]), ["mean", "sd", "median", "min", "max"],
          agg["per_class"], 6 * 3 * 12 * 3)
    iv_metrics = [m for m in METRICS if m not in ("best_epoch", "epochs_run", "train_seconds")]
    table("intervals.csv", lambda r: (r["arm"], r["seed_set"], r["metric"]),
          ["n", "mean", "sd", "low", "high", "seeds_up", "seeds_down"], agg["intervals"], 4 * 3 * len(iv_metrics))
    t = pd.read_csv(analysis / "paired_differences.csv")
    bad = [r for r in t.itertuples() if abs(r.difference - agg["paired"][(r.arm, r.seed_set, r.metric)][r.seed]) > AGG_TOL]
    ck.add(g, "paired_differences.csv: every per-seed difference", len(t) == 4 * (3 + 7 + 10) * len(iv_metrics) and not bad, len(t))
    dec = json.loads((analysis / "decisions.json").read_text())
    ck.add(g, "analysis reports no missing run", dec["missing"] == [])
    for d in dec["decisions"]:
        own = selection[d["seed_set"]][d["model"]]
        same = d["decided"] and d["selected"] == own["selected"] and all(
            v["tests"] == own["verdicts"][a]["tests"] and v["qualifies"] == own["verdicts"][a]["qualifies"]
            and abs(v["mean_gain"] - own["verdicts"][a]["mean_gain"]) < AGG_TOL for a, v in d["verdicts"].items())
        ck.add(g, f"decision {d['model']} {d['seed_set']} = own application of the rule", same, own["selected"])
    ck.add(g, "4 decisions (2 architectures x original and extended rule)", len(dec["decisions"]) == 4)


def check_history(agg, selection, ck) -> None:
    g = "consistency with the three-seed report"
    old = json.loads((REPO / "paper_assets/crosscheck_phase3.json").read_text())
    bad = []
    for arm, values in old["summary"].items():
        for m in METRICS:
            mean, sd = values[m]
            new = agg["desc"][(arm, "original_0-2", m)]
            if abs(mean - new["mean"]) > AGG_TOL or abs(sd - new["sd"]) > AGG_TOL:
                bad.append((arm, m))
    ck.add(g, "means and SDs of seeds 0-2 equal the published Phase-3 cross-check (6 arms)", not bad and len(old["summary"]) == 6, bad[:5])
    ck.add(g, "original rule on seeds 0-2 gives the published decisions",
           all(selection["original_0-2"][m]["selected"] == old["selection"][m]["selected"] for m in ARCH))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup", default=str(REPO / "results/kaggle_backup"))
    ap.add_argument("--ext", default=str(REPO / "results/kaggle_backup_phase3_extension"))
    ap.add_argument("--analysis", default=str(REPO / "results/phase3_extension/analysis"))
    ap.add_argument("--out", default=str(REPO / "results/phase3_extension/verification"))
    args = ap.parse_args()
    backup, ext, analysis, out = Path(args.backup), Path(args.ext), Path(args.analysis), Path(args.out)
    if (out / "verification_60_runs.json").exists():
        raise SystemExit(f"{out} already holds a verification - nothing is overwritten")
    ck = V.Checks()
    ref = V.load_reference(backup, ck)
    runs = {(arm, s): V.load_run(V.run_dir(backup, arm, m, s) if s in ORIG else ext_run_dir(ext, arm, m, s), arm, m, s, ref, ck)
            for m in ARCH for arm in arms(m) for s in SEEDS}
    check_matrix(runs, ext, ck)
    V.check_conditions(runs, ref, ck)
    check_integrity(runs, ref, ck)
    ckpt = check_checkpoints(runs, ck)
    kaggle = check_notebooks(runs, ext, ck)
    agg = aggregate(runs, ref)
    c_old = yaml.safe_load((REPO / "configs/phase3/selection_criteria.yaml").read_text())
    c_ext = yaml.safe_load((REPO / V_CRIT).read_text())
    selection = {"original_0-2": select(agg, c_old, "original_0-2"), "all_0-9": select(agg, c_ext, "all_0-9")}
    check_analysis(analysis, runs, agg, selection, ck)
    check_history(agg, selection, ck)

    platforms = sorted({r["env"].get("platform", "") for r in runs.values()})
    limitations = [
        "Inference on the validation images was not repeated locally: the image data are not stored locally. Predictions "
        "are verified against the split and against logs, not re-generated from the checkpoints.",
        "Logits and full probability vectors were not saved by the training runs; only predicted class and top probability.",
        "The pretrained weights were downloaded and hashed inside the Kaggle sessions; locally only the gate record is checked.",
        "GPU, Docker image and library versions rest on the files written by the Kaggle sessions and the notebook metadata.",
        f"Checkpoints were loaded locally with timm {ckpt['timm_local']} / torch {ckpt['torch_local']} (training: timm 1.0.30 "
        "/ torch 2.11.0).",
    ]
    n_fail = sum(r["status"] == "FAIL" for r in ck.rows)
    groups = pd.DataFrame(ck.rows).groupby("group", sort=False).status.agg(total="size", passed=lambda s: int((s == "PASS").sum()))
    key = lambda d: {"|".join(map(str, k)): v for k, v in d.items()}  # noqa: E731
    table = [{"arm": a, "seed": s, "model": r["model"], "strategy": STRATEGY[a], "dir": str(r["dir"].relative_to(REPO)),
              **r["values"]} for (a, s), r in runs.items()]
    result = {"passed": len(ck.rows) - n_fail, "total": len(ck.rows), "groups": groups.reset_index().to_dict("records"),
              "limitations": limitations, "platforms": platforms, "checkpoints": ckpt, "kaggle": kaggle,
              "selection": selection, "runs": table, "desc": key(agg["desc"]), "intervals": key(agg["intervals"]),
              "per_class": key(agg["per_class"]), "checks": ck.rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification_60_runs.json").write_text(
        json.dumps(result, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    lines = [f"# Phase 3 extension – independent verification of 60 runs: {'PASS' if n_fail == 0 else 'FAIL'}", "",
             f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS (`scripts/verify_phase3_ext_results.py`, no import from the "
             "training package; per-run tolerance 1e-12, aggregates 1e-9).", "", "| Group | Passed | Total |", "|---|---:|---:|"]
    lines += [f"| {r.group} | {r.passed} | {r.total} |" for r in groups.reset_index().itertuples()]
    lines += ["", "## Not verifiable locally", ""] + [f"- {x}" for x in limitations]
    lines += ["", "## All checks", "", "| Status | Group | Check | Detail |", "|---|---|---|---|"]
    lines += [f"| {r['status']} | {r['group']} | {r['check']} | {r['detail'].replace('|', '/')[:240]} |" for r in ck.rows]
    (out / "verification_60_runs.md").write_text("\n".join(lines) + "\n")
    print(f"{len(ck.rows) - n_fail}/{len(ck.rows)} checks PASS")
    print(groups.to_string())
    for r in [r for r in ck.rows if r["status"] == "FAIL"][:40]:
        print("FAIL:", r["group"], "|", r["check"], "|", r["detail"][:400])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
