"""Phase-3 extension: additional seeds 3-9 for all six configurations, resumable and failure-tolerant.

Training is done by the UNCHANGED `scripts/train.py`, one subprocess per run, with exactly the overrides of the
Phase-2 and Phase-3 notebooks. This module only plans the runs, checks the preconditions ("gates"), records every
finished run with a SHA-256 marker, and resumes from the outputs of earlier notebook versions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import yaml

from .config import apply_overrides, load_config
from .phase2 import REQUIRED_FILES
from .phase3 import ARCHITECTURES, RUN_ARTIFACTS
from .training.subset_eval import evaluate_run

EXT_SEEDS = tuple(range(3, 10))
ORIGINAL_SEEDS = (0, 1, 2)
NUM_WORKERS = 4  # as in every earlier run: the augmentation seeds depend on it
FINGERPRINT = "d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1"
LIB_KEYS = ("python", "torch", "torchvision", "timm", "numpy", "sklearn", "cuda_version", "cudnn_version")
# timm ImageNet-1k weights on the Hugging Face Hub; both repositories were last modified on 2025-01-21, before the
# Phase-2 runs (November 2026). Values read from the Hub API on 2026-11-29.
PRETRAINED = {
    "efficientnet_b0": {"repo": "timm/efficientnet_b0.ra_in1k", "commit": "1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a",
                        "file": "model.safetensors", "sha256": "d569899762ea9b1384ee07f4af64805cf8caa1c55f9253ebb1080dc40e87a2cd"},
    "convnext_tiny": {"repo": "timm/convnext_tiny.fb_in1k", "commit": "b43a6303c9fcf176d2d707478a128c2c91e93528",
                      "file": "model.safetensors", "sha256": "08b9dc9c3a3a29421de7996761e176501896d1ae7fc3085cf56a643772329276"},
}
MARKER = "run_complete.json"
CRITERIA = "configs/phase3/selection_criteria_extension.yaml"
# re-evaluation of the original baseline checkpoints in the new session (preprocessing, libraries, model code)
REEVAL_MAX_FLIPS = 2
REEVAL_MAX_PROB_DIFF = 0.01


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(name: str, ok, detail="") -> dict:
    return {"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)}


# ------------------------------------------------------------------------------------------------ plan
def arms_of(model: str) -> list[str]:
    spec = ARCHITECTURES[model]
    return [spec["baseline"], *spec["arms"]]


def check_seeds(seeds) -> list[int]:
    seeds = [int(s) for s in seeds]
    bad = [s for s in seeds if s not in EXT_SEEDS]
    if bad or len(set(seeds)) != len(seeds):
        raise ValueError(f"the extension trains only the additional seeds {list(EXT_SEEDS)}, each once; got {seeds}")
    return seeds


def jobs(model: str, seeds=EXT_SEEDS) -> list[tuple[str, int]]:
    """Interleaved by seed, so that an interrupted session leaves complete, paired seeds."""
    return [(arm, seed) for seed in check_seeds(seeds) for arm in arms_of(model)]


def run_dir(out: str | Path, model: str, arm: str, seed: int) -> Path:
    return Path(out) / "runs" / arm / model / f"lr{ARCHITECTURES[model]['lr']:g}_seed{seed}"


def config_file(model: str, arm: str) -> str:
    return ARCHITECTURES[model]["configs"][arm]


def overrides(model: str, seed: int, device: str = "cuda", extra=()) -> list[str]:
    return [f"seed={seed}", f"train.lr={ARCHITECTURES[model]['lr']}", f"data.num_workers={NUM_WORKERS}", f"device={device}", *extra]


def train_command(model: str, arm: str, seed: int, target: str | Path, device: str = "cuda", extra=()) -> list[str]:
    cmd = [sys.executable, "scripts/train.py", "--config", config_file(model, arm)]
    for item in overrides(model, seed, device, extra):
        cmd += ["--set", item]
    return [*cmd, "--run-dir", str(target)]


def resolved_config(repo: str | Path, model: str, arm: str, seed: int, device: str = "cuda", extra=()) -> dict:
    return apply_overrides(load_config(Path(repo) / config_file(model, arm)), overrides(model, seed, device, extra))


def flat(d: dict, prefix=()) -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, (*prefix, k)) if isinstance(v, dict) else {".".join((*prefix, k)): v})
    return out


def differences(a: dict, b: dict) -> dict:
    x, y = flat(a), flat(b)
    return {k: (x.get(k), y.get(k)) for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k) or (k in x) != (k in y)}


# ------------------------------------------------------------------------------------------------ gates
def config_gate(repo: str | Path, model: str, device: str = "cuda", extra=(), seeds=EXT_SEEDS) -> list[dict]:
    """Every new run must resolve to the configuration of the original seed-0 run of the same arm, except the seed."""
    out = []
    for arm in arms_of(model):
        ref = yaml.safe_load((Path(repo) / "configs/phase3/reference" / f"{arm}_seed0.yaml").read_text())
        bad = {}
        for seed in seeds:
            diff = differences(resolved_config(repo, model, arm, seed, device, extra), ref)
            if diff != {"seed": (seed, 0)}:
                bad[seed] = diff
        out.append(check(f"{arm}: configuration of seeds {seeds[0]}-{seeds[-1]} = original run {arm} seed 0 except the seed", not bad,
                         bad or "only the seed differs"))
    return out


def original_baseline_gate(repo: str | Path, model: str, baseline_runs: str | Path, device: str = "cuda", extra=()) -> list[dict]:
    """The new baseline configuration against the three ORIGINAL Phase-2 runs (attached notebook output)."""
    base, lr = ARCHITECTURES[model]["baseline"], ARCHITECTURES[model]["lr"]
    out = []
    for seed in ORIGINAL_SEEDS:
        f = Path(baseline_runs) / model / f"lr{lr:g}_seed{seed}" / "config.yaml"
        original = yaml.safe_load(f.read_text())
        diff = differences(resolved_config(repo, model, base, EXT_SEEDS[0], device, extra), original)
        out.append(check(f"new {base} configuration = original Phase-2 run seed {seed} except the seed",
                         diff == {"seed": (EXT_SEEDS[0], seed)}, diff))
    return out


def criteria_gate(repo: str | Path) -> dict:
    locked = (Path(repo) / CRITERIA.replace(".yaml", ".sha256")).read_text().split()[0]
    now = sha256(Path(repo) / CRITERIA)
    return check("extended selection criteria unchanged since they were fixed", now == locked, f"{now[:16]} (locked {locked[:16]})")


def library_gate(reference: dict, current: dict) -> dict:
    diff = {k: {"baseline": reference.get(k), "now": current.get(k)} for k in LIB_KEYS if reference.get(k) != current.get(k)}
    return check("library versions identical to the original baseline runs", not diff,
                 diff or {k: current.get(k) for k in LIB_KEYS})


def gpu_gate(info: dict) -> dict:
    gpus = info.get("gpus") or []
    return check("NVIDIA Tesla T4, as in every earlier run", bool(info.get("cuda_available")) and gpus and all(g == "Tesla T4" for g in gpus), gpus)


def weights_gate(model: str, cache: str | Path) -> list[dict]:
    """The pretrained file in the Hugging Face cache (downloaded by timm) must be the recorded one."""
    spec = PRETRAINED[model]
    repo = Path(cache) / f"models--{spec['repo'].replace('/', '--')}"
    snapshots = sorted(p for p in (repo / "snapshots").glob("*") if p.is_dir())
    files = sorted({f.name for s in snapshots for f in s.iterdir() if f.suffix in (".safetensors", ".bin", ".pth", ".pt")})
    target = repo / "snapshots" / spec["commit"] / spec["file"]
    digest = sha256(target) if target.is_file() else None
    return [check(f"pretrained weights: repository {spec['repo']} at the recorded commit, only {spec['file']} downloaded",
                  [s.name for s in snapshots] == [spec["commit"]] and files == [spec["file"]],
                  {"snapshots": [s.name for s in snapshots], "weight_files": files}),
            check("pretrained weights: SHA-256 equals the recorded value", digest == spec["sha256"], digest)]


def reeval_compare(saved: pd.DataFrame, names: list[str], y_pred, probs, tag: str) -> dict:
    """Predictions of an original checkpoint evaluated now vs. the val_predictions.csv written when it was trained."""
    now = [names[i] for i in y_pred]
    same_order = len(saved) == len(now)
    flips = sum(a != b for a, b in zip(saved["pred"], now)) if same_order else len(saved)
    diff = float(abs(saved["prob_max"].to_numpy() - probs.max(1)).max()) if same_order else math.inf
    return check(f"{tag}: re-evaluated original checkpoint reproduces its saved predictions "
                 f"(at most {REEVAL_MAX_FLIPS} different labels, top probability within {REEVAL_MAX_PROB_DIFF})",
                 same_order and flips <= REEVAL_MAX_FLIPS and diff <= REEVAL_MAX_PROB_DIFF,
                 f"{flips} of {len(saved)} labels differ, largest probability difference {diff:.2e}")


def reeval_gate(repo: str | Path, model: str, baseline_runs: str | Path, device: str = "cuda", extra=()) -> list[dict]:
    import torch

    from .data.dataloaders import build_dataloaders
    from .device import get_device
    from .models import build_model
    from .seed import set_seed
    from .training.callbacks import load_checkpoint
    from .training.engine import predict

    spec, dev, out = ARCHITECTURES[model], get_device(device), []
    for seed in ORIGINAL_SEEDS:
        run = Path(baseline_runs) / model / f"lr{spec['lr']:g}_seed{seed}"
        cfg = apply_overrides(yaml.safe_load((run / "config.yaml").read_text()), [f"device={device}", *extra])
        if not Path(cfg["data"]["split_dir"]).is_absolute():
            cfg["data"]["split_dir"] = str(Path(repo) / cfg["data"]["split_dir"])
        set_seed(cfg["seed"])  # the cuDNN flags of the original final evaluation
        data = build_dataloaders(cfg, dev)
        net = build_model({**cfg["model"], "pretrained": False}, len(data.class_names)).to(dev)
        load_checkpoint(run / "best.pt", net, map_location=dev)
        amp = bool(cfg["train"].get("amp", False)) and dev.type == "cuda"
        _, _, y_pred, probs = predict(net, data.val_loader, dev, None, amp)
        saved = pd.read_csv(run / "val_predictions.csv")
        if saved["filepath"].tolist() != data.val_df["filepath"].tolist():
            out.append(check(f"{spec['baseline']} seed {seed}: same validation files in the same order", False))
            continue
        out.append(reeval_compare(saved, data.class_names, y_pred, probs, f"{spec['baseline']} seed {seed}"))
        del net, data
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------ finished runs
def required_files(arm: str) -> tuple[str, ...]:
    return (*REQUIRED_FILES, "strict_metrics.json") if arm in ("B0", "C0") else RUN_ARTIFACTS


def run_problems(path: str | Path, model: str, arm: str, seed: int, expected_config: dict, reference_env: dict,
                 fingerprint: str = FINGERPRINT, n_train: int = 3800, n_val: int = 950) -> list[str]:
    """Everything that disqualifies a finished run. Empty list = the run counts."""
    import numpy as np
    import torch

    path = Path(path)
    missing = [f for f in required_files(arm) if not (path / f).is_file()]
    if missing:
        return [f"missing artifacts: {missing}"]
    problems = []
    try:
        m = json.loads((path / "metrics.json").read_text())
        if (m["model"], m["seed"]) != (model, seed) or not math.isclose(m["lr"], ARCHITECTURES[model]["lr"]):
            problems.append(f"model/seed/lr is {m['model']}/{m['seed']}/{m['lr']}")
        if m["split_fingerprint"] != fingerprint or (m["n_train"], m["n_val"]) != (n_train, n_val):
            problems.append("split differs from the pinned one")
        diff = differences(yaml.safe_load((path / "config.yaml").read_text()), expected_config)
        if diff:
            problems.append(f"configuration differs: {diff}")
        env = json.loads((path / "environment.json").read_text())
        libs = {k: (reference_env.get(k), env.get(k)) for k in LIB_KEYS if reference_env.get(k) != env.get(k)}
        if libs:
            problems.append(f"library versions differ: {libs}")
        h = pd.read_csv(path / "history.csv")
        if not np.isfinite(h.select_dtypes("number").to_numpy()).all() or len(h) != m["epochs_run"]:
            problems.append("history incomplete or not finite")
        if int(h["epoch"][h["val_macro_f1"].idxmax()]) != m["best_epoch"]:
            problems.append("best epoch is not the maximum of the history")
        pred = pd.read_csv(path / "val_predictions.csv")
        if len(pred) != n_val or abs(float((pred["true"] == pred["pred"]).mean()) - m["val_accuracy"]) > 1e-12:
            problems.append("predictions do not reproduce the accuracy")
        if (arm not in ("B0", "C0")) != (path / "balancing.json").is_file():
            problems.append("balancing record does not match the arm")
        ck = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if ck["epoch"] != m["best_epoch"]:
            problems.append("checkpoint epoch differs from best epoch")
    except Exception as e:  # noqa: BLE001 - any unreadable file disqualifies the run
        problems.append(f"unreadable: {type(e).__name__}: {e}")
    return problems


def write_marker(path: str | Path, info: dict) -> None:
    path = Path(path)
    files = {str(f.relative_to(path)): sha256(f) for f in sorted(path.rglob("*")) if f.is_file() and f.name != MARKER}
    tmp = path / (MARKER + ".tmp")
    tmp.write_text(json.dumps({**info, "files": files}, indent=2))
    os.replace(tmp, path / MARKER)


def verify_marker(path: str | Path, model: str, arm: str, seed: int) -> list[str]:
    """Problems of the completion marker itself: identity and unchanged files."""
    path = Path(path)
    if not (path / MARKER).is_file():
        return ["no completion marker"]
    try:
        info = json.loads((path / MARKER).read_text())
        if (info["model"], info["arm"], info["seed"]) != (model, arm, seed):
            return [f"marker belongs to {info['model']} {info['arm']} seed {info['seed']}"]
        changed = [n for n, digest in info["files"].items() if not (path / n).is_file() or sha256(path / n) != digest]
        extra = [n for n in ("best.pt", "metrics.json", "val_predictions.csv", "config.yaml") if n not in info["files"]]
        return ([f"files changed or missing: {changed}"] if changed else []) + ([f"not recorded: {extra}"] if extra else [])
    except Exception as e:  # noqa: BLE001
        return [f"unreadable marker: {e}"]


def find_candidates(roots, model: str, arm: str, seed: int) -> list[Path]:
    found = []
    for root in roots:
        for marker in sorted(Path(root).rglob(MARKER)):
            try:
                info = json.loads(marker.read_text())
            except ValueError:
                continue
            if (info.get("model"), info.get("arm"), info.get("seed")) == (model, arm, seed):
                found.append(marker.parent)
    return found


# ------------------------------------------------------------------------------------------------ execution
def stream(cmd: list[str], cwd: str | Path, log: Path, timeout: float) -> tuple[int, bool]:
    """Run a command, echo its output and store it. Kills the whole process group after `timeout` seconds."""
    log.parent.mkdir(parents=True, exist_ok=True)
    killed = threading.Event()
    with open(log, "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             start_new_session=True)

        def stop():
            killed.set()
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timer = threading.Timer(timeout, stop)
        timer.start()
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            rc = p.wait()
        finally:
            timer.cancel()
            if p.poll() is None:
                stop()
        if killed.is_set():
            f.write(f"\n[killed after the time limit of {timeout:.0f} s]\n")
    return rc, killed.is_set()


def execute(repo, model: str, out, reference_env: dict, resume_roots=(), seeds=EXT_SEEDS, device: str = "cuda", extra=(),
            budget_seconds: float = 11 * 3600, started_at: float | None = None, estimate_seconds: float = 1500,
            timeout_seconds: float = 2700, max_consecutive_failures: int = 3, command=None, expected=None,
            fingerprint: str = FINGERPRINT, n_train: int = 3800, n_val: int = 950, subset=None, clock=time.time,
            plan=None, problems_fn=None) -> dict:
    """Run (or resume) every job. Finished runs are recorded immediately; a failed run does not affect the others.
    No new run is started if it might not finish inside the time budget, or after repeated consecutive failures.
    `plan` (a list of (arm, seed)) and `problems_fn` (replacing `run_problems`) let a later phase reuse this loop."""
    repo, out = Path(repo), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started_at = clock() if started_at is None else started_at
    command = command or (lambda arm, seed, target: train_command(model, arm, seed, target, device, extra))
    expected = expected or (lambda arm, seed: resolved_config(repo, model, arm, seed, device, extra))
    subset = subset or repo / "configs" / "val_strict_subset.csv"
    custom_plan = plan is not None
    plan = list(plan) if custom_plan else jobs(model, seeds)
    problems_fn = problems_fn or run_problems
    state = {"model": model, "seeds": sorted({s for _, s in plan}) if custom_plan else check_seeds(seeds),
             "budget_seconds": budget_seconds, "jobs": {}}
    longest, consecutive = 0.0, 0

    def record(key, **info):
        state["jobs"][key] = info
        tmp = out / "status.json.tmp"
        tmp.write_text(json.dumps(state, indent=2, default=str))
        os.replace(tmp, out / "status.json")
        print(f"[{info['state']}] {key}" + (f": {info['detail']}" if info.get("detail") else ""), flush=True)

    def problems_of(path, arm, seed):
        return verify_marker(path, model, arm, seed) or problems_fn(path, model, arm, seed, expected(arm, seed), reference_env,
                                                                    fingerprint, n_train, n_val)

    def set_aside(path, arm, seed):
        """Move an unusable run directory out of the way; nothing is deleted."""
        k = 1
        while (out / "failed" / f"{arm}_seed{seed}_attempt{k}").exists():
            k += 1
        dest = out / "failed" / f"{arm}_seed{seed}_attempt{k}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            shutil.move(str(path), str(dest))
        else:
            dest.mkdir()
        return dest

    for arm, seed in plan:
        key = f"{arm} seed {seed}"
        target = run_dir(out, model, arm, seed)
        if (target / MARKER).is_file() and not problems_of(target, arm, seed):
            record(key, state="completed", detail="already complete in this output folder")
            continue
        # resume from the outputs of an earlier notebook version
        valid, rejected = [], []
        for cand in find_candidates(resume_roots, model, arm, seed):
            bad = problems_of(cand, arm, seed)
            (rejected if bad else valid).append((cand, bad))
        for cand, bad in rejected:
            print(f"[resume] {key}: {cand} is not usable: {bad}", flush=True)
        if valid:
            digests = {sha256(c / "best.pt") + sha256(c / "val_predictions.csv") for c, _ in valid}
            if len(digests) > 1:
                raise RuntimeError(f"{key}: several different completed runs attached: {[str(c) for c, _ in valid]}")
            if target.exists():
                set_aside(target, arm, seed)
            partial = target.with_name(target.name + ".copying")
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(valid[0][0], partial)
            os.replace(partial, target)
            bad = problems_of(target, arm, seed)
            if not bad:
                record(key, state="resumed", detail=f"copied from {valid[0][0]}")
                continue
            set_aside(target, arm, seed)
            print(f"[resume] {key}: copy failed verification: {bad}", flush=True)
        elapsed = clock() - started_at
        need = max(estimate_seconds, 1.25 * longest)
        if consecutive >= max_consecutive_failures:
            record(key, state="not_started", detail=f"{consecutive} consecutive failures: systematic problem suspected")
            continue
        if elapsed + need > budget_seconds:
            record(key, state="not_started",
                   detail=f"time budget: {elapsed / 3600:.2f} h used, {need / 60:.0f} min needed, budget {budget_seconds / 3600:.2f} h")
            continue
        if target.exists():
            set_aside(target, arm, seed)
        print(f"\n===== {arm}  {model}  seed={seed} =====", flush=True)
        log = out / "logs" / f"{arm}_seed{seed}.log"
        t0 = clock()
        error = None
        try:
            rc, timed_out = stream(command(arm, seed, target), repo, log, min(timeout_seconds, max(60.0, budget_seconds - elapsed)))
            if timed_out:
                error = "stopped at the per-run time limit"
            elif rc != 0:
                error = f"training process ended with exit code {rc}"
            else:
                evaluate_run(target, subset)
                shutil.copy2(log, target / "train.log")
                bad = problems_fn(target, model, arm, seed, expected(arm, seed), reference_env, fingerprint, n_train, n_val)
                error = "; ".join(bad) or None
        except Exception as e:  # noqa: BLE001 - one run must not stop the others
            error = f"{type(e).__name__}: {e}"
        wall = clock() - t0
        if error is None:
            longest, consecutive = max(longest, wall), 0
            write_marker(target, {"model": model, "arm": arm, "seed": seed, "started_at": t0, "wall_seconds": wall,
                                  "libraries": {k: reference_env.get(k) for k in LIB_KEYS}})
            record(key, state="completed", detail=f"{wall:.0f} s", wall_seconds=wall)
        else:
            consecutive += 1
            dest = set_aside(target, arm, seed)
            if log.is_file():
                shutil.copy2(log, dest / "train.log")
            (dest / "error.txt").write_text(error + "\n")
            record(key, state="failed", detail=error, wall_seconds=wall)
    counts = pd.Series([j["state"] for j in state["jobs"].values()]).value_counts().to_dict()
    state["summary"] = counts
    state["complete"] = sum(counts.get(s, 0) for s in ("completed", "resumed")) == len(plan)
    (out / "status.json").write_text(json.dumps(state, indent=2, default=str))
    return state
