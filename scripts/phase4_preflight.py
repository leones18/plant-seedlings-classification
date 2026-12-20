"""Pre-flight checks for Phase 4 on the real data, before any run: configurations, unchanged data pipeline and validation,
MixUp / CutMix on real batches against an independent re-implementation, the soft-target loss against an independent
float32 reference (also under mixed precision), and one forward/backward pass per method. Trains nothing, writes no model.

    python scripts/phase4_preflight.py --out outputs_p4/preflight.json [--model efficientnet_b0|convnext_tiny]
        [--baseline-runs <phase-2 runs dir>] [--device cuda] [--set data.train_dir=... --set data.num_workers=0]

Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml
from torch.utils.data import SequentialSampler

from plant_seedlings import phase4 as p4
from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.data.transforms import RANDOM_TRANSFORMS
from plant_seedlings.device import describe_device, get_device
from plant_seedlings.models import build_model
from plant_seedlings.phase3 import ARCHITECTURES, config_differences
from plant_seedlings.seed import set_seed
from plant_seedlings.training.engine import autocast_ctx
from plant_seedlings.training.mixing import MIXING_SEED_OFFSET, BatchMixer, get_mixing
from plant_seedlings.training.trainer import build_criterion

LOSS_TOL = 1e-5      # losses computed in float32 from the logits (the soft-target loss always; the baseline criterion on float32 logits)
# The unchanged baseline criterion, run under float16 autocast, rounds its per-sample log-probabilities to float16 (Phase 3 measured
# 2e-3 as the bound and documented it in scripts/phase3_preflight.py): the same tolerance is used for the same computation here.
AMP_TOL = 2e-3
IMAGE_TOL = 1e-6


def reference_loss(logits, ta, tb, lam) -> float:
    """lam * mean(lse - z[a]) + (1 - lam) * mean(lse - z[b]) in float32, without any torch loss function."""
    z = logits.detach().float()
    lse = torch.logsumexp(z, dim=1)
    return float(lam * (lse - z.gather(1, ta[:, None]).squeeze(1)).mean() + (1 - lam) * (lse - z.gather(1, tb[:, None]).squeeze(1)).mean())


def expected_mix(method, alpha, prob, seed, x, y):
    """Independent re-statement of the specification (decision, lambda, partner order, centre) for the FIRST draw."""
    rng = np.random.default_rng(seed + MIXING_SEED_OFFSET)
    if not rng.random() < prob:
        return None
    lam = float(rng.beta(alpha, alpha))
    order = torch.as_tensor(rng.permutation(x.size(0)), device=x.device)
    if method == "mixup":
        return lam * x + (1 - lam) * x[order], y[order], lam
    h, w = x.size(2), x.size(3)
    cut_h, cut_w = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
    cy, cx = int(rng.integers(h)), int(rng.integers(w))
    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, h)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, w)
    out = x.clone()
    out[:, :, y1:y2, x1:x2] = x[order][:, :, y1:y2, x1:x2]
    return out, y[order], 1 - (y2 - y1) * (x2 - x1) / (h * w)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=list(ARCHITECTURES), default="efficientnet_b0")
    ap.add_argument("--baseline-runs", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    checks: list[dict] = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})
        print(f"[{checks[-1]['status']}] {name}: {detail}")

    root, device = _bootstrap.REPO_ROOT, get_device(args.device)
    spec, base, arms = ARCHITECTURES[args.model], ARCHITECTURES[args.model]["baseline"], p4.arms_of(args.model)

    def resolve(arm, seed=0):
        if arm == base:
            return apply_overrides(load_config(root / spec["configs"][arm]), [f"seed={seed}", f"train.lr={spec['lr']}", *args.set])
        return p4.resolved_config(root, args.model, arm, seed, str(device.type), args.set)

    def build(arm, seed=0):
        cfg = resolve(arm, seed)
        if not Path(cfg["data"]["split_dir"]).is_absolute():
            cfg["data"]["split_dir"] = str(root / cfg["data"]["split_dir"])
        set_seed(cfg["seed"])
        return cfg, build_dataloaders(cfg, device)

    for arm in arms:
        cfg, method = resolve(arm), p4.method_of(arm)
        add(f"{arm}: {args.model}, learning rate {spec['lr']:g}, {method} with the fixed parameters, no balancing, no label smoothing",
            cfg["model"]["name"] == args.model and cfg["train"]["lr"] == spec["lr"] and get_mixing(cfg) == {"method": method, **p4.PARAMS[method]}
            and not cfg.get("balancing") and cfg["train"]["label_smoothing"] == 0.0, f"{get_mixing(cfg)}")
    if args.baseline_runs:
        for arm in arms:
            for seed in (0, 1, 2):
                ref = yaml.safe_load((Path(args.baseline_runs) / args.model / f"lr{spec['lr']:g}_seed{seed}" / "config.yaml").read_text())
                diff = config_differences(resolve(arm, seed), ref, {("mixing",)})
                add(f"{arm} seed {seed}: config equals the Phase-2 run {base} except name and mixing", not diff, diff or "no other difference")

    data = {a: build(a) for a in [base, *arms]}
    cfg0, b0 = data[base]
    for arm in arms:
        cfg, d = data[arm]
        add(f"{arm}: train/val files and order identical to {base}, validation sequential without random transform",
            d.train_df["filepath"].tolist() == b0.train_df["filepath"].tolist() and d.val_df["filepath"].tolist() == b0.val_df["filepath"].tolist()
            and isinstance(d.val_loader.sampler, SequentialSampler) and not any(isinstance(t, RANDOM_TRANSFORMS) for t in d.val_loader.dataset.transform.transforms)
            and repr(d.val_loader.dataset.transform) == repr(b0.val_loader.dataset.transform))
        add(f"{arm}: training transform, sampler and {len(d.train_loader)} steps per epoch identical to {base}",
            repr(d.train_loader.dataset.transform) == repr(b0.train_loader.dataset.transform) and len(d.train_loader) == len(b0.train_loader)
            and type(d.train_loader.sampler) is type(b0.train_loader.sampler))
        # fresh loaders of the same seed (a loader's own generator advances with every pass); the augmentation of a loader
        # without workers draws from the global generator, hence the seeding right before the first batch
        (_, fresh_a), (_, fresh_b) = build(arm), build(base)
        set_seed(cfg["seed"])
        xa, ya = next(iter(fresh_a.train_loader))
        set_seed(cfg0["seed"])
        xb, yb = next(iter(fresh_b.train_loader))
        add(f"{arm}: first training batch (images after augmentation, labels) identical to {base} of the same seed",
            torch.equal(xa, xb) and torch.equal(ya, yb), f"{tuple(xa.shape)}")

    num_classes = len(b0.class_names)
    amp = device.type == "cuda"
    for arm in arms:
        cfg, d = data[arm]
        method, prm = p4.method_of(arm), p4.PARAMS[p4.method_of(arm)]
        loader = iter(d.train_loader)
        x, y = next(loader)
        x, y = x.to(device), y.to(device)
        x0 = x.clone()
        mixer = BatchMixer(method, prm["alpha"], prm["prob"], num_classes, cfg["seed"])
        out, mix = mixer(x, y)
        want = expected_mix(method, prm["alpha"], prm["prob"], cfg["seed"], x0, y)
        if want is None:
            add(f"{arm}: first batch is not mixed (as the specification's first draw says)", mix is None and out is x)
        else:
            add(f"{arm}: mixed batch = independent re-implementation of {method}",
                mix is not None and float((out - want[0]).abs().max()) <= IMAGE_TOL and torch.equal(mix[0], want[1]) and abs(mix[1] - want[2]) < 1e-12,
                f"max image difference {float((out - want[0]).abs().max()):.1e}, lambda {mix[1]:.4f}")
        add(f"{arm}: the loader's batch is not modified in place", torch.equal(x, x0))
        # the training step: loss under the same autocast as training against the float32 reference
        set_seed(cfg["seed"])
        model = build_model(cfg["model"], num_classes).to(device).train()
        crit = build_criterion(cfg["train"], None).to(device)
        # a batch that is certainly mixed (drawn from a second stream) and one that is certainly not
        other = BatchMixer(method, prm["alpha"], prm["prob"], num_classes, cfg["seed"] + 1)
        mixed_img, mixed_info = next(((o, m) for o, m in (other(x, y) for _ in range(200)) if m is not None), (None, None))
        add(f"{arm}: a mixed batch occurs within 200 draws", mixed_info is not None)
        for label, (img, m) in (("mixed batch", (mixed_img, mixed_info)), ("unmixed batch", (x, None))):
            if m is None and label == "mixed batch":
                continue
            model.zero_grad(set_to_none=True)
            with autocast_ctx(device, amp):
                logits = model(img)
                loss = mixer.loss(logits, y, *m) if m is not None else crit(logits, y)
            loss.backward()
            ref = reference_loss(logits, y, *(m if m is not None else (y, 1.0)))
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            norm = float(sum(g.float().norm() ** 2 for g in grads) ** 0.5)
            tol = LOSS_TOL
            if m is None:  # baseline criterion: its formula in float32 exactly, the autocast step within the float16 rounding bound
                with torch.no_grad():
                    f32 = float(crit(logits.detach().float(), y))
                add(f"{arm}: {label}: baseline criterion on float32 logits = independent reference (tolerance {LOSS_TOL:g})", abs(f32 - ref) <= LOSS_TOL, f"{f32:.7f} vs {ref:.7f}")
                tol = AMP_TOL if amp else LOSS_TOL
            add(f"{arm}: {label}: training-step loss = independent float32 reference (tolerance {tol:g}), gradient finite and non-zero",
                abs(loss.item() - ref) <= tol and all(torch.isfinite(g).all() for g in grads) and norm > 0,
                f"{loss.item():.7f} vs {ref:.7f}, grad norm {norm:.3f}, {'float16 autocast' if amp else 'float32'}")
        # decisions over many batches (small tensors: only the random stream is exercised)
        sim = BatchMixer(method, prm["alpha"], prm["prob"], num_classes, cfg["seed"])
        t, tl = torch.zeros(4, 3, 8, 8), torch.zeros(4, dtype=torch.long)
        n = 3000
        mixed = sum(sim(t, tl)[1] is not None for _ in range(n))
        sd = math.sqrt(n * prm["prob"] * (1 - prm["prob"]))
        add(f"{arm}: {mixed} of {n} simulated batches mixed (probability {prm['prob']:g})", abs(mixed - n * prm["prob"]) <= 4 * sd + (0 if sd else 0),
            sim.epoch_stats())
        del model

    # speed (reported, not judged): a few training steps with and without mixing
    cfg, d = data[arms[0]]
    model = build_model(cfg["model"], num_classes).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    x, y = next(iter(d.train_loader))
    x, y = x.to(device), y.to(device)
    timing = {}
    for label, mixer in (("without mixing", None), ("with mixing", BatchMixer(p4.method_of(arms[0]), 0.2, 1.0, num_classes, 0))):
        for i in range(8):
            if i == 3 and device.type == "cuda":
                torch.cuda.synchronize()
            if i == 3:
                t0 = time.perf_counter()
            img, m = (x, None) if mixer is None else mixer(x, y)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, amp):
                logits = model(img)
                loss = crit(logits, y) if m is None else mixer.loss(logits, y, *m)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        timing[label] = (time.perf_counter() - t0) / 5
    print(f"seconds per step (batch {x.size(0)}): {timing}")

    status = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"overall": status, "model": args.model, "device": describe_device(device), "seconds_per_step": timing,
                                    "checks": checks}, indent=2))
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} pre-flight checks PASS -> {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
