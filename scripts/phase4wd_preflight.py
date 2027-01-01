"""Pre-flight checks for Phase 4d (weight decay) on the real data, before any run: configurations, unchanged data pipeline and validation,
the optimiser itself (one AdamW group with every trainable parameter, the configured decay, decoupled update theta <- theta - lr_t*wd*theta,
decay not in the Adam moments, decay scaled by the cosine learning rate, a step skipped by the gradient scaler does not decay), no random
numbers drawn by the optimiser, a training step against an independent float32 reference (also under mixed precision) and the
validation-logit output. Trains nothing, writes no model.

    python scripts/phase4wd_preflight.py --out outputs_p4wd/preflight.json [--model efficientnet_b0|convnext_tiny]
        [--baseline-runs <phase-2 runs dir>] [--device cuda] [--set data.train_dir=... --set data.num_workers=0]

Tolerances (those of the verified Phase-3 / 4 / 4b protocol, written down before the first Phase-4d run):
  float32 computations                                                1e-5   STRICT, never loosened
  optimiser updates against the closed form (float32, per tensor)     1e-6   relative to the largest entry of the tensor, STRICT
  the training step run under float16 autocast                        2e-3   the bound Phase 3 measured for the same computation; the
                                                                          float32 path of the very same step is checked at 1e-5
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import SequentialSampler

from plant_seedlings import extension as ext
from plant_seedlings import phase4 as p4
from plant_seedlings import phase4wd as p4wd
from plant_seedlings.calibration import calibration_metrics, negative_log_likelihood, softmax64
from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.data.transforms import RANDOM_TRANSFORMS
from plant_seedlings.device import describe_device, get_device
from plant_seedlings.models import build_model
from plant_seedlings.phase3 import ARCHITECTURES
from plant_seedlings.seed import set_seed
from plant_seedlings.training.engine import autocast_ctx, make_grad_scaler, predict
from plant_seedlings.training.mixing import BatchMixer, get_label_smoothing, get_mixing
from plant_seedlings.training.trainer import build_criterion, build_optimizer, build_scheduler

spec = importlib.util.spec_from_file_location("p4pre", Path(__file__).with_name("phase4_preflight.py"))
P4PRE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P4PRE)  # the tolerances of the verified Phase-4 pre-flight
LOSS_TOL, AMP_TOL = P4PRE.LOSS_TOL, P4PRE.AMP_TOL
assert LOSS_TOL == 1e-5 and AMP_TOL == 2e-3
DECAY_TOL = 1e-6  # float32, relative to the largest entry of each tensor (about 8 units in the last place); never loosened


def classifier_of(model: nn.Module) -> nn.Linear:
    """The final linear layer that receives the (dropped-out) pooled features."""
    return model.head.fc if hasattr(model, "head") and hasattr(model.head, "fc") else model.classifier


def parameter_kinds(model: nn.Module) -> dict:
    """Number of parameters (scalars) by kind: weight matrices / filters, biases, normalisation scales, ConvNeXt layer scale."""
    norm = {id(p) for m in model.modules() if "Norm" in type(m).__name__ for p in m.parameters(recurse=False)}
    out = {"weights": 0, "bias": 0, "norm_scale": 0, "layer_scale": 0}
    for n, p in model.named_parameters():
        kind = "bias" if n.endswith("bias") else "norm_scale" if id(p) in norm else "layer_scale" if n.endswith("gamma") else "weights"
        out[kind] += p.numel()
    return out


def worst(pairs) -> float:
    """Largest |a - b| of all tensors, each relative to the largest |b| of its tensor."""
    return max(float((a - b).abs().max() / b.abs().max().clamp_min(1e-12)) for a, b in pairs)


def dropout_census(model: nn.Module) -> dict:
    """No dropout or stochastic depth may be active in this phase (the references have none)."""
    mods = list(model.named_modules())
    active = [(n, m.p) for n, m in mods if isinstance(m, nn.Dropout) and m.p > 0]
    return {"drop_path": sum(type(m).__name__ == "DropPath" for _, m in mods), "active_modules": active,
            "functional_rate": float(getattr(model, "drop_rate", 0.0)), "head_drop": getattr(getattr(model, "head", None), "drop", None)}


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
    spec_, ref_arm, base = ARCHITECTURES[args.model], p4wd.reference_of(args.model), ARCHITECTURES[args.model]["baseline"]
    arms, mixing = p4wd.arms_of(args.model), p4wd.REFERENCE_MIXING[args.model]

    def resolve(arm, seed=0):
        if arm == ref_arm and arm == base:
            return apply_overrides(load_config(root / spec_["configs"][arm]), [f"seed={seed}", f"train.lr={spec_['lr']}", *args.set])
        if arm == ref_arm:
            return p4.resolved_config(root, args.model, arm, seed, str(device.type), args.set)
        return p4wd.resolved_config(root, args.model, arm, seed, str(device.type), args.set)

    def build(arm, seed=0):
        cfg = resolve(arm, seed)
        if not Path(cfg["data"]["split_dir"]).is_absolute():
            cfg["data"]["split_dir"] = str(root / cfg["data"]["split_dir"])
        set_seed(cfg["seed"])
        return cfg, build_dataloaders(cfg, device)

    # --- configurations -------------------------------------------------------------------------------------------------------------
    ref_train = resolve(ref_arm)["train"]
    add(f"{ref_arm}: reference trained with AdamW, weight decay {p4wd.REFERENCE_WEIGHT_DECAY[args.model]:g}, cosine schedule",
        ref_train["weight_decay"] == p4wd.REFERENCE_WEIGHT_DECAY[args.model] and ref_train["optimizer"] == "adamw" and ref_train["scheduler"] == "cosine")
    for arm in arms:
        cfg, wd = resolve(arm), p4wd.WEIGHT_DECAY[arm]
        add(f"{arm}: {args.model}, AdamW, learning rate {spec_['lr']:g}, cosine schedule, weight decay {wd:g}, no dropout, no drop path, label smoothing 0, "
            f"{'CutMix with the fixed parameters' if mixing else 'no mixing'}, no balancing, validation logits requested",
            cfg["model"]["name"] == args.model and cfg["train"]["optimizer"] == "adamw" and cfg["train"]["scheduler"] == "cosine"
            and cfg["train"]["lr"] == spec_["lr"] and cfg["train"]["weight_decay"] == wd and not cfg["train"].get("grad_clip_norm")
            and cfg["model"].get("dropout", 0.0) == 0.0 and not any("drop_path" in k for k in cfg["model"]) and get_label_smoothing(cfg) == 0.0
            and (get_mixing(cfg) == mixing if mixing else get_mixing(cfg) == {"method": "none"} and not cfg.get("mixing"))
            and not cfg.get("balancing") and cfg["output"].get("save_val_logits") is True, f"{get_mixing(cfg)}")
    if args.baseline_runs:
        for arm in arms:
            for seed in (0, 1, 2):
                ref = yaml.safe_load((Path(args.baseline_runs) / args.model / f"lr{spec_['lr']:g}_seed{seed}" / "config.yaml").read_text())
                diff = ext.differences(resolve(arm, seed), ref)
                want = p4wd.expected_differences(arm, seed)
                want.pop("seed", None)  # the Phase-2 run of the same seed is the comparison, so the seed does not differ
                want["experiment_name"] = (want["experiment_name"][0], ref["experiment_name"])
                add(f"{arm} seed {seed}: config equals the Phase-2 run {base} except seed, name, "
                    f"{'CutMix, ' if mixing else ''}weight decay and the logits flag", diff == want, diff if diff != want else "only these differ")

    # --- data pipeline identical to the reference ------------------------------------------------------------------------------------
    data = {a: build(a) for a in [ref_arm, *arms]}
    cfg0, b0 = data[ref_arm]
    for arm in arms:
        cfg, d = data[arm]
        add(f"{arm}: train/val files and order identical to {ref_arm}, validation sequential without random transform",
            d.train_df["filepath"].tolist() == b0.train_df["filepath"].tolist() and d.val_df["filepath"].tolist() == b0.val_df["filepath"].tolist()
            and isinstance(d.val_loader.sampler, SequentialSampler) and not any(isinstance(t, RANDOM_TRANSFORMS) for t in d.val_loader.dataset.transform.transforms)
            and repr(d.val_loader.dataset.transform) == repr(b0.val_loader.dataset.transform))
        add(f"{arm}: training transform, sampler and {len(d.train_loader)} steps per epoch identical to {ref_arm}",
            repr(d.train_loader.dataset.transform) == repr(b0.train_loader.dataset.transform) and len(d.train_loader) == len(b0.train_loader)
            and type(d.train_loader.sampler) is type(b0.train_loader.sampler))
        (_, fa), (_, fb) = build(arm), build(ref_arm)
        set_seed(cfg["seed"])
        xa, ya = next(iter(fa.train_loader))
        set_seed(cfg0["seed"])
        xb, yb = next(iter(fb.train_loader))
        add(f"{arm}: first training batch (images after augmentation, labels) identical to {ref_arm} of the same seed",
            torch.equal(xa, xb) and torch.equal(ya, yb), f"{tuple(xa.shape)}")

    num_classes = len(b0.class_names)
    amp = device.type == "cuda"
    set_seed(cfg0["seed"])
    ref_model = build_model(cfg0["model"], num_classes).to(device)
    kinds = parameter_kinds(ref_model)
    ref_opt = build_optimizer(ref_model, cfg0["train"])
    bad = p4wd.optimizer_problems(ref_model, ref_opt, p4wd.REFERENCE_WEIGHT_DECAY[args.model], spec_["lr"])
    add(f"{ref_arm}: optimiser of the reference = one AdamW group with all {sum(kinds.values()):,} trainable parameters, weight decay "
        f"{p4wd.REFERENCE_WEIGHT_DECAY[args.model]:g}", not bad and sum(kinds.values()) == sum(q.numel() for q in ref_model.parameters()), bad or kinds)
    ref_census = dropout_census(ref_model)
    add(f"{ref_arm}: no active dropout anywhere and no DropPath module (as in the reference runs)",
        not ref_census["active_modules"] and ref_census["functional_rate"] == 0.0 and ref_census["drop_path"] == 0, ref_census)
    for arm in arms:
        cfg, d = data[arm]
        wd, lr = p4wd.WEIGHT_DECAY[arm], spec_["lr"]
        x, y = next(iter(d.train_loader))
        x, y = x.to(device), y.to(device)
        set_seed(cfg["seed"])
        model = build_model(cfg["model"], num_classes).to(device)
        add(f"{arm}: initial weights identical to {ref_arm} of the same seed (pretrained backbone, new head)",
            all(torch.equal(u, v) for u, v in zip(model.state_dict().values(), ref_model.state_dict().values())) and list(model.state_dict()) == list(ref_model.state_dict()))
        c = dropout_census(model)
        add(f"{arm}: no dropout and no stochastic depth active", not c["active_modules"] and c["functional_rate"] == 0.0 and c["drop_path"] == 0, c)
        # --- the optimiser of this configuration -----------------------------------------------------------------------------------------
        opt = build_optimizer(model, cfg["train"])
        bad = p4wd.optimizer_problems(model, opt, wd, lr)
        add(f"{arm}: optimiser = one decoupled AdamW group with every trainable parameter (bias, normalisation and layer scale included), "
            f"weight decay {wd:g}, learning rate {lr:g}", not bad, bad or parameter_kinds(model))
        before = {n: q.detach().clone() for n, q in model.named_parameters()}
        buffers = {n: q.detach().clone() for n, q in model.named_buffers()}
        for q in model.parameters():
            q.grad = torch.zeros_like(q)
        opt.step()
        dev = worst((q.detach(), before[n] * (1 - lr * wd)) for n, q in model.named_parameters())
        add(f"{arm}: a step with zero gradients multiplies every parameter tensor by 1 - lr*wd = {1 - lr * wd:.7f} and leaves the buffers alone "
            f"(tolerance {DECAY_TOL:g})", dev <= DECAY_TOL and all(torch.equal(q, buffers[n]) for n, q in model.named_buffers()), f"largest deviation {dev:.1e}")
        # --- decoupled: same gradients with and without decay -----------------------------------------------------------------------------
        model.load_state_dict(ref_model.state_dict(), strict=True)
        plain = copy.deepcopy(model)
        opt, opt0 = build_optimizer(model, cfg["train"]), build_optimizer(plain, {**cfg["train"], "weight_decay": 0.0})
        start = {n: q.detach().clone() for n, q in model.named_parameters()}
        crit = build_criterion(cfg["train"], None).to(device)
        model.train()
        scaler = make_grad_scaler(amp)
        with autocast_ctx(device, amp):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        missing = [n for n, q in model.named_parameters() if q.grad is None]
        finite = all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)
        add(f"{arm}: every trainable parameter receives a gradient in a real training step (so every parameter is decayed)", not missing, missing or "none missing")
        if finite:
            for a_, b_ in zip(model.parameters(), plain.parameters()):
                b_.grad = a_.grad.detach().clone()
        else:  # float16 overflow of the first scaled step is normal; the comparison needs finite gradients, so they are taken in float32
            model.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            for a_, b_ in zip(model.parameters(), plain.parameters()):
                b_.grad = a_.grad.detach().clone()
        rng = torch.get_rng_state()
        rng_gpu = torch.cuda.get_rng_state() if device.type == "cuda" else None
        opt.step()
        opt0.step()
        add(f"{arm}: the optimiser draws no random numbers (data order, augmentation and CutMix streams unchanged)",
            torch.equal(rng, torch.get_rng_state()) and (rng_gpu is None or torch.equal(rng_gpu, torch.cuda.get_rng_state())))
        zero = {n: q.detach() for n, q in plain.named_parameters()}
        dev = worst((q.detach(), zero[n] - lr * wd * start[n]) for n, q in model.named_parameters())
        same_moments = all(torch.equal(opt.state[q]["exp_avg"], opt0.state[q0]["exp_avg"]) and torch.equal(opt.state[q]["exp_avg_sq"], opt0.state[q0]["exp_avg_sq"])
                           for q, q0 in zip(model.parameters(), plain.parameters()))
        moved = any(not torch.equal(zero[n], start[n]) for n in start)
        add(f"{arm}: decoupled decay on real gradients: update = update without decay - lr*wd*theta (tolerance {DECAY_TOL:g}); Adam moments identical "
            "with and without decay (decay is not part of the gradient)", dev <= DECAY_TOL and same_moments and moved, f"largest deviation {dev:.1e}, moments identical: {same_moments}")
        # --- schedule: the decay follows the cosine learning rate ---------------------------------------------------------------------------
        opt = build_optimizer(model, cfg["train"])
        sched, lrs = build_scheduler(opt, cfg["train"]), []
        n_epochs = cfg["train"]["epochs"]
        devs = []
        for epoch in range(1, n_epochs + 1):
            lrs.append(opt.param_groups[0]["lr"])
            if epoch in (1, n_epochs // 2 + 1, n_epochs):
                keep = {n: q.detach().clone() for n, q in model.named_parameters()}
                for q in model.parameters():
                    q.grad = torch.zeros_like(q)
                opt.step()
                devs.append(worst((q.detach(), keep[n] * (1 - p4wd.cosine_lr(epoch, lr, n_epochs) * wd)) for n, q in model.named_parameters()))
                opt.state.clear()
            sched.step()
        want = [p4wd.cosine_lr(e, lr, n_epochs) for e in range(1, n_epochs + 1)]
        add(f"{arm}: learning rate of every epoch = cosine from {lr:g} (closed form) and weight decay stays {wd:g}; the decay of a step is scaled by the "
            "learning rate of its epoch", np.allclose(lrs, want, rtol=1e-9, atol=1e-15) and opt.param_groups[0]["weight_decay"] == wd and max(devs) <= DECAY_TOL,
            f"{len(lrs)} epochs, pure decay over the full schedule {100 * (1 - math.exp(-p4wd.log_shrinkage(want, wd, len(d.train_loader)))):.2f} %")
        if device.type == "cuda":  # a step with non-finite gradients is skipped completely by the scaler, including the decay
            keep = {n: q.detach().clone() for n, q in model.named_parameters()}
            sc = make_grad_scaler(True)
            sc.scale(torch.ones((), device=device))
            for q in model.parameters():
                q.grad = torch.full_like(q, float("inf"))
            sc.step(opt)
            sc.update()
            add(f"{arm}: a step skipped by the gradient scaler (non-finite gradients) does not decay the parameters",
                all(torch.equal(q.detach(), keep[n]) for n, q in model.named_parameters()))
        model.load_state_dict(ref_model.state_dict(), strict=True)
        del plain, opt0
        lin, captured = classifier_of(model), {}
        # --- one training step: float32 strict, float16 autocast at the Phase-3 bound -------------------------------------------------
        crit = build_criterion(cfg["train"], None).to(device)
        add(f"{arm}: training criterion is the plain hard-label cross-entropy (label smoothing 0)",
            isinstance(crit, nn.CrossEntropyLoss) and crit.label_smoothing == 0.0)
        model.train()
        hook = lin.register_forward_hook(lambda mod, inp, out: captured.update(z=inp[0].detach()))
        for label, use_amp, tol in (("float32", False, LOSS_TOL), ("float16 autocast", amp, AMP_TOL if amp else LOSS_TOL)):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(77)
            with autocast_ctx(device, use_amp):
                logits = model(x)
                loss = crit(logits, y)
            loss.backward()
            z = captured["z"].float()
            ref = float(nn.functional.cross_entropy(z @ lin.weight.float().T + lin.bias.float(), y))
            grads = [g for g in (q.grad for q in model.parameters()) if g is not None]
            norm = float(sum(g.float().norm() ** 2 for g in grads) ** 0.5)
            add(f"{arm}: {label} training step: loss = independent float32 cross-entropy of the pooled features (tolerance {tol:g}), "
                "gradient finite and non-zero",
                abs(loss.item() - ref) <= tol and all(torch.isfinite(g).all() for g in grads) and norm > 0,
                f"{loss.item():.7f} vs {ref:.7f}, grad norm {norm:.3f}{'' if use_amp or label == 'float32' else ' (no CUDA: float32)'}")
        hook.remove()
        if mixing:
            prm = p4.PARAMS["cutmix"]
            m1, m2 = (BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"]) for _ in range(2))
            opt = build_optimizer(model, cfg["train"])
            draws_a, draws_b = [], []
            for _ in range(20):
                o, mi = m1(x, y)
                draws_a.append((o.sum().item(), None if mi is None else (mi[0].tolist(), mi[1])))
                opt.step()  # an optimiser step between the draws must not change the mixing stream (gradients of the last backward)
                o, mi = m2(x, y)
                draws_b.append((o.sum().item(), None if mi is None else (mi[0].tolist(), mi[1])))
            add(f"{arm}: optimiser steps do not change the CutMix stream (20 draws identical with and without steps in between)", draws_a == draws_b)
            model.load_state_dict(ref_model.state_dict(), strict=True)
        # --- validation: deterministic, hard labels, logits output -------------------------------------------------------------------
        val_loss, y_true, y_pred, probs, logits_np = predict(model, d.val_loader, device, nn.CrossEntropyLoss(), amp, return_logits=True)
        _, _, y_pred2, _, logits_np2 = predict(model, d.val_loader, device, nn.CrossEntropyLoss(), amp, return_logits=True)
        n_val = len(d.val_df)
        add(f"{arm}: validation is deterministic (two passes identical)", np.array_equal(logits_np, logits_np2) and np.array_equal(y_pred, y_pred2))
        add(f"{arm}: validation logits [n_val, K] float32, finite, softmax = probabilities, argmax = predictions",
            logits_np.shape == (n_val, num_classes) and logits_np.dtype == np.float32 and np.isfinite(logits_np).all()
            and np.allclose(softmax64(logits_np), probs, atol=1e-6) and np.array_equal(logits_np.argmax(1), y_pred), f"{logits_np.shape}")
        add(f"{arm}: validation loss = hard-label NLL of the logits (tolerance 1e-5)",
            abs(val_loss - negative_log_likelihood(logits_np, y_true)) <= 1e-5, f"{val_loss:.7f}")
        m = calibration_metrics(logits_np, y_true)
        add(f"{arm}: calibration metrics computable from the validation logits and hard labels", all(math.isfinite(m[k]) for k in ("ece", "nll", "brier")),
            {k: round(m[k], 4) for k in ("ece", "nll", "brier")})
        del model, opt

    # speed (reported, not judged): a few training steps with the reference decay and with the largest decay
    cfg, d = data[arms[-1]]
    x, y = next(iter(d.train_loader))
    x, y = x.to(device), y.to(device)
    timing = {}
    for value in (p4wd.REFERENCE_WEIGHT_DECAY[args.model], p4wd.WEIGHT_DECAY[arms[-1]]):
        model = build_model(cfg["model"], num_classes).to(device).train()
        opt = build_optimizer(model, {**cfg["train"], "weight_decay": value})
        crit = nn.CrossEntropyLoss()
        for i in range(8):
            if i == 3 and device.type == "cuda":
                torch.cuda.synchronize()
            if i == 3:
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, amp):
                loss = crit(model(x), y)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        timing[f"weight decay {value:g}"] = (time.perf_counter() - t0) / 5
    print(f"seconds per step (batch {x.size(0)}): {timing}")

    status = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"overall": status, "model": args.model, "device": describe_device(device), "seconds_per_step": timing,
                                    "tolerances": {"float32": LOSS_TOL, "optimizer_step_relative": DECAY_TOL, "float16_autocast_step": AMP_TOL}, "checks": checks}, indent=2))
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} pre-flight checks PASS -> {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
