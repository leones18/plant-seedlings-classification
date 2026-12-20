"""Pre-flight checks for Phase 4b (label smoothing) on the real data, before any run: configurations, unchanged data pipeline and
validation, the smoothed target and the losses on real batches against an independent float32 reference (also under mixed
precision), CutMix interaction (smoothing applied once), the unsmoothed validation loss and the validation-logit output.
Trains nothing, writes no model.

    python scripts/phase4ls_preflight.py --out outputs_p4ls/preflight.json [--model efficientnet_b0|convnext_tiny]
        [--baseline-runs <phase-2 runs dir>] [--device cuda] [--set data.train_dir=... --set data.num_workers=0]

Tolerances (written down before the first Phase-4b run; they are those of the verified Phase-3 / Phase-4 protocol):
  float32 computations (every loss computed from float32 logits)      1e-5   STRICT, never loosened
  the criterion run under float16 autocast (training step)           2e-3   the bound that Phase 3 measured and documented for the SAME
                                                                          computation (Phase 4's ConvNeXt launch v1 failed because 1e-5 was
                                                                          demanded of it); the float32 formula of that very criterion is
                                                                          checked separately at 1e-5, so nothing is weakened
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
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
from plant_seedlings import phase4ls as p4ls
from plant_seedlings.calibration import calibration_metrics, negative_log_likelihood, softmax64
from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.data.transforms import RANDOM_TRANSFORMS
from plant_seedlings.device import describe_device, get_device
from plant_seedlings.models import build_model
from plant_seedlings.phase3 import ARCHITECTURES
from plant_seedlings.seed import set_seed
from plant_seedlings.training import trainer as trainer_module
from plant_seedlings.training.engine import autocast_ctx, predict
from plant_seedlings.training.mixing import (
    BatchMixer,
    get_label_smoothing,
    get_mixing,
    mixed_targets,
    smooth_targets,
    soft_target_cross_entropy,
)
from plant_seedlings.training.trainer import build_criterion

spec = importlib.util.spec_from_file_location("p4pre", Path(__file__).with_name("phase4_preflight.py"))
P4PRE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P4PRE)  # expected_mix() and the tolerances of the verified Phase-4 pre-flight
LOSS_TOL, AMP_TOL, IMAGE_TOL = P4PRE.LOSS_TOL, P4PRE.AMP_TOL, P4PRE.IMAGE_TOL
assert LOSS_TOL == 1e-5 and AMP_TOL == 2e-3


def smoothed_reference(logits, ta, tb, lam, eps) -> float:
    """lam * L(ta) + (1 - lam) * L(tb), L(t) = mean over the batch of  logsumexp(z) - [(1 - eps) z_t + eps * mean_k z_k]  (float32,
    algebraically -sum_k q_k log softmax(z)_k with q = (1 - eps) onehot + eps / K), without any torch loss function."""
    z = logits.detach().float()
    lse = torch.logsumexp(z, dim=1)
    uniform = z.mean(dim=1)

    def one(t):
        return (lse - (1 - eps) * z.gather(1, t[:, None]).squeeze(1) - eps * uniform).mean()
    return float(lam * one(ta) + (1 - lam) * one(tb))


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
    spec_, ref_arm, base = ARCHITECTURES[args.model], p4ls.reference_of(args.model), ARCHITECTURES[args.model]["baseline"]
    arms, mixing = p4ls.arms_of(args.model), p4ls.REFERENCE_MIXING[args.model]

    def resolve(arm, seed=0):
        if arm == ref_arm and arm == base:
            return apply_overrides(load_config(root / spec_["configs"][arm]), [f"seed={seed}", f"train.lr={spec_['lr']}", *args.set])
        if arm == ref_arm:
            return p4.resolved_config(root, args.model, arm, seed, str(device.type), args.set)
        return p4ls.resolved_config(root, args.model, arm, seed, str(device.type), args.set)

    def build(arm, seed=0):
        cfg = resolve(arm, seed)
        if not Path(cfg["data"]["split_dir"]).is_absolute():
            cfg["data"]["split_dir"] = str(root / cfg["data"]["split_dir"])
        set_seed(cfg["seed"])
        return cfg, build_dataloaders(cfg, device)

    for arm in arms:
        cfg, eps = resolve(arm), p4ls.EPSILONS[arm]
        add(f"{arm}: {args.model}, learning rate {spec_['lr']:g}, label smoothing {eps:g}, "
            f"{'CutMix with the fixed parameters' if mixing else 'no mixing'}, no balancing, validation logits requested",
            cfg["model"]["name"] == args.model and cfg["train"]["lr"] == spec_["lr"] and get_label_smoothing(cfg) == eps
            and (get_mixing(cfg) == mixing if mixing else get_mixing(cfg) == {"method": "none"} and not cfg.get("mixing"))
            and not cfg.get("balancing") and cfg["output"].get("save_val_logits") is True, f"{get_mixing(cfg)}")
        add(f"{arm}: epsilon is a number in [0, 1)", 0.0 <= eps < 1.0 and math.isfinite(eps))
    if args.baseline_runs:
        for arm in arms:
            for seed in (0, 1, 2):
                ref = yaml.safe_load((Path(args.baseline_runs) / args.model / f"lr{spec_['lr']:g}_seed{seed}" / "config.yaml").read_text())
                diff = ext.differences(resolve(arm, seed), ref)
                want = p4ls.expected_differences(arm, seed)
                want.pop("seed", None)  # the Phase-2 run of the same seed is the comparison, so the seed does not differ
                want["experiment_name"] = (want["experiment_name"][0], ref["experiment_name"])
                add(f"{arm} seed {seed}: config equals the Phase-2 run {base} except seed, name, "
                    f"{'CutMix, ' if mixing else ''}label smoothing and the logits flag", diff == want, diff if diff != want else "only these differ")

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
    add("trainer: the validation criterion is the unsmoothed nn.CrossEntropyLoss()", "eval_criterion = nn.CrossEntropyLoss()" in inspect.getsource(trainer_module.fit))
    for arm in arms:
        cfg, d = data[arm]
        eps = p4ls.EPSILONS[arm]
        x, y = next(iter(d.train_loader))
        x, y = x.to(device), y.to(device)
        set_seed(cfg["seed"])
        model = build_model(cfg["model"], num_classes).to(device).train()
        crit = build_criterion(cfg["train"], None).to(device)
        crit_ref = build_criterion(cfg0["train"], None).to(device)
        onehot = nn.functional.one_hot(y, num_classes).float()
        q = smooth_targets(onehot, eps, num_classes)
        idx = torch.arange(len(y), device=device)
        add(f"{arm}: smoothed target rows sum to one, true class (1 - eps) + eps/K, others eps/K (K = {num_classes}, eps = {eps:g})",
            torch.allclose(q.sum(1), torch.ones_like(q.sum(1)), atol=1e-6) and torch.allclose(q[idx, y], torch.full_like(q[idx, y], (1 - eps) + eps / num_classes), atol=1e-7)
            and bool(((q + onehot * 1.0)[onehot == 0] == eps / num_classes).all()), f"max |row sum - 1| = {float((q.sum(1) - 1).abs().max()):.1e}")
        # --- the unmixed (hard-label) training step ------------------------------------------------------------------------------------------
        model.zero_grad(set_to_none=True)
        with autocast_ctx(device, amp):
            logits = model(x)
            loss = crit(logits, y)
        loss.backward()
        z32 = logits.detach().float()
        ref = smoothed_reference(z32, y, y, 1.0, eps)
        with torch.no_grad():
            hard32, soft32 = float(crit(z32, y)), float(soft_target_cross_entropy(z32, q))
        add(f"{arm}: hard-label criterion on float32 logits = independent float32 reference (tolerance {LOSS_TOL:g})", abs(hard32 - ref) <= LOSS_TOL, f"{hard32:.7f} vs {ref:.7f}")
        add(f"{arm}: soft-target path on the smoothed one-hot = independent float32 reference (tolerance {LOSS_TOL:g})", abs(soft32 - ref) <= LOSS_TOL, f"{soft32:.7f} vs {ref:.7f}")
        add(f"{arm}: hard-label and soft-target loss paths agree (tolerance {LOSS_TOL:g})", abs(hard32 - soft32) <= LOSS_TOL, f"{hard32:.7f} vs {soft32:.7f}")
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norm = float(sum(g.float().norm() ** 2 for g in grads) ** 0.5)
        tol = AMP_TOL if amp else LOSS_TOL
        add(f"{arm}: unmixed training-step loss = independent float32 reference (tolerance {tol:g}), gradient finite and non-zero",
            abs(loss.item() - ref) <= tol and all(torch.isfinite(g).all() for g in grads) and norm > 0,
            f"{loss.item():.7f} vs {ref:.7f}, grad norm {norm:.3f}, {'float16 autocast' if amp else 'float32'}")
        with torch.no_grad():
            zero_a, zero_b = float(build_criterion({"label_smoothing": 0.0})(z32, y)), float(crit_ref(z32, y))
        add(f"{arm}: epsilon = 0 reproduces the loss of the reference configuration exactly", zero_a == zero_b == float(nn.CrossEntropyLoss()(z32, y)), f"{zero_a:.7f}")
        # --- the mixed step (EfficientNet-B0 + CutMix) -----------------------------------------------------------------------------------------
        if mixing:
            prm = p4.PARAMS["cutmix"]
            x0 = x.clone()
            mixer = BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"], eps)
            ref_mixer = BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"])
            out, mix = mixer(x, y)
            out_ref, mix_ref = ref_mixer(x, y)
            add(f"{arm}: smoothing does not change the mixing stream (images, partners, lambda identical to the reference mixer)",
                torch.equal(out, out_ref) and (mix is None) == (mix_ref is None) and (mix is None or (torch.equal(mix[0], mix_ref[0]) and mix[1] == mix_ref[1])))
            want = P4PRE.expected_mix("cutmix", prm["alpha"], prm["prob"], cfg["seed"], x0, y)
            add(f"{arm}: first draw = independent re-implementation of CutMix",
                (mix is None and want is None) or (mix is not None and want is not None and float((out - want[0]).abs().max()) <= IMAGE_TOL and torch.equal(mix[0], want[1]) and abs(mix[1] - want[2]) < 1e-12))
            add(f"{arm}: the loader's batch is not modified in place", torch.equal(x, x0))
            other = BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"] + 1, eps)
            other_ref = BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"] + 1)
            drawn = next(((o, m, other_ref.loss) for o, m in (other(x, y) for _ in range(200)) if m is not None), None)
            add(f"{arm}: a mixed batch occurs within 200 draws", drawn is not None)
            if drawn:
                img, (partner, lam), _ = drawn
                model.zero_grad(set_to_none=True)
                with autocast_ctx(device, amp):
                    logits = model(img)
                    loss = other.loss(logits, y, partner, lam)
                loss.backward()
                z32 = logits.detach().float()
                ref = smoothed_reference(z32, y, partner, lam, eps)
                t = mixed_targets(y, partner, lam, num_classes)
                twice = float(-(smooth_targets(smooth_targets(t, eps, num_classes), eps, num_classes) * torch.log_softmax(z32, 1)).sum(1).mean())
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                norm = float(sum(g.float().norm() ** 2 for g in grads) ** 0.5)
                add(f"{arm}: mixed training-step loss (float32 soft-target path) = independent float32 reference (tolerance {LOSS_TOL:g}), gradient finite and non-zero",
                    abs(loss.item() - ref) <= LOSS_TOL and all(torch.isfinite(g).all() for g in grads) and norm > 0,
                    f"{loss.item():.7f} vs {ref:.7f}, grad norm {norm:.3f}, {'float16 autocast' if amp else 'float32'}")
                add(f"{arm}: smoothing applied exactly once to the mixed target (double smoothing would give {twice:.5f})",
                    abs(float(loss) - twice) > 1e-4 and torch.allclose(smooth_targets(t, eps, num_classes).sum(1), torch.ones(len(y), device=device), atol=1e-6),
                    f"loss {loss.item():.5f}, mixed target rows sum to one")
                ref0 = float(ref_mixer.loss(z32, y, partner, lam))
                add(f"{arm}: epsilon = 0 mixed loss of the reference mixer = lambda-weighted hard cross-entropy (tolerance {LOSS_TOL:g})",
                    abs(ref0 - smoothed_reference(z32, y, partner, lam, 0.0)) <= LOSS_TOL, f"{ref0:.7f}")
            sim = BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"], eps)
            t_, tl = torch.zeros(4, 3, 8, 8), torch.zeros(4, dtype=torch.long)
            n = 3000
            mixed = sum(sim(t_, tl)[1] is not None for _ in range(n))
            sd = math.sqrt(n * prm["prob"] * (1 - prm["prob"]))
            add(f"{arm}: {mixed} of {n} simulated batches mixed (probability {prm['prob']:g})", abs(mixed - n * prm["prob"]) <= 4 * sd, sim.epoch_stats())
        # --- validation: hard labels, unsmoothed loss, logits output -------------------------------------------------------------------------
        model.eval()
        val_loss, y_true, y_pred, probs, logits_np = predict(model, d.val_loader, device, nn.CrossEntropyLoss(), amp, return_logits=True)
        n_val = len(d.val_df)
        add(f"{arm}: validation logits [n_val, K] float32, finite, softmax = probabilities, argmax = predictions",
            logits_np.shape == (n_val, num_classes) and logits_np.dtype == np.float32 and np.isfinite(logits_np).all()
            and np.allclose(softmax64(logits_np), probs, atol=1e-6) and np.array_equal(logits_np.argmax(1), y_pred), f"{logits_np.shape}")
        add(f"{arm}: validation loss of the unsmoothed criterion = hard-label NLL of the logits (tolerance 1e-5) - validation untouched by epsilon",
            abs(val_loss - negative_log_likelihood(logits_np, y_true)) <= 1e-5, f"{val_loss:.7f}")
        m = calibration_metrics(logits_np, y_true)
        add(f"{arm}: calibration metrics computable from the validation logits and hard labels", all(math.isfinite(m[k]) for k in ("ece", "nll", "brier")),
            {k: round(m[k], 4) for k in ("ece", "nll", "brier")})
        del model

    # speed (reported, not judged): a few training steps with the reference loss and with smoothing
    cfg, d = data[arms[0]]
    model = build_model(cfg["model"], num_classes).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    x, y = next(iter(d.train_loader))
    x, y = x.to(device), y.to(device)
    timing = {}
    for label, crit in (("epsilon 0", build_criterion({"label_smoothing": 0.0})), ("with smoothing", build_criterion(cfg["train"]))):
        for i in range(8):
            if i == 3 and device.type == "cuda":
                torch.cuda.synchronize()
            if i == 3:
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, amp):
                loss = crit.to(device)(model(x), y)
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
                                    "tolerances": {"float32": LOSS_TOL, "float16_autocast_criterion": AMP_TOL}, "checks": checks}, indent=2))
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} pre-flight checks PASS -> {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
