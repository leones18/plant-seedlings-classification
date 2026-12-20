"""Pre-flight checks for Phase 4c (classifier dropout) on the real data, before any run: configurations, unchanged data pipeline and
validation, the dropout itself (probability, placement, exactly one active classifier dropout, no stochastic depth, inverted scaling,
train-mode randomness, eval-mode identity, reproducibility, checkpoint interchangeability), a training step against an independent
float32 reference (also under mixed precision), the unchanged CutMix stream and the validation-logit output. Trains nothing,
writes no model.

    python scripts/phase4do_preflight.py --out outputs_p4do/preflight.json [--model efficientnet_b0|convnext_tiny]
        [--baseline-runs <phase-2 runs dir>] [--device cuda] [--set data.train_dir=... --set data.num_workers=0]

Tolerances (those of the verified Phase-3 / 4 / 4b protocol, written down before the first Phase-4c run):
  float32 computations                                                1e-5   STRICT, never loosened
  the training step run under float16 autocast                        2e-3   the bound Phase 3 measured for the same computation; the
                                                                          float32 path of the very same step is checked at 1e-5
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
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
from plant_seedlings import phase4do as p4do
from plant_seedlings.calibration import calibration_metrics, negative_log_likelihood, softmax64
from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.data.transforms import RANDOM_TRANSFORMS
from plant_seedlings.device import describe_device, get_device
from plant_seedlings.models import build_model
from plant_seedlings.models.factory import get_classifier_dropout
from plant_seedlings.phase3 import ARCHITECTURES
from plant_seedlings.seed import set_seed
from plant_seedlings.training.engine import autocast_ctx, predict
from plant_seedlings.training.mixing import BatchMixer, get_label_smoothing, get_mixing
from plant_seedlings.training.trainer import build_criterion

spec = importlib.util.spec_from_file_location("p4pre", Path(__file__).with_name("phase4_preflight.py"))
P4PRE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P4PRE)  # the tolerances of the verified Phase-4 pre-flight
LOSS_TOL, AMP_TOL = P4PRE.LOSS_TOL, P4PRE.AMP_TOL
assert LOSS_TOL == 1e-5 and AMP_TOL == 2e-3


def classifier_of(model: nn.Module) -> nn.Linear:
    """The final linear layer that receives the (dropped-out) pooled features."""
    return model.head.fc if hasattr(model, "head") and hasattr(model.head, "fc") else model.classifier


def pooled_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The classifier input WITHOUT dropout, in the model's CURRENT mode (train mode: batch statistics of BatchNorm, as in the
    dropped-out forward): the functional rate is set to 0 and every nn.Dropout is put in eval mode for this one forward only."""
    rate, drops = model.drop_rate, [d for d in model.modules() if isinstance(d, nn.Dropout)]
    states = [d.training for d in drops]
    model.drop_rate = 0.0
    for d in drops:
        d.eval()
    try:
        return model.forward_head(model.forward_features(x), pre_logits=True)
    finally:
        model.drop_rate = rate
        for d, s in zip(drops, states):
            d.train(s)


def dropout_census(model: nn.Module) -> dict:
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
    spec_, ref_arm, base = ARCHITECTURES[args.model], p4do.reference_of(args.model), ARCHITECTURES[args.model]["baseline"]
    arms, mixing = p4do.arms_of(args.model), p4do.REFERENCE_MIXING[args.model]

    def resolve(arm, seed=0):
        if arm == ref_arm and arm == base:
            return apply_overrides(load_config(root / spec_["configs"][arm]), [f"seed={seed}", f"train.lr={spec_['lr']}", *args.set])
        if arm == ref_arm:
            return p4.resolved_config(root, args.model, arm, seed, str(device.type), args.set)
        return p4do.resolved_config(root, args.model, arm, seed, str(device.type), args.set)

    def build(arm, seed=0):
        cfg = resolve(arm, seed)
        if not Path(cfg["data"]["split_dir"]).is_absolute():
            cfg["data"]["split_dir"] = str(root / cfg["data"]["split_dir"])
        set_seed(cfg["seed"])
        return cfg, build_dataloaders(cfg, device)

    # --- configurations -------------------------------------------------------------------------------------------------------------
    add(f"{ref_arm}: reference classifier dropout {p4do.REFERENCE_DROPOUT[args.model]:g}, no drop path",
        get_classifier_dropout(resolve(ref_arm)["model"]) == p4do.REFERENCE_DROPOUT[args.model] and not any("drop_path" in k for k in resolve(ref_arm)["model"]))
    for arm in arms:
        cfg, p = resolve(arm), p4do.DROPOUT[arm]
        add(f"{arm}: {args.model}, learning rate {spec_['lr']:g}, classifier dropout {p:g}, no drop path, label smoothing 0, "
            f"{'CutMix with the fixed parameters' if mixing else 'no mixing'}, no balancing, validation logits requested",
            cfg["model"]["name"] == args.model and cfg["train"]["lr"] == spec_["lr"] and get_classifier_dropout(cfg["model"]) == p
            and not any("drop_path" in k for k in cfg["model"]) and get_label_smoothing(cfg) == 0.0
            and (get_mixing(cfg) == mixing if mixing else get_mixing(cfg) == {"method": "none"} and not cfg.get("mixing"))
            and not cfg.get("balancing") and cfg["output"].get("save_val_logits") is True, f"{get_mixing(cfg)}")
    if args.baseline_runs:
        for arm in arms:
            for seed in (0, 1, 2):
                ref = yaml.safe_load((Path(args.baseline_runs) / args.model / f"lr{spec_['lr']:g}_seed{seed}" / "config.yaml").read_text())
                diff = ext.differences(resolve(arm, seed), ref)
                want = p4do.expected_differences(arm, seed)
                want.pop("seed", None)  # the Phase-2 run of the same seed is the comparison, so the seed does not differ
                want["experiment_name"] = (want["experiment_name"][0], ref["experiment_name"])
                add(f"{arm} seed {seed}: config equals the Phase-2 run {base} except seed, name, "
                    f"{'CutMix, ' if mixing else ''}classifier dropout and the logits flag", diff == want, diff if diff != want else "only these differ")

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
    ref_census = dropout_census(ref_model)
    add(f"{ref_arm}: no active dropout anywhere and no DropPath module (as in the reference runs)",
        not ref_census["active_modules"] and ref_census["functional_rate"] == 0.0 and ref_census["drop_path"] == 0, ref_census)
    for arm in arms:
        cfg, d = data[arm]
        p = p4do.DROPOUT[arm]
        x, y = next(iter(d.train_loader))
        x, y = x.to(device), y.to(device)
        set_seed(cfg["seed"])
        model = build_model(cfg["model"], num_classes).to(device)
        c = dropout_census(model)
        if args.model == "convnext_tiny":
            ok = c["active_modules"] == [("head.drop", p)] and c["functional_rate"] == p
            where = "head.drop (nn.Dropout) before head.fc"
        else:
            ok = not c["active_modules"] and c["functional_rate"] == p
            where = "functional dropout in forward_head after global pooling, before classifier"
        add(f"{arm}: exactly one active classifier dropout, p = {p:g}, at {where}; no other dropout active", ok, c)
        add(f"{arm}: stochastic depth unchanged (0 DropPath modules, as {ref_arm})", c["drop_path"] == 0 == ref_census["drop_path"])
        keys_a, keys_b = list(model.state_dict()), list(ref_model.state_dict())
        add(f"{arm}: state_dict keys and shapes identical to {ref_arm} (checkpoints interchangeable, dropout has no parameters)",
            keys_a == keys_b and all(model.state_dict()[k].shape == ref_model.state_dict()[k].shape for k in keys_a), f"{len(keys_a)} tensors")
        ref_model.load_state_dict(model.state_dict(), strict=True)
        # --- placement and inverted scaling (float32, train mode) -----------------------------------------------------------------------
        model.train()
        lin = classifier_of(model)
        captured = {}
        hook = lin.register_forward_hook(lambda mod, inp, out: captured.update(z=inp[0].detach(), out=out.detach()))
        with torch.no_grad():
            pooled = pooled_features(model, x).float()
            torch.manual_seed(1234)
            logits_a = model(x).float()
            za = captured["z"].float()
            torch.manual_seed(1234)
            logits_b = model(x).float()
            zb = captured["z"].float()
            torch.manual_seed(4321)
            model(x)
            zc = captured["z"].float()
        kept = za != 0
        scaled = pooled / (1 - p)
        frac = 1 - kept.float().mean().item()
        n_el = za.numel()
        sd = math.sqrt(n_el * p * (1 - p)) / n_el
        add(f"{arm}: classifier input = pooled features with a fraction {p:g} set to zero and the rest scaled by 1/(1-p) "
            f"(inverted dropout, float32 tolerance {LOSS_TOL:g})",
            abs(frac - p) <= 4 * sd + 1.0 / n_el and torch.allclose(za[kept], scaled[kept], rtol=LOSS_TOL, atol=LOSS_TOL),
            f"dropped fraction {frac:.4f} (expected {p:g} +- {4 * sd:.4f})")
        indep = za @ lin.weight.float().T + lin.bias.float()
        add(f"{arm}: logits = independent linear map of the dropped-out features (tolerance {LOSS_TOL:g})",
            float((logits_a - indep).abs().max()) <= LOSS_TOL, f"max diff {float((logits_a - indep).abs().max()):.2e}")
        add(f"{arm}: train mode is stochastic (another seed gives another mask) and reproducible (same seed, same mask)",
            torch.equal(za, zb) and torch.equal(logits_a, logits_b) and not torch.equal(za, zc))
        # --- eval mode: identity, equal to p = 0 with the same weights, no MC dropout ----------------------------------------------------
        model.eval()
        ref_model.load_state_dict(model.state_dict(), strict=True)  # same weights and normalisation statistics
        ref_model.eval()
        with torch.no_grad():
            pooled = pooled_features(model, x).float()
            e1, e2, e0 = model(x).float(), model(x).float(), ref_model(x).float()
            ze = captured["z"].float()
        hook.remove()
        add(f"{arm}: eval mode is the identity: deterministic, classifier input = pooled features, logits equal to the p = 0 model "
            "with the same weights (tolerance 1e-5)",
            torch.equal(e1, e2) and float((e1 - e0).abs().max()) <= LOSS_TOL and torch.allclose(ze, pooled, atol=LOSS_TOL, rtol=LOSS_TOL),
            f"max |p model - p=0 model| = {float((e1 - e0).abs().max()):.2e}")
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
            add(f"{arm}: {label} training step: loss = independent float32 cross-entropy of the dropped-out features (tolerance {tol:g}), "
                "gradient finite and non-zero",
                abs(loss.item() - ref) <= tol and all(torch.isfinite(g).all() for g in grads) and norm > 0,
                f"{loss.item():.7f} vs {ref:.7f}, grad norm {norm:.3f}{'' if use_amp or label == 'float32' else ' (no CUDA: float32)'}")
        hook.remove()
        if device.type == "cuda":
            state = torch.get_rng_state()
            with torch.no_grad(), autocast_ctx(device, amp):
                model(x)
            add(f"{arm}: dropout on the GPU leaves the CPU random stream (data order, augmentation) untouched",
                torch.equal(state, torch.get_rng_state()))
        if mixing:
            prm = p4.PARAMS["cutmix"]
            m1 = BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"])
            m2 = BatchMixer("cutmix", prm["alpha"], prm["prob"], num_classes, cfg["seed"])
            draws_a, draws_b = [], []
            for _ in range(20):
                o, mi = m1(x, y)
                draws_a.append((o.sum().item(), None if mi is None else (mi[0].tolist(), mi[1])))
                with torch.no_grad():
                    model(x[:2])  # a dropout forward between the draws must not change the mixing stream
                o, mi = m2(x, y)
                draws_b.append((o.sum().item(), None if mi is None else (mi[0].tolist(), mi[1])))
            add(f"{arm}: dropout does not change the CutMix stream (20 draws identical with and without dropout forwards in between)", draws_a == draws_b)
        # --- validation: deterministic, hard labels, logits output -------------------------------------------------------------------
        val_loss, y_true, y_pred, probs, logits_np = predict(model, d.val_loader, device, nn.CrossEntropyLoss(), amp, return_logits=True)
        _, _, y_pred2, _, logits_np2 = predict(model, d.val_loader, device, nn.CrossEntropyLoss(), amp, return_logits=True)
        n_val = len(d.val_df)
        add(f"{arm}: validation is deterministic (two passes identical: no MC dropout)", np.array_equal(logits_np, logits_np2) and np.array_equal(y_pred, y_pred2))
        add(f"{arm}: validation logits [n_val, K] float32, finite, softmax = probabilities, argmax = predictions",
            logits_np.shape == (n_val, num_classes) and logits_np.dtype == np.float32 and np.isfinite(logits_np).all()
            and np.allclose(softmax64(logits_np), probs, atol=1e-6) and np.array_equal(logits_np.argmax(1), y_pred), f"{logits_np.shape}")
        add(f"{arm}: validation loss = hard-label NLL of the logits (tolerance 1e-5)",
            abs(val_loss - negative_log_likelihood(logits_np, y_true)) <= 1e-5, f"{val_loss:.7f}")
        m = calibration_metrics(logits_np, y_true)
        add(f"{arm}: calibration metrics computable from the validation logits and hard labels", all(math.isfinite(m[k]) for k in ("ece", "nll", "brier")),
            {k: round(m[k], 4) for k in ("ece", "nll", "brier")})
        del model

    # speed (reported, not judged): a few training steps with p = 0 and with the largest p
    cfg, d = data[arms[-1]]
    x, y = next(iter(d.train_loader))
    x, y = x.to(device), y.to(device)
    timing = {}
    for label, model_cfg in (("p 0", {**cfg["model"], "dropout": 0.0}), (f"p {p4do.DROPOUT[arms[-1]]:g}", cfg["model"])):
        model = build_model(model_cfg, num_classes).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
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
        timing[label] = (time.perf_counter() - t0) / 5
    print(f"seconds per step (batch {x.size(0)}): {timing}")

    status = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"overall": status, "model": args.model, "device": describe_device(device), "seconds_per_step": timing,
                                    "tolerances": {"float32": LOSS_TOL, "float16_autocast_step": AMP_TOL}, "checks": checks}, indent=2))
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} pre-flight checks PASS -> {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
