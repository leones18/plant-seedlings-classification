"""Pre-flight checks for Phase 3 on the real data, before any run: class counts and weights, sampler behaviour,
unchanged validation data, and one forward/backward pass per balancing strategy. Trains nothing and writes no model.

    python scripts/phase3_preflight.py --out outputs_p3/preflight.json [--model efficientnet_b0|convnext_tiny]
        [--baseline-runs <phase-2 runs dir>] [--device cuda]
        [--set data.train_dir=... --set data.num_workers=0]      # overrides apply to all three configs

With --baseline-runs the resolved config of every balanced run (seeds 0-2) is compared with the config the baseline
run of the same seed was trained with.

Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import RandomSampler, SequentialSampler, WeightedRandomSampler

from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.data.balancing import expected_unique_fraction, inverse_frequency_weights, make_weighted_sampler
from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.data.transforms import RANDOM_TRANSFORMS
from plant_seedlings.device import describe_device, get_device
from plant_seedlings.models import build_model
from plant_seedlings.phase3 import ARCHITECTURES, config_differences
from plant_seedlings.seed import set_seed
from plant_seedlings.training.engine import autocast_ctx
from plant_seedlings.training.trainer import build_criterion

SIM_EPOCHS = 50
FLOAT32_TOL = 1e-5  # training criterion on float32 logits against the independent reference
# Under mixed precision the per-sample log-probabilities are float16. Rounding to the nearest float16 moves a value below
# 8 by at most 2^-9 = 0.00195, so a (weighted) batch mean of such losses is within that of the exact value (an untrained
# 12-class head gives losses around 4.5). Single losses of 8 or more may round by up to 2^-8; because the errors have
# random signs, their batch mean stays far below the bound. The largest per-sample loss is printed with the check.
AMP_TOL = 2e-3


def check_loss(criterion, logits: torch.Tensor, targets: torch.Tensor, reported: float,
               expected_weights=None) -> list[tuple[str, bool, str]]:
    """Checks one training batch. `reported` is the loss the training step computed (possibly mixed precision),
    `expected_weights` the specified class weights (None = unweighted). The reference is computed here in float32
    without any torch loss function: sum_i w_{y_i} (logsumexp(z_i) - z_{i,y_i}) / sum_i w_{y_i}.
    Returns (name, passed, detail) for: the criterion's weights, its formula in float32, the reported value."""
    z = logits.detach().float()
    classes = z.shape[1]
    w = torch.ones(classes) if expected_weights is None else torch.as_tensor(np.asarray(expected_weights), dtype=torch.float32)
    w = w.to(z.device)
    if criterion.weight is None:
        weights_ok = expected_weights is None
    else:
        weights_ok = (expected_weights is not None and criterion.weight.shape == w.shape
                      and torch.allclose(criterion.weight.float().to(z.device), w, rtol=0, atol=1e-6))
    nll = torch.logsumexp(z, dim=1) - z.gather(1, targets[:, None]).squeeze(1)
    reference = float((w[targets] * nll).sum() / w[targets].sum())
    with torch.no_grad():
        full = float(criterion(z, targets))
    kind = "weighted mean sum(w*nll)/sum(w)" if expected_weights is not None else "unweighted mean nll"
    return [
        ("criterion uses " + ("the specified class weights" if expected_weights is not None else "no class weights"),
         bool(weights_ok), "no weight" if criterion.weight is None else f"weight sum {float(criterion.weight.sum()):.4f}"),
        (f"float32 loss = independent {kind} (tolerance {FLOAT32_TOL:g})", abs(full - reference) <= FLOAT32_TOL,
         f"{full:.7f} vs {reference:.7f}, difference {abs(full - reference):.1e}"),
        (f"training-step loss within {AMP_TOL:g} of the float32 reference", abs(reported - reference) <= AMP_TOL,
         f"{reported:.7f} vs {reference:.7f}, difference {abs(reported - reference):.1e}, "
         f"largest per-sample loss {float(nll.max()):.3f}"),
    ]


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

    root = _bootstrap.REPO_ROOT
    device = get_device(args.device)

    spec = ARCHITECTURES[args.model]
    base, (loss_arm, sampler_arm) = spec["baseline"], spec["arms"]

    def resolve(arm, seed=0):
        # the baseline config carries the sweep default, so its selected rate is set; the balanced configs must have it
        lr = [f"train.lr={spec['lr']}"] if arm == base else []
        return apply_overrides(load_config(root / spec["configs"][arm]), [f"seed={seed}", *lr, *args.set])

    def build(arm, seed=0):
        cfg = resolve(arm, seed)
        if not Path(cfg["data"]["split_dir"]).is_absolute():
            cfg["data"]["split_dir"] = str(root / cfg["data"]["split_dir"])
        set_seed(cfg["seed"])
        return cfg, build_dataloaders(cfg, device)

    for arm in spec["arms"]:
        cfg = resolve(arm)
        add(f"{arm}: model {args.model}, learning rate = selected Phase-2 rate {spec['lr']:g}",
            cfg["model"]["name"] == args.model and cfg["train"]["lr"] == spec["lr"], f"{cfg['model']['name']}, {cfg['train']['lr']:g}")
    if args.baseline_runs:
        for arm in spec["arms"]:
            for seed in (0, 1, 2):
                ref_file = Path(args.baseline_runs) / args.model / f"lr{spec['lr']:g}_seed{seed}" / "config.yaml"
                diff = config_differences(resolve(arm, seed), yaml.safe_load(ref_file.read_text()))
                add(f"{arm} seed {seed}: config equals the Phase-2 run {base} except the balancing strategy",
                    not diff, diff or "no other difference")

    arms = {a: build(a) for a in spec["configs"]}
    cfg0, b0 = arms[base]
    pinned_train = pd.read_csv(Path(cfg0["data"]["split_dir"]) / "train.csv")
    pinned_val = pd.read_csv(Path(cfg0["data"]["split_dir"]) / "val.csv")
    names, n = b0.class_names, len(pinned_train)
    expected_fp = cfg0["data"].get("expected_split_fingerprint")

    # --- split integrity and validation isolation ----------------------------------------------
    for arm, (cfg, d) in arms.items():
        if expected_fp:
            add(f"{arm}: split fingerprint = pinned", d.split_manifest["fingerprint_sha256"] == expected_fp,
                d.split_manifest["fingerprint_sha256"][:16])
        add(f"{arm}: train/val equal the pinned split files, disjoint",
            d.train_df["filepath"].tolist() == pinned_train["filepath"].tolist()
            and d.val_df["filepath"].tolist() == pinned_val["filepath"].tolist()
            and not set(d.train_df["filepath"]) & set(d.val_df["filepath"]), f"{len(d.train_df)} / {len(d.val_df)}")
        val_tf = d.val_loader.dataset.transform.transforms
        add(f"{arm}: validation unchanged (sequential, no random transform, same files as {base})",
            isinstance(d.val_loader.sampler, SequentialSampler)
            and not any(isinstance(t, RANDOM_TRANSFORMS) for t in val_tf)
            and [str(p) for p in d.val_loader.dataset.paths] == [str(p) for p in b0.val_loader.dataset.paths]
            and repr(d.val_loader.dataset.transform) == repr(b0.val_loader.dataset.transform), repr(val_tf[0]))
        add(f"{arm}: training transform identical to {base}",
            repr(d.train_loader.dataset.transform) == repr(b0.train_loader.dataset.transform))
        add(f"{arm}: {len(d.train_loader)} steps per epoch, as {base}", len(d.train_loader) == len(b0.train_loader))

    # --- class frequencies and weights (training partition only) -------------------------------
    counts = pinned_train["label"].value_counts().reindex(names).to_numpy()
    weights = inverse_frequency_weights(counts)
    table = pd.DataFrame({"class": names, "train_count": counts, "class_weight": weights,
                          "sample_probability": 1 / (len(names) * counts),
                          "expected_draws_per_epoch": n / len(names),
                          "expected_unique_fraction": expected_unique_fraction(counts)})
    print(table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    info1 = arms[loss_arm][1].balancing
    add(f"{loss_arm}: class weights = N / (C * n_c) from the training partition",
        np.allclose([info1["class_weights"][c] for c in names], weights)
        and [info1["class_counts"][c] for c in names] == counts.tolist(),
        f"min {weights.min():.4f} max {weights.max():.4f}")
    add("sample-weighted mean class weight = 1", np.isclose((weights * counts).sum() / n, 1.0))

    # --- sampling order ------------------------------------------------------------------------
    s0, s1, s2 = (arms[a][1].train_loader.sampler for a in (base, loss_arm, sampler_arm))
    add(f"{base}/{loss_arm}: shuffling without replacement", isinstance(s0, RandomSampler) and isinstance(s1, RandomSampler)
        and not s1.replacement)
    add(f"{loss_arm}: identical sample order as {base} (same seed)", list(build(base)[1].train_loader.sampler)
        == list(build(loss_arm)[1].train_loader.sampler))
    add(f"{sampler_arm}: WeightedRandomSampler, with replacement, N draws per epoch",
        isinstance(s2, WeightedRandomSampler) and s2.replacement and s2.num_samples == n, f"{s2.num_samples}")
    labels = pinned_train["label_idx"].to_numpy()
    a, b, c = (make_weighted_sampler(labels, len(names), seed) for seed in (0, 0, 1))
    ep_a = [list(a), list(a)]
    add(f"{sampler_arm}: same seed -> identical draws in every epoch", ep_a == [list(b), list(b)])
    add(f"{sampler_arm}: other seed and next epoch -> different draws", list(c) != ep_a[0] and ep_a[0] != ep_a[1])
    add(f"{sampler_arm}: loader uses exactly this seeded sampler", list(build(sampler_arm)[1].train_loader.sampler) == ep_a[0])
    sim = make_weighted_sampler(labels, len(names), 0)
    draws, unique = [], []
    for _ in range(SIM_EPOCHS):
        idx = np.fromiter(sim, dtype=np.int64)
        draws.append(np.bincount(labels[idx], minlength=len(names)))
        unique.append([len(np.unique(idx[labels[idx] == k])) / counts[k] for k in range(len(names))])
        if idx.min() < 0 or idx.max() >= n:
            raise AssertionError("sampler index outside the training partition")
    table["simulated_draws"] = np.mean(draws, axis=0)
    table["simulated_unique_fraction"] = np.mean(unique, axis=0)
    dev = np.abs(table["simulated_draws"] / (n / len(names)) - 1).max()
    add(f"{sampler_arm}: mean draws per class over {SIM_EPOCHS} epochs within 3 % of N / C", dev < 0.03, f"max deviation {dev:.2%}")
    dev_u = np.abs(table["simulated_unique_fraction"] - table["expected_unique_fraction"]).max()
    add(f"{sampler_arm}: unique-image share matches the expectation (0.02)", dev_u < 0.02, f"max deviation {dev_u:.4f}")

    # --- one forward / backward pass per strategy ----------------------------------------------
    amp = device.type == "cuda"
    for arm in spec["arms"]:
        cfg, d = arms[arm]
        set_seed(cfg["seed"])
        model = build_model(cfg["model"], len(names)).to(device).train()
        w = weights if arm == loss_arm else None
        criterion = build_criterion(cfg["train"], w).to(device)
        x, y = next(iter(d.train_loader))
        x, y = x.to(device), y.to(device)
        with autocast_ctx(device, amp):
            logits = model(x)
            loss = criterion(logits, y)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = all(torch.isfinite(g).all() for g in grads)
        norm = float(sum(g.float().norm() ** 2 for g in grads) ** 0.5)
        add(f"{arm}: forward/backward finite, non-zero gradient", bool(torch.isfinite(loss)) and finite and norm > 0,
            f"loss {loss.item():.4f}, grad norm {norm:.3f}, batch {tuple(x.shape)}")
        # the specified weights, recomputed here from the pinned training counts (not with the code under test)
        specified = n / (len(names) * counts.astype(np.float64)) if arm == loss_arm else None
        for name, ok, detail in check_loss(criterion, logits, y, loss.item(), specified):
            add(f"{arm}: {name}", ok, detail)
        del model

    status = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"overall": status, "model": args.model, "device": describe_device(device), "checks": checks,
                               "table": table.to_dict(orient="records")}, indent=2))
    table.to_csv(out.with_suffix(".csv"), index=False)
    print(table[["class", "train_count", "class_weight", "expected_draws_per_epoch", "simulated_draws",
                 "expected_unique_fraction"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} pre-flight checks PASS -> {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
