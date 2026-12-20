"""Batch-level MixUp and CutMix (Phase 4). Training only: validation and inference never see a mixed image.

For a batch of images x with labels y and a random partner order pi (a permutation of the batch, as in both papers'
reference implementations, one lambda and one partner order per batch):

mixup    lambda ~ Beta(a, a);   x~ = lambda * x + (1 - lambda) * x[pi]                      (Zhang et al., 2018)
cutmix   lambda ~ Beta(a, a);   a box with area share 1 - lambda (side sqrt(1 - lambda) of the image side, centre
         uniform, clipped to the image) of x is replaced by the same box of x[pi]; lambda is then set to the exact
         pixel share that stayed:  lambda = 1 - box area / image area                       (Yun et al., 2019)

Both use the target  t = lambda * onehot(y) + (1 - lambda) * onehot(y[pi])  and the soft-target cross-entropy
-sum_k t_k log softmax(z)_k, which equals lambda * CE(z, y) + (1 - lambda) * CE(z, y[pi]). A batch that is not mixed
(probability `prob` < 1) is trained with the unchanged training criterion on hard labels.

Randomness: every decision of a run (mix or not, lambda, partner order, box centre) comes from one numpy Generator seeded
with `seed + MIXING_SEED_OFFSET`. It does not touch the global generators, the data loader, the augmentation or the weight
initialisation, so a run with mixing sees the same images, augmentations and initial weights as the baseline of the same
seed. With `prob = 0` the training step is identical to the baseline step.

Training accuracy of a mixed batch counts lambda * [pred = y] + (1 - lambda) * [pred = y[pi]]; training loss and
accuracy of mixed batches are therefore not comparable with the baseline. Early stopping, checkpoint selection and every
reported metric use the unmixed validation set exactly as before.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("none", "mixup", "cutmix")
MIXING_SEED_OFFSET = 200_017  # keeps the stream apart from the sampler (100_003) and from the data-loader seeds
STATS_FIELDS = ["epoch", "batches", "mixed_batches", "mean_lambda", "mean_minor_share"]


def get_mixing(cfg: dict) -> dict:
    """The validated `mixing` section of a resolved config. Configs without the key (Phases 1-3) mean "none"."""
    section = dict(cfg.get("mixing") or {})
    unknown = set(section) - {"method", "alpha", "prob"}
    if unknown:
        raise ValueError(f"Unknown mixing keys {sorted(unknown)}; supported: method, alpha, prob")
    method = section.get("method") or "none"
    if method not in METHODS:
        raise ValueError(f"Unknown mixing method {method!r}; expected one of {METHODS}")
    if method == "none":
        if set(section) - {"method"}:
            raise ValueError("mixing.alpha / mixing.prob need method mixup or cutmix")
        return {"method": "none"}
    try:
        alpha, prob = float(section["alpha"]), float(section["prob"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"mixing.method {method} needs numeric alpha and prob") from e
    if not (math.isfinite(alpha) and alpha > 0):
        raise ValueError(f"mixing.alpha must be a positive number, got {alpha}")
    if not (0.0 < prob <= 1.0):
        raise ValueError(f"mixing.prob must lie in (0, 1], got {prob}")
    # one change at a time: MixUp / CutMix is never combined with the other regularisers of the study
    if (cfg.get("balancing") or {}).get("strategy", "none") != "none":
        raise ValueError("MixUp / CutMix is not combined with class balancing")
    if float(cfg.get("train", {}).get("label_smoothing", 0.0) or 0.0) != 0.0:
        raise ValueError("MixUp / CutMix is not combined with label smoothing")
    return {"method": method, "alpha": alpha, "prob": prob}


def mixed_targets(targets_a: torch.Tensor, targets_b: torch.Tensor, lam: float, num_classes: int) -> torch.Tensor:
    """Soft target lam * onehot(a) + (1 - lam) * onehot(b), float32, one row per image."""
    one_hot = lambda t: F.one_hot(t, num_classes).to(torch.float32)  # noqa: E731
    return lam * one_hot(targets_a) + (1.0 - lam) * one_hot(targets_b)


def soft_target_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of -sum_k t_k log softmax(z)_k, computed in float32 (also under AMP)."""
    return -(soft_targets * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()


def cutmix_box(height: int, width: int, lam: float, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """(y1, y2, x1, x2) of the pasted box: side = sqrt(1 - lam) * image side, uniform centre, clipped to the image."""
    ratio = math.sqrt(1.0 - lam)
    cut_h, cut_w = int(height * ratio), int(width * ratio)
    cy, cx = int(rng.integers(height)), int(rng.integers(width))
    y1, y2 = int(np.clip(cy - cut_h // 2, 0, height)), int(np.clip(cy + cut_h // 2, 0, height))
    x1, x2 = int(np.clip(cx - cut_w // 2, 0, width)), int(np.clip(cx + cut_w // 2, 0, width))
    return y1, y2, x1, x2


class BatchMixer:
    """Draws the mixing decisions of a run and mixes batches on whatever device the images are on."""

    def __init__(self, method: str, alpha: float, prob: float, num_classes: int, seed: int):
        if method not in ("mixup", "cutmix"):
            raise ValueError(f"BatchMixer needs mixup or cutmix, got {method!r}")
        if not (alpha > 0 and 0.0 <= prob <= 1.0):
            raise ValueError("alpha must be positive and prob in [0, 1]")
        self.method, self.alpha, self.prob, self.num_classes = method, float(alpha), float(prob), int(num_classes)
        self.rng = np.random.default_rng(int(seed) + MIXING_SEED_OFFSET)
        self.start_epoch()

    def start_epoch(self) -> None:
        self._batches, self._lams = 0, []

    def __call__(self, images: torch.Tensor, targets: torch.Tensor):
        """images [B, C, H, W], targets [B] (long). Returns (images, None) for an unmixed batch and
        (mixed images, (partner targets, lambda)) for a mixed one; the input tensor is never modified."""
        self._batches += 1
        # the decision is always drawn first, so the stream does not depend on the outcome of earlier decisions' branches
        if not self.rng.random() < self.prob:
            return images, None
        lam = float(self.rng.beta(self.alpha, self.alpha))
        order = torch.as_tensor(self.rng.permutation(images.size(0)), device=images.device)
        if self.method == "mixup":
            mixed = lam * images + (1.0 - lam) * images[order]
        else:
            y1, y2, x1, x2 = cutmix_box(images.size(2), images.size(3), lam, self.rng)
            mixed = images.clone()
            mixed[:, :, y1:y2, x1:x2] = images[order][:, :, y1:y2, x1:x2]
            lam = 1.0 - (y2 - y1) * (x2 - x1) / (images.size(2) * images.size(3))  # exact pixel share of the original
        self._lams.append(lam)
        return mixed, (targets[order], lam)

    def loss(self, logits, targets, partner, lam):
        return soft_target_cross_entropy(logits, mixed_targets(targets, partner, lam, self.num_classes))

    @staticmethod
    def correct(logits, targets, partner, lam) -> float:
        pred = logits.argmax(1)
        return lam * (pred == targets).sum().item() + (1.0 - lam) * (pred == partner).sum().item()

    def epoch_stats(self) -> dict:
        lams = self._lams
        return {"batches": self._batches, "mixed_batches": len(lams),
                "mean_lambda": float(np.mean(lams)) if lams else float("nan"),
                "mean_minor_share": float(np.mean([min(x, 1.0 - x) for x in lams])) if lams else float("nan")}
