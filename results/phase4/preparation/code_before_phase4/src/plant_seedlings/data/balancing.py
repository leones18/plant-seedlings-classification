"""Class balancing (Phase 3). Everything is computed from the **training** partition only.

With n_c training images of class c, N = sum_c n_c and C classes:

weighted_loss     class weight  w_c = N / (C * n_c)  in the training cross-entropy. torch's mean reduction divides by
                  the summed weights of the batch, so a common factor of all w_c cancels; this scaling (sample-weighted
                  mean weight = 1) only makes the numbers readable. Sampling is unchanged (shuffle without replacement).
weighted_sampler  image i is drawn with probability p_i = (1 / n_{y_i}) / sum_j (1 / n_{y_j}) = 1 / (C * n_{y_i}),
                  with replacement, N draws per epoch (same number of steps as without balancing). Every class is
                  expected N / C times per epoch. The loss stays the unweighted cross-entropy.

The two strategies are mutually exclusive by construction (one config key). Validation data, validation order, the
validation loss and all metrics are never affected.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from ..seed import make_generator

STRATEGIES = ("none", "weighted_loss", "weighted_sampler")
# the sampler has its own generator so that its stream is independent of the DataLoader's worker seeds
SAMPLER_SEED_OFFSET = 100_003


def get_strategy(cfg: dict) -> str:
    """`balancing.strategy` of a resolved config. Configs without the key (Phase 1 and 2) mean "none"."""
    section = cfg.get("balancing") or {}
    unknown = set(section) - {"strategy"}
    if unknown:
        raise ValueError(f"Unknown balancing keys {sorted(unknown)}; only 'strategy' is supported")
    strategy = section.get("strategy") or "none"
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown balancing strategy {strategy!r}; expected one of {STRATEGIES}")
    return strategy


def class_counts(labels, num_classes: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size == 0 or labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError(f"labels must be non-empty and lie in [0, {num_classes})")
    counts = np.bincount(labels, minlength=num_classes)
    if (counts == 0).any():
        raise ValueError(f"classes without training images: {np.flatnonzero(counts == 0).tolist()}")
    return counts


def inverse_frequency_weights(counts) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    if (counts <= 0).any():
        raise ValueError("every class needs at least one training image")
    return counts.sum() / (len(counts) * counts)


def sample_weights(labels, num_classes: int) -> np.ndarray:
    counts = class_counts(labels, num_classes)
    return 1.0 / counts[np.asarray(labels, dtype=np.int64)]


def make_weighted_sampler(labels, num_classes: int, seed: int) -> WeightedRandomSampler:
    weights = torch.as_tensor(sample_weights(labels, num_classes), dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True,
                                 generator=make_generator(seed + SAMPLER_SEED_OFFSET))


def expected_unique_fraction(counts, num_samples: int | None = None) -> np.ndarray:
    """Expected share of a class's images drawn at least once in one epoch of weighted sampling."""
    counts = np.asarray(counts, dtype=np.float64)
    draws = counts.sum() if num_samples is None else num_samples
    return 1.0 - (1.0 - 1.0 / (len(counts) * counts)) ** draws


def balancing_info(strategy: str, labels, class_names: list[str]) -> dict:
    """What a run uses, for `balancing.json`: training counts and the weights / sampling expectation."""
    counts = class_counts(labels, len(class_names))
    n, c = int(counts.sum()), len(counts)
    info = {"strategy": strategy, "computed_from": "training partition", "n_train": n,
            "class_counts": {name: int(k) for name, k in zip(class_names, counts)}}
    if strategy == "weighted_loss":
        info["formula"] = "w_c = N / (C * n_c), torch CrossEntropyLoss(weight=w), mean reduction"
        info["class_weights"] = {name: float(w) for name, w in zip(class_names, inverse_frequency_weights(counts))}
    elif strategy == "weighted_sampler":
        info["formula"] = "p_i = 1 / (C * n_{y_i}), with replacement, N draws per epoch"
        info["num_samples_per_epoch"] = n
        info["sampler_seed_offset"] = SAMPLER_SEED_OFFSET
        info["expected_draws_per_class"] = n / c
        info["expected_unique_fraction"] = {name: float(u) for name, u in zip(class_names, expected_unique_fraction(counts))}
    return info
