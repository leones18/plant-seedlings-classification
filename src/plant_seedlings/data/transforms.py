"""Image transforms.

Validation/test transforms are built by a *separate* function that contains
only deterministic operations (resize, tensor conversion, normalisation) - so
augmentation can never leak into evaluation, whatever the train policy is.
"""
from __future__ import annotations

from torchvision import transforms as T

# Transforms that are random by nature; must never appear in an eval pipeline.
RANDOM_TRANSFORMS = (
    T.RandomResizedCrop,
    T.RandomHorizontalFlip,
    T.RandomVerticalFlip,
    T.RandomRotation,
    T.ColorJitter,
    T.RandomApply,
    T.RandomAffine,
    T.RandomCrop,
    T.RandomErasing,
)


def build_eval_transform(image_size: int, mean, std) -> T.Compose:
    return T.Compose(
        [
            T.Resize((image_size, image_size), antialias=True),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def build_train_transform(image_size: int, mean, std, aug_cfg: dict | None = None) -> T.Compose:
    aug_cfg = aug_cfg or {}
    policy = aug_cfg.get("policy", "standard")
    if policy == "none":
        return build_eval_transform(image_size, mean, std)
    if policy != "standard":
        # mixup/cutmix are batch-level and are added in the training loop (phase 5)
        raise ValueError(f"Unknown augmentation policy {policy!r}")

    ops = [
        T.RandomResizedCrop(image_size, scale=tuple(aug_cfg.get("rrc_scale", (0.6, 1.0))), antialias=True),
    ]
    if aug_cfg.get("hflip", True):
        ops.append(T.RandomHorizontalFlip())
    if aug_cfg.get("vflip", True):
        ops.append(T.RandomVerticalFlip())
    deg = aug_cfg.get("rotation_degrees", 0)
    if deg:
        ops.append(T.RandomRotation(deg))
    cj = aug_cfg.get("color_jitter", 0.0)
    if cj:
        ops.append(T.ColorJitter(brightness=cj, contrast=cj, saturation=cj))
    ops += [T.ToTensor(), T.Normalize(mean=mean, std=std)]
    return T.Compose(ops)


def is_deterministic(transform: T.Compose) -> bool:
    return not any(isinstance(t, RANDOM_TRANSFORMS) for t in transform.transforms)


def build_transforms(cfg: dict) -> tuple[T.Compose, T.Compose]:
    d = cfg["data"]
    train_tf = build_train_transform(d["image_size"], d["mean"], d["std"], cfg.get("augmentation"))
    eval_tf = build_eval_transform(d["image_size"], d["mean"], d["std"])
    assert is_deterministic(eval_tf), "evaluation transform must not contain random ops"
    return train_tf, eval_tf
