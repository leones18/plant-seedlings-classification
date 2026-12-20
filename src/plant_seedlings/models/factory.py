"""Model registry: the CNN baseline (`simple_cnn`) and timm backbones (`resnet18`, `efficientnet_b0`,
`convnext_tiny`). timm models are fine-tuned end to end with a fresh `num_classes` head."""
from __future__ import annotations

import math
from typing import Callable

from torch import nn

from .simple_cnn import SimpleCNN

_REGISTRY: dict[str, Callable[..., nn.Module]] = {}


def register(name: str):
    def deco(fn):
        _REGISTRY[name] = fn
        return fn

    return deco


@register("simple_cnn")
def _simple_cnn(num_classes: int, model_cfg: dict) -> nn.Module:
    return SimpleCNN(num_classes=num_classes, dropout=model_cfg.get("dropout", 0.3))


def get_classifier_dropout(model_cfg: dict) -> float:
    """`model.dropout` of a timm backbone = the probability of the architecture's own classifier dropout (timm `drop_rate`;
    EfficientNet: functional dropout after global pooling, ConvNeXt: `head.drop` before `head.fc`). Default 0.0; must be a
    finite number in [0, 1) - bool, None, strings, NaN, infinity, negative values and 1 or more are refused. No layer is added
    and stochastic depth (`drop_path_rate`) is not touched."""
    p = model_cfg.get("dropout", 0.0)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p < 1.0:
        raise ValueError(f"model.dropout must be a finite number in [0, 1), got {p!r}")
    return float(p)


def _timm_backbone(default_name: str):
    """Factory for a timm model. `model.pretrained` (default false) loads the ImageNet weights - this
    downloads them and fails loudly when that is impossible (no silent fallback to random weights).
    `model.timm_name` pins the exact weight tag, `model.dropout` is the classifier drop rate."""
    def build(num_classes: int, model_cfg: dict) -> nn.Module:
        import timm

        return timm.create_model(model_cfg.get("timm_name", default_name),
                                 pretrained=bool(model_cfg.get("pretrained", False)),
                                 num_classes=num_classes, drop_rate=get_classifier_dropout(model_cfg))
    return build


register("resnet18")(_timm_backbone("resnet18.a1_in1k"))
# Phase 2 (E3/E4). The weight tags are pinned in the configs; the defaults here are the pure ImageNet-1k tags
# (convnext_tiny.fb_in1k, not timm's default in12k_ft_in1k, which saw extra pre-training data).
register("efficientnet_b0")(_timm_backbone("efficientnet_b0.ra_in1k"))
register("convnext_tiny")(_timm_backbone("convnext_tiny.fb_in1k"))


def available_models() -> list[str]:
    return sorted(_REGISTRY)


def build_model(model_cfg: dict, num_classes: int) -> nn.Module:
    name = model_cfg["name"]
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Available: {available_models()}")
    return _REGISTRY[name](num_classes, model_cfg)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
