import pytest
import torch
from PIL import Image

from plant_seedlings.data.transforms import (
    build_eval_transform,
    build_train_transform,
    build_transforms,
    is_deterministic,
)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


@pytest.fixture
def image():
    torch.manual_seed(0)
    arr = (torch.rand(50, 60, 3) * 255).byte().numpy()
    return Image.fromarray(arr)


def test_eval_transform_is_deterministic(image):
    tf = build_eval_transform(32, MEAN, STD)
    assert is_deterministic(tf)
    assert torch.equal(tf(image), tf(image))
    assert tf(image).shape == (3, 32, 32)


def test_train_transform_is_random(image):
    tf = build_train_transform(32, MEAN, STD, {"policy": "standard", "rotation_degrees": 180})
    assert not is_deterministic(tf)
    outs = [tf(image) for _ in range(5)]
    assert outs[0].shape == (3, 32, 32)
    assert any(not torch.equal(outs[0], o) for o in outs[1:])


def test_policy_none_has_no_augmentation():
    assert is_deterministic(build_train_transform(32, MEAN, STD, {"policy": "none"}))


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        build_train_transform(32, MEAN, STD, {"policy": "magic"})


def test_build_transforms_eval_never_augmented(smoke_cfg):
    smoke_cfg["augmentation"]["policy"] = "standard"
    _, eval_tf = build_transforms(smoke_cfg)
    assert is_deterministic(eval_tf)
