import pytest
import torch

from plant_seedlings.models import SimpleCNN, available_models, build_model, count_parameters


@pytest.mark.parametrize("size", [32, 64, 224])
def test_simple_cnn_output_shape(size):
    model = SimpleCNN(num_classes=12).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 12)
    assert torch.isfinite(out).all()


def test_factory_builds_registered_model():
    assert "simple_cnn" in available_models()
    model = build_model({"name": "simple_cnn", "dropout": 0.1}, num_classes=5)
    assert model(torch.randn(1, 3, 32, 32)).shape == (1, 5)
    assert count_parameters(model) > 0


def test_factory_unknown_model():
    with pytest.raises(KeyError):
        build_model({"name": "does_not_exist"}, num_classes=12)


def test_gradients_reach_all_parameters():
    model = SimpleCNN(num_classes=12)
    loss = torch.nn.functional.cross_entropy(model(torch.randn(4, 3, 32, 32)), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_resnet18_registered_and_shape():
    assert "resnet18" in available_models()
    model = build_model({"name": "resnet18", "pretrained": False}, num_classes=12).eval()  # no download
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).shape == (2, 12)
    assert 11_100_000 < count_parameters(model) < 11_300_000  # 11.18 M with a 12-class head


def test_resnet18_pretrained_flag_and_weight_tag_are_forwarded(monkeypatch):
    import timm

    calls = []
    monkeypatch.setattr(timm, "create_model", lambda name, **kw: calls.append((name, kw)) or torch.nn.Linear(1, 1))
    build_model({"name": "resnet18", "pretrained": True, "timm_name": "resnet18.a1_in1k", "dropout": 0.1}, 12)
    build_model({"name": "resnet18"}, 12)  # default: random weights, never silently pretrained
    assert calls[0] == ("resnet18.a1_in1k", {"pretrained": True, "num_classes": 12, "drop_rate": 0.1})
    assert calls[1][1]["pretrained"] is False


def test_phase2_configs_differ_only_in_model_and_lr():
    from plant_seedlings.config import load_config
    from conftest import REPO_ROOT

    a, b = (load_config(REPO_ROOT / "configs" / "phase2" / f"{n}.yaml") for n in ("e1_simple_cnn", "e2_resnet18"))
    for k in ("model", "experiment_name"):
        a.pop(k), b.pop(k)
    a["train"].pop("lr"), b["train"].pop("lr")
    assert a == b
    assert a["data"]["expected_split_fingerprint"] == "d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1"
    assert a["data"]["require_existing_split"] is True and a["train"]["epochs"] == 30


@pytest.mark.parametrize("name,low,high", [("efficientnet_b0", 4_000_000, 4_100_000), ("convnext_tiny", 27_700_000, 27_900_000)])
def test_phase2b_backbones_registered_and_shape(name, low, high):
    assert name in available_models()
    model = build_model({"name": name, "pretrained": False}, num_classes=12).eval()  # no download
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).shape == (2, 12)
    assert low < count_parameters(model) < high


def test_phase2b_configs_pin_weights_and_match_e2_conditions():
    from plant_seedlings.config import load_config
    from conftest import REPO_ROOT

    cfgs = {n: load_config(REPO_ROOT / "configs" / "phase2" / f"{n}.yaml")
            for n in ("e2_resnet18", "e3_efficientnet_b0", "e4_convnext_tiny")}
    assert cfgs["e3_efficientnet_b0"]["model"]["timm_name"] == "efficientnet_b0.ra_in1k"
    assert cfgs["e4_convnext_tiny"]["model"]["timm_name"] == "convnext_tiny.fb_in1k"
    ref = cfgs.pop("e2_resnet18")
    for k in ("model", "experiment_name"):
        ref.pop(k)
    ref["train"].pop("lr")
    for name, c in cfgs.items():
        assert c["model"]["pretrained"] is True and c["model"]["dropout"] == 0.0, name
        for k in ("model", "experiment_name"):
            c.pop(k)
        c["train"].pop("lr")
        assert c == ref, name


def test_probe_runs_on_cpu_for_every_phase2_config():
    from plant_seedlings.config import load_config
    from plant_seedlings.training.probe import probe_model
    from conftest import REPO_ROOT

    cfg = load_config(REPO_ROOT / "configs" / "phase2" / "e3_efficientnet_b0.yaml")
    cfg["data"]["image_size"], cfg["train"]["batch_size"] = 32, 2
    r = probe_model(cfg, steps=3, warmup=1, device="cpu")
    assert r["model"] == "efficientnet_b0" and r["step_seconds"] > 0 and r["peak_memory_gb"] is None
