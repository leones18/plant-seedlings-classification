"""Phase 4d: the weight decay as implemented by the unchanged trainer - optimiser type, parameter groups, decoupled update, default value,
learning-rate schedule, gradient scaler, both architectures (CPU). The optimiser code was not changed for Phase 4d; these tests pin what it
does, because the interpretation of the experiment rests on it."""
import copy
import inspect
import math

import pytest
import torch
from torch import nn

from plant_seedlings import phase4wd as p4wd
from plant_seedlings.config import load_config
from plant_seedlings.models import build_model
from plant_seedlings.training import trainer
from plant_seedlings.training.engine import train_one_epoch
from plant_seedlings.training.trainer import build_optimizer, build_scheduler

from conftest import REPO_ROOT

TAGS = {"efficientnet_b0": "efficientnet_b0.ra_in1k", "convnext_tiny": "convnext_tiny.fb_in1k"}
LR = {"efficientnet_b0": 1e-3, "convnext_tiny": 1e-4}
MODELS = list(TAGS)
STEPS = 119  # ceil(3800 / 32)


def train_cfg(model, wd, **kw):
    return {"optimizer": "adamw", "lr": LR[model], "weight_decay": wd, "scheduler": "cosine", "epochs": 30, **kw}


@pytest.fixture(scope="module")
def nets():
    out = {}
    for m, tag in TAGS.items():
        torch.manual_seed(0)
        out[m] = build_model({"name": m, "timm_name": tag, "pretrained": False}, 12)
    return out


def small():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 36, 12))


def set_grads(model, seed=None):
    g = torch.Generator().manual_seed(seed or 0)
    for p in model.parameters():
        p.grad = torch.zeros_like(p) if seed is None else torch.randn(p.shape, generator=g)


# --------------------------------------------------------------------------- what the references used
@pytest.mark.parametrize("model, path", [("efficientnet_b0", "configs/phase4/a2_efficientnet_b0_cutmix.yaml"), ("convnext_tiny", "configs/phase2/e4_convnext_tiny.yaml")])
def test_reference_value_is_explicit_and_not_a_framework_default(model, path):
    cfg = load_config(REPO_ROOT / path)
    assert cfg["train"]["weight_decay"] == 1e-4 == p4wd.REFERENCE_WEIGHT_DECAY[model] and cfg["train"]["optimizer"] == "adamw"
    assert inspect.signature(torch.optim.AdamW).parameters["weight_decay"].default == 1e-2  # PyTorch's default is another value
    assert 'weight_decay=train_cfg.get("weight_decay", 0.0)' in inspect.getsource(trainer.build_optimizer)


# --------------------------------------------------------------------------- groups
@pytest.mark.parametrize("model, wd", [(m, w) for m in MODELS for w in (1e-4, *(p4wd.WEIGHT_DECAY[a] for a in p4wd.arms_of(m)))])
def test_one_group_with_every_trainable_parameter(nets, model, wd):
    net = nets[model]
    opt = build_optimizer(net, train_cfg(model, wd))
    assert p4wd.optimizer_problems(net, opt, wd, LR[model]) == []
    ids = {id(p) for p in opt.param_groups[0]["params"]}
    one_d = [n for n, p in net.named_parameters() if p.ndim <= 1]
    assert one_d and all(id(p) in ids for p in net.parameters())  # bias / normalisation / layer scale are decayed too
    assert any(n.endswith("gamma") for n in one_d) == (model == "convnext_tiny")


def test_the_optimiser_check_detects_every_deviation():
    net = small()
    ok = lambda **kw: torch.optim.AdamW(list(net.parameters()), **{"lr": 1e-3, "weight_decay": 0.05, **kw})  # noqa: E731
    check = lambda o: p4wd.optimizer_problems(net, o, 0.05, 1e-3)  # noqa: E731
    assert check(ok()) == []

    class NotQuiteAdamW(torch.optim.AdamW):
        pass
    for o in (NotQuiteAdamW(net.parameters(), lr=1e-3, weight_decay=0.05), ok(weight_decay=0.01), ok(lr=1e-4), ok(betas=(0.8, 0.999)), ok(eps=1e-6), ok(amsgrad=True), torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0.05),
              torch.optim.SGD(net.parameters(), lr=1e-3, weight_decay=0.05), torch.optim.AdamW(list(net.parameters())[1:], lr=1e-3, weight_decay=0.05),
              torch.optim.AdamW([{"params": [p for p in net.parameters() if p.ndim > 1]}, {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0.0}],
                                lr=1e-3, weight_decay=0.05)):
        assert check(o), o


# --------------------------------------------------------------------------- the update itself
@pytest.mark.parametrize("model, wd", [(m, p4wd.WEIGHT_DECAY[a]) for a, (m, _) in p4wd.ARMS.items()])
def test_zero_gradient_step_multiplies_every_parameter_by_one_minus_lr_wd(nets, model, wd):
    net = copy.deepcopy(nets[model])
    before = [p.detach().clone() for p in net.parameters()]
    buffers = [b.clone() for b in net.buffers()]
    opt = build_optimizer(net, train_cfg(model, wd))
    set_grads(net)
    opt.step()
    for p, b in zip(net.parameters(), before):
        assert torch.allclose(p, b * (1 - LR[model] * wd), rtol=2e-7, atol=1e-12)
    assert all(torch.equal(a, b) for a, b in zip(net.buffers(), buffers))


def test_decay_is_decoupled_from_the_adam_moments_over_several_steps():
    """Against a plain-Python float64 implementation of Loshchilov & Hutter's decoupled update in PyTorch's convention (decay times lr)."""
    wd, lr, (b1, b2), eps = 0.5, 1e-3, (0.9, 0.999), 1e-8
    net = small().double()
    l2 = copy.deepcopy(net)
    opt = build_optimizer(net, {"lr": lr, "weight_decay": wd})
    coupled = torch.optim.Adam(l2.parameters(), lr=lr, weight_decay=wd)
    ref = [p.detach().clone() for p in net.parameters()]
    m, v = [torch.zeros_like(p) for p in ref], [torch.zeros_like(p) for p in ref]
    for t in range(1, 6):
        g_all = [torch.randn(p.shape, generator=torch.Generator().manual_seed(100 * t + i), dtype=torch.float64) for i, p in enumerate(ref)]
        for i, g in enumerate(g_all):
            m[i], v[i] = b1 * m[i] + (1 - b1) * g, b2 * v[i] + (1 - b2) * g * g
            ref[i] = ref[i] - lr * wd * ref[i] - lr * (m[i] / (1 - b1 ** t)) / ((v[i] / (1 - b2 ** t)).sqrt() + eps)
        for model_, o in ((net, opt), (l2, coupled)):
            for p, g in zip(model_.parameters(), g_all):
                p.grad = g.clone()
            o.step()
    assert all(torch.allclose(p, r, rtol=1e-12, atol=1e-14) for p, r in zip(net.parameters(), ref))
    assert any(not torch.allclose(p, r, rtol=1e-6) for p, r in zip(l2.parameters(), ref))  # L2 in the gradient is a different method


def test_missing_weight_decay_key_means_no_decay_not_the_pytorch_default():
    net = small()
    before = [p.detach().clone() for p in net.parameters()]
    opt = build_optimizer(net, {"lr": 1e-3})
    set_grads(net)
    opt.step()
    assert opt.param_groups[0]["weight_decay"] == 0.0 and all(torch.equal(a, b) for a, b in zip(net.parameters(), before))


# --------------------------------------------------------------------------- schedule and cumulative strength
@pytest.mark.parametrize("model", MODELS)
def test_cosine_schedule_matches_the_closed_form_and_scales_the_decay(model):
    wd = 0.5
    net = small().double()
    opt = build_optimizer(net, train_cfg(model, wd))
    sched = build_scheduler(opt, train_cfg(model, wd))
    start, lrs = [p.detach().clone() for p in net.parameters()], []
    set_grads(net)
    for _ in range(30):
        lrs.append(opt.param_groups[0]["lr"])
        for _ in range(3):
            opt.step()
        sched.step()
    assert lrs == pytest.approx([p4wd.cosine_lr(e, LR[model]) for e in range(1, 31)], rel=1e-9)
    assert lrs[0] == LR[model] and 0 < lrs[-1] < 0.01 * LR[model] and opt.param_groups[0]["weight_decay"] == wd
    factor = math.exp(-p4wd.log_shrinkage(lrs, wd, 3))
    assert all(torch.allclose(p, s * factor, rtol=1e-10) for p, s in zip(net.parameters(), start))


def test_cumulative_strength_of_the_planned_arms_and_the_references():
    def percent(model, wd):
        return 100 * (1 - math.exp(-p4wd.log_shrinkage([p4wd.cosine_lr(e, LR[model]) for e in range(1, 31)], wd, STEPS)))
    got = {a: percent(m, p4wd.WEIGHT_DECAY[a]) for a, (m, _) in p4wd.ARMS.items()}
    assert got == pytest.approx({"W1": 8.81, "W2": 60.24, "W3": 8.81, "W4": 60.24}, abs=0.01)
    assert percent("efficientnet_b0", 1e-4) == pytest.approx(0.0184, abs=1e-3) and percent("convnext_tiny", 1e-4) == pytest.approx(0.00184, abs=1e-4)
    for a, b, per_step in (("W1", "W3", 5e-5), ("W2", "W4", 5e-4)):  # matched decay per step of the two architectures
        assert LR["efficientnet_b0"] * p4wd.WEIGHT_DECAY[a] == pytest.approx(per_step) == pytest.approx(LR["convnext_tiny"] * p4wd.WEIGHT_DECAY[b])


# --------------------------------------------------------------------------- inside the training loop
def _epoch(wd, seed=3):
    torch.manual_seed(seed)
    net = small()
    data = [(torch.randn(8, 3, 8, 8), torch.arange(8) % 12) for _ in range(4)]
    opt = build_optimizer(net, {"lr": 1e-2, "weight_decay": wd})
    state = torch.get_rng_state()
    train_one_epoch(net, data, nn.CrossEntropyLoss(), opt, torch.device("cpu"))
    assert torch.equal(state, torch.get_rng_state())  # no random numbers are drawn by optimiser or loop
    return net


def test_training_loop_applies_the_decay_and_zero_decay_is_a_different_run():
    norm = lambda n: sum(float((p.detach() ** 2).sum()) for p in n.parameters())  # noqa: E731
    a, b, c = _epoch(0.0), _epoch(5.0), _epoch(0.0)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), c.parameters()))
    assert norm(b) < 0.9 * norm(a)


def test_a_step_skipped_by_the_gradient_scaler_does_not_decay():
    net = small()
    opt = build_optimizer(net, {"lr": 1e-3, "weight_decay": 0.5})
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    before = [p.detach().clone() for p in net.parameters()]
    for bad in (True, False):
        opt.zero_grad(set_to_none=True)
        scaler.scale(net(torch.randn(4, 3, 8, 8)).sum()).backward()
        if bad:
            next(net.parameters()).grad.fill_(float("inf"))
        scaler.step(opt)
        scaler.update()
        assert all(torch.equal(p, b) for p, b in zip(net.parameters(), before)) == bad


@pytest.mark.parametrize("model", MODELS)
def test_every_parameter_gets_a_gradient_so_every_parameter_is_decayed(nets, model):
    net = copy.deepcopy(nets[model]).train()
    nn.functional.cross_entropy(net(torch.randn(2, 3, 64, 64)), torch.tensor([1, 2])).backward()
    assert not [n for n, p in net.named_parameters() if p.grad is None]


def test_a_single_group_is_required_even_if_every_setting_is_right():
    net = small()
    ps = list(net.parameters())
    opt = torch.optim.AdamW([{"params": ps[:2]}, {"params": ps[2:]}], lr=1e-3, weight_decay=0.05)
    assert p4wd.optimizer_problems(net, opt, 0.05, 1e-3) == ["2 parameter groups instead of 1"]


def test_the_training_loop_uses_the_scaler_path_for_mixed_precision():
    """On CUDA the loop must step through the scaler, which skips non-finite steps (no CUDA here: the calls are recorded with a stand-in)."""
    class Scaler:
        calls = []

        def scale(self, loss):
            self.calls.append("scale")
            return loss

        def step(self, opt):
            self.calls.append("step")  # a skipped step: the optimiser is not called

        def update(self):
            self.calls.append("update")

    class FakeCuda:
        type = "cuda"

    from unittest import mock
    net = small()
    before = [p.detach().clone() for p in net.parameters()]
    data = [(torch.randn(4, 3, 8, 8), torch.arange(4))]
    move = lambda self, *a, **k: self  # noqa: E731
    with mock.patch.object(torch.Tensor, "to", move), mock.patch("plant_seedlings.training.engine.autocast_ctx", lambda *a: __import__("contextlib").nullcontext()):
        train_one_epoch(net, data, nn.CrossEntropyLoss(), build_optimizer(net, {"lr": 1e-3, "weight_decay": 0.5}), FakeCuda(), Scaler(), True)
    assert Scaler.calls == ["scale", "step", "update"] and all(torch.equal(a, b) for a, b in zip(net.parameters(), before))
