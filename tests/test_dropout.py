"""Phase 4c: the classifier dropout of the timm backbones (EfficientNet-B0, ConvNeXt-Tiny) - configuration, placement, scaling,
train / eval behaviour, reproducibility, stochastic depth, checkpoints, baseline compatibility and mixed precision (CPU)."""
import importlib.util
import inspect
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from plant_seedlings.models import build_model
from plant_seedlings.models.factory import get_classifier_dropout

from conftest import REPO_ROOT

TAGS = {"efficientnet_b0": "efficientnet_b0.ra_in1k", "convnext_tiny": "convnext_tiny.fb_in1k"}
MODELS = list(TAGS)
ARCHIVE = REPO_ROOT / "results/phase4_do/preparation/code_before_phase4c/src/plant_seedlings/models/factory.py"


def cfg(model, p=None, **kw):
    c = {"name": model, "timm_name": TAGS[model], "pretrained": False, **kw}
    if p is not None:
        c["dropout"] = p
    return c


def make(model, p=None, seed=0):
    torch.manual_seed(seed)
    return build_model(cfg(model, p), 12)


def classifier(m):
    return m.head.fc if hasattr(m, "head") else m.classifier


def capture(m):
    store = {}
    classifier(m).register_forward_hook(lambda mod, inp, out: store.update(z=inp[0].detach().clone()))
    return store


def pooled(model, x):
    """The classifier input WITHOUT dropout, in the model's CURRENT mode (train mode: batch statistics of BatchNorm, as in the
    dropped-out forward): the functional rate is set to 0 and every nn.Dropout is put in eval mode for this one forward only."""
    rate, drops = model.drop_rate, [d for d in model.modules() if isinstance(d, nn.Dropout)]
    states = [d.training for d in drops]
    model.drop_rate = 0.0
    for d in drops:
        d.eval()
    try:
        with torch.no_grad():
            return model.forward_head(model.forward_features(x), pre_logits=True)
    finally:
        model.drop_rate = rate
        for d, s in zip(drops, states):
            d.train(s)


X = torch.randn(4, 3, 64, 64, generator=torch.Generator().manual_seed(3))


# --------------------------------------------------------------------------- configuration
@pytest.mark.parametrize("value, want", [(None, 0.0), (0, 0.0), (0.0, 0.0), (0.2, 0.2), (0.4, 0.4), (0.999, 0.999)])
def test_valid_probabilities(value, want):
    c = {} if value is None else {"dropout": value}
    p = get_classifier_dropout(c)
    assert p == want and type(p) is float


@pytest.mark.parametrize("value", [True, False, None, "0.2", -0.1, 1.0, 1.5, float("nan"), float("inf"), -float("inf"), [0.2]])
def test_invalid_probabilities_are_refused(value):
    with pytest.raises(ValueError, match="model.dropout"):
        get_classifier_dropout({"dropout": value})
    with pytest.raises(ValueError, match="model.dropout"):
        build_model({**cfg("convnext_tiny"), "dropout": value}, 12)


# --------------------------------------------------------------------------- placement, no duplicate, no stochastic depth
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("p", [0.0, 0.2, 0.4])
def test_exactly_one_classifier_dropout_at_the_architectures_own_position(model, p):
    m = make(model, p)
    active = [(n, d.p) for n, d in m.named_modules() if isinstance(d, nn.Dropout) and d.p > 0]
    assert m.drop_rate == p
    if model == "convnext_tiny":
        assert active == ([("head.drop", p)] if p else [])
        names = [n for n, _ in m.head.named_children()]
        assert names.index("drop") == names.index("fc") - 1  # dropout directly before the final linear layer
    else:
        assert active == []  # functional dropout only, nothing stacked
        src = inspect.getsource(type(m).forward_head)
        assert "F.dropout(x, p=self.drop_rate, training=self.training)" in src
        assert src.index("global_pool") < src.index("F.dropout") < src.index("self.classifier(x)")
    assert sum(type(d).__name__ == "DropPath" for d in m.modules()) == 0  # stochastic depth stays off


@pytest.mark.parametrize("model", MODELS)
def test_no_other_dropout_or_drop_path_changes_with_p(model):
    a, b = make(model, 0.0), make(model, 0.4)
    other = lambda m: [(n, type(d).__name__, getattr(d, "p", None)) for n, d in m.named_modules()  # noqa: E731
                       if ("Drop" in type(d).__name__ and n != "head.drop")]
    assert other(a) == other(b)


# --------------------------------------------------------------------------- behaviour
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("p", [0.2, 0.4])
def test_train_mode_zeroes_a_fraction_p_and_scales_the_rest_by_one_over_one_minus_p(model, p):
    m = make(model, p).train()
    store = capture(m)
    ref = pooled(m, X)
    big = torch.cat([X] * 8)
    with torch.no_grad():
        torch.manual_seed(5)
        logits = m(X)
    z = store["z"]
    kept = z != 0
    assert torch.allclose(z[kept], ref[kept] / (1 - p), rtol=1e-5, atol=1e-6)
    assert torch.allclose(logits, z @ classifier(m).weight.T + classifier(m).bias, atol=1e-5)
    with torch.no_grad():
        torch.manual_seed(6)
        m(big)
    frac = (store["z"] == 0).float().mean().item()
    n = store["z"].numel()
    assert abs(frac - p) < 4 * math.sqrt(p * (1 - p) / n)


@pytest.mark.parametrize("model", MODELS)
def test_train_mode_is_stochastic_and_reproducible_under_a_seed(model):
    m = make(model, 0.4).train()
    with torch.no_grad():
        torch.manual_seed(1)
        a = m(X)
        torch.manual_seed(1)
        b = m(X)
        torch.manual_seed(2)
        c = m(X)
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.parametrize("model", MODELS)
def test_eval_mode_is_the_identity_and_equals_the_p0_model_with_the_same_weights(model):
    m, m0 = make(model, 0.4), make(model, 0.0, seed=1)
    m0.load_state_dict(m.state_dict(), strict=True)
    m.eval(), m0.eval()
    store = capture(m)
    with torch.no_grad():
        a, b, c = m(X), m(X), m0(X)
    assert torch.equal(a, b) and torch.allclose(a, c, atol=0, rtol=0)
    assert torch.allclose(store["z"], pooled(m, X))


def test_p0_train_mode_has_no_randomness_in_the_head():
    m = make("convnext_tiny", 0.0).train()  # LayerNorm only: no batch statistics, so train = eval without dropout
    with torch.no_grad():
        torch.manual_seed(1)
        a = m(X)
        torch.manual_seed(2)
        b = m(X)
    assert torch.equal(a, b)


# --------------------------------------------------------------------------- checkpoints and baseline compatibility
@pytest.mark.parametrize("model", MODELS)
def test_checkpoints_are_interchangeable_between_probabilities(model):
    sd = {p: make(model, p).state_dict() for p in (0.0, 0.2, 0.4)}
    assert list(sd[0.0]) == list(sd[0.2]) == list(sd[0.4])
    assert all(torch.equal(sd[0.0][k], sd[0.4][k]) for k in sd[0.0])  # same seed: same initialisation, dropout has no parameters
    target = make(model, 0.2, seed=9)
    target.load_state_dict(sd[0.0], strict=True)


def _archived_factory():
    spec = importlib.util.spec_from_file_location("factory_before_phase4c", ARCHIVE,
                                                  submodule_search_locations=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "plant_seedlings.models"
    spec.loader.exec_module(mod)
    return mod


needs_archive = pytest.mark.skipif(not ARCHIVE.is_file(), reason="archive of the pre-Phase-4c factory not in this copy (Kaggle overlay)")


@needs_archive
def test_the_archived_factory_is_the_phase4b_snapshot_version():
    import hashlib
    import json
    snap = json.loads((REPO_ROOT / "results/phase4_ls/preparation/files_before_the_runs_sha256.json").read_text())
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == snap["src/plant_seedlings/models/factory.py"]


@needs_archive
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("p", [None, 0.0, 0.2, 0.4])
def test_construction_is_identical_to_the_archived_factory(model, p):
    old = _archived_factory()
    torch.manual_seed(0)
    a = old.build_model(cfg(model, p), 12)
    b = make(model, p)
    assert repr(a) == repr(b) and a.drop_rate == b.drop_rate
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    a.train(), b.train()
    with torch.no_grad():
        torch.manual_seed(4)
        ya = a(X)
        torch.manual_seed(4)
        yb = b(X)
    assert torch.equal(ya, yb)


# --------------------------------------------------------------------------- mixed precision
@pytest.mark.parametrize("model", MODELS)
def test_autocast_forward_backward_with_dropout(model):
    m = make(model, 0.4).train()
    y = torch.arange(4) % 12
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    m = m.to(device)
    store = capture(m)
    with torch.autocast(device_type=device, dtype=dtype):
        torch.manual_seed(3)
        logits = m(X.to(device))
        loss = F.cross_entropy(logits, y.to(device))
    loss.backward()
    lin = classifier(m)
    ref = F.cross_entropy(store["z"].float() @ lin.weight.float().T + lin.bias.float(), y.to(device))
    assert torch.isfinite(loss) and abs(loss.item() - ref.item()) <= (2e-3 if dtype == torch.float16 else 3e-2)
    assert all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)
