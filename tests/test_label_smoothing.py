"""Phase 4b: label smoothing (CPU, synthetic data). The target distribution is re-derived here from Szegedy et al. (2016):
q = (1 - epsilon) * t + epsilon / K, applied once to the final target."""
import copy
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from plant_seedlings.calibration import negative_log_likelihood
from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.models import SimpleCNN
from plant_seedlings.seed import set_seed
from plant_seedlings.training import fit, train_one_epoch
from plant_seedlings.training.engine import predict
from plant_seedlings.training.mixing import (
    BatchMixer,
    get_label_smoothing,
    mixed_targets,
    smooth_targets,
    soft_target_cross_entropy,
)
from plant_seedlings.training.trainer import build_criterion

from conftest import SYNTHETIC_CFG
from test_mixing import _toy_loader, restore_global_determinism_flags  # noqa: F401  (autouse fixture of that module)

K = 12


def _naive_smoothed_ce(z, y, eps):
    """-sum_k q_k log p_k with q built element by element in plain python (float64)."""
    total = 0.0
    for row, label in zip(z.tolist(), y.tolist()):
        m = max(row)
        logp = [v - m - math.log(sum(math.exp(w - m) for w in row)) for v in row]
        total += -sum(((1 - eps) * (1.0 if k == label else 0.0) + eps / len(row)) * logp[k] for k in range(len(row)))
    return total / len(y)


# --------------------------------------------------------------------------- the target distribution
@pytest.mark.parametrize("eps", [0.0, 0.05, 0.1, 0.5])
def test_target_is_the_papers_formula_and_sums_to_one(eps):
    y = torch.tensor([0, 3, 11, 5])
    q = smooth_targets(F.one_hot(y, K).float(), eps, K)
    for row, label in zip(q.tolist(), y.tolist()):
        assert sum(row) == pytest.approx(1.0, abs=1e-6)
        assert row[label] == pytest.approx((1 - eps) + eps / K, abs=1e-7)
        assert all(v == pytest.approx(eps / K, abs=1e-7) for k, v in enumerate(row) if k != label)


def test_the_two_epsilons_of_the_study_have_the_documented_true_class_mass():
    onehot = F.one_hot(torch.tensor([2]), K).float()
    assert smooth_targets(onehot, 0.05, K)[0, 2].item() == pytest.approx(0.95 + 0.05 / 12, abs=1e-7)  # 0.954167
    assert smooth_targets(onehot, 0.10, K)[0, 2].item() == pytest.approx(0.90 + 0.10 / 12, abs=1e-7)  # 0.908333


def test_epsilon_zero_is_the_identity_without_any_arithmetic():
    t = torch.rand(4, K)
    assert smooth_targets(t, 0.0, K) is t


@pytest.mark.parametrize("eps", [0.05, 0.1])
def test_smoothing_a_soft_target_keeps_unit_mass_and_is_linear(eps):
    a, b = torch.tensor([1, 2, 3]), torch.tensor([3, 2, 0])
    t = mixed_targets(a, b, 0.7, K)
    q = smooth_targets(t, eps, K)
    assert torch.allclose(q.sum(1), torch.ones(3), atol=1e-6)
    lin = 0.7 * smooth_targets(F.one_hot(a, K).float(), eps, K) + 0.3 * smooth_targets(F.one_hot(b, K).float(), eps, K)
    assert torch.allclose(q, lin, atol=1e-6)  # smoothing the mixed target = mixing the smoothed targets


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5, float("nan"), float("inf"), "x", True, None, [0.1]])
def test_invalid_epsilons_are_rejected_everywhere(bad):
    with pytest.raises(ValueError):
        get_label_smoothing({"train": {"label_smoothing": bad}})
    with pytest.raises(ValueError):
        build_criterion({"label_smoothing": bad})
    with pytest.raises(ValueError):
        BatchMixer("cutmix", 1.0, 0.5, K, seed=0, label_smoothing=bad if isinstance(bad, float) else 2.0)


def test_epsilon_defaults_to_zero_and_accepts_numeric_strings_of_numbers():
    assert get_label_smoothing({}) == 0.0 and get_label_smoothing({"train": {}}) == 0.0
    assert get_label_smoothing({"train": {"label_smoothing": 0}}) == 0.0 and get_label_smoothing({"train": {"label_smoothing": "0.1"}}) == 0.1


# --------------------------------------------------------------------------- loss: hard and soft paths agree
@pytest.mark.parametrize("eps", [0.0, 0.05, 0.1])
def test_hard_label_loss_equals_soft_target_loss_equals_a_naive_python_loss(eps):
    g = torch.Generator().manual_seed(0)
    z, y = torch.randn(64, K, generator=g) * 3, torch.randint(0, K, (64,), generator=g)
    hard = build_criterion({"label_smoothing": eps})(z, y).item()
    soft = soft_target_cross_entropy(z, smooth_targets(F.one_hot(y, K).float(), eps, K)).item()
    naive = _naive_smoothed_ce(z.double(), y, eps)
    assert hard == pytest.approx(naive, abs=1e-5) and soft == pytest.approx(naive, abs=1e-5) and hard == pytest.approx(soft, abs=1e-6)
    # the textbook decomposition H(q', p) = (1 - eps) H(q, p) + eps H(u, p)
    ce, uniform = F.cross_entropy(z, y).item(), (-F.log_softmax(z, 1).mean(1)).mean().item()
    assert soft == pytest.approx((1 - eps) * ce + eps * uniform, abs=1e-5)


def test_epsilon_zero_preserves_the_existing_loss_bit_for_bit():
    z, y = torch.randn(32, K), torch.randint(0, K, (32,))
    assert torch.equal(build_criterion({})(z, y), build_criterion({"label_smoothing": 0.0})(z, y))
    assert torch.equal(build_criterion({})(z, y), nn.CrossEntropyLoss()(z, y))
    t = mixed_targets(y, y.flip(0), 0.3, K)
    assert torch.equal(soft_target_cross_entropy(z, smooth_targets(t, 0.0, K)), soft_target_cross_entropy(z, t))


@pytest.mark.parametrize("eps", [0.05, 0.1])
def test_float16_logits_stay_within_the_documented_amp_tolerance(eps):
    """Under autocast the model emits float16 logits; the criterion (hard path) and our soft path (float32 inside) must
    agree with the float32 reference to the Phase-3 AMP tolerance 2e-3, and with each other much closer."""
    g = torch.Generator().manual_seed(1)
    z32, y = torch.randn(64, K, generator=g) * 3, torch.randint(0, K, (64,), generator=g)
    z16 = z32.half()
    ref = _naive_smoothed_ce(z16.float().double(), y, eps)  # the exact loss of the float16 logits
    hard = build_criterion({"label_smoothing": eps})(z16.float(), y).item()
    soft = soft_target_cross_entropy(z16, smooth_targets(F.one_hot(y, K).float(), eps, K)).item()
    assert abs(soft - ref) < 1e-5 and abs(hard - ref) < 1e-5
    assert abs(soft - _naive_smoothed_ce(z32.double(), y, eps)) < 2e-3


def test_extreme_logits_give_finite_loss_and_gradient():
    for scale in (1e2, 1e4):
        z = (torch.randn(16, K) * scale).requires_grad_()
        y = torch.randint(0, K, (16,))
        for loss in (build_criterion({"label_smoothing": 0.1})(z, y),
                     soft_target_cross_entropy(z, smooth_targets(mixed_targets(y, y.flip(0), 0.4, K), 0.1, K))):
            assert torch.isfinite(loss)
            (g,) = torch.autograd.grad(loss, z, retain_graph=True)
            assert torch.isfinite(g).all()


def test_the_gradient_wrt_the_logits_is_p_minus_q():
    z, y = torch.randn(8, K, dtype=torch.float64, requires_grad=True), torch.randint(0, K, (8,))
    q = smooth_targets(F.one_hot(y, K).double(), 0.1, K)
    (g,) = torch.autograd.grad(-(q * F.log_softmax(z, 1)).sum(1).mean(), z)
    assert torch.allclose(g, (F.softmax(z, 1) - q) / 8, atol=1e-12)


# --------------------------------------------------------------------------- CutMix / MixUp interaction
@pytest.mark.parametrize("method", ["cutmix", "mixup"])
@pytest.mark.parametrize("eps", [0.05, 0.1])
def test_mixed_loss_is_lambda_weighted_smoothed_cross_entropy_applied_once(method, eps):
    g = torch.Generator().manual_seed(2)
    x, y = torch.randn(32, 3, 8, 8, generator=g), torch.randint(0, K, (32,), generator=g)
    z = torch.randn(32, K, generator=g) * 2
    mixer = BatchMixer(method, 1.0, 1.0, K, seed=0, label_smoothing=eps)
    _, (partner, lam) = mixer(x, y)
    got = mixer.loss(z, y, partner, lam).item()
    crit = build_criterion({"label_smoothing": eps})
    want = lam * crit(z, y).item() + (1 - lam) * crit(z, partner).item()
    assert got == pytest.approx(want, abs=1e-5)
    twice = soft_target_cross_entropy(z, smooth_targets(smooth_targets(mixed_targets(y, partner, lam, K), eps, K), eps, K)).item()
    assert abs(got - twice) > 1e-4  # a double smoothing would be a different, detectable loss
    # the total target mass of every row is one
    assert torch.allclose(smooth_targets(mixed_targets(y, partner, lam, K), eps, K).sum(1), torch.ones(32), atol=1e-6)


def test_with_epsilon_zero_the_mixer_is_bitwise_the_phase4_mixer():
    z, y = torch.randn(32, K), torch.randint(0, K, (32,))
    x = torch.randn(32, 3, 8, 8)
    a, b = BatchMixer("cutmix", 1.0, 0.5, K, seed=5), BatchMixer("cutmix", 1.0, 0.5, K, seed=5, label_smoothing=0.0)
    for _ in range(6):
        (xa, ma), (xb, mb) = a(x, y), b(x, y)
        assert torch.equal(xa, xb) and (ma is None) == (mb is None)
        if ma is not None:
            assert torch.equal(a.loss(z, y, *ma), b.loss(z, y, *mb))


def test_smoothing_does_not_touch_the_mixing_random_stream_or_the_images():
    x, y = torch.randn(32, 3, 8, 8), torch.randint(0, K, (32,))
    a, b = BatchMixer("cutmix", 1.0, 0.5, K, seed=5), BatchMixer("cutmix", 1.0, 0.5, K, seed=5, label_smoothing=0.1)
    for _ in range(20):
        (xa, ma), (xb, mb) = a(x, y), b(x, y)
        assert torch.equal(xa, xb) and (ma is None) == (mb is None)
        if ma is not None:
            assert torch.equal(ma[0], mb[0]) and ma[1] == mb[1]


def test_unmixed_cutmix_batches_use_the_smoothed_criterion_on_hard_labels():
    """CutMix with probability 0.5: an unmixed batch is trained with the criterion (hard labels, smoothing eps), a mixed one with the
    soft path; both give the same q convention, so the epoch loss is reproducible from the replayed stream."""
    eps = 0.1
    set_seed(0)
    model = SimpleCNN(num_classes=3, dropout=0.0)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    got = train_one_epoch(model, _toy_loader(), build_criterion({"label_smoothing": eps}), opt, torch.device("cpu"),
                          mixer=BatchMixer("cutmix", 1.0, 0.5, 3, seed=4, label_smoothing=eps))
    replica, total, n = BatchMixer("cutmix", 1.0, 0.5, 3, seed=4), 0.0, 0
    crit = build_criterion({"label_smoothing": eps})
    model.train()
    for x, y in _toy_loader():
        img, mix = replica(x, y)
        with torch.no_grad():
            z = model(img)
        if mix is None:
            total += crit(z, y).item() * len(y)
        else:
            partner, lam = mix
            total += (lam * crit(z, y) + (1 - lam) * crit(z, partner)).item() * len(y)
        n += len(y)
    assert got["loss"] == pytest.approx(total / n, abs=1e-5)


def test_label_smoothing_runs_the_training_step_and_changes_it():
    def one(eps):
        set_seed(0)
        m = SimpleCNN(num_classes=3, dropout=0.0)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        train_one_epoch(m, _toy_loader(), build_criterion({"label_smoothing": eps}), opt, torch.device("cpu"))
        return {k: v.clone() for k, v in m.state_dict().items()}
    a, b, c = one(0.0), one(0.0), one(0.1)
    assert all(torch.equal(a[k], b[k]) for k in a) and any(not torch.equal(a[k], c[k]) for k in a)


# --------------------------------------------------------------------------- logits output
def test_predict_logits_are_optional_and_consistent():
    set_seed(0)
    model = SimpleCNN(num_classes=3, dropout=0.0)
    out4 = predict(model, _toy_loader(), torch.device("cpu"))
    out5 = predict(model, _toy_loader(), torch.device("cpu"), return_logits=True)
    assert len(out4) == 4 and len(out5) == 5
    assert np.array_equal(out4[3], out5[3]) and out5[4].dtype == np.float32
    p = torch.softmax(torch.as_tensor(out5[4]), 1).numpy()
    assert np.allclose(p, out5[3], atol=1e-7) and np.array_equal(out5[4].argmax(1), out5[2])


# --------------------------------------------------------------------------- the complete run
@pytest.fixture(scope="module")
def runs(tmp_path_factory, train_dir):
    root = tmp_path_factory.mktemp("lsruns")
    base = apply_overrides(load_config(SYNTHETIC_CFG), [f"data.train_dir={train_dir}", f"data.split_dir={root / 'splits'}",
                                                         "train.epochs=3", "train.deterministic=true", "device=cpu", "model.pretrained=false",
                                                         "data.num_workers=0", f"output.root={root / 'out'}", "seed=3", "data.require_existing_split=false"])
    cm = {"method": "cutmix", "alpha": 1.0, "prob": 0.5}
    variants = {"base": {}, "base_logits": {"output": {"save_val_logits": True}},
                "ls": {"train": {"label_smoothing": 0.1}, "output": {"save_val_logits": True}},
                "ls_again": {"train": {"label_smoothing": 0.1}, "output": {"save_val_logits": True}},
                "cm": {"mixing": cm}, "cm_zero": {"mixing": cm, "train": {"label_smoothing": 0.0}, "output": {"save_val_logits": True}},
                "cm_ls": {"mixing": cm, "train": {"label_smoothing": 0.1}, "output": {"save_val_logits": True}}}
    out = {}
    for name, edit in variants.items():
        cfg = copy.deepcopy(base)
        for k, v in edit.items():
            cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) and k != "mixing" else v
        out[name] = fit(cfg, run_dir=root / name, verbose=False)
    out["cfg"] = base
    return out


def _hist(d):
    return pd.read_csv(d / "history.csv").drop(columns="epoch_seconds")


def _weights(d):
    return torch.load(d / "best.pt", weights_only=True)["model_state"]


def test_the_logits_flag_changes_nothing_in_training(runs):
    assert not (runs["base"] / "val_logits.npy").exists() and (runs["base_logits"] / "val_logits.npy").exists()
    assert _hist(runs["base"]).equals(_hist(runs["base_logits"]))
    a, b = _weights(runs["base"]), _weights(runs["base_logits"])
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_epsilon_zero_with_cutmix_equals_the_cutmix_run_exactly(runs):
    assert _hist(runs["cm"]).equals(_hist(runs["cm_zero"]))
    a, b = _weights(runs["cm"]), _weights(runs["cm_zero"])
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert "label_smoothing" not in json.loads((runs["cm_zero"] / "metrics.json").read_text())


def test_validation_loss_is_the_unsmoothed_cross_entropy_of_the_saved_logits(runs):
    for name in ("base_logits", "ls", "cm_ls"):
        d = runs[name]
        logits = np.load(d / "val_logits.npy")
        cls = torch.load(d / "best.pt", weights_only=True)["class_names"]
        pred = pd.read_csv(d / "val_predictions.csv")
        labels = np.array([cls.index(t) for t in pred["true"]])
        m = json.loads((d / "metrics.json").read_text())
        assert logits.dtype == np.float32 and logits.shape == (len(pred), len(cls))
        assert m["val_loss"] == pytest.approx(negative_log_likelihood(logits, labels), abs=1e-5)  # hard labels, no smoothing
        assert np.array_equal(logits.argmax(1), [cls.index(p) for p in pred["pred"]])
        best = _hist(d).loc[lambda h: h.epoch == m["best_epoch"]].iloc[0]
        assert best["val_loss"] == pytest.approx(m["val_loss"], abs=1e-4)


def test_smoothing_is_recorded_and_changes_training_but_not_the_format(runs):
    m = json.loads((runs["ls"] / "metrics.json").read_text())
    assert m["label_smoothing"] == 0.1 and "mixing" not in m
    assert not (runs["ls"] / "mixing.json").exists()
    info = json.loads((runs["cm_ls"] / "mixing.json").read_text())
    assert info["label_smoothing"] == 0.1 and info["method"] == "cutmix"
    assert list(_hist(runs["ls"]).columns) == list(_hist(runs["base"]).columns)
    assert not _hist(runs["ls"]).equals(_hist(runs["base"])) and not _hist(runs["cm_ls"]).equals(_hist(runs["cm"]))
    a, b = _weights(runs["base"]), _weights(runs["ls"])
    assert set(a) == set(b) and all(a[k].shape == b[k].shape for k in a)  # checkpoints are interchangeable


def test_same_seed_gives_identical_smoothed_runs(runs):
    assert _hist(runs["ls"]).equals(_hist(runs["ls_again"]))
    a, b = _weights(runs["ls"]), _weights(runs["ls_again"])
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert np.array_equal(np.load(runs["ls"] / "val_logits.npy"), np.load(runs["ls_again"] / "val_logits.npy"))


def test_a_checkpoint_of_a_smoothed_run_loads_and_reproduces_its_saved_logits(runs):
    from plant_seedlings.training.callbacks import load_checkpoint
    d = runs["cm_ls"]
    ck = torch.load(d / "best.pt", weights_only=True)
    cfg = ck["config"]
    assert cfg["train"]["label_smoothing"] == 0.1 and cfg["mixing"]["method"] == "cutmix"
    from plant_seedlings.data.dataloaders import build_dataloaders
    from plant_seedlings.models import build_model
    data = build_dataloaders(runs["cfg"], torch.device("cpu"))
    model = build_model(runs["cfg"]["model"], len(ck["class_names"]))
    load_checkpoint(d / "best.pt", model, map_location="cpu")
    *_, logits = predict(model, data.val_loader, torch.device("cpu"), return_logits=True)
    assert np.allclose(logits, np.load(d / "val_logits.npy"), atol=1e-5)


@pytest.mark.parametrize("eps", [0.05, 0.1])
def test_our_soft_path_equals_pytorch_cross_entropy_with_probability_targets_and_label_smoothing(eps):
    """PyTorch documents label_smoothing for class-probability targets as (1 - eps) * target + eps / C; our mixed-target loss must be
    the same function (independent of our own smooth_targets)."""
    g = torch.Generator().manual_seed(3)
    z = torch.randn(40, K, generator=g) * 2
    y = torch.randint(0, K, (40,), generator=g)
    t = mixed_targets(y, y.flip(0), 0.65, K)
    ours = soft_target_cross_entropy(z, smooth_targets(t, eps, K)).item()
    torch_ref = F.cross_entropy(z, t, label_smoothing=eps).item()
    assert ours == pytest.approx(torch_ref, abs=1e-6)


def test_the_trainer_hands_epsilon_to_the_mixer(runs, monkeypatch, tmp_path):
    """The mixed batches are smoothed through the mixer's loss: a trainer that built the mixer without epsilon would smooth only the
    unmixed half of the batches of a CutMix run."""
    from plant_seedlings.training import trainer as trainer_module
    seen = []

    class Spy(trainer_module.BatchMixer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self.label_smoothing)

    monkeypatch.setattr(trainer_module, "BatchMixer", Spy)
    cfg = copy.deepcopy(runs["cfg"])
    cfg["train"]["epochs"] = 1
    cfg["output"]["root"] = str(tmp_path / "out")
    cfg["mixing"] = {"method": "cutmix", "alpha": 1.0, "prob": 0.5}
    cfg["train"]["label_smoothing"] = 0.07
    fit(cfg, run_dir=tmp_path / "spy", verbose=False)
    assert seen == [0.07]


@pytest.mark.parametrize("flag", [False, True])
def test_boolean_epsilon_is_rejected(flag):
    with pytest.raises(ValueError):
        get_label_smoothing({"train": {"label_smoothing": flag}})
