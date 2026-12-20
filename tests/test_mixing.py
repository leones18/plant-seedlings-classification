"""Phase 4: MixUp and CutMix (CPU, synthetic data). The mixing rules are re-derived here from the papers' definitions."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

from plant_seedlings.config import apply_overrides, load_config
from plant_seedlings.models import SimpleCNN
from plant_seedlings.seed import set_seed
from plant_seedlings.training import fit, train_one_epoch
from plant_seedlings.training.mixing import (
    MIXING_SEED_OFFSET,
    BatchMixer,
    cutmix_box,
    get_mixing,
    mixed_targets,
    soft_target_cross_entropy,
)

from conftest import REPO_ROOT, SYNTHETIC_CFG

@pytest.fixture(scope="module", autouse=True)
def restore_global_determinism_flags():
    """set_seed(deterministic=True) changes process-wide torch flags; later test modules must not inherit them."""
    state = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(state[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = state[1], state[2]


CONFIGS = {"a1": "a1_efficientnet_b0_mixup", "a2": "a2_efficientnet_b0_cutmix", "a3": "a3_convnext_tiny_mixup", "a4": "a4_convnext_tiny_cutmix"}


# --------------------------------------------------------------------------- configuration
def test_missing_section_and_none_mean_no_mixing():
    assert get_mixing({}) == {"method": "none"}
    assert get_mixing({"mixing": {"method": "none"}}) == {"method": "none"}
    assert get_mixing({"mixing": None}) == {"method": "none"}
    assert get_mixing(load_config(REPO_ROOT / "configs/phase2/e3_efficientnet_b0.yaml")) == {"method": "none"}


@pytest.mark.parametrize("arm, method, alpha, prob", [("a1", "mixup", 0.2, 1.0), ("a2", "cutmix", 1.0, 0.5),
                                                       ("a3", "mixup", 0.2, 1.0), ("a4", "cutmix", 1.0, 0.5)])
def test_the_four_phase4_configs(arm, method, alpha, prob):
    cfg = load_config(REPO_ROOT / "configs/phase4" / f"{CONFIGS[arm]}.yaml")
    assert get_mixing(cfg) == {"method": method, "alpha": alpha, "prob": prob}
    assert cfg["experiment_name"] == CONFIGS[arm]


@pytest.mark.parametrize("bad", [{"method": "mix"}, {"method": "mixup"}, {"method": "mixup", "alpha": 0.2},
                                 {"method": "mixup", "alpha": 0, "prob": 1}, {"method": "mixup", "alpha": -1, "prob": 1},
                                 {"method": "mixup", "alpha": float("nan"), "prob": 1}, {"method": "mixup", "alpha": float("inf"), "prob": 1},
                                 {"method": "cutmix", "alpha": 1, "prob": 0}, {"method": "cutmix", "alpha": 1, "prob": 1.5},
                                 {"method": "cutmix", "alpha": 1, "prob": -0.1}, {"method": "cutmix", "alpha": "x", "prob": 1},
                                 {"method": "none", "alpha": 1}, {"method": "cutmix", "alpha": 1, "prob": 1, "extra": 1}])
def test_invalid_mixing_sections_are_rejected(bad):
    with pytest.raises(ValueError):
        get_mixing({"mixing": bad})


def test_mixing_is_never_combined_with_class_balancing_but_may_be_with_label_smoothing():
    ok = {"method": "mixup", "alpha": 0.2, "prob": 1.0}
    with pytest.raises(ValueError, match="balancing"):
        get_mixing({"mixing": ok, "balancing": {"strategy": "weighted_loss"}})
    # since Phase 4b label smoothing may be combined (an invalid epsilon is still rejected)
    assert get_mixing({"mixing": ok, "train": {"label_smoothing": 0.1}})["method"] == "mixup"
    with pytest.raises(ValueError, match="label_smoothing"):
        get_mixing({"mixing": ok, "train": {"label_smoothing": 1.0}})
    assert get_mixing({"mixing": ok, "balancing": {"strategy": "none"}, "train": {"label_smoothing": 0.0}})["method"] == "mixup"


# --------------------------------------------------------------------------- soft targets and loss
def test_mixed_targets():
    a, b = torch.tensor([0, 2, 1]), torch.tensor([1, 2, 0])
    t = mixed_targets(a, b, 0.3, 3)
    assert torch.allclose(t.sum(1), torch.ones(3))
    assert torch.allclose(t[0], torch.tensor([0.3, 0.7, 0.0])) and torch.allclose(t[1], torch.tensor([0.0, 0.0, 1.0]))
    assert torch.equal(mixed_targets(a, b, 1.0, 3), F.one_hot(a, 3).float())
    assert t.dtype == torch.float32


def test_soft_target_cross_entropy_equals_the_two_term_form_and_torch():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(16, 12, generator=g)
    a, b = torch.randint(0, 12, (16,), generator=g), torch.randint(0, 12, (16,), generator=g)
    for lam in (0.0, 0.2, 0.5, 0.93, 1.0):
        soft = soft_target_cross_entropy(z, mixed_targets(a, b, lam, 12))
        two_term = lam * F.cross_entropy(z, a) + (1 - lam) * F.cross_entropy(z, b)
        assert soft.item() == pytest.approx(two_term.item(), abs=1e-6)
        assert soft.item() == pytest.approx(F.cross_entropy(z, mixed_targets(a, b, lam, 12)).item(), abs=1e-6)
    assert soft_target_cross_entropy(z, F.one_hot(a, 12).float()).item() == pytest.approx(F.cross_entropy(z, a).item(), abs=1e-6)


def test_soft_target_gradient_is_softmax_minus_target():
    z = torch.randn(5, 4, requires_grad=True)
    t = mixed_targets(torch.tensor([0, 1, 2, 3, 0]), torch.tensor([1, 1, 3, 0, 2]), 0.4, 4)
    soft_target_cross_entropy(z, t).backward()
    assert torch.allclose(z.grad, (torch.softmax(z.detach(), 1) - t) / 5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_soft_target_cross_entropy_is_float32_for_half_precision_logits(dtype):
    z = (torch.randn(8, 12) * 30).to(dtype)  # large logits: a half-precision softmax would lose accuracy
    t = mixed_targets(torch.arange(8) % 12, torch.flip(torch.arange(8), [0]) % 12, 0.5, 12)
    loss = soft_target_cross_entropy(z, t)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert loss.item() == pytest.approx(soft_target_cross_entropy(z.float(), t).item(), abs=1e-5)


# --------------------------------------------------------------------------- CutMix box
@pytest.mark.parametrize("lam", [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0])
def test_cutmix_box_is_inside_the_image_and_has_the_specified_side(lam):
    rng = np.random.default_rng(1)
    for h, w in ((32, 32), (40, 24), (224, 224), (7, 5)):
        for _ in range(60):
            y1, y2, x1, x2 = cutmix_box(h, w, lam, rng)
            assert 0 <= y1 <= y2 <= h and 0 <= x1 <= x2 <= w
            assert (y2 - y1) <= int(h * (1 - lam) ** 0.5) and (x2 - x1) <= int(w * (1 - lam) ** 0.5)
    assert cutmix_box(32, 32, 1.0, np.random.default_rng(0))[1] == cutmix_box(32, 32, 1.0, np.random.default_rng(0))[0]  # lam = 1: empty


def test_cutmix_box_is_unclipped_for_central_centres():
    # a box that fits keeps exactly its side: centre drawn far from the borders
    class Fixed:
        def integers(self, n):
            return n // 2
    y1, y2, x1, x2 = cutmix_box(100, 100, 0.75, Fixed())  # side int(100 * 0.5) = 50
    assert (y2 - y1, x2 - x1) == (50, 50) and (y1, x1) == (25, 25)


# --------------------------------------------------------------------------- the mixer
def labelled_batch(b=8, size=12, num_classes=12):
    """Image i is the constant i + 1, so every pixel of a mixed image shows which source images it came from."""
    images = torch.arange(1, b + 1, dtype=torch.float32).view(b, 1, 1, 1).expand(b, 3, size, size).clone()
    return images, torch.arange(b) % num_classes


def replay(seed, method, alpha, prob, b, size):
    """The draws of the first mixed batch in the order the specification gives: decision, lambda, partners, centre."""
    rng = np.random.default_rng(seed + MIXING_SEED_OFFSET)
    assert rng.random() < prob
    lam = float(rng.beta(alpha, alpha))
    order = rng.permutation(b)
    return lam, order, rng


def test_mixup_interpolates_images_and_pairs_the_partner_labels():
    images, targets = labelled_batch()
    original = images.clone()
    mixer = BatchMixer("mixup", 0.2, 1.0, 12, seed=5)
    out, (partner, lam) = mixer(images, targets)
    exp_lam, order, _ = replay(5, "mixup", 0.2, 1.0, 8, 12)
    assert lam == exp_lam and torch.equal(partner, targets[torch.as_tensor(order)])
    assert torch.allclose(out, lam * original + (1 - lam) * original[torch.as_tensor(order)])
    assert torch.equal(images, original)  # the loader's tensor is not modified
    assert 0 < lam < 1


def test_cutmix_pastes_a_box_and_uses_the_exact_pixel_share():
    images, targets = labelled_batch(size=16)
    original = images.clone()
    mixer = BatchMixer("cutmix", 1.0, 1.0, 12, seed=11)
    out, (partner, lam) = mixer(images, targets)
    lam0, order, rng = replay(11, "cutmix", 1.0, 1.0, 8, 16)
    y1, y2, x1, x2 = cutmix_box(16, 16, lam0, rng)
    partner_images = original[torch.as_tensor(order)]
    inside = torch.zeros(16, 16, dtype=torch.bool)
    inside[y1:y2, x1:x2] = True
    assert torch.equal(out[:, :, inside], partner_images[:, :, inside])
    assert torch.equal(out[:, :, ~inside], original[:, :, ~inside])
    assert lam == pytest.approx(1 - inside.float().mean().item()) and lam >= lam0 - 1e-12
    assert torch.equal(partner, targets[torch.as_tensor(order)]) and torch.equal(images, original)


def test_probability_zero_leaves_the_batch_and_the_loss_untouched():
    images, targets = labelled_batch()
    mixer = BatchMixer("cutmix", 1.0, 0.0, 12, seed=0)
    for _ in range(50):
        out, mix = mixer(images, targets)
        assert out is images and mix is None
    assert mixer.epoch_stats()["mixed_batches"] == 0 and mixer.epoch_stats()["batches"] == 50


def test_probability_one_always_mixes_and_probability_half_mixes_about_half():
    images, targets = labelled_batch()
    always = BatchMixer("mixup", 0.2, 1.0, 12, seed=1)
    assert all(always(images, targets)[1] is not None for _ in range(300))
    half = BatchMixer("cutmix", 1.0, 0.5, 12, seed=1)
    n = 2000
    mixed = sum(half(images, targets)[1] is not None for _ in range(n))
    assert abs(mixed - n / 2) < 4 * (n * 0.25) ** 0.5


def test_lambda_follows_the_beta_distribution():
    images, targets = labelled_batch(b=4, size=4)
    mixer = BatchMixer("mixup", 0.2, 1.0, 12, seed=3)
    lams = [mixer(images, targets)[1][1] for _ in range(3000)]
    assert stats.kstest(lams, stats.beta(0.2, 0.2).cdf).pvalue > 1e-3
    assert np.mean(lams) == pytest.approx(0.5, abs=0.03)
    cut = BatchMixer("cutmix", 1.0, 1.0, 12, seed=3)
    # the drawn lambda is uniform; the pasted share after clipping is never larger than 1 - lambda
    shares = [1 - cut(images, targets)[1][1] for _ in range(3000)]
    assert max(shares) <= 1.0 and np.mean(shares) < 0.5


def test_reproducible_seed_dependent_and_independent_of_the_global_generators():
    images, targets = labelled_batch()

    def stream(seed, method):
        m = BatchMixer(method, 0.5 if method == "mixup" else 1.0, 0.7, 12, seed=seed)
        return [(None if (r := m(images, targets))[1] is None else (r[0].clone(), r[1][0].clone(), r[1][1])) for _ in range(40)]

    def same(x, y):
        return all((a is None and b is None) or (a is not None and b is not None and torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2])
                   for a, b in zip(x, y))
    for method in ("mixup", "cutmix"):
        assert same(stream(4, method), stream(4, method))
        assert not same(stream(4, method), stream(5, method))
        torch.manual_seed(123)
        np.random.seed(7)
        a = stream(9, method)
        torch.manual_seed(999)
        np.random.seed(1)
        assert same(a, stream(9, method))
    # drawing mixing decisions does not consume the global generators
    torch.manual_seed(0)
    expected = torch.rand(3)
    np.random.seed(0)
    nrand = np.random.rand(3)
    torch.manual_seed(0)
    np.random.seed(0)
    for method in ("mixup", "cutmix"):
        for _ in range(5):
            BatchMixer(method, 1.0, 1.0, 12, seed=0)(images, targets)
    assert torch.equal(torch.rand(3), expected) and np.array_equal(np.random.rand(3), nrand)


@pytest.mark.parametrize("method", ["mixup", "cutmix"])
@pytest.mark.parametrize("shape", [(1, 3, 8, 8), (2, 3, 8, 8), (5, 3, 6, 10), (3, 1, 1, 1)])
def test_small_batches_and_non_square_images(method, shape):
    images = torch.randn(*shape)
    targets = torch.arange(shape[0]) % 3
    mixer = BatchMixer(method, 1.0, 1.0, 3, seed=2)
    for _ in range(20):
        out, mix = mixer(images, targets)
        assert out.shape == images.shape and torch.isfinite(out).all()
        partner, lam = mix
        assert 0.0 <= lam <= 1.0 and partner.shape == targets.shape
        loss = mixer.loss(torch.randn(shape[0], 3), targets, partner, lam)
        assert torch.isfinite(loss)
    if method == "mixup" and shape[0] == 1:
        assert torch.allclose(out, images)  # the only partner is the image itself


def test_training_accuracy_of_mixed_batches_is_lambda_weighted():
    logits = torch.tensor([[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0], [5.0, 0, 0]])  # predictions 0, 1, 2, 0
    targets, partner = torch.tensor([0, 1, 0, 0]), torch.tensor([0, 2, 2, 1])
    # correct for the original label: 1, 1, 0, 1 -> 3; for the partner label: 1, 0, 1, 0 -> 2
    assert BatchMixer.correct(logits, targets, partner, 0.75) == pytest.approx(0.75 * 3 + 0.25 * 2)
    assert BatchMixer.correct(logits, targets, partner, 1.0) == 3


def test_epoch_statistics_reset_every_epoch():
    images, targets = labelled_batch()
    mixer = BatchMixer("mixup", 0.2, 1.0, 12, seed=0)
    for _ in range(7):
        mixer(images, targets)
    s = mixer.epoch_stats()
    assert s["batches"] == s["mixed_batches"] == 7 and 0 <= s["mean_minor_share"] <= 0.5 and 0 < s["mean_lambda"] < 1
    mixer.start_epoch()
    assert mixer.epoch_stats()["batches"] == 0 and np.isnan(mixer.epoch_stats()["mean_lambda"])


# --------------------------------------------------------------------------- the training step
def _toy_loader(n=24, size=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, size, size, generator=g)
    y = torch.arange(n) % 3
    x[y == 1] += 1.5
    x[y == 2] -= 1.5
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def _epoch(mixer, seed=0, epochs=3):
    set_seed(seed, deterministic=True)
    model = SimpleCNN(num_classes=3, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    crit = torch.nn.CrossEntropyLoss()
    rows = [train_one_epoch(model, _toy_loader(), crit, opt, torch.device("cpu"), mixer=mixer) for _ in range(epochs)]
    return rows, {k: v.clone() for k, v in model.state_dict().items()}


def test_a_mixer_that_never_mixes_gives_a_bit_identical_training_step():
    base_rows, base_w = _epoch(None)
    rows, w = _epoch(BatchMixer("cutmix", 1.0, 0.0, 3, seed=0))
    assert rows == base_rows and all(torch.equal(base_w[k], w[k]) for k in base_w)


@pytest.mark.parametrize("method", ["mixup", "cutmix"])
def test_mixing_changes_the_step_but_not_the_data_order_and_is_reproducible(method):
    base_rows, base_w = _epoch(None)
    rows1, w1 = _epoch(BatchMixer(method, 1.0, 1.0, 3, seed=0))
    rows2, w2 = _epoch(BatchMixer(method, 1.0, 1.0, 3, seed=0))
    assert rows1 == rows2 and all(torch.equal(w1[k], w2[k]) for k in w1)
    assert any(not torch.equal(base_w[k], w1[k]) for k in base_w)
    assert [r["class_counts"] for r in rows1] == [r["class_counts"] for r in base_rows]  # same images drawn per epoch
    assert all(np.isfinite(r["loss"]) and 0 <= r["accuracy"] <= 1 for r in rows1)


@pytest.mark.parametrize("method", ["mixup", "cutmix"])
def test_the_epoch_loss_and_accuracy_are_those_of_the_mixed_batches(method):
    """With a learning rate of zero the weights never change, so the loss of every batch can be recomputed from a replica of
    the mixer stream: lambda * CE(z, y) + (1 - lambda) * CE(z, y[pi]) on the mixed images, lambda-weighted accuracy."""
    set_seed(0)
    model = SimpleCNN(num_classes=3, dropout=0.0)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    got = train_one_epoch(model, _toy_loader(), torch.nn.CrossEntropyLoss(), opt, torch.device("cpu"), mixer=BatchMixer(method, 1.0, 0.7, 3, seed=4))
    replica, total, correct, n = BatchMixer(method, 1.0, 0.7, 3, seed=4), 0.0, 0.0, 0
    model.train()
    for x, y in _toy_loader():
        img, mix = replica(x, y)
        with torch.no_grad():
            z = model(img)
        if mix is None:
            total += F.cross_entropy(z, y).item() * len(y)
            correct += (z.argmax(1) == y).sum().item()
        else:
            partner, lam = mix
            total += (lam * F.cross_entropy(z, y) + (1 - lam) * F.cross_entropy(z, partner)).item() * len(y)
            correct += lam * (z.argmax(1) == y).sum().item() + (1 - lam) * (z.argmax(1) == partner).sum().item()
        n += len(y)
    assert got["loss"] == pytest.approx(total / n, abs=1e-5) and got["accuracy"] == pytest.approx(correct / n, abs=1e-9)
    assert replica.epoch_stats()["mixed_batches"] > 0  # the 70 % probability did mix some of the three batches


def test_mixed_training_still_learns():
    set_seed(0)
    model = SimpleCNN(num_classes=3, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    mixer = BatchMixer("mixup", 0.4, 1.0, 3, seed=0)
    losses = [train_one_epoch(model, _toy_loader(), torch.nn.CrossEntropyLoss(), opt, torch.device("cpu"), mixer=mixer)["loss"] for _ in range(10)]
    assert losses[-1] < losses[0]


# --------------------------------------------------------------------------- the complete run
@pytest.fixture(scope="module")
def runs(tmp_path_factory, train_dir):
    root = tmp_path_factory.mktemp("mixruns")
    base = apply_overrides(load_config(SYNTHETIC_CFG), [f"data.train_dir={train_dir}", f"data.split_dir={root / 'splits'}",
                                                         "train.epochs=3", "train.deterministic=true", "device=cpu", "model.pretrained=false",
                                                         "data.num_workers=0", f"output.root={root / 'out'}", "seed=3", "data.require_existing_split=false"])
    out = {}
    for name, mixing in (("base", None), ("mixup", {"method": "mixup", "alpha": 0.2, "prob": 1.0}),
                         ("cutmix", {"method": "cutmix", "alpha": 1.0, "prob": 0.5}), ("cutmix_again", {"method": "cutmix", "alpha": 1.0, "prob": 0.5})):
        cfg = copy.deepcopy(base)
        if mixing:
            cfg["mixing"] = mixing
        out[name] = fit(cfg, run_dir=root / name, verbose=False)
    out["cfg"] = base
    return out


def test_runs_write_the_mixing_records_only_when_mixing(runs):
    assert not (runs["base"] / "mixing.json").exists() and not (runs["base"] / "train_mixing.csv").exists()
    assert "mixing" not in json.loads((runs["base"] / "metrics.json").read_text())
    for name, method, prob in (("mixup", "mixup", 1.0), ("cutmix", "cutmix", 0.5)):
        d = runs[name]
        info = json.loads((d / "mixing.json").read_text())
        assert info["method"] == method and info["prob"] == prob and info["validation"] == "unmixed"
        assert json.loads((d / "metrics.json").read_text())["mixing"] == method
        t = pd.read_csv(d / "train_mixing.csv")
        h = pd.read_csv(d / "history.csv")
        assert list(t.epoch) == list(h.epoch) and (t.mixed_batches <= t.batches).all() and (t.batches > 0).all()
        if prob == 1.0:
            assert (t.mixed_batches == t.batches).all()
        assert not (d / "balancing.json").exists()


def test_validation_is_unmixed_and_selection_is_unchanged(runs):
    for name in ("mixup", "cutmix"):
        h, base = pd.read_csv(runs[name] / "history.csv"), pd.read_csv(runs["base"] / "history.csv")
        m = json.loads((runs[name] / "metrics.json").read_text())
        assert m["monitor"] == "val_macro_f1" and m["best_epoch"] == int(h.epoch[h.val_macro_f1.idxmax()])
        assert list(h.columns) == list(base.columns)  # history format is the baseline format
        pred = pd.read_csv(runs[name] / "val_predictions.csv")
        assert abs((pred.true == pred.pred).mean() - m["val_accuracy"]) < 1e-12


def test_same_seed_gives_identical_mixed_runs(runs):
    a = torch.load(runs["cutmix"] / "best.pt", weights_only=True)["model_state"]
    b = torch.load(runs["cutmix_again"] / "best.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    ha, hb = (pd.read_csv(runs[n] / "history.csv").drop(columns="epoch_seconds") for n in ("cutmix", "cutmix_again"))
    assert ha.equals(hb) and pd.read_csv(runs["cutmix"] / "train_mixing.csv").equals(pd.read_csv(runs["cutmix_again"] / "train_mixing.csv"))


def test_a_run_refuses_mixing_with_balancing_or_an_invalid_label_smoothing(runs, tmp_path):
    for extra in ({"balancing": {"strategy": "weighted_loss"}}, {"train": {"label_smoothing": 1.5}}):
        cfg = copy.deepcopy(runs["cfg"])
        cfg["mixing"] = {"method": "mixup", "alpha": 0.2, "prob": 1.0}
        for k, v in extra.items():
            cfg[k] = {**cfg.get(k, {}), **v}
        with pytest.raises(ValueError):
            fit(cfg, run_dir=tmp_path / "x", verbose=False)
