"""Phase 3 (class balancing): counts, weights, weighted loss, sampler, seeds, validation isolation, backward
compatibility, split integrity, and the evaluation / selection tooling on synthetic data (CPU, 32 px)."""
import copy
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import RandomSampler, SequentialSampler, WeightedRandomSampler

from plant_seedlings.config import apply_overrides, load_config, save_config
from plant_seedlings.data.balancing import (balancing_info, class_counts, expected_unique_fraction, get_strategy,
                                            inverse_frequency_weights, make_weighted_sampler, sample_weights)
from plant_seedlings.data.dataloaders import build_dataloaders
from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.splits import ensure_split
from plant_seedlings.data.transforms import RANDOM_TRANSFORMS
from plant_seedlings.phase3 import (ARCHITECTURES, ARM_STRATEGY, BASELINE_OF, apply_selection, arm_dirs,
                                    check_conditions, collect, config_differences, criteria_for, minority_classes,
                                    missing_artifacts, summarize, write_report)
from plant_seedlings.seed import make_generator, set_seed
from plant_seedlings.training import fit
from plant_seedlings.training.subset_eval import evaluate_run
from plant_seedlings.training.trainer import build_criterion

from conftest import REPO_ROOT, SYNTHETIC_CFG

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase3_preflight import AMP_TOL, check_loss  # noqa: E402

CONFIGS = REPO_ROOT / "configs"
CRITERIA = yaml.safe_load((CONFIGS / "phase3" / "selection_criteria.yaml").read_text())
# training counts of the pinned split v2d (splits/v2_grouped/train.csv), alphabetical class order
REAL_TRAIN_COUNTS = [210, 312, 229, 489, 177, 380, 523, 177, 413, 185, 397, 308]


# --------------------------------------------------------------------------- frequencies and weights
def test_class_counts():
    assert class_counts([0, 2, 2, 1, 2], 3).tolist() == [1, 1, 3]
    with pytest.raises(ValueError, match="without training images"):
        class_counts([0, 0, 2], 3)
    for bad in ([], [0, 3], [-1, 0]):
        with pytest.raises(ValueError):
            class_counts(bad, 3)


def test_inverse_frequency_weights_known_values():
    w = inverse_frequency_weights([1, 2, 3])  # N = 6, C = 3
    assert w.tolist() == pytest.approx([2.0, 1.0, 2 / 3])
    assert (w * np.array([1, 2, 3])).sum() / 6 == pytest.approx(1.0)
    assert inverse_frequency_weights([5, 5]).tolist() == [1.0, 1.0]
    with pytest.raises(ValueError):
        inverse_frequency_weights([3, 0])


def test_real_training_counts_and_weights():
    train = pd.read_csv(REPO_ROOT / "splits" / "v2_grouped" / "train.csv")
    counts = class_counts(train["label_idx"], 12)
    assert counts.tolist() == REAL_TRAIN_COUNTS and counts.sum() == 3800
    w = inverse_frequency_weights(counts)
    assert w[0] == pytest.approx(3800 / (12 * 210)) and w[6] == pytest.approx(3800 / (12 * 523))
    assert minority_classes(train["label"].value_counts().to_dict()) and len(
        minority_classes(train["label"].value_counts().to_dict())) == 7


# --------------------------------------------------------------------------- weighted loss
def test_weighted_loss_matches_definition():
    torch.manual_seed(0)
    logits, y = torch.randn(16, 3), torch.randint(0, 3, (16,))
    w = torch.tensor([2.0, 1.0, 0.5])
    nll = -torch.log_softmax(logits, 1)[torch.arange(16), y]
    expected = (w[y] * nll).sum() / w[y].sum()
    assert build_criterion({}, w.numpy())(logits, y).item() == pytest.approx(expected.item(), abs=1e-6)
    # a common factor of the weights cancels in torch's weighted mean
    assert build_criterion({}, 7 * w.numpy())(logits, y).item() == pytest.approx(expected.item(), abs=1e-6)
    assert build_criterion({})(logits, y).item() == pytest.approx(nll.mean().item(), abs=1e-6)
    assert build_criterion({}).weight is None


def test_weighted_loss_shifts_gradient_to_rare_class():
    logits = torch.zeros(2, 2, requires_grad=True)
    build_criterion({}, [3.0, 1.0])(logits, torch.tensor([0, 1])).backward()
    assert logits.grad[0].abs().sum() == pytest.approx(3 * logits.grad[1].abs().sum().item())


# --------------------------------------------------------------------------- sampler
def test_sample_weights_give_equal_class_mass():
    labels = np.repeat([0, 1, 2], [2, 5, 13])
    w = sample_weights(labels, 3)
    assert [w[labels == c].sum() for c in range(3)] == pytest.approx([1.0, 1.0, 1.0])


def test_weighted_sampler_length_and_distribution():
    labels = np.repeat(np.arange(12), REAL_TRAIN_COUNTS)
    s = make_weighted_sampler(labels, 12, seed=0)
    assert isinstance(s, WeightedRandomSampler) and s.replacement and len(s) == s.num_samples == 3800
    draws = np.stack([np.bincount(labels[list(s)], minlength=12) for _ in range(40)])
    assert (draws.sum(1) == 3800).all()
    assert np.abs(draws.mean(0) / (3800 / 12) - 1).max() < 0.03
    # the rare class is oversampled, the largest class undersampled
    assert draws.mean(0)[4] > 1.5 * 177 and draws.mean(0)[6] < 0.7 * 523


def test_expected_unique_fraction_matches_simulation():
    labels = np.repeat(np.arange(12), REAL_TRAIN_COUNTS)
    s = make_weighted_sampler(labels, 12, seed=1)
    seen = [len(set(s)) for _ in range(20)]
    expected = (expected_unique_fraction(REAL_TRAIN_COUNTS) * np.array(REAL_TRAIN_COUNTS)).sum()
    assert np.mean(seen) == pytest.approx(expected, rel=0.01)


def test_sampler_seed_reproducibility():
    labels = np.repeat(np.arange(4), [3, 9, 20, 8])
    first = [list(make_weighted_sampler(labels, 4, 0)) for _ in range(2)]
    assert first[0] == first[1]
    a, b = make_weighted_sampler(labels, 4, 2), make_weighted_sampler(labels, 4, 2)
    epochs = [list(a), list(a), list(a)]
    assert epochs == [list(b), list(b), list(b)] and epochs[0] != epochs[1]
    assert list(make_weighted_sampler(labels, 4, 3)) != epochs[0]
    # independent of the global torch RNG
    torch.manual_seed(123)
    torch.rand(10)
    assert list(make_weighted_sampler(labels, 4, 2)) == epochs[0]


# --------------------------------------------------------------------------- configuration
def test_get_strategy():
    assert get_strategy({}) == get_strategy({"balancing": {"strategy": "none"}}) == "none"
    for bad in ({"balancing": {"strategy": "smote"}}, {"balancing": {"strategy": "weighted_loss", "sampler": True}},
                {"balancing": {"strategy": ["weighted_loss", "weighted_sampler"]}}):
        with pytest.raises((ValueError, TypeError)):
            get_strategy(bad)


@pytest.mark.parametrize("name,phase2,lr,strategy", [
    ("b1_efficientnet_b0_weighted_loss", "e3_efficientnet_b0", 0.001, "weighted_loss"),
    ("b2_efficientnet_b0_weighted_sampler", "e3_efficientnet_b0", 0.001, "weighted_sampler"),
    ("b3_convnext_tiny_weighted_loss", "e4_convnext_tiny", 0.0001, "weighted_loss"),
    ("b4_convnext_tiny_weighted_sampler", "e4_convnext_tiny", 0.0001, "weighted_sampler")])
def test_phase3_configs_differ_from_baseline_only_in_balancing(name, phase2, lr, strategy):
    cfg = load_config(CONFIGS / "phase3" / f"{name}.yaml")
    base = load_config(CONFIGS / "phase2" / f"{phase2}.yaml")
    assert get_strategy(cfg) == strategy and cfg["train"]["lr"] == lr
    reference = apply_overrides(load_config(CONFIGS / "phase2" / f"{phase2}.yaml"), [f"train.lr={lr}"])
    assert config_differences(cfg, reference) == {}
    base["train"]["lr"], base["experiment_name"], base["balancing"] = lr, name, {"strategy": strategy}
    assert cfg == base


def test_experiment_matrix():
    assert {m: (s["baseline"], s["arms"], s["lr"]) for m, s in ARCHITECTURES.items()} == {
        "efficientnet_b0": ("B0", ("B1", "B2"), 0.001), "convnext_tiny": ("C0", ("B3", "B4"), 0.0001)}
    assert ARM_STRATEGY == {"B0": "none", "B1": "weighted_loss", "B2": "weighted_sampler",
                            "C0": "none", "B3": "weighted_loss", "B4": "weighted_sampler"}
    assert BASELINE_OF == {"B1": "B0", "B2": "B0", "B3": "C0", "B4": "C0"}
    for model, spec in ARCHITECTURES.items():
        for arm, path in spec["configs"].items():
            cfg = load_config(REPO_ROOT / path)
            assert cfg["model"]["name"] == model and get_strategy(cfg) == ARM_STRATEGY[arm]
            if arm != spec["baseline"]:
                assert cfg["train"]["lr"] == spec["lr"]
    # nothing of one architecture is comparable with the other one's baseline
    assert config_differences(load_config(REPO_ROOT / ARCHITECTURES["convnext_tiny"]["configs"]["B3"]),
                              load_config(REPO_ROOT / ARCHITECTURES["efficientnet_b0"]["configs"]["B0"]))


@pytest.mark.parametrize("model", list(ARCHITECTURES))
def test_criteria_thresholds_are_the_approved_ones_for_every_architecture(model):
    c = criteria_for(CRITERIA, model)
    assert c["baseline"] == ARCHITECTURES[model]["baseline"] and c["preference"] == list(ARCHITECTURES[model]["arms"])
    assert {k: v for k, v in c.items() if k not in ("baseline", "preference")} == {
        "seeds": [0, 1, 2], "primary_metric": "val_macro_f1", "min_mean_gain": 0.0025, "min_positive_seeds": 2,
        "max_accuracy_drop": 0.005, "min_strict_gain": 0.0, "tie_metric": "black_grass_f1"}
    assert CRITERIA["baseline"] == "B0"  # the file itself is not modified


def test_earlier_configs_have_no_balancing():
    for path in [CONFIGS / "base.yaml", *sorted((CONFIGS / "phase2").glob("*.yaml"))]:
        assert get_strategy(load_config(path)) == "none", path


def test_criteria_file():
    assert CRITERIA["baseline"] == "B0" and CRITERIA["seeds"] == [0, 1, 2]
    assert CRITERIA["primary_metric"] == "val_macro_f1" and CRITERIA["min_mean_gain"] == 0.0025
    assert (CRITERIA["min_positive_seeds"], CRITERIA["max_accuracy_drop"], CRITERIA["min_strict_gain"]) == (2, 0.005, 0.0)


# --------------------------------------------------------------------------- loaders
def _with(cfg, strategy):
    c = copy.deepcopy(cfg)
    if strategy:
        c["balancing"] = {"strategy": strategy}
    return c


def _order(cfg):
    set_seed(cfg["seed"])
    return list(build_dataloaders(cfg).train_loader.sampler)


def test_loaders_validation_isolated_and_split_unchanged(smoke_cfg):
    set_seed(0)
    bundles = {s: build_dataloaders(_with(smoke_cfg, s)) for s in (None, "weighted_loss", "weighted_sampler")}
    ref = bundles[None]
    for d in bundles.values():
        pd.testing.assert_frame_equal(d.train_df, ref.train_df)
        pd.testing.assert_frame_equal(d.val_df, ref.val_df)
        assert not set(d.train_df["filepath"]) & set(d.val_df["filepath"])
        assert d.split_manifest["fingerprint_sha256"] == ref.split_manifest["fingerprint_sha256"]
        assert isinstance(d.val_loader.sampler, SequentialSampler)
        assert not any(isinstance(t, RANDOM_TRANSFORMS) for t in d.val_loader.dataset.transform.transforms)
        assert len(d.train_loader) == len(ref.train_loader)
        assert torch.equal(next(iter(d.val_loader))[0], next(iter(ref.val_loader))[0])
    assert isinstance(bundles["weighted_loss"].train_loader.sampler, RandomSampler)
    assert isinstance(bundles["weighted_sampler"].train_loader.sampler, WeightedRandomSampler)
    counts = ref.train_df["label_idx"].value_counts().sort_index().tolist()
    for s in ("weighted_loss", "weighted_sampler"):
        info = bundles[s].balancing
        assert list(info["class_counts"].values()) == counts and info["n_train"] == len(ref.train_df)
    assert ref.balancing == {"strategy": "none"}


def test_balancing_uses_training_partition_only(smoke_cfg):
    info = build_dataloaders(_with(smoke_cfg, "weighted_loss")).balancing
    d = build_dataloaders(smoke_cfg)
    train = np.bincount(d.train_df["label_idx"], minlength=12)
    everything = train + np.bincount(d.val_df["label_idx"], minlength=12)
    got = np.array(list(info["class_weights"].values()))
    assert np.allclose(got, inverse_frequency_weights(train))
    assert not np.allclose(got, inverse_frequency_weights(everything))


def test_backward_compatibility_of_unbalanced_loader(smoke_cfg):
    """Without balancing the training order is the Phase-2 order: shuffle with a generator seeded by cfg seed."""
    d = build_dataloaders(smoke_cfg)
    old = torch.utils.data.DataLoader(d.train_loader.dataset, batch_size=smoke_cfg["train"]["batch_size"],
                                      shuffle=True, generator=make_generator(smoke_cfg["seed"]))
    assert list(d.train_loader.sampler) == list(old.sampler)
    assert _order(smoke_cfg) == _order(_with(smoke_cfg, "none")) == _order(_with(smoke_cfg, "weighted_loss"))
    assert _order(_with(smoke_cfg, "weighted_sampler")) != _order(smoke_cfg)


def test_balancing_info_sampler():
    labels = np.repeat([0, 1], [1, 3])
    info = balancing_info("weighted_sampler", labels, ["a", "b"])
    assert info["expected_draws_per_class"] == 2 and info["num_samples_per_epoch"] == 4
    assert "class_weights" not in info


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def phase3(train_dir, tmp_path_factory):
    """B0 (root/b0/...) and B1, B2 (root/runs/<arm>/...), seeds 0 and 1, 2 epochs each, pinned synthetic split."""
    tmp = tmp_path_factory.mktemp("phase3")
    cfg = load_config(SYNTHETIC_CFG)
    cfg["data"] |= {"train_dir": str(train_dir), "split_dir": str(tmp / "splits"), "require_existing_split": False,
                    "image_size": 32, "max_samples_per_class": None}
    cfg["train"]["epochs"], cfg["device"] = 2, "cpu"
    cfg["model"] = {"name": "simple_cnn", "pretrained": False, "dropout": 0.0}
    d = cfg["data"]
    _, _, man = ensure_split(index_image_folder(train_dir), d["split_dir"], seed=d["split_seed"],
                             val_size=d["val_size"], train_dir=train_dir)
    d["expected_split_fingerprint"], d["require_existing_split"] = man["fingerprint_sha256"], True
    roots = {"B0": tmp / "b0", "B1": tmp / "runs" / "B1", "B2": tmp / "runs" / "B2"}
    strategy = {"B0": None, "B1": "weighted_loss", "B2": "weighted_sampler"}
    for arm, root in roots.items():
        for seed in (0, 1):
            c = _with(cfg, strategy[arm])
            c["seed"], c["train"]["lr"], c["experiment_name"] = seed, 0.001, arm
            fit(c, run_dir=root / "simple_cnn" / f"lr0.001_seed{seed}", verbose=False)
    val = pd.read_csv(tmp / "splits" / "val.csv")
    strict = val[["filepath", "label"]].assign(strict=True)
    strict.loc[strict.index[:3], "strict"] = False
    strict.to_csv(tmp / "strict.csv", index=False)
    arms = {a: arm_dirs(r, "simple_cnn", 0.001, [0, 1]) for a, r in roots.items()}
    return {"tmp": tmp, "arms": arms, "strict": tmp / "strict.csv", "train": tmp / "splits" / "train.csv"}


@pytest.mark.slow
def test_fit_writes_balancing_artifacts(phase3):
    b0, b1, b2 = (phase3["arms"][a][0] for a in ("B0", "B1", "B2"))
    assert not (b0 / "balancing.json").exists() and not (b0 / "train_class_counts.csv").exists()
    assert "balancing" not in json.loads((b0 / "metrics.json").read_text())
    assert "balancing" not in yaml.safe_load((b0 / "config.yaml").read_text())
    counts = pd.read_csv(phase3["train"])["label"].value_counts().sort_index()
    e1 = pd.read_csv(b1 / "train_class_counts.csv").set_index("epoch")
    e2 = pd.read_csv(b2 / "train_class_counts.csv").set_index("epoch")
    assert len(e1) == len(e2) == 2 and (e1[counts.index] == counts).all().all()
    assert (e2.sum(axis=1) == counts.sum()).all() and not (e2[counts.index] == counts).all().all()
    assert json.loads((b1 / "metrics.json").read_text())["balancing"] == "weighted_loss"
    # the validation loss stays the unweighted cross-entropy
    p = pd.read_csv(b1 / "val_predictions.csv")
    assert p["filepath"].tolist() == pd.read_csv(b0 / "val_predictions.csv")["filepath"].tolist()


@pytest.mark.slow
def test_collect_conditions_and_report(phase3, tmp_path):
    rows = collect(phase3["arms"], phase3["strict"], phase3["train"])
    checks = check_conditions(rows, phase3["train"])
    assert all(c["status"] == "PASS" for c in checks), [c for c in checks if c["status"] != "PASS"]
    for r in rows:
        recall = r["per_class"]["recall"]
        assert r["val_balanced_accuracy"] == pytest.approx(recall.mean())
        assert r["confusion"].sum() == len(pd.read_csv(phase3["tmp"] / "splits" / "val.csv"))
    summary, deltas = summarize(rows)
    assert set(summary.arm) == {"B0", "B1", "B2"} and len(deltas) == 4
    md = write_report(rows, tmp_path / "rep", {**CRITERIA, "seeds": [0, 1], "min_positive_seeds": 2})
    text = md.read_text()
    assert "Pre-defined selection rule" in text and (tmp_path / "rep" / "selection.json").exists()
    assert "| B1 | Black-grass precision |" in text and "| B2 | Minority-class recall |" in text
    with pytest.raises(ValueError, match="all seeds"):  # incomplete seeds are never judged
        apply_selection(summary, deltas, CRITERIA)


@pytest.mark.slow
def test_second_architecture_is_compared_with_its_own_baseline(phase3, tmp_path):
    """The same runs under the ConvNeXt arm names: C0 is the reference of B3 and B4."""
    dirs = phase3["arms"]
    rows = collect({"C0": dirs["B0"], "B3": dirs["B1"], "B4": dirs["B2"]}, phase3["strict"], phase3["train"])
    checks = check_conditions(rows, phase3["train"])
    assert all(c["status"] == "PASS" for c in checks), [c for c in checks if c["status"] != "PASS"]
    assert sum("config equals C0" in c["check"] for c in checks) == 4
    criteria = {**criteria_for(CRITERIA, "convnext_tiny"), "seeds": [0, 1], "min_positive_seeds": 2}
    text = write_report(rows, tmp_path / "rep", criteria).read_text()
    assert "paired differences to C0" in text and "- Selected for simple_cnn: " in text  # the model, not a metric name
    assert "class balancing, simple_cnn" in text
    assert "B0" not in text and (tmp_path / "rep" / "paired_deltas_vs_c0.csv").exists()
    assert text.index("| C0 (none)") < text.index("B3 (weighted_loss)")
    summary, deltas = summarize(rows, "C0")
    base = summary.set_index("arm").loc["C0", "val_macro_f1_mean"]
    for arm in ("B3", "B4"):
        gain = summary.set_index("arm").loc[arm, "val_macro_f1_mean"] - base
        assert deltas[deltas.arm == arm].val_macro_f1.mean() == pytest.approx(gain)


@pytest.mark.slow
def test_wrong_baseline_is_rejected(phase3, tmp_path):
    dirs = phase3["arms"]
    rows = collect({"B0": dirs["B0"], "B3": dirs["B1"]}, phase3["strict"], phase3["train"])
    failed = [c["check"] for c in check_conditions(rows, phase3["train"]) if c["status"] == "FAIL"]
    assert "B3 seed 0: baseline run C0 of the same seed present" in failed
    with pytest.raises(ValueError, match="own baseline"):
        write_report(rows, tmp_path / "rep")


@pytest.mark.slow
def test_missing_artifacts(phase3, tmp_path):
    import shutil

    run = shutil.copytree(phase3["arms"]["B2"][1], tmp_path / "run")
    (run / "strict_metrics.json").unlink(missing_ok=True)
    assert missing_artifacts(run) == ["strict_metrics.json"]
    evaluate_run(run, phase3["strict"])
    assert missing_artifacts(run) == []
    (run / "best.pt").unlink()
    (run / "balancing.json").unlink()
    assert missing_artifacts(run) == ["best.pt", "balancing.json"]


@pytest.mark.slow
def test_conditions_detect_tampering(phase3, tmp_path):
    import shutil

    arms = {}
    for arm, dirs in phase3["arms"].items():
        arms[arm] = []
        for d in dirs:
            arms[arm].append(shutil.copytree(d, tmp_path / arm / d.name))
    counts = arms["B2"][0] / "train_class_counts.csv"
    shutil.copy(arms["B1"][0] / "train_class_counts.csv", counts)  # sampler that did nothing but claims to
    cfg = yaml.safe_load((arms["B1"][1] / "config.yaml").read_text())
    cfg["train"]["batch_size"] += 1  # a second difference to B0
    (arms["B1"][1] / "config.yaml").write_text(yaml.safe_dump(cfg))
    failed = [c["check"] for c in check_conditions(collect(arms, phase3["strict"], phase3["train"]), phase3["train"])
              if c["status"] == "FAIL"]
    assert any("config equals B0" in f for f in failed), failed
    assert "B2 seed 0: sampler active (no epoch draws exactly the training counts)" in failed, failed
    cfg["train"]["batch_size"] -= 1
    cfg["train"]["epochs"] = 1  # only the epoch count differs: tolerated for smoke runs, not for full runs
    (arms["B1"][1] / "config.yaml").write_text(yaml.safe_dump(cfg))
    rows = collect(arms, phase3["strict"], phase3["train"])
    bad = lambda smoke: [c for c in check_conditions(rows, phase3["train"], smoke)
                         if c["status"] == "FAIL" and "config equals B0" in c["check"]]
    assert bad(False) and not bad(True)


@pytest.mark.slow
@pytest.mark.parametrize("model", list(ARCHITECTURES))
def test_preflight_script_on_synthetic_data(model, train_dir, tmp_path):
    spec = ARCHITECTURES[model]
    split_dir = tmp_path / "splits"
    ensure_split(index_image_folder(train_dir), split_dir, seed=42, val_size=0.2, train_dir=train_dir)
    sets = [f"data.train_dir={train_dir}", f"data.split_dir={split_dir}", "data.expected_split_fingerprint=null",
            "data.image_size=32", "data.num_workers=0", "model.pretrained=false"]
    for seed in (0, 1, 2):  # the configs the Phase-2 baseline runs were "trained" with
        ref = apply_overrides(load_config(REPO_ROOT / spec["configs"][spec["baseline"]]),
                              [f"seed={seed}", f"train.lr={spec['lr']}", *sets])
        if seed == 2:
            ref["train"]["weight_decay"] = 0.5  # one baseline config that differs -> must be reported
        save_config(ref, tmp_path / "base" / model / f"lr{spec['lr']:g}_seed{seed}" / "config.yaml")
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "phase3_preflight.py"), "--out",
                          str(tmp_path / "pre.json"), "--model", model, "--device", "cpu",
                          "--baseline-runs", str(tmp_path / "base"), *[x for s in sets for x in ("--set", s)]],
                         capture_output=True, text=True, cwd=tmp_path)
    report = json.loads((tmp_path / "pre.json").read_text())
    assert report["model"] == model
    failed = [c["check"] for c in report["checks"] if c["status"] == "FAIL"]
    config_failures = sorted(f.split(":")[0] for f in failed if "config equals the Phase-2 run" in f)
    assert config_failures == [f"{arm} seed 2" for arm in spec["arms"]], res.stdout + res.stderr
    # on a tiny synthetic split the statistical sampler checks have large noise; every other exact check must pass
    assert not [f for f in failed if "mean draws" not in f and "unique-image" not in f
                and "config equals" not in f], res.stdout + res.stderr
    names = " ".join(c["check"] for c in report["checks"])
    assert all(f"{arm}: forward/backward" in names for arm in spec["arms"])


# --------------------------------------------------------------------------- pre-flight loss check (mixed precision)
W = torch.as_tensor(3800 / (12 * np.array(REAL_TRAIN_COUNTS)), dtype=torch.float32)


def _mixed_precision_loss(z, y, w=None):
    """The loss as the GPU step reports it: float16 log-probabilities, reduced in float32."""
    nll = -torch.log_softmax(z, 1).half().float().gather(1, y[:, None]).squeeze(1)
    w = torch.ones(len(y)) if w is None else w[y]
    return float((w * nll).sum() / w.sum())


def _batch(seed, scale=1.5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(32, 12, generator=g) * scale, torch.randint(0, 12, (32,), generator=g)


def _verdict(checks):
    return [ok for _, ok, _ in checks]  # [weights, float32 formula, reported value]


@pytest.mark.parametrize("weights", [None, W], ids=["unweighted", "weighted"])
def test_mixed_precision_discrepancy_regression(weights):
    """Kaggle smoke Version 2: a correct mixed-precision loss differed from float32 by more than the old 1e-4."""
    crit = build_criterion({}, None if weights is None else weights.numpy())
    exact = lambda z, y: float(crit(z, y))
    z, y = next((z, y) for z, y in map(_batch, range(100))
                if abs(_mixed_precision_loss(z, y, weights) - exact(z, y)) > 1e-4)  # the old check fails here
    reported = _mixed_precision_loss(z, y, weights)
    assert 1e-4 < abs(reported - exact(z, y)) < AMP_TOL
    assert _verdict(check_loss(crit, z, y, reported, None if weights is None else weights.numpy())) == [True] * 3


def test_observed_kaggle_values_pass_and_were_float16():
    reference, reported = 4.475446, 4.475586
    assert abs(reported - reference) > 1e-4 and abs(reported - reference) < AMP_TOL == 2e-3
    assert f"{round(reported * 8192) / 8192:.6f}" == f"{reported:.6f}"  # a mean of 32 float16 values (k / 2^13)
    # a batch whose float32 loss is exactly the observed reference
    t = -np.log((np.exp(reference) - 1) / 11)
    z, y = torch.zeros(32, 12), torch.zeros(32, dtype=torch.long)
    z[:, 0] = float(t)
    assert float(build_criterion({})(z, y)) == pytest.approx(reference, abs=1e-5)
    assert _verdict(check_loss(build_criterion({}), z, y, reported)) == [True] * 3


def test_amp_tolerance_covers_the_float16_rounding_bound():
    worst = 0.0
    for seed in range(300):
        z, y = _batch(seed, scale=1.0)
        nll = -torch.log_softmax(z, 1)[torch.arange(32), y]
        assert float(nll.max()) < 8  # the range for which the 2^-9 bound is stated
        worst = max(worst, abs(_mixed_precision_loss(z, y, W) - float(build_criterion({}, W.numpy())(z, y))))
    assert 1e-4 < worst <= 2 ** -9 + 1e-6 < AMP_TOL


@pytest.mark.parametrize("name,criterion,expected,failing", [
    ("weights missing", torch.nn.CrossEntropyLoss(), W, {0, 1}),
    ("weights in the unweighted arm", torch.nn.CrossEntropyLoss(weight=W), None, {0, 1}),
    ("weights from other counts", torch.nn.CrossEntropyLoss(weight=W.flip(0)), W, {0, 1}),
    ("rescaled weights", torch.nn.CrossEntropyLoss(weight=2 * W), W, {0}),
    ("label smoothing", torch.nn.CrossEntropyLoss(label_smoothing=0.1), None, {1}),
    ("sum reduction", torch.nn.CrossEntropyLoss(reduction="sum"), None, {1}),
])
def test_wrong_loss_configurations_still_fail(name, criterion, expected, failing):
    z, y = _batch(1)
    reported = float(criterion(z, y))
    verdict = _verdict(check_loss(criterion, z, y, reported, None if expected is None else expected.numpy()))
    assert {i for i in failing if not verdict[i]} == failing, (name, verdict)
    assert not all(verdict)


@pytest.mark.parametrize("weights", [None, W], ids=["unweighted", "weighted"])
def test_wrong_reported_loss_still_fails(weights):
    z, y = _batch(2)
    w = None if weights is None else weights.numpy()
    crit = build_criterion({}, w)
    good = float(crit(z, y))
    for offset, ok in ((0.0, True), (0.0019, True), (-0.0019, True), (0.0021, False), (-0.0021, False), (0.05, False)):
        assert _verdict(check_loss(crit, z, y, good + offset, w)) == [True, True, ok], offset
    assert not _verdict(check_loss(crit, z, y, float("nan"), w))[2]
    other = float(build_criterion({}, None if weights is not None else W.numpy())(z, y))  # the other arm's loss
    assert not _verdict(check_loss(crit, z, y, other, w))[2]


# --------------------------------------------------------------------------- selection rule
def _fake(gains_b1, gains_b2, acc=0.0, strict=0.0, bg=(0.8, 0.8, 0.8)):
    rows = []
    base = {"B0": 0.979, "B1": None, "B2": None}
    for arm, gains in (("B0", [0, 0, 0]), ("B1", gains_b1), ("B2", gains_b2)):
        for seed, g in enumerate(gains):
            r = {k: 0.0 for k in ["val_balanced_accuracy", "strict_accuracy", "strict_balanced_accuracy",
                                  "minority_recall", "black_grass_recall", "black_grass_precision", "bg_as_lsb",
                                  "lsb_as_bg", "best_epoch", "epochs_run", "train_seconds"]}
            r |= {"arm": arm, "seed": seed, "val_macro_f1": base["B0"] + g,
                  "val_accuracy": 0.98 + (acc if arm != "B0" else 0), "strict_macro_f1": 0.977 + (strict if arm != "B0" else 0),
                  "black_grass_f1": bg[["B0", "B1", "B2"].index(arm)]}
            rows.append(r)
    return summarize(rows)


def test_selection_rule():
    good, small, one_seed = [0.004, 0.003, 0.003], [0.001, 0.001, 0.001], [0.02, -0.001, -0.001]
    assert apply_selection(*_fake(small, one_seed), CRITERIA)["selected"] is None  # too small / only one seed up
    two_seeds = apply_selection(*_fake(small, [0.01, 0.01, -0.001]), CRITERIA)
    assert two_seeds["selected"] == "B2" and two_seeds["verdicts"]["B2"]["tests"]["positive_seeds"]
    assert apply_selection(*_fake(small, [0.01, 0.01, 0.0]), CRITERIA)["selected"] == "B2"
    assert apply_selection(*_fake(small, [0.02, 0.0, 0.0]), CRITERIA)["selected"] is None  # zero is no improvement
    d = apply_selection(*_fake(good, small), CRITERIA)
    assert d["selected"] == "B1" and d["propose_b3"]
    assert apply_selection(*_fake(good, good, acc=-0.006), CRITERIA)["selected"] is None  # accuracy guard
    assert apply_selection(*_fake(good, good, strict=-0.001), CRITERIA)["selected"] is None  # strict guard
    assert apply_selection(*_fake(good, [0.008] * 3), CRITERIA)["selected"] == "B2"  # clearly better
    close = [0.0045, 0.0035, 0.0035]
    assert apply_selection(*_fake(good, close, bg=(0.8, 0.85, 0.9)), CRITERIA)["selected"] == "B2"  # tie: Black-grass F1
    assert apply_selection(*_fake(good, close, bg=(0.8, 0.9, 0.9)), CRITERIA)["selected"] == "B1"  # tie: preference
