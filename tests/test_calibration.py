"""Phase 4b: calibration metrics against independent, deliberately naive implementations and hand-computed cases."""
import math

import numpy as np
import pytest

from plant_seedlings.calibration import (
    N_BINS,
    brier_score,
    calibration_metrics,
    expected_calibration_error,
    negative_log_likelihood,
    reliability_bins,
    softmax64,
)


def _naive_probs(z):
    return [[math.exp(v) / sum(math.exp(w) for w in row) for v in row] for row in z]


def _naive(z, y):
    p = _naive_probs(z)
    n = len(y)
    nll = -sum(math.log(p[i][y[i]]) for i in range(n)) / n
    brier = sum(sum((p[i][k] - (1.0 if k == y[i] else 0.0)) ** 2 for k in range(len(p[i]))) for i in range(n)) / n
    conf = [max(r) for r in p]
    ok = [r.index(max(r)) == y[i] for i, r in enumerate(p)]
    ece = 0.0
    for b in range(N_BINS):  # (b/15, (b+1)/15]
        idx = [i for i in range(n) if b / N_BINS < conf[i] <= (b + 1) / N_BINS]
        if idx:
            ece += len(idx) / n * abs(sum(ok[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return ece, nll, brier


@pytest.fixture
def case():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 12)) * 2.5
    y = rng.integers(0, 12, size=200)
    z[np.arange(120), y[:120]] += 3.0  # most images are classified correctly, some are not
    return z, y


def test_metrics_equal_a_naive_python_implementation(case):
    z, y = case
    ece, nll, brier = _naive(z.tolist(), y.tolist())
    m = calibration_metrics(z, y)
    assert m["ece"] == pytest.approx(ece, abs=1e-12) and m["nll"] == pytest.approx(nll, abs=1e-12)
    assert m["brier"] == pytest.approx(brier, abs=1e-12)
    assert expected_calibration_error(z, y) == m["ece"] and negative_log_likelihood(z, y) == m["nll"] and brier_score(z, y) == m["brier"]


def test_hand_computed_cases():
    # two images, K = 3: p = (0.8, 0.1, 0.1) true 0 (right); p = (0.5, 0.3, 0.2) true 1 (wrong)
    z = np.log(np.array([[0.8, 0.1, 0.1], [0.5, 0.3, 0.2]]))
    y = np.array([0, 1])
    assert negative_log_likelihood(z, y) == pytest.approx(-(math.log(0.8) + math.log(0.3)) / 2)
    assert brier_score(z, y) == pytest.approx((0.04 + 0.01 + 0.01 + 0.25 + 0.49 + 0.04) / 2)
    # bins: 0.8 -> (0.7333, 0.8] accuracy 1; 0.5 -> (0.4667, 0.5333] accuracy 0
    assert expected_calibration_error(z, y) == pytest.approx(0.5 * abs(1 - 0.8) + 0.5 * abs(0 - 0.5))
    m = calibration_metrics(z, y)
    assert m["confidence_correct"] == pytest.approx(0.8) and m["confidence_wrong"] == pytest.approx(0.5) and m["n_wrong"] == 1


def test_perfectly_calibrated_and_extreme_cases():
    z = np.zeros((10, 4))  # uniform: confidence 0.25 everywhere, accuracy decided by labels
    y = np.array([0] * 3 + [1] * 7)  # argmax of ties = class 0 -> accuracy 0.3
    assert expected_calibration_error(z, y) == pytest.approx(abs(0.3 - 0.25))
    sure = np.full((5, 3), -1e3)
    sure[:, 2] = 1e3
    m = calibration_metrics(sure, np.full(5, 2))
    assert m["ece"] == pytest.approx(0.0, abs=1e-12) and m["nll"] == pytest.approx(0.0, abs=1e-12) and m["brier"] == pytest.approx(0.0, abs=1e-12)
    wrong = calibration_metrics(sure, np.zeros(5, dtype=int))
    assert wrong["brier"] == pytest.approx(2.0) and wrong["ece"] == pytest.approx(1.0) and wrong["nll"] > 1e3  # finite and huge, not inf/nan
    assert math.isnan(wrong["confidence_correct"]) and not math.isnan(wrong["confidence_wrong"])


def test_bins_partition_the_images_and_a_confidence_of_one_stays_in_the_last_bin(case):
    z, y = case
    bins = reliability_bins(z, y)
    assert len(bins) == N_BINS and sum(b["count"] for b in bins) == len(y)
    sure = np.array([[1e3, 0.0, 0.0]])
    assert reliability_bins(sure, np.array([0]))[-1]["count"] == 1
    assert softmax64(sure).max() <= 1.0


def test_invariances_and_inputs(case):
    z, y = case
    m = calibration_metrics(z, y)
    shifted = calibration_metrics(z + 123.0, y)  # softmax is shift invariant
    assert all(shifted[k] == pytest.approx(m[k], abs=1e-9) for k in ("ece", "nll", "brier"))
    assert calibration_metrics(z.astype(np.float32), y)["nll"] == pytest.approx(m["nll"], abs=1e-4)
    for bad_z, bad_y in ((z[:, 0], y), (z, y[:-1]), (np.where(np.eye(200, 12) > 0, np.nan, z), y), (z, y + 12), (z, y.astype(float)), (z[:0], y[:0])):
        with pytest.raises(ValueError):
            calibration_metrics(bad_z, bad_y)


def test_label_smoothing_style_logits_are_less_confident(case):
    z, y = case
    assert calibration_metrics(z * 0.5, y)["mean_confidence"] < calibration_metrics(z, y)["mean_confidence"]


def test_the_binning_is_the_predefined_one_15_equal_width_bins_closed_on_the_right():
    assert N_BINS == 15
    assert len(reliability_bins(np.zeros((5, 5)), np.zeros(5, dtype=int))) == 15
    # uniform logits over 5 classes: confidence exactly 0.2 = 3/15, which belongs to the bin (2/15, 3/15], not to (3/15, 4/15]
    bins = reliability_bins(np.zeros((5, 5)), np.zeros(5, dtype=int))
    assert [b["count"] for b in bins].index(5) == 2 and bins[2]["upper"] == pytest.approx(0.2)
    # 15 bins and not 10: confidence 0.25 lies in (3/15, 4/15] -> bin 3 (with 10 bins it would be bin 2)
    quarter = reliability_bins(np.zeros((4, 4)), np.zeros(4, dtype=int))
    assert [b["count"] for b in quarter].index(4) == 3
