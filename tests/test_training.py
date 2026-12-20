import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from plant_seedlings.models import SimpleCNN
from plant_seedlings.seed import set_seed
from plant_seedlings.training import (
    EarlyStopping,
    compute_metrics,
    confusion,
    load_checkpoint,
    predict,
    save_checkpoint,
    train_one_epoch,
)


def test_metrics_known_values():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 0, 2, 2]
    m = compute_metrics(y_true, y_pred, num_classes=3)
    assert m["accuracy"] == pytest.approx(5 / 6)
    # F1: class0 = 0.8, class1 = 2/3, class2 = 1.0
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 1.0) / 3)
    assert m["micro_f1"] == pytest.approx(m["accuracy"])
    cm = confusion(y_true, y_pred, 3)
    assert cm.tolist() == [[2, 0, 0], [1, 1, 0], [0, 0, 2]]


def test_macro_f1_counts_absent_classes():
    # class 3 exists but is never predicted nor present -> still part of the macro average
    m = compute_metrics([0, 1, 2], [0, 1, 2], num_classes=4)
    assert m["macro_f1"] == pytest.approx(0.75)
    assert confusion([0, 1, 2], [0, 1, 2], 4).shape == (4, 4)


def test_early_stopping_max():
    es = EarlyStopping(patience=2, mode="max")
    assert es.step(0.5, 1) and es.step(0.6, 2)
    assert not es.step(0.6, 3) and not es.should_stop
    assert not es.step(0.55, 4) and es.should_stop
    assert es.best == 0.6 and es.best_epoch == 2


def test_early_stopping_min_and_disabled():
    es = EarlyStopping(patience=1, mode="min", enabled=False)
    es.step(1.0, 1)
    es.step(2.0, 2)
    assert not es.should_stop and es.best == 1.0


def _toy_loader(n=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.arange(n) % 3
    x[y == 1] += 1.5  # make classes separable
    x[y == 2] -= 1.5
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def test_train_one_epoch_reduces_loss():
    set_seed(0)
    model = SimpleCNN(num_classes=3, dropout=0.0)
    loader = _toy_loader()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    crit = torch.nn.CrossEntropyLoss()
    losses = [train_one_epoch(model, loader, crit, opt, torch.device("cpu"))["loss"] for _ in range(8)]
    assert losses[-1] < losses[0]


def test_predict_outputs():
    model = SimpleCNN(num_classes=3)
    loss, y, pred, prob = predict(model, _toy_loader(), torch.device("cpu"), torch.nn.CrossEntropyLoss())
    assert loss > 0 and y.shape == pred.shape == (24,)
    assert prob.shape == (24, 3) and np.allclose(prob.sum(1), 1, atol=1e-5)
    assert not model.training


def test_checkpoint_roundtrip(tmp_path):
    a, b = SimpleCNN(num_classes=3), SimpleCNN(num_classes=3)
    save_checkpoint(tmp_path / "best.pt", a, epoch=3, metrics={"val_macro_f1": 0.5}, cfg={"x": 1},
                    class_names=["a", "b", "c"])
    state = load_checkpoint(tmp_path / "best.pt", b)
    assert state["epoch"] == 3 and state["class_names"] == ["a", "b", "c"]
    for pa, pb in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.equal(pa, pb)


def test_seeding_makes_training_reproducible():
    def run():
        set_seed(123)
        model = SimpleCNN(num_classes=3)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        train_one_epoch(model, _toy_loader(), torch.nn.CrossEntropyLoss(), opt, torch.device("cpu"))
        return model.state_dict()

    s1, s2 = run(), run()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
