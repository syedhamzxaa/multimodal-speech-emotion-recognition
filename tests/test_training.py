import numpy as np
import torch
from torch import nn

from src.data.subset import class_weights, stratified_fraction
from src.evaluation.metrics import compute_metrics
from src.training.train import predict, train_model

LABELS = ["a", "b", "c"]


def test_metrics_match_hand_calculation():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 0, 2, 2]
    m = compute_metrics(y_true, y_pred, LABELS)
    assert abs(m["accuracy"] - 5 / 6) < 1e-9
    # class b: precision 1/1, recall 1/2 -> f1 = 2/3 ; a: p=2/3 r=1 f1=0.8 ; c: f1=1
    assert abs(m["per_class"]["b"]["f1-score"] - 2 / 3) < 1e-9
    assert abs(m["macro_f1"] - (0.8 + 2 / 3 + 1.0) / 3) < 1e-9
    assert m["confusion_matrix"] == [[2, 0, 0], [1, 1, 0], [0, 0, 2]]


def test_metrics_handles_class_never_predicted():
    m = compute_metrics([0, 1, 2], [0, 0, 0], LABELS)
    assert m["per_class"]["c"]["f1-score"] == 0.0


def test_stratified_fraction_keeps_proportions():
    labels = np.array([0] * 80 + [1] * 18 + [2] * 2)
    idx = stratified_fraction(labels, 0.25, seed=1)
    sub = labels[idx]
    assert abs((sub == 0).sum() - 20) <= 1
    assert (sub == 2).sum() >= 1                    # rare class survives
    assert len(set(idx)) == len(idx)                # no duplicates
    assert np.array_equal(idx, stratified_fraction(labels, 0.25, seed=1))  # repeatable


def test_stratified_fraction_full():
    assert len(stratified_fraction(np.array([0, 1, 1]), 1.0, 0)) == 3


def test_class_weights_rare_class_larger():
    w = class_weights(np.array([0] * 90 + [1] * 10), 2)
    assert w[1] > w[0]


def test_training_learns_separable_data_and_restores_best():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    x = rng.normal(size=(300, 8)).astype(np.float32)
    x[np.arange(300), y] += 4.0                     # class id is easy to see in the features
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    model, hist = train_model(model, x[:200], y[:200], x[200:], y[200:], n_classes=3,
                              epochs=20, batch_size=16, lr=0.01, verbose=False)
    _, pred = predict(model, x[200:])
    m = compute_metrics(y[200:], pred, LABELS)
    assert m["macro_f1"] > 0.9
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert set(hist[0]) >= {"epoch", "train_loss", "dev_loss", "dev_macro_f1"}


def test_training_is_repeatable():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 4)).astype(np.float32)
    y = rng.integers(0, 2, 60)

    def run():
        torch.manual_seed(5)
        m = nn.Linear(4, 2)
        _, h = train_model(m, x[:40], y[:40], x[40:], y[40:], n_classes=2,
                           epochs=3, batch_size=8, seed=3, verbose=False)
        return [r["train_loss"] for r in h]

    assert run() == run()
