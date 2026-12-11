import numpy as np
import torch

from src.evaluation.metrics import compute_metrics
from src.fusion.fusion import (EarlyFusion, GatedFusion, late_fusion,
                               mean_text_gate)
from src.training.train import predict, train_model

LABELS = [str(i) for i in range(3)]


def make_data(n, rng, audio_informative=True):
    """Class id is visible in the text vector; audio either shows it too or is pure noise."""
    y = rng.integers(0, 3, n)
    text = rng.normal(size=(n, 10)).astype(np.float32)
    text[np.arange(n), y] += 3.0
    audio = rng.normal(size=(n, 6)).astype(np.float32)
    if audio_informative:
        audio[np.arange(n), y] += 3.0
    return np.concatenate([text, audio], axis=1), y


def test_output_shapes():
    x = torch.randn(5, 16)
    assert EarlyFusion(10, 6, 3)(x).shape == (5, 3)
    m = GatedFusion(10, 6, 3, proj=8)
    assert m(x).shape == (5, 3)
    g, _, _ = m.gate_values(x)
    assert g.shape == (5, 8) and ((g > 0) & (g < 1)).all()


def test_early_and_gated_learn():
    rng = np.random.default_rng(0)
    x, y = make_data(400, rng)
    for model in (EarlyFusion(10, 6, 3), GatedFusion(10, 6, 3, proj=16)):
        model, _ = train_model(model, x[:300], y[:300], x[300:], y[300:], n_classes=3,
                               epochs=25, batch_size=16, lr=0.01, verbose=False)
        _, pred = predict(model, x[300:])
        assert compute_metrics(y[300:], pred, LABELS)["macro_f1"] > 0.9


def test_gate_prefers_the_informative_modality():
    """When audio is pure noise, the gate should lean towards text (> 0.5)."""
    rng = np.random.default_rng(1)
    x, y = make_data(600, rng, audio_informative=False)
    model = GatedFusion(10, 6, 3, proj=16)
    model, _ = train_model(model, x[:450], y[:450], x[450:], y[450:], n_classes=3,
                           epochs=30, batch_size=16, lr=0.01, verbose=False)
    mean_gate, per_sample = mean_text_gate(model, x[450:])
    assert mean_gate > 0.5 and len(per_sample) == 150


def test_late_fusion_weight_follows_better_model():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 300)
    good = np.eye(3)[y] * 0.8 + 0.1                      # confident and correct
    noise = rng.dirichlet(np.ones(3), size=300)           # uninformative
    probs, w = late_fusion(good, noise, y, good, noise)
    assert w > 0.5                  # ties between equally good weights pick the first one
    assert (probs.argmax(1) == y).mean() > 0.95
    _, w2 = late_fusion(good, noise, weight=0.3)
    assert w2 == 0.3
