import numpy as np

from src.training.experiments import run_all_models

LABELS = ["a", "b", "c"]


def fake_split(n, rng):
    y = rng.integers(0, 3, n)
    text = rng.normal(size=(n, 12)).astype(np.float32)
    text[np.arange(n), y] += 2.0
    audio = rng.normal(size=(n, 8)).astype(np.float32)
    audio[np.arange(n), y] += 1.0
    return {"text": text, "audio": audio, "label": y}


def test_run_all_models_smoke():
    rng = np.random.default_rng(0)
    data = {"train": fake_split(300, rng), "dev": fake_split(80, rng), "test": fake_split(90, rng)}
    res = run_all_models(data, fraction=0.5, seed=1, labels=LABELS, epochs=8)
    assert set(res) == {"text", "audio", "early", "gated", "late"}
    for r in res.values():
        assert 0.0 <= r["test"]["macro_f1"] <= 1.0
        assert abs(r["n_train"] - 150) <= 3      # per-class rounding can add a sample or two
    assert res["text"]["test"]["macro_f1"] > 0.6          # signal is easy to see
    assert 0.0 <= res["gated"]["mean_text_gate_test"] <= 1.0
    assert set(res["gated"]["text_gate_by_true_class"]) == set(LABELS)
    assert 0.0 <= res["late"]["text_weight"] <= 1.0


def test_same_seed_gives_same_result():
    rng = np.random.default_rng(3)
    data = {"train": fake_split(200, rng), "dev": fake_split(60, rng), "test": fake_split(60, rng)}
    a = run_all_models(data, 1.0, 5, LABELS, epochs=4)
    b = run_all_models(data, 1.0, 5, LABELS, epochs=4)
    assert a["early"]["test"]["macro_f1"] == b["early"]["test"]["macro_f1"]
