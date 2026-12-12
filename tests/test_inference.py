import numpy as np

from src.inference import (build_model, fit_scaler, load_bundle, predict_emotion,
                           save_bundle)

LABELS = list("abcdefg")


def make_bundle(tmp_path):
    rng = np.random.default_rng(0)
    scalers = {"text": fit_scaler(rng.normal(size=(20, 8)).astype(np.float32)),
               "audio": fit_scaler(rng.normal(size=(20, 6)).astype(np.float32))}
    models = {name: build_model(name, 8, 6, 7).eval() for name in ("text", "audio", "gated")}
    save_bundle(tmp_path / "demo.pt", models, scalers, LABELS, layer=12)
    return models, load_bundle(tmp_path / "demo.pt")


def test_saved_bundle_gives_same_predictions(tmp_path):
    models, bundle = make_bundle(tmp_path)
    assert bundle["labels"] == LABELS and bundle["layer"] == 12
    for name, model in models.items():
        for a, b in zip(model.parameters(), bundle["models"][name].parameters()):
            assert np.allclose(a.detach().numpy(), b.detach().numpy())


def test_predict_uses_only_the_inputs_given(tmp_path):
    _, bundle = make_bundle(tmp_path)
    text, audio = np.ones(8, np.float32), np.ones(6, np.float32)

    probs, gate = predict_emotion(bundle, text_vec=text)
    assert list(probs) == ["text"] and gate is None

    probs, gate = predict_emotion(bundle, audio_vec=audio)
    assert list(probs) == ["audio"] and gate is None

    probs, gate = predict_emotion(bundle, text_vec=text, audio_vec=audio)
    assert list(probs) == ["text", "audio", "gated"] and 0 < gate < 1
    for p in probs.values():
        assert p.shape == (7,) and np.isclose(p.sum(), 1, atol=1e-5)
