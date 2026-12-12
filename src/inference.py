"""Save the trained classifiers and use them on new input.

A "bundle" is one file holding the three classifiers (text, audio, gated),
the mean/std used to scale their inputs, the labels and the WavLM layer.
"""
import numpy as np
import torch

from src.fusion.fusion import GatedFusion, mean_text_gate
from src.models.heads import MLPHead
from src.training.train import predict


def build_model(name, text_dim, audio_dim, n_classes):
    if name == "text":
        return MLPHead(text_dim, n_classes)
    if name == "audio":
        return MLPHead(audio_dim, n_classes)
    return GatedFusion(text_dim, audio_dim, n_classes)


def fit_scaler(x):
    """Mean and std of the training features."""
    return x.mean(0, keepdims=True).astype(np.float32), (x.std(0, keepdims=True) + 1e-6).astype(np.float32)


def scale(x, scaler):
    mean, std = scaler
    return ((x - mean) / std).astype(np.float32)


def save_bundle(path, models, scalers, labels, layer):
    torch.save({
        "models": {name: m.state_dict() for name, m in models.items()},
        "scalers": {name: [torch.from_numpy(a) for a in s] for name, s in scalers.items()},
        "labels": list(labels),
        "layer": int(layer),
    }, path)


def load_bundle(path):
    saved = torch.load(path, weights_only=True)
    scalers = {name: tuple(a.numpy() for a in s) for name, s in saved["scalers"].items()}
    text_dim = scalers["text"][0].shape[1]
    audio_dim = scalers["audio"][0].shape[1]
    models = {}
    for name, state in saved["models"].items():
        models[name] = build_model(name, text_dim, audio_dim, len(saved["labels"]))
        models[name].load_state_dict(state)
        models[name].eval()
    return {"models": models, "scalers": scalers,
            "labels": saved["labels"], "layer": saved["layer"]}


def predict_emotion(bundle, text_vec=None, audio_vec=None):
    """Probabilities for one utterance from whatever input is available.

    Returns (dict model name -> probabilities, text gate or None).
    """
    models, scalers = bundle["models"], bundle["scalers"]
    out, gate, t, a = {}, None, None, None
    if text_vec is not None:
        t = scale(text_vec.reshape(1, -1), scalers["text"])
        out["text"] = predict(models["text"], t)[0][0]
    if audio_vec is not None:
        a = scale(audio_vec.reshape(1, -1), scalers["audio"])
        out["audio"] = predict(models["audio"], a)[0][0]
    if t is not None and a is not None:
        x = np.concatenate([t, a], axis=1)
        out["gated"] = predict(models["gated"], x)[0][0]
        gate = mean_text_gate(models["gated"], x)[0]
    return out, gate
