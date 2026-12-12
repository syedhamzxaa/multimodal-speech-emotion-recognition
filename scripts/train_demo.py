"""Train the classifiers used by scripts/predict.py and save them.

    python -m scripts.train_demo

Needs the cached features (see the README). Same settings as the experiments
with all the training data and seed 42. Takes well under a minute on a CPU.
"""
import json

import numpy as np

from scripts.run_experiments import load_data
from src.evaluation.metrics import compute_metrics
from src.inference import build_model, fit_scaler, save_bundle, scale
from src.training.train import predict, train_model
from src.utils import load_config, resolve, set_seed

SEED = 42


def main():
    cfg = load_config()
    labels = cfg["labels"]
    results = resolve(cfg["paths"]["results_dir"])
    layer = json.loads((results / "wavlm_layer_selection.json").read_text())["best_layer"]
    data = load_data("wavlm", layer)

    scalers = {m: fit_scaler(data["train"][m]) for m in ("text", "audio")}
    x = {}
    for split in ("train", "dev", "test"):
        t = scale(data[split]["text"], scalers["text"])
        a = scale(data[split]["audio"], scalers["audio"])
        x[split] = {"text": t, "audio": a, "gated": _join(t, a)}

    dims = (x["train"]["text"].shape[1], x["train"]["audio"].shape[1])
    models = {}
    for name in ("text", "audio", "gated"):
        set_seed(SEED)
        model = build_model(name, *dims, len(labels))
        model, _ = train_model(model, x["train"][name], data["train"]["label"],
                               x["dev"][name], data["dev"]["label"], n_classes=len(labels),
                               epochs=30, patience=5, seed=SEED, verbose=False)
        _, pred = predict(model, x["test"][name])
        score = compute_metrics(data["test"]["label"], pred, labels)["macro_f1"]
        print(f"{name:6s} test macro-F1 {score:.3f}")
        models[name] = model

    out = resolve(cfg["paths"]["checkpoint_dir"])
    out.mkdir(parents=True, exist_ok=True)
    save_bundle(out / "demo.pt", models, scalers, labels, layer)
    print("saved", out / "demo.pt")


def _join(t, a):
    return np.concatenate([t, a], axis=1)


if __name__ == "__main__":
    main()
