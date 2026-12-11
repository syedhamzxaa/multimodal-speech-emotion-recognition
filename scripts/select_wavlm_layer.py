"""Pick the WavLM layer that works best for emotion, using DEV scores only.

    python -m scripts.select_wavlm_layer

Trains a small MLP head on each of the 13 layers (same settings for all) and
saves the scores and the winner to results/wavlm_layer_selection.json.
The test set is not touched here.
"""
import json

import numpy as np

from src.data.loading import load_features
from src.models.heads import MLPHead
from src.training.train import predict, train_model
from src.evaluation.metrics import compute_metrics
from src.utils import load_config, resolve, set_seed


def main():
    cfg = load_config()
    labels = cfg["labels"]
    tr = load_features("train", ("wavlm", "label"))
    dev = load_features("dev", ("wavlm", "label"))
    scores = {}
    for layer in range(13):
        set_seed(42)
        x_tr = tr["wavlm"][:, layer].astype(np.float32)
        x_dev = dev["wavlm"][:, layer].astype(np.float32)
        mean, std = x_tr.mean(0, keepdims=True), x_tr.std(0, keepdims=True) + 1e-6
        x_tr, x_dev = (x_tr - mean) / std, (x_dev - mean) / std
        model, _ = train_model(MLPHead(768, len(labels)), x_tr, tr["label"], x_dev, dev["label"],
                               n_classes=len(labels), epochs=30, patience=5, seed=42,
                               verbose=False)
        _, pred = predict(model, x_dev)
        scores[layer] = compute_metrics(dev["label"], pred, labels)["macro_f1"]
        print(f"layer {layer:2d}: dev macro-F1 {scores[layer]:.3f}")
    best = max(scores, key=scores.get)
    out = resolve(cfg["paths"]["results_dir"]) / "wavlm_layer_selection.json"
    out.write_text(json.dumps({"dev_macro_f1_by_layer": scores, "best_layer": best}, indent=1))
    print("best layer:", best)


if __name__ == "__main__":
    main()
