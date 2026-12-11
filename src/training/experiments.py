"""Train and test every model for ONE (fraction, seed) pair.

All models see exactly the same training subset, the same standardisation
(fitted on that subset) and the same training settings, so differences come
from the model and not from the setup.
"""
import time

import numpy as np
import torch

from src.data.subset import stratified_fraction
from src.evaluation.metrics import compute_metrics
from src.fusion.fusion import EarlyFusion, GatedFusion, late_fusion, mean_text_gate
from src.models.heads import MLPHead
from src.training.train import predict, train_model
from src.utils import set_seed


def _scale(train, *others):
    mean, std = train.mean(0, keepdims=True), train.std(0, keepdims=True) + 1e-6
    return [((a - mean) / std).astype(np.float32) for a in (train, *others)]


def run_all_models(data, fraction, seed, labels, epochs=30, batch_size=32, lr=1e-3,
                   weight_decay=1e-4, patience=5):
    """data[split] = dict(text=(N,dt), audio=(N,da), label=(N,)) for train/dev/test.

    Returns {model_name: result dict}. The test set is only used to report the
    final scores of each model after training on train and stopping on dev.
    """
    n_cls = len(labels)
    idx = stratified_fraction(data["train"]["label"], fraction, seed)
    y_tr = data["train"]["label"][idx]
    y_dev, y_te = data["dev"]["label"], data["test"]["label"]

    t_tr, t_dev, t_te = _scale(data["train"]["text"][idx], data["dev"]["text"], data["test"]["text"])
    a_tr, a_dev, a_te = _scale(data["train"]["audio"][idx], data["dev"]["audio"], data["test"]["audio"])
    cat = lambda t, a: np.concatenate([t, a], axis=1)
    x = {"text": (t_tr, t_dev, t_te), "audio": (a_tr, a_dev, a_te),
         "early": (cat(t_tr, a_tr), cat(t_dev, a_dev), cat(t_te, a_te))}
    x["gated"] = x["early"]
    dt, da = t_tr.shape[1], a_tr.shape[1]

    def build(name):
        set_seed(seed)
        return {"text": lambda: MLPHead(dt, n_cls), "audio": lambda: MLPHead(da, n_cls),
                "early": lambda: EarlyFusion(dt, da, n_cls),
                "gated": lambda: GatedFusion(dt, da, n_cls)}[name]()

    results, probs = {}, {}
    for name in ["text", "audio", "early", "gated"]:
        tr, dev, te = x[name]
        model = build(name)
        start = time.time()
        model, hist = train_model(model, tr, y_tr, dev, y_dev, n_classes=n_cls, epochs=epochs,
                                  batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                                  patience=patience, seed=seed, verbose=False)
        seconds = time.time() - start
        p_dev, pred_dev = predict(model, dev)
        p_te, pred_te = predict(model, te)
        probs[name] = (p_dev, p_te)
        results[name] = {
            "dev": compute_metrics(y_dev, pred_dev, labels),
            "test": compute_metrics(y_te, pred_te, labels),
            "history": hist, "n_train": int(len(idx)), "train_seconds": round(seconds, 1),
            "n_params": sum(p.numel() for p in model.parameters()),
        }
        if name == "gated":
            mean_gate, per_sample = mean_text_gate(model, te)
            results[name]["mean_text_gate_test"] = mean_gate
            # does the model lean on text more for some emotions than others?
            results[name]["text_gate_by_true_class"] = {
                labels[c]: float(per_sample[y_te == c].mean()) for c in range(n_cls)
                if (y_te == c).any()}

    fused_te, w = late_fusion(probs["text"][1], probs["audio"][1], y_dev,
                              probs["text"][0], probs["audio"][0])
    fused_dev, _ = late_fusion(probs["text"][0], probs["audio"][0], weight=w)
    results["late"] = {
        "dev": compute_metrics(y_dev, fused_dev.argmax(1), labels),
        "test": compute_metrics(y_te, fused_te.argmax(1), labels),
        "text_weight": w, "n_train": int(len(idx)), "train_seconds": 0.0,
        "n_params": results["text"]["n_params"] + results["audio"]["n_params"],
    }
    return results
