"""Tables for the dashboard, built from saved results and cached features.

Nothing here draws anything, so every function can be tested on its own.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference import scale
from src.training.train import predict
from src.visualization.plots import MODEL_NAMES, MODEL_ORDER, load_fusion_runs

SPLITS = ["train", "dev", "test"]


def load_scores(fusion_dir, audio_kind="wavlm"):
    """One row per (model, fraction, seed) with the test scores."""
    df = load_fusion_runs(fusion_dir, audio_kind)
    if not df.empty:
        df["name"] = df["model"].map(MODEL_NAMES)
    return df


def summarise(scores, metrics=("macro_f1", "weighted_f1", "accuracy")):
    """Mean and std over seeds for every (model, fraction)."""
    out = scores.groupby(["model", "fraction"])[list(metrics)].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out = out.fillna(0).reset_index()
    out["name"] = out["model"].map(MODEL_NAMES)
    return out


def load_run(fusion_dir, fraction, seed, audio_kind="wavlm"):
    path = Path(fusion_dir) / f"{audio_kind}_f{fraction}_s{seed}.json"
    return json.loads(path.read_text())


def per_class_table(runs, labels):
    """Mean test F1 per (model, emotion) over the given runs."""
    rows = []
    for model in MODEL_ORDER:
        for label in labels:
            f1 = [r[model]["test"]["per_class"][label]["f1-score"] for r in runs]
            rows.append({"model": model, "name": MODEL_NAMES[model],
                         "emotion": label, "f1": float(np.mean(f1))})
    return pd.DataFrame(rows)


def confusion_table(matrix, labels):
    """Long table: one row per (true, predicted) with the count and row share."""
    rows = []
    for i, true in enumerate(labels):
        total = sum(matrix[i])
        for j, pred in enumerate(labels):
            rows.append({"true": true, "predicted": pred, "count": int(matrix[i][j]),
                         "share": matrix[i][j] / total if total else 0.0})
    return pd.DataFrame(rows)


def history_table(run, model):
    return pd.DataFrame(run[model]["history"])


def class_counts(processed_dir):
    """Utterances per emotion and split, or None if the data is not prepared."""
    frames = []
    for split in SPLITS:
        path = Path(processed_dir) / f"{split}.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        counts = df[df.has_audio]["emotion"].value_counts().rename_axis("emotion")
        frame = counts.reset_index(name="count")
        frame["split"] = split
        frame["share"] = frame["count"] / frame["count"].sum()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def predictions_table(meta, text_emb, audio, bundle):
    """What the three demo models predict for every row of a split.

    meta has columns id, text, emotion; text_emb and audio are feature arrays
    in the same row order.
    """
    labels = bundle["labels"]
    t = scale(text_emb, bundle["scalers"]["text"])
    a = scale(audio, bundle["scalers"]["audio"])
    inputs = {"text": t, "audio": a, "gated": np.concatenate([t, a], axis=1)}
    table = meta[["id", "text", "emotion"]].reset_index(drop=True).copy()
    for name, x in inputs.items():
        probs, pred = predict(bundle["models"][name], x)
        table[f"{name}_pred"] = [labels[i] for i in pred]
        table[f"{name}_conf"] = probs.max(axis=1)
    return table
