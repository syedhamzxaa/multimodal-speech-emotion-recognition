"""Plots made only from saved result files (nothing is invented here)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no window needed, just save png files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ORDER = ["text", "audio", "early", "late", "gated"]
MODEL_NAMES = {"text": "Text only", "audio": "Audio only", "early": "Early fusion",
               "late": "Late fusion", "gated": "Gated fusion"}


def load_fusion_runs(fusion_dir, audio_kind):
    """One row per (model, fraction, seed) with the test scores."""
    rows = []
    for path in sorted(Path(fusion_dir).glob(f"{audio_kind}_f*_s*.json")):
        res = json.loads(path.read_text())
        s = res["settings"]
        for model in MODEL_ORDER:
            t = res[model]["test"]
            rows.append({"model": model, "fraction": s["fraction"], "seed": s["seed"],
                         "accuracy": t["accuracy"], "macro_f1": t["macro_f1"],
                         "weighted_f1": t["weighted_f1"]})
    return pd.DataFrame(rows)


def plot_model_comparison(df, path, fraction=1.0, metric="macro_f1"):
    """Bar chart: mean +- std over seeds for every model at one data fraction."""
    sub = df[df.fraction == fraction]
    stats = sub.groupby("model")[metric].agg(["mean", "std"]).reindex(MODEL_ORDER)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar([MODEL_NAMES[m] for m in stats.index], stats["mean"],
           yerr=stats["std"].fillna(0), capsize=4, color="#4c72b0")
    for i, (v, s) in enumerate(zip(stats["mean"], stats["std"].fillna(0))):
        ax.text(i, v + s + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylabel(metric.replace("_", " ") + " (test)")
    ax.set_title(f"Model comparison, {int(fraction * 100)}% of training data\n"
                 f"(mean +- std over {sub.seed.nunique()} seeds)")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fraction_curves(df, path, metric="macro_f1"):
    """Score against the share of training data used."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for model in MODEL_ORDER:
        g = df[df.model == model].groupby("fraction")[metric].agg(["mean", "std"]).fillna(0)
        ax.plot(g.index * 100, g["mean"], marker="o", label=MODEL_NAMES[model])
        ax.fill_between(g.index * 100, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.15)
    ax.set_xlabel("training data used (%)")
    ax.set_ylabel(metric.replace("_", " ") + " (test)")
    ax.set_title("Performance against amount of training data")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, labels, title, path):
    """Confusion matrix with each row scaled to 1 (recall per true class)."""
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(history, title, path):
    """Train/dev loss and dev macro-F1 per epoch (shows over-fitting)."""
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    a1.plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
    if "dev_loss" in history[0]:
        a1.plot(ep, [h["dev_loss"] for h in history], marker="o", label="dev")
    a1.set_xlabel("epoch")
    a1.set_ylabel("loss")
    a1.legend()
    a2.plot(ep, [h["dev_macro_f1"] for h in history], marker="o", color="green")
    a2.set_xlabel("epoch")
    a2.set_ylabel("dev macro-F1")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gate_by_class(gate_dicts, path):
    """Average share of text used by the gated model for each true emotion.

    gate_dicts: list (one per seed) of {emotion: mean text gate}.
    Above 0.5 = the model leans on text, below 0.5 = on audio.
    """
    labels = list(gate_dicts[0])
    vals = np.array([[g[l] for l in labels] for g in gate_dicts])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(labels, vals.mean(0), yerr=vals.std(0), capsize=4, color="#dd8452")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("average text gate (1 = only text)")
    ax.set_title("How much the gated model relies on text, by true emotion")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
