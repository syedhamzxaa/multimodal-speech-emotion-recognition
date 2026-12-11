"""Metrics used for every model, so the comparison is fair.

Macro-F1 is the headline number: it averages F1 over the classes equally,
so rare emotions (fear, disgust) count as much as the common 'neutral'.
Accuracy alone is misleading on MELD because of class imbalance.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)


def compute_metrics(y_true, y_pred, labels):
    """Return a dict of overall scores, per-class scores and the confusion matrix."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx = list(range(len(labels)))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=idx, average="macro", zero_division=0)
    _, _, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=idx, average="weighted", zero_division=0)
    per_class = classification_report(
        y_true, y_pred, labels=idx, target_names=labels,
        output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "weighted_f1": float(w_f1),
        "per_class": {k: per_class[k] for k in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
    }
