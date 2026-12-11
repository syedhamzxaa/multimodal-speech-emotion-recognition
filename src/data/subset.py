"""Helpers for building training subsets and class weights."""
import numpy as np


def stratified_fraction(labels, fraction, seed):
    """Pick `fraction` of the samples while keeping the class proportions.

    Returns sorted indices. Every class keeps at least one sample so no class
    disappears in the 10% experiment.
    """
    labels = np.asarray(labels)
    if fraction >= 1.0:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    picked = []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        n = max(1, int(round(len(cls_idx) * fraction)))
        picked.extend(rng.choice(cls_idx, size=n, replace=False))
    return np.sort(np.array(picked))


def class_weights(labels, n_classes):
    """Weight per class = total / (n_classes * count). Rare classes get bigger weights."""
    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    return (len(labels) / (n_classes * counts)).astype(np.float32)
