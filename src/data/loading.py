"""Load the cached feature arrays for a split."""
import numpy as np

from src.utils import load_config, resolve


def feature_dir():
    cfg = load_config()
    return resolve(cfg["paths"]["processed_dir"]) / "features"


def load_features(split, names=("label",)):
    """Return a dict with the requested arrays, e.g. names=('mel', 'label')."""
    d = feature_dir()
    missing = [f"{split}_{n}.npy" for n in names if not (d / f"{split}_{n}.npy").exists()]
    if missing:
        raise SystemExit(f"features not found: {', '.join(missing)} in {d}\n"
                         "Prepare the data and features first (see 'Running it' in the README).")
    return {n: np.load(d / f"{split}_{n}.npy") for n in names}


def standardize(train, *others):
    """Scale features to zero mean / unit std using TRAIN statistics only."""
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True) + 1e-6
    return [(a - mean) / std for a in (train, *others)]


def normalize_mel(train, *others):
    """Scalar mean/std normalisation of spectrograms (kept as float16)."""
    sub = train[:: max(1, len(train) // 2000)].astype(np.float32)
    mean, std = float(sub.mean()), float(sub.std()) + 1e-6
    return [((a.astype(np.float32) - mean) / std).astype(np.float16) for a in (train, *others)]
