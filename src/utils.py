"""Small helpers shared by every script: config loading, seeding, paths."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

# repo root = the folder that contains src/
ROOT = Path(__file__).resolve().parent.parent


def load_config(path="configs/default.yaml"):
    """Read the yaml config. Relative paths are taken from the repo root."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Make runs repeatable (python, numpy and torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve(rel_path):
    """Turn a path from the config into an absolute path under the repo root."""
    return ROOT / rel_path
