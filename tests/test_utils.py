import torch

from src.utils import load_config, resolve, set_seed


def test_config_has_seven_labels():
    cfg = load_config()
    assert len(cfg["labels"]) == 7
    assert cfg["audio"]["sample_rate"] == 16000


def test_set_seed_is_repeatable():
    set_seed(1)
    a = torch.rand(3)
    set_seed(1)
    b = torch.rand(3)
    assert torch.equal(a, b)


def test_resolve_is_absolute():
    assert resolve("data/raw").is_absolute()
