import numpy as np
import pytest

from src.text.cleaning import clean_text
from src.text.embed import embed_texts, load_encoder
from src.utils import load_config


def test_clean_text_basic():
    assert clean_text("  Hello   there!\n") == "Hello there!"
    assert clean_text(None) == ""


def test_clean_text_fixes_broken_apostrophe():
    broken = "Iâ\u0080\u0099m fine"      # what MELD sometimes contains
    assert clean_text(broken) == "I'm fine"


def test_clean_text_fixes_control_char_apostrophe():
    # the real MELD csv has U+0092 where an apostrophe should be ("he\x92s")
    assert clean_text("heÂ\u0092s lost it") == "he's lost it"
    assert clean_text("he\u0092s lost it") == "he's lost it"


def test_clean_text_keeps_normal_text():
    assert clean_text("Café is nice?") == "Café is nice?"


@pytest.fixture(scope="module")
def encoder():
    name = load_config()["text"]["model_name"]
    try:
        return load_encoder(name)
    except OSError:
        pytest.skip("DistilBERT not in the local cache")


def test_embedding_shape_and_determinism(encoder):
    tok, model = encoder
    a = embed_texts(["I am so happy!", "This is terrible."], tok, model)
    b = embed_texts(["I am so happy!"], tok, model)
    assert a.shape == (2, 768)
    assert np.allclose(a[0], b[0], atol=1e-4)     # padding must not change the result
    assert not np.allclose(a[0], a[1])            # different text, different vector
