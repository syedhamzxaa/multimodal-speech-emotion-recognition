import numpy as np
import pytest

from src.audio.wavlm import load_wavlm, wavlm_layer_means


@pytest.fixture(scope="module")
def wavlm():
    try:
        return load_wavlm()
    except OSError:
        pytest.skip("WavLM not in the local cache")


def tone(freq, seconds=1.0, sr=16000):
    t = np.arange(int(sr * seconds)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_wavlm_output_shape_and_determinism(wavlm):
    ext, model = wavlm
    a = wavlm_layer_means(tone(300), ext, model)
    b = wavlm_layer_means(tone(300), ext, model)
    c = wavlm_layer_means(tone(900, 2.0), ext, model)
    assert a.shape == (13, 768)
    assert np.isfinite(a).all()
    assert np.allclose(a, b, atol=1e-5)
    assert not np.allclose(a, c, atol=1e-3)         # different sounds, different features
