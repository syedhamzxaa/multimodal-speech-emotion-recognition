import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.preprocessing.build_features import build_split_features
from src.text.embed import load_encoder
from src.utils import load_config

SR = 16000


def make_df(tmp_path):
    t = np.arange(SR) / SR
    for i, f in enumerate([220, 440]):
        sf.write(tmp_path / f"c{i}.wav", 0.4 * np.sin(2 * np.pi * f * t), SR)
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    return pd.DataFrame({
        "text": ["I am happy!", "go away", "broken one", "no audio at all"],
        "label": [3, 0, 2, 4],
        "wav_path": [str(tmp_path / n) for n in ["c0.wav", "c1.wav", "broken.wav", "missing.wav"]],
        "has_audio": [True, True, True, False],
    })


def test_audio_only_drops_bad_rows(tmp_path):
    cfg = load_config()
    arrays, kept = build_split_features(make_df(tmp_path), cfg, show_progress=False)
    assert len(kept) == 2                          # broken + missing were dropped
    assert arrays["mel"].shape == (2, 64, 376) and arrays["mel"].dtype == np.float16
    assert arrays["hand"].shape == (2, 34)
    assert list(arrays["label"]) == [3, 0]
    assert "text_emb" not in arrays


def test_text_rows_stay_aligned_with_audio(tmp_path):
    cfg = load_config()
    try:
        tok, model = load_encoder(cfg["text"]["model_name"])
    except OSError:
        pytest.skip("DistilBERT not in the local cache")
    arrays, kept = build_split_features(make_df(tmp_path), cfg, tok, model, show_progress=False)
    assert arrays["text_emb"].shape == (2, 768)
    assert list(kept["text"]) == ["I am happy!", "go away"]
