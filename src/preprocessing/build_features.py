"""Build and cache all features for one split.

For every utterance we store:
  mel      (N, n_mels, frames)  log-Mel spectrogram, float16 to save disk
  hand     (N, 34)              hand-made audio statistics
  text_emb (N, 768)             frozen DistilBERT sentence vector
  label    (N,)                 emotion id
Rows whose audio is missing or unreadable are dropped from ALL modalities,
so every model is trained and tested on exactly the same utterances.
"""
import numpy as np
from tqdm import tqdm

from src.audio.features import hand_features, load_wav, log_mel
from src.text.cleaning import clean_text
from src.text.embed import embed_texts


def audio_features_for_row(wav_path, audio_cfg):
    """Returns (mel, hand) for one wav, or None if the file cannot be used."""
    try:
        y = load_wav(wav_path, audio_cfg["sample_rate"], audio_cfg["max_seconds"])
        if len(y) == 0:
            return None
        mel = log_mel(y, audio_cfg["sample_rate"], audio_cfg["max_seconds"],
                      audio_cfg["n_mels"], audio_cfg["n_fft"], audio_cfg["hop_length"])
        hand = hand_features(y, audio_cfg["sample_rate"], audio_cfg["n_fft"],
                             audio_cfg["hop_length"])
        return mel.astype(np.float16), hand
    except Exception as err:               # a bad clip should not stop the whole run
        print(f"  skipping {wav_path}: {err}")
        return None


def build_split_features(df, cfg, tokenizer=None, text_model=None, show_progress=True):
    """df needs columns: text, label, wav_path, has_audio. Returns (arrays, kept_df)."""
    df = df[df["has_audio"]].reset_index(drop=True)
    mels, hands, keep = [], [], []
    rows = tqdm(df["wav_path"], desc="audio") if show_progress else df["wav_path"]
    for i, path in enumerate(rows):
        result = audio_features_for_row(path, cfg["audio"])
        if result is not None:
            mels.append(result[0])
            hands.append(result[1])
            keep.append(i)

    kept = df.iloc[keep].reset_index(drop=True)
    arrays = {
        "mel": np.stack(mels) if mels else np.zeros((0, cfg["audio"]["n_mels"], 0), np.float16),
        "hand": np.stack(hands) if hands else np.zeros((0, 34), np.float32),
        "label": kept["label"].to_numpy(dtype=np.int64),
    }
    if tokenizer is not None:
        texts = [clean_text(t) for t in kept["text"]]
        arrays["text_emb"] = embed_texts(texts, tokenizer, text_model,
                                         max_length=cfg["text"]["max_length"])
    return arrays, kept
