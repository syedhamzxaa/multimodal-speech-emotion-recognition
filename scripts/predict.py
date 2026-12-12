"""Predict the emotion of one utterance.

    python -m scripts.predict --example                 # random clip from the MELD test set
    python -m scripts.predict --audio clip.wav --text "I can't believe you did that!"
    python -m scripts.predict --text "I can't believe you did that!"
    python -m scripts.predict --audio clip.wav

Any audio or video file that ffmpeg can read works; only the first 6 s are used.
Run scripts/train_demo.py once before this.
"""
import argparse
import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd

from src.audio.features import load_wav
from src.data.prepare import video_to_wav
from src.inference import load_bundle, predict_emotion
from src.text.cleaning import fix_mojibake
from src.utils import load_config, resolve
from transformers import logging as hf_logging   # after src, on purpose

NAMES = {"text": "Text only", "audio": "Audio only", "gated": "Text + audio"}


def audio_vector(path, cfg, layer):
    from src.audio.wavlm import load_wavlm, wavlm_layer_means

    sr = cfg["audio"]["sample_rate"]
    cache = resolve(".cache")
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        wav = Path(tmp) / "input.wav"
        if not video_to_wav(path, wav, sr):
            raise SystemExit(f"could not read audio from {path}")
        y = load_wav(wav, sr, cfg["audio"]["max_seconds"])
    extractor, model = load_wavlm()
    return wavlm_layer_means(y, extractor, model, sr)[layer]


def text_vector(text, cfg):
    from src.text.cleaning import clean_text
    from src.text.embed import embed_texts, load_encoder

    tokenizer, model = load_encoder(cfg["text"]["model_name"])
    return embed_texts([clean_text(text)], tokenizer, model, cfg["text"]["max_length"])[0]


def random_example(cfg):
    processed = resolve(cfg["paths"]["processed_dir"])
    if not (processed / "test.csv").exists():
        raise SystemExit("--example needs the MELD data prepared (see the README)")
    df = pd.read_csv(processed / "test.csv")
    row = df[df.has_audio].sample(1).iloc[0]
    return row["text"], processed / "wav" / "test" / f"{row['id']}.wav", row["emotion"], row["id"]


def show(probs, gate, labels):
    print()
    for name, p in probs.items():
        best = p.argmax()
        print(f"{NAMES[name]:13s} {labels[best]} ({p[best]:.0%})")
    main_name = list(probs)[-1]                     # gated when both inputs exist
    print(f"\n{NAMES[main_name]}, all emotions:")
    for i in probs[main_name].argsort()[::-1]:
        p = probs[main_name][i]
        print(f"  {labels[i]:9s}{p:6.0%}  {'#' * round(p * 40)}")
    if gate is not None:
        print(f"\ngate towards text: {gate:.2f} (1 = only text, 0 = only audio)")


def quiet():
    """Hide library messages so only the prediction is printed."""
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    warnings.filterwarnings("ignore", message="Support for mismatched")
    # some MELD transcripts have characters the Windows console cannot show
    sys.stdout.reconfigure(errors="replace")


def main():
    quiet()
    parser = argparse.ArgumentParser(description="Predict the emotion of one utterance.")
    parser.add_argument("--text", help="what was said")
    parser.add_argument("--audio", help="audio or video file of it being said")
    parser.add_argument("--example", action="store_true", help="use a random MELD test clip")
    args = parser.parse_args()
    if not (args.text or args.audio or args.example):
        parser.error("give --text and/or --audio, or use --example")

    cfg = load_config()
    path = resolve(cfg["paths"]["checkpoint_dir"]) / "demo.pt"
    if not path.exists():
        raise SystemExit("no trained models yet: run  python -m scripts.train_demo")
    bundle = load_bundle(path)

    text, audio, truth = args.text, args.audio, None
    if audio and not Path(audio).is_file():
        raise SystemExit(f"file not found: {audio}")
    if args.example:
        text, audio, truth, clip = random_example(cfg)
        print(f"MELD test clip {clip}: {audio}")
    if text:
        print(f'Said: "{fix_mojibake(text)}"')

    probs, gate = predict_emotion(
        bundle,
        text_vec=text_vector(text, cfg) if text else None,
        audio_vec=audio_vector(audio, cfg, bundle["layer"]) if audio else None)
    show(probs, gate, bundle["labels"])
    if truth:
        print(f"\ncorrect answer: {truth}")


if __name__ == "__main__":
    main()
