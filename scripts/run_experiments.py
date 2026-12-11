"""Run the full comparison: text, audio, early / late / gated fusion.

    python -m scripts.run_experiments            # all fractions and seeds from the config
    python -m scripts.run_experiments --audio cnn   # use the CNN embeddings instead of WavLM

One json per (fraction, seed) goes to results/fusion/. Finished runs are skipped.
The WavLM layer comes from scripts/select_wavlm_layer.py (chosen on dev).
"""
import argparse
import json

import numpy as np

from src.data.loading import load_features
from src.training.experiments import run_all_models
from src.utils import load_config, resolve


def load_data(audio_kind, layer):
    data = {}
    for split in ["train", "dev", "test"]:
        f = load_features(split, ("text_emb", "label"))
        if audio_kind == "wavlm":
            audio = load_features(split, ("wavlm",))["wavlm"][:, layer].astype(np.float32)
        else:                              # embeddings saved by the audio CNN run
            path = resolve("experiments") / "embeddings" / f"audio_v1_f1.0_s42_{split}.npy"
            audio = np.load(path)
        data[split] = {"text": f["text_emb"], "audio": audio, "label": f["label"]}
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", choices=["wavlm", "cnn"], default="wavlm")
    parser.add_argument("--fractions", type=float, nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config()
    fractions = args.fractions or cfg["training"]["train_fractions"]
    seeds = args.seeds or cfg["training"]["seeds"]
    results_dir = resolve(cfg["paths"]["results_dir"])
    layer = 0
    if args.audio == "wavlm":
        layer = json.loads((results_dir / "wavlm_layer_selection.json").read_text())["best_layer"]
    data = load_data(args.audio, layer)

    out = results_dir / "fusion"
    out.mkdir(parents=True, exist_ok=True)
    for frac in fractions:
        for seed in seeds:
            path = out / f"{args.audio}_f{frac}_s{seed}.json"
            if path.exists():
                continue
            res = run_all_models(data, frac, seed, cfg["labels"])
            res["settings"] = {"audio": args.audio, "wavlm_layer": layer,
                               "fraction": frac, "seed": seed}
            path.write_text(json.dumps(res, indent=1))
            line = "  ".join(f"{m} {res[m]['test']['macro_f1']:.3f}"
                             for m in ["text", "audio", "early", "late", "gated"])
            print(f"frac {frac} seed {seed} | test macro-F1: {line}")


if __name__ == "__main__":
    main()
