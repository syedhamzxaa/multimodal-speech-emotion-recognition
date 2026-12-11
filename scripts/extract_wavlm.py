"""Cache frozen WavLM features (13 layers x 768) for every utterance.

    python -m scripts.extract_wavlm

Rows follow the same order as data/processed/features/{split}_meta.csv, so
they line up with the text and CNN features. Splits already done are skipped.
"""
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.audio.features import load_wav
from src.audio.wavlm import load_wavlm, wavlm_layer_means
from src.utils import load_config, resolve


def main():
    cfg = load_config()
    sr, max_s = cfg["audio"]["sample_rate"], cfg["audio"]["max_seconds"]
    processed = resolve(cfg["paths"]["processed_dir"])
    feat_dir = processed / "features"
    extractor, model = load_wavlm()

    for split in ["dev", "test", "train"]:
        out_path = feat_dir / f"{split}_wavlm.npy"
        if out_path.exists():
            print(f"[{split}] already done, skipping")
            continue
        ids = pd.read_csv(feat_dir / f"{split}_meta.csv")["id"].tolist()
        start = time.time()
        feats = np.zeros((len(ids), 13, 768), dtype=np.float16)
        for i, cid in enumerate(tqdm(ids, desc=split)):
            y = load_wav(processed / "wav" / split / f"{cid}.wav", sr, max_s)
            feats[i] = wavlm_layer_means(y, extractor, model, sr)
        np.save(out_path, feats)
        print(f"[{split}] {len(ids)} clips in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
