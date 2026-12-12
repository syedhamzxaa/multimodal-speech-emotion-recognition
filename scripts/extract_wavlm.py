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
        # progress is saved every 250 clips so an interruption never loses much work
        part_path = feat_dir / f"{split}_wavlm_partial.npz"
        feats = np.zeros((len(ids), 13, 768), dtype=np.float16)
        done = 0
        if part_path.exists():
            saved = np.load(part_path)
            done = int(saved["done"])
            feats[:done] = saved["feats"][:done]
            print(f"[{split}] resuming from clip {done}")
        for i in tqdm(range(done, len(ids)), desc=split, initial=done, total=len(ids)):
            y = load_wav(processed / "wav" / split / f"{ids[i]}.wav", sr, max_s)
            feats[i] = wavlm_layer_means(y, extractor, model, sr)
            if (i + 1) % 250 == 0:
                np.savez(part_path, feats=feats, done=i + 1)
        np.save(out_path, feats)
        part_path.unlink(missing_ok=True)
        print(f"[{split}] {len(ids)} clips in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
