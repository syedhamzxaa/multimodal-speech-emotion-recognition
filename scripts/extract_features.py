"""Compute and cache features for train/dev/test (run after src.data.prepare).

    python -m scripts.extract_features

Output goes to data/processed/features/. Existing splits are skipped, so you
can stop and re-run safely.
"""
import numpy as np
import pandas as pd

from src.preprocessing.build_features import build_split_features
from src.text.embed import load_encoder
from src.utils import load_config, resolve


def main():
    cfg = load_config()
    processed = resolve(cfg["paths"]["processed_dir"])
    out_dir = processed / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, text_model = load_encoder(cfg["text"]["model_name"])

    for split in ["train", "dev", "test"]:
        if (out_dir / f"{split}_label.npy").exists():
            print(f"[{split}] already done, skipping")
            continue
        df = pd.read_csv(processed / f"{split}.csv")
        print(f"[{split}] {len(df)} rows in csv")
        arrays, kept = build_split_features(df, cfg, tokenizer, text_model)
        for name, arr in arrays.items():
            np.save(out_dir / f"{split}_{name}.npy", arr)
        kept[["id", "text", "emotion", "label"]].to_csv(out_dir / f"{split}_meta.csv", index=False)
        print(f"[{split}] kept {len(kept)} of {len(df)} rows")


if __name__ == "__main__":
    main()
