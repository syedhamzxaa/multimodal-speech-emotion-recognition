"""Late fusion of the fine-tuned text model with the WavLM audio model.

    python -m scripts.fuse_finetuned          # after scripts.finetune_text

The audio classifier is trained exactly as in the main experiments. The fusion
weight is chosen on dev. Results go to results/text_finetune/late_fusion_s*.json.

Only late fusion is used here: the fine-tuned model has seen the training
sentences, so its features on the training set would mislead a fusion network
trained on top of them.
"""
import json

import numpy as np

from scripts.run_experiments import load_data
from src.evaluation.metrics import compute_metrics
from src.fusion.fusion import late_fusion
from src.inference import build_model, fit_scaler, scale
from src.training.train import predict, train_model
from src.utils import load_config, resolve, set_seed


def main():
    cfg = load_config()
    labels = cfg["labels"]
    results = resolve(cfg["paths"]["results_dir"])
    layer = json.loads((results / "wavlm_layer_selection.json").read_text())["best_layer"]
    data = load_data("wavlm", layer)
    scaler = fit_scaler(data["train"]["audio"])
    audio = {s: scale(data[s]["audio"], scaler) for s in data}
    probs_dir = resolve("experiments") / "text_finetune"

    for seed in cfg["training"]["seeds"]:
        if not (probs_dir / f"s{seed}_test_probs.npy").exists():
            print(f"seed {seed}: no fine-tuned probabilities, skipping")
            continue
        text_dev = np.load(probs_dir / f"s{seed}_dev_probs.npy")
        text_test = np.load(probs_dir / f"s{seed}_test_probs.npy")

        set_seed(seed)
        model = build_model("audio", 0, audio["train"].shape[1], len(labels))
        model, _ = train_model(model, audio["train"], data["train"]["label"], audio["dev"],
                               data["dev"]["label"], n_classes=len(labels), epochs=30,
                               patience=5, seed=seed, verbose=False)
        audio_dev, _ = predict(model, audio["dev"])
        audio_test, _ = predict(model, audio["test"])

        fused, weight = late_fusion(text_test, audio_test, data["dev"]["label"],
                                    text_dev, audio_dev)
        out = {"seed": seed, "text_weight": weight,
               "text": compute_metrics(data["test"]["label"], text_test.argmax(1), labels),
               "late": compute_metrics(data["test"]["label"], fused.argmax(1), labels)}
        (results / "text_finetune" / f"late_fusion_s{seed}.json").write_text(json.dumps(out, indent=1))
        print(f"seed {seed}: text {out['text']['macro_f1']:.3f}  "
              f"+ audio {out['late']['macro_f1']:.3f}  (text weight {weight:.2f})")


if __name__ == "__main__":
    main()
