"""Train and test one unimodal model and save the results as json.

    python -m scripts.run_unimodal --model text  --fraction 1.0 --seed 42
    python -m scripts.run_unimodal --model hand  --fraction 1.0 --seed 42
    python -m scripts.run_unimodal --model audio --fraction 1.0 --seed 42

text  = frozen DistilBERT sentence vectors + MLP head
hand  = hand-made audio statistics (MFCC, pitch, ...) + MLP head
audio = CNN on log-Mel spectrograms (also saves 128-d embeddings for fusion)

The test set is only used once, at the end, with the model that was best on dev.
"""
import argparse
import json
import time

import numpy as np
import torch

from src.data.loading import load_features, normalize_mel, standardize
from src.data.subset import stratified_fraction
from src.evaluation.metrics import compute_metrics
from src.models.audio_cnn import AudioCNN
from src.models.heads import MLPHead
from src.training.train import predict, train_model
from src.utils import load_config, resolve, set_seed

FEATURE = {"text": "text_emb", "hand": "hand", "audio": "mel"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=FEATURE, required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--tag", default="", help="suffix to tell experiment versions apart")
    args = parser.parse_args()

    cfg = load_config()
    labels = cfg["labels"]
    tr = cfg["training"]
    epochs = args.epochs or tr["epochs"]
    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    feat = FEATURE[args.model]
    train = load_features("train", (feat, "label"))
    dev = load_features("dev", (feat, "label"))
    test = load_features("test", (feat, "label"))
    x_tr, x_dev, x_te = train[feat], dev[feat], test[feat]

    if args.model == "audio":
        x_tr, x_dev, x_te = normalize_mel(x_tr, x_dev, x_te)
    else:
        x_tr, x_dev, x_te = standardize(x_tr, x_dev, x_te)
        x_tr, x_dev, x_te = (a.astype(np.float32) for a in (x_tr, x_dev, x_te))

    # same subset for every model with the same fraction + seed
    idx = stratified_fraction(train["label"], args.fraction, args.seed)
    x_sub, y_sub = x_tr[idx], train["label"][idx]

    if args.model == "audio":
        model = AudioCNN(n_classes=len(labels))
        lr = args.lr or tr["lr"]
    else:
        model = MLPHead(x_tr.shape[1], len(labels))
        lr = args.lr or 1e-3
    n_params = sum(p.numel() for p in model.parameters())

    start = time.time()
    model, history = train_model(
        model, x_sub, y_sub, x_dev, dev["label"], n_classes=len(labels),
        epochs=epochs, batch_size=tr["batch_size"], lr=lr,
        weight_decay=tr["weight_decay"], patience=args.patience, seed=args.seed)
    train_seconds = time.time() - start

    _, dev_pred = predict(model, x_dev)
    _, test_pred = predict(model, x_te)
    result = {
        "model": args.model, "fraction": args.fraction, "seed": args.seed,
        "lr": lr, "patience": args.patience, "tag": args.tag,
        "n_train": int(len(idx)), "n_params": n_params,
        "train_seconds": round(train_seconds, 1), "epochs_run": len(history),
        "dev": compute_metrics(dev["label"], dev_pred, labels),
        "test": compute_metrics(test["label"], test_pred, labels),
        "history": history,
    }

    name = f"{args.model}{args.tag}_f{args.fraction}_s{args.seed}"
    out = resolve(cfg["paths"]["results_dir"]) / "unimodal"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=1))

    if args.model == "audio":                      # embeddings for the fusion models
        emb_dir = resolve("experiments") / "embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
        model.eval()
        for split, x in (("train", x_tr), ("dev", x_dev), ("test", x_te)):
            with torch.no_grad():
                emb = np.concatenate([
                    model.embed(torch.as_tensor(x[i:i + 128]).float()).numpy()
                    for i in range(0, len(x), 128)])
            np.save(emb_dir / f"{name}_{split}.npy", emb)

    t = result["test"]
    print(f"{name}: test acc {t['accuracy']:.3f}  macroF1 {t['macro_f1']:.3f}  "
          f"weightedF1 {t['weighted_f1']:.3f}  ({train_seconds:.0f}s)")


if __name__ == "__main__":
    main()
