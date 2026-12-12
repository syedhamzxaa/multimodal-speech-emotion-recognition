"""Fine-tune all of DistilBERT on the MELD transcripts (text only).

    python -m scripts.finetune_text

Same settings as notebooks/finetune_distilbert_colab.ipynb, but runs on a CPU:
each batch is only padded to its own longest sentence, which makes it much
faster. The best epoch is chosen on dev and the test set is scored once per
seed. Seeds that already have a result file are skipped.

Scores go to results/text_finetune/, probabilities (needed for late fusion)
to experiments/text_finetune/.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
import src  # noqa: F401  (sets the model cache folder, must come before transformers)
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.data.loading import feature_dir
from src.data.subset import class_weights
from src.evaluation.metrics import compute_metrics
from src.text.cleaning import clean_text
from src.utils import load_config, resolve, set_seed

EPOCHS, BATCH, LR = 4, 32, 2e-5


def encode(df, tokenizer, max_length):
    enc = tokenizer([clean_text(t) for t in df.text], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], torch.tensor(df.label.values)


def trim(ids, mask):
    """Drop the columns that are padding for every sentence in the batch."""
    width = int(mask.sum(1).max())
    return ids[:, :width], mask[:, :width]


@torch.no_grad()
def predict_probs(model, ids, mask, batch_size=128):
    model.eval()
    out = []
    for i in range(0, len(ids), batch_size):
        x, m = trim(ids[i:i + batch_size], mask[i:i + batch_size])
        out.append(torch.softmax(model(input_ids=x, attention_mask=m).logits, dim=1).numpy())
    return np.concatenate(out)


def run(seed, model_name, data, labels, checkpoint):
    set_seed(seed)
    (tr_ids, tr_mask, tr_y), (dv_ids, dv_mask, dv_y), (te_ids, te_mask, te_y) = data
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights(tr_y.numpy(), len(labels))))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(tr_ids) + BATCH - 1) // BATCH)
    schedule = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    order_gen = torch.Generator().manual_seed(seed)

    history, best_f1, best_state = [], -1.0, None
    first_epoch, spent = 1, 0.0
    if checkpoint.exists():                 # continue after the last finished epoch
        saved = torch.load(checkpoint, weights_only=False)     # our own file
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        schedule.load_state_dict(saved["schedule"])
        order_gen.set_state(saved["order_gen"])
        torch.set_rng_state(saved["rng"])
        history, best_f1, best_state = saved["history"], saved["best_f1"], saved["best_state"]
        first_epoch, spent = len(history) + 1, saved["spent"]
        print(f"seed {seed}: resuming at epoch {first_epoch}", flush=True)

    start = time.time() - spent
    for epoch in range(first_epoch, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(tr_ids), generator=order_gen)
        total = 0.0
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            x, m = trim(tr_ids[b], tr_mask[b])
            loss = loss_fn(model(input_ids=x, attention_mask=m).logits, tr_y[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            total += loss.item() * len(b)
            if (i // BATCH) % 50 == 0:
                print(f"seed {seed} epoch {epoch} batch {i // BATCH} "
                      f"({time.time() - start:.0f}s)", flush=True)
        dev_probs = predict_probs(model, dv_ids, dv_mask)
        dev_f1 = f1_score(dv_y.numpy(), dev_probs.argmax(1), average="macro",
                          labels=list(range(len(labels))), zero_division=0)
        history.append({"epoch": epoch, "train_loss": total / len(order),
                        "dev_macro_f1": float(dev_f1),
                        "dev_accuracy": float((dev_probs.argmax(1) == dv_y.numpy()).mean())})
        print(f"seed {seed} epoch {epoch}: train_loss {history[-1]['train_loss']:.3f}  "
              f"dev_macroF1 {dev_f1:.3f}", flush=True)
        if dev_f1 > best_f1:                       # keep the best epoch according to DEV only
            best_f1 = dev_f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "schedule": schedule.state_dict(), "order_gen": order_gen.get_state(),
                    "rng": torch.get_rng_state(), "history": history, "best_f1": best_f1,
                    "best_state": best_state, "spent": time.time() - start},
                   checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)

    model.load_state_dict(best_state)
    dev_probs = predict_probs(model, dv_ids, dv_mask)
    test_probs = predict_probs(model, te_ids, te_mask)      # test is scored once
    result = {"model": "distilbert_finetuned", "seed": seed, "epochs": EPOCHS, "lr": LR,
              "batch_size": BATCH, "device": "cpu",
              "train_seconds": round(time.time() - start, 1),
              "n_params": sum(p.numel() for p in model.parameters()),
              "dev": compute_metrics(dv_y.numpy(), dev_probs.argmax(1), labels),
              "test": compute_metrics(te_y.numpy(), test_probs.argmax(1), labels),
              "history": history}
    return result, dev_probs, test_probs


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=cfg["training"]["seeds"])
    args = parser.parse_args()

    results = resolve(cfg["paths"]["results_dir"]) / "text_finetune"
    probs_dir = resolve("experiments") / "text_finetune"
    results.mkdir(parents=True, exist_ok=True)
    probs_dir.mkdir(parents=True, exist_ok=True)

    name = cfg["text"]["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    # the same utterances, in the same order, as the audio features
    data = [encode(pd.read_csv(feature_dir() / f"{split}_meta.csv"), tokenizer,
                   cfg["text"]["max_length"]) for split in ("train", "dev", "test")]

    for seed in args.seeds:
        path = results / f"text_finetune_s{seed}.json"
        if path.exists():
            print(f"seed {seed} already done, skipping")
            continue
        checkpoint = probs_dir / f"s{seed}_checkpoint.pt"
        result, dev_probs, test_probs = run(seed, name, data, cfg["labels"], checkpoint)
        np.save(probs_dir / f"s{seed}_dev_probs.npy", dev_probs)
        np.save(probs_dir / f"s{seed}_test_probs.npy", test_probs)
        path.write_text(json.dumps(result, indent=1))
        checkpoint.unlink(missing_ok=True)        # about 1 GB, no longer needed
        t = result["test"]
        print(f"== seed {seed}: TEST acc {t['accuracy']:.3f} macroF1 {t['macro_f1']:.3f} "
              f"weightedF1 {t['weighted_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
