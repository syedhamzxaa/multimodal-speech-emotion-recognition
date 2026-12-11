"""One training loop used by every model (audio CNN, fusion heads, ...).

Inputs are plain arrays: features x and integer labels y. The model is any
torch module that maps a batch of x to class logits.
"""
import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from src.data.subset import class_weights


@torch.no_grad()
def predict(model, x, batch_size=128):
    """Return (probabilities, predicted classes) for all samples in x."""
    model.eval()
    probs = []
    for start in range(0, len(x), batch_size):
        batch = torch.as_tensor(x[start:start + batch_size]).float()
        probs.append(torch.softmax(model(batch), dim=1).numpy())
    probs = np.concatenate(probs)
    return probs, probs.argmax(1)


def train_model(model, train_x, train_y, dev_x, dev_y, n_classes=7,
                epochs=15, batch_size=32, lr=1e-3, weight_decay=1e-4,
                patience=4, seed=42, verbose=True):
    """Train with class-weighted loss and early stopping on dev macro-F1.

    Returns (model with the best weights, history list). The history keeps
    train loss and dev scores per epoch for the training curves.
    """
    g = torch.Generator().manual_seed(seed)
    weights = torch.tensor(class_weights(train_y, n_classes))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_y_t = torch.as_tensor(train_y).long()
    dev_y_t = torch.as_tensor(dev_y).long()
    history, best_f1, best_state, bad_epochs = [], -1.0, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=g).numpy()
        total, n = 0.0, 0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:          # batch norm needs more than one sample
                continue
            xb = torch.as_tensor(train_x[idx]).float()
            loss = loss_fn(model(xb), train_y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)

        probs, pred = predict(model, dev_x)
        dev_loss = loss_fn(torch.log(torch.as_tensor(probs) + 1e-9), dev_y_t).item()
        # dev loss: cross-entropy of the predicted probabilities (class weighted,
        # same as the training loss, so the two curves can be compared)
        dev_f1 = f1_score(dev_y, pred, average="macro", labels=list(range(n_classes)),
                          zero_division=0)
        row = {"epoch": epoch, "train_loss": total / max(n, 1), "dev_loss": dev_loss,
               "dev_macro_f1": float(dev_f1), "dev_accuracy": float((pred == dev_y).mean())}
        history.append(row)
        if verbose:
            print(f"epoch {epoch:2d}  train_loss {row['train_loss']:.3f}  "
                  f"dev_loss {dev_loss:.3f}  dev_macroF1 {dev_f1:.3f}")

        if dev_f1 > best_f1:
            best_f1, best_state, bad_epochs = dev_f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model, history
