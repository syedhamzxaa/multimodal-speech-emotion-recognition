"""Ways of combining a text vector and an audio vector.

All models take ONE input row: [text vector | audio vector] glued together,
so the same training loop works for every model. `text_dim` tells the model
where the split is.

early : concatenate both, then an MLP.
gated : project each modality to the same size, learn a gate g in (0, 1) per
        feature from both, and mix  g * text + (1 - g) * audio.
        The average gate shows how much the model relies on text vs audio.
late  : (function below) combine the class probabilities of two separately
        trained models with a weight picked on the dev set.
"""
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


class EarlyFusion(nn.Module):
    def __init__(self, text_dim, audio_dim, n_classes=7, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim + audio_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class GatedFusion(nn.Module):
    def __init__(self, text_dim, audio_dim, n_classes=7, proj=128, dropout=0.3):
        super().__init__()
        self.text_dim = text_dim
        self.text_proj = nn.Sequential(nn.Linear(text_dim, proj), nn.ReLU(), nn.Dropout(dropout))
        self.audio_proj = nn.Sequential(nn.Linear(audio_dim, proj), nn.ReLU(), nn.Dropout(dropout))
        self.gate = nn.Linear(2 * proj, proj)
        self.classifier = nn.Linear(proj, n_classes)

    def gate_values(self, x):
        """Gate per sample, shape (batch, proj). 1 = trust text, 0 = trust audio."""
        t = self.text_proj(x[:, :self.text_dim])
        a = self.audio_proj(x[:, self.text_dim:])
        return torch.sigmoid(self.gate(torch.cat([t, a], dim=1))), t, a

    def forward(self, x):
        g, t, a = self.gate_values(x)
        return self.classifier(g * t + (1 - g) * a)


@torch.no_grad()
def mean_text_gate(model, x, batch_size=256):
    """Average gate over a dataset (and per sample): how much text is used."""
    model.eval()
    per_sample = []
    for i in range(0, len(x), batch_size):
        g, _, _ = model.gate_values(torch.as_tensor(x[i:i + batch_size]).float())
        per_sample.append(g.mean(dim=1).numpy())
    per_sample = np.concatenate(per_sample)
    return float(per_sample.mean()), per_sample


def late_fusion(prob_text, prob_audio, y_dev_true=None, prob_text_dev=None,
                prob_audio_dev=None, weight=None):
    """Weighted average of two probability tables.

    If `weight` is not given it is chosen on the DEV set (grid over 0..1,
    best macro-F1) from prob_text_dev / prob_audio_dev. Returns (probs, weight).
    """
    if weight is None:
        grid = np.linspace(0, 1, 21)
        scores = [f1_score(y_dev_true,
                           (w * prob_text_dev + (1 - w) * prob_audio_dev).argmax(1),
                           average="macro", zero_division=0) for w in grid]
        weight = float(grid[int(np.argmax(scores))])
    return weight * prob_text + (1 - weight) * prob_audio, weight
