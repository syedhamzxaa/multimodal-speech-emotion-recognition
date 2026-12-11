"""Small classifier on top of a fixed feature vector (an MLP)."""
from torch import nn


class MLPHead(nn.Module):
    """Linear -> ReLU -> Dropout -> Linear. Used for text embeddings,
    hand-made audio features and (later) fused vectors."""

    def __init__(self, in_dim, n_classes=7, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)
