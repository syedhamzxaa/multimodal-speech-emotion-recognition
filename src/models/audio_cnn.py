"""Small CNN that reads a log-Mel spectrogram.

A spectrogram is like a one-channel image (frequency x time). Convolution
layers slide small filters over it and learn patterns such as rising pitch
or bursts of energy. Each block: conv -> batch norm -> ReLU -> max pool.
At the end we average over the whole image, so clips of different content
all give a vector of the same size.
"""
import torch
from torch import nn


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class AudioCNN(nn.Module):
    def __init__(self, n_classes=7, emb_dim=128, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 64),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed_layer = nn.Sequential(nn.Linear(64, emb_dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(emb_dim, n_classes)

    def embed(self, mel):
        """mel: (batch, n_mels, frames) -> embedding (batch, emb_dim)."""
        x = self.features(mel.unsqueeze(1))
        x = self.pool(x).flatten(1)
        return self.embed_layer(x)

    def forward(self, mel):
        return self.classifier(self.embed(mel))
