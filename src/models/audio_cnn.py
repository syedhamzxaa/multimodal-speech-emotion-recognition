"""Small CNN that reads a log-Mel spectrogram.

A spectrogram is like a one-channel image (frequency x time). Convolution
layers slide small filters over it and learn patterns such as rising pitch
or bursts of energy. Each block: conv -> batch norm -> ReLU -> max pool.

Two changes made after the first version failed to learn (see README):
* Clips are zero-padded to a fixed length. Most MELD clips are short, so
  padding filled much of each spectrogram and diluted the average. Padded
  frames are constant across frequency, so the model finds them itself and
  leaves them out when averaging over time.
* SpecAugment during training: random time and frequency stripes are blanked
  so the model cannot memorise exact spectrograms.
"""
import torch
from torch import nn
import torch.nn.functional as F


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def valid_frame_mask(mel, eps=1e-3):
    """(batch, frames) bool: True for real frames, False for constant padding."""
    mask = mel.float().std(dim=1) > eps
    empty = ~mask.any(dim=1)           # guard: a fully silent clip keeps all frames
    mask[empty] = True
    return mask


def spec_augment(mel, max_time=40, max_freq=10):
    """Blank one random time stripe and one random frequency stripe per sample (value 0)."""
    b, n_freq, n_time = mel.shape
    mel = mel.clone()
    t_w = torch.randint(0, max_time + 1, (b, 1))
    t_0 = (torch.rand(b, 1) * (n_time - t_w)).long()
    f_w = torch.randint(0, max_freq + 1, (b, 1))
    f_0 = (torch.rand(b, 1) * (n_freq - f_w)).long()
    t = torch.arange(n_time).unsqueeze(0)
    f = torch.arange(n_freq).unsqueeze(0)
    time_mask = (t >= t_0) & (t < t_0 + t_w)       # (b, n_time)
    freq_mask = (f >= f_0) & (f < f_0 + f_w)       # (b, n_freq)
    mel[time_mask.unsqueeze(1).expand(-1, n_freq, -1)] = 0.0
    mel[freq_mask.unsqueeze(2).expand(-1, -1, n_time)] = 0.0
    return mel


class AudioCNN(nn.Module):
    def __init__(self, n_classes=7, emb_dim=128, dropout=0.3, widths=(16, 32, 64, 64),
                 specaug=True):
        super().__init__()
        chans = (1,) + tuple(widths)
        self.features = nn.Sequential(*[conv_block(chans[i], chans[i + 1])
                                        for i in range(len(widths))])
        self.specaug = specaug
        self.embed_layer = nn.Sequential(nn.Linear(widths[-1], emb_dim), nn.ReLU(),
                                         nn.Dropout(dropout))
        self.classifier = nn.Linear(emb_dim, n_classes)

    def embed(self, mel):
        """mel: (batch, n_mels, frames) -> embedding (batch, emb_dim)."""
        mask = valid_frame_mask(mel)                       # computed before augmentation
        if self.training and self.specaug:
            mel = spec_augment(mel)
        x = self.features(mel.unsqueeze(1))                # (B, C, F', T')
        x = x.mean(dim=2)                                  # average over frequency
        m = F.adaptive_max_pool1d(mask.float().unsqueeze(1), x.shape[-1])  # (B, 1, T')
        x = (x * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)
        return self.embed_layer(x)

    def forward(self, mel):
        return self.classifier(self.embed(mel))
