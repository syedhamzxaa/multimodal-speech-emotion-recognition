"""Frozen WavLM-base-plus as an audio feature extractor.

WavLM is a transformer pretrained (without labels) on ~94k hours of speech.
We do not train it. For each clip we take the hidden states of every layer
(13 = input embedding + 12 transformer layers) and average them over time,
giving a (13, 768) array. Lower layers hold more acoustic detail, upper
layers more linguistic content; which layer is best for emotion is decided
on the dev set.
"""
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

MODEL_NAME = "microsoft/wavlm-base-plus"


def load_wavlm(model_name=MODEL_NAME):
    extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return extractor, model


@torch.inference_mode()
def wavlm_layer_means(y, extractor, model, sample_rate=16000):
    """y: mono float waveform at 16 kHz -> array (13, 768), mean over time per layer.

    Clips are processed one at a time so no padding can leak into the result.
    """
    inputs = extractor(y, sampling_rate=sample_rate, return_tensors="pt")
    out = model(**inputs, output_hidden_states=True)
    layers = torch.stack(out.hidden_states, dim=0)[:, 0]     # (13, frames, 768)
    return layers.mean(dim=1).numpy().astype(np.float32)
