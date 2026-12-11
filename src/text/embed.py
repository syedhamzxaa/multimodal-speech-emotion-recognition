"""Turn sentences into DistilBERT vectors.

How it works, step by step:
1. The tokenizer splits text into word pieces ("unhappiness" -> "un", "##happiness")
   and maps each piece to an integer id. [CLS] and [SEP] tokens are added.
2. DistilBERT reads all token ids and gives one 768-number vector per token.
   Each vector depends on the whole sentence (that is what attention does).
3. We average the token vectors (ignoring padding) to get one 768-number
   vector for the whole sentence.

Here the model is frozen (not trained). Fine-tuning is done separately.
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def load_encoder(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def embed_texts(texts, tokenizer, model, max_length=64, batch_size=64):
    """Return an array of shape (len(texts), 768) with mean-pooled embeddings."""
    out = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start:start + batch_size])
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        hidden = model(**enc).last_hidden_state          # (B, T, 768)
        mask = enc["attention_mask"].unsqueeze(-1)        # (B, T, 1)
        mean = (hidden * mask).sum(1) / mask.sum(1)       # ignore padding
        out.append(mean.numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.dim))
