"""Experimento: valida un modelo multilingüe directamente vía transformers/torch
(mean pooling + normalización L2), sin pasar por MediaPipe Tasks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from eval_utils import load_pairs, report, score_pairs

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def make_embed_fn(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()

    def embed(text: str) -> np.ndarray:
        enc = tokenizer([text], padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc)
        token_embeddings = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        summed = (token_embeddings * mask).sum(1)
        counts = mask.sum(1).clamp(min=1e-9)
        mean_pooled = summed / counts
        normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
        return normalized[0].numpy()

    return embed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    parser.add_argument("--pairs-json", type=Path, default=None, help="Pares JSON personalizados (opcional)")
    args = parser.parse_args()

    similar_pairs, unrelated_pairs = load_pairs(args.pairs_json)
    print(f"Cargando modelo: {args.model}")
    embed_fn = make_embed_fn(args.model)

    similar_scores = score_pairs(embed_fn, similar_pairs, "Pares similares")
    unrelated_scores = score_pairs(embed_fn, unrelated_pairs, "Pares no relacionados")
    report(similar_scores, unrelated_scores)


if __name__ == "__main__":
    main()
