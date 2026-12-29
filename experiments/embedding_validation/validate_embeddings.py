"""Experimento: valida si un modelo Text Embedder de MediaPipe (.tflite)
produce separación semántica útil en español (descartado tras probar USE).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.text.text_embedder import TextEmbedder, TextEmbedderOptions

from eval_utils import load_pairs, report, score_pairs


def load_embedder(model_path: str) -> TextEmbedder:
    options = TextEmbedderOptions(base_options=BaseOptions(model_asset_path=model_path))
    return TextEmbedder.create_from_options(options)


def make_embed_fn(embedder: TextEmbedder):
    def embed(text: str) -> np.ndarray:
        e = embedder.embed(text).embeddings[0]
        return np.array(e.embedding, dtype=np.float32)

    return embed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Ruta a un modelo .tflite de Text Embedder")
    parser.add_argument("--pairs-json", type=Path, default=None, help="Pares JSON personalizados (opcional)")
    args = parser.parse_args()

    similar_pairs, unrelated_pairs = load_pairs(args.pairs_json)
    print(f"Cargando modelo: {args.model}")
    embed_fn = make_embed_fn(load_embedder(args.model))

    similar_scores = score_pairs(embed_fn, similar_pairs, "Pares similares")
    unrelated_scores = score_pairs(embed_fn, unrelated_pairs, "Pares no relacionados")
    report(similar_scores, unrelated_scores)


if __name__ == "__main__":
    main()
