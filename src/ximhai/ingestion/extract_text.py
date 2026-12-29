"""VLM transcription pipeline converting scanned textbook pages to Markdown."""

from __future__ import annotations

import argparse
import glob
import logging
import os

logger = logging.getLogger(__name__)

PROMPT = """
    Transcribe todo el texto visible en esta imagen.
    Conserva la estructura original usando sintaxis Markdown:
    usa #/## para títulos, - o 1. para listas, ** ** para negritas,
    y tablas Markdown si hay tablas en la imagen.
    No agregues comentarios, explicaciones, ni texto que no esté en la imagen.
    Devuelve únicamente el contenido transcrito en Markdown.
    """

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"


def load_pipeline(model_id: str = MODEL_ID):
    """Lazily loads torch and transformers so the module imports without a GPU."""
    import torch
    from transformers import pipeline

    return pipeline(
        "image-text-to-text",
        model=model_id,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )


def extract_text(pipe, path_image: str, max_new_tokens: int = 3072) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": path_image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    output = pipe(
        messages,
        return_full_text=False,
        generate_kwargs={
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": 1.15,
        },
    )
    return output[0]["generated_text"].strip()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="./resources/*.jpg", help="Patrón glob de las imágenes")
    parser.add_argument("--output", default="resultado.md", help="Archivo Markdown de salida")
    parser.add_argument("--model", default=MODEL_ID, help="Modelo VLM en Hugging Face")
    parser.add_argument(
        "--separator",
        action="store_true",
        help="Si se pasa, agrega un comentario con el nombre del archivo antes de cada bloque",
    )
    args = parser.parse_args()

    images = sorted(glob.glob(args.input))
    if not images:
        logger.error("No se encontraron imágenes con el patrón: %s", args.input)
        return

    import torch

    logger.info("GPU disponible: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("Device: %s", torch.cuda.get_device_name(0))

    logger.info("Cargando %s", args.model)
    pipe = load_pipeline(args.model)

    with open(args.output, "w", encoding="utf-8") as f:
        for i, path in enumerate(images, start=1):
            logger.info("[%d/%d] processing %s...", i, len(images), path)
            text = extract_text(pipe, path)
            if args.separator:
                name = os.path.basename(path)
                block = f"<!-- fuente: {name} -->\n\n{text}"
            else:
                block = text
            if i > 1:
                f.write("\n\n")
            f.write(block)
            f.flush()

    logger.info("Listo. Texto combinado guardado en: %s", args.output)


if __name__ == "__main__":
    main()
