"""Experimento fallido documentado: fine-tuning de un clasificador de intención
con BatchAllTripletLoss (10/16 en prueba, reemplazado por tool-calling nativo).

Se entrena desde el modelo base para no mezclar el objetivo de clasificación de
intención con el objetivo de retrieval de contenido/entidades.

Uso:
    python experiments/intent_classifier/build_intent_dataset.py
    python experiments/intent_classifier/finetune_intent_classifier.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import BatchAllTripletLoss

BASE_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
TRAIN_PATH = Path("data/intent_finetune_train.jsonl")
EVAL_PATH = Path("data/intent_finetune_eval.jsonl")
DEFAULT_OUTPUT_DIR = "models/intent-classifier-finetuned"


def load_jsonl(path: Path) -> Dataset:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return Dataset.from_list(rows).class_encode_column("label")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not TRAIN_PATH.exists() or not EVAL_PATH.exists():
        raise SystemExit(
            f"No encuentro {TRAIN_PATH} / {EVAL_PATH} -- corre primero "
            "experiments/intent_classifier/build_intent_dataset.py."
        )

    train_dataset = load_jsonl(TRAIN_PATH)
    eval_dataset = load_jsonl(EVAL_PATH)
    print(f"Train: {len(train_dataset)} filas -- Eval: {len(eval_dataset)} filas")

    model = SentenceTransformer(BASE_MODEL)
    loss = BatchAllTripletLoss(model)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=5,
        load_best_model_at_end=True,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
    )
    trainer.train()

    model.save(args.output)
    print(f"Modelo guardado en: {args.output}")


if __name__ == "__main__":
    main()
