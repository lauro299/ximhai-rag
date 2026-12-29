"""Fine-tuning contrastivo de un modelo sentence-transformers con
MultipleNegativesRankingLoss sobre los pares generados por
`training/build_finetune_dataset.py`.

Uso:
    python training/build_finetune_dataset.py --db book.db --split-mode group
    python training/finetune_embedder.py --output models/embedder-book-finetuned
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
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

BASE_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
TRAIN_PATH = Path("data/embedder_finetune_train.jsonl")
EVAL_PATH = Path("data/embedder_finetune_eval.jsonl")
DEFAULT_OUTPUT_DIR = "models/embedder-book-finetuned"


def load_jsonl(path: Path) -> Dataset:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--eval", type=Path, default=EVAL_PATH)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.train.exists() or not args.eval.exists():
        raise SystemExit(
            f"No encuentro {args.train} / {args.eval} -- corre primero "
            "training/build_finetune_dataset.py."
        )

    train_dataset = load_jsonl(args.train)
    eval_dataset = load_jsonl(args.eval)
    print(f"Base model: {args.base_model}")
    print(f"Train: {len(train_dataset)} pares -- Eval: {len(eval_dataset)} pares")

    model = SentenceTransformer(args.base_model)
    loss = MultipleNegativesRankingLoss(model)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=10,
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
