"""Genera el dataset de pares (pregunta, texto-positivo) para el fine-tuning
contrastivo del embedder (paraphrase-multilingual-MiniLM-L12-v2).

Mejoras respecto a la primera versión:
  1. **Sin data leakage por defecto (`--split-mode group`):** agrupa por
     `proyecto_id` ANTES de expandir las plantillas de preguntas. Así ningún
     pasaje aparece a la vez en train y en eval (la versión anterior hacía un
     shuffle aleatorio tras generar 4-5 plantillas sobre el mismo texto, por
     lo que eval loss medía memorización parcial).
  2. **Casos curados resueltos dinámicamente:** en lugar de hardcodear
     `chunk_ids` (ej. `[65, 66]`, `[67]`, `[238, 239, 240]`), que se rompen en
     silencio si cambia el chunking, los resuelve buscando por título de
     proyecto o substring normalizado dentro de `book.db`.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ximhai.retrieval.text_utils import normalize  # noqa: E402

DEFAULT_DB = "book.db"
OUTPUT_DIR = Path("data")
TRAIN_PATH = OUTPUT_DIR / "embedder_finetune_train.jsonl"
EVAL_PATH = OUTPUT_DIR / "embedder_finetune_eval.jsonl"
EVAL_FRACTION = 0.15
SEED = 42
MAX_CHUNKS_PER_INTRO = 2

PROYECTO_TEMPLATES = [
    '¿Qué es "{title}"?',
    '¿De qué trata el proyecto "{title}"?',
    'Muestra el proyecto "{title}"',
    'Háblame del proyecto "{title}"',
    '¿En qué consiste "{title}"?',
]

FASE_TEMPLATES = [
    '¿Qué plantea la fase {fase} del proyecto "{title}"?',
    'Muestra la fase {fase} de "{title}"',
    '¿Qué actividades hay en {fase} para "{title}"?',
    'En "{title}", ¿qué se hace en {fase}?',
]

# Casos curados resueltos dinámicamente por título o lectura (sin chunk_ids
# fijos para no depender de un índice de chunking específico).
CURATED_CASES = [
    {
        "queries": [
            "que es Juguemos con la Lengua?",
            "Juguemos con la lengua",
        ],
        "proyecto_title": "Juguemos con la lengua",
        "max_chunks": 2,
    },
    {
        "queries": [
            'muestra la lectura "El puñal"',
            '¿De qué trata "El puñal"?',
            '¿A qué proyecto pertenece "El puñal"?',
        ],
        "text_match": "El puñal",
        "window": 0,
    },
    {
        "queries": [
            'de que habla "Yo Julio tarqui"',
            'puedes desplegar "Yo Julio Tarqui"?',
            '¿Qué es "Yo, Julio Tarqui"?',
        ],
        "text_match": "Yo, Julio Tarqui",
        "window": 1,
    },
]


def fetch_proyectos(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT id, title FROM proyecto ORDER BY id").fetchall()


def fetch_intro_text(conn: sqlite3.Connection, proyecto_id: int) -> str | None:
    rows = conn.execute(
        "SELECT text FROM chunk WHERE proyecto_id = ? ORDER BY id LIMIT ?",
        (proyecto_id, MAX_CHUNKS_PER_INTRO),
    ).fetchall()
    return " ".join(r["text"] for r in rows) if rows else None


def fetch_fase_groups(conn: sqlite3.Connection, proyecto_id: int) -> dict[str, str]:
    rows = conn.execute(
        "SELECT fase, text FROM chunk WHERE proyecto_id = ? AND fase IS NOT NULL ORDER BY id",
        (proyecto_id,),
    ).fetchall()
    groups: dict[str, list[str]] = {}
    for row in rows:
        groups.setdefault(row["fase"], []).append(row["text"])
    return {fase: " ".join(texts) for fase, texts in groups.items()}


def resolve_curated_case(conn: sqlite3.Connection, case: dict) -> tuple[int, str] | None:
    """Returns `(proyecto_id, positive_text)` resolved dynamically from the DB."""
    if "proyecto_title" in case:
        needle = normalize(case["proyecto_title"])
        for row in fetch_proyectos(conn):
            if needle in normalize(row["title"]):
                limit = case.get("max_chunks", MAX_CHUNKS_PER_INTRO)
                chunks = conn.execute(
                    "SELECT text FROM chunk WHERE proyecto_id = ? ORDER BY id LIMIT ?",
                    (row["id"], limit),
                ).fetchall()
                if chunks:
                    return row["id"], " ".join(c["text"] for c in chunks)
        return None

    if "text_match" in case:
        needle = normalize(case["text_match"])
        rows = conn.execute("SELECT id, proyecto_id, text FROM chunk ORDER BY id").fetchall()
        for idx, row in enumerate(rows):
            if needle in normalize(row["text"]):
                window = case.get("window", 0)
                pid = row["proyecto_id"]
                selected = [
                    r["text"]
                    for r in rows[max(0, idx - window) : idx + window + 1]
                    if r["proyecto_id"] == pid
                ]
                return pid, " ".join(selected)
        return None

    return None


def build_pairs(conn: sqlite3.Connection, curated_cases: list[dict] | None = None) -> list[dict]:
    pairs: list[dict] = []

    for proyecto in fetch_proyectos(conn):
        pid = proyecto["id"]
        title = proyecto["title"]
        intro = fetch_intro_text(conn, pid)
        if not intro:
            continue
        for template in PROYECTO_TEMPLATES:
            pairs.append({"proyecto_id": pid, "query": template.format(title=title), "text": intro})

        for fase, text in fetch_fase_groups(conn, pid).items():
            for template in FASE_TEMPLATES:
                pairs.append(
                    {
                        "proyecto_id": pid,
                        "query": template.format(title=title, fase=fase),
                        "text": text,
                    }
                )

    for case in curated_cases if curated_cases is not None else CURATED_CASES:
        resolved = resolve_curated_case(conn, case)
        if resolved is None:
            continue
        pid, text = resolved
        for query in case["queries"]:
            pairs.append({"proyecto_id": pid, "query": query, "text": text})

    return pairs


def split_pairs(
    pairs: list[dict],
    eval_fraction: float = EVAL_FRACTION,
    seed: int = SEED,
    split_mode: str = "group",
) -> tuple[list[dict], list[dict]]:
    """Splits pairs into `(train_pairs, eval_pairs)`.

    In `group` mode (default), entire projects are held out for eval so no
    positive passage leaks across train and eval.
    """
    rng = random.Random(seed)
    if split_mode == "group":
        project_ids = sorted({p["proyecto_id"] for p in pairs})
        if len(project_ids) < 2:
            raise ValueError("Grouped split requires at least 2 distinct projects.")
        rng.shuffle(project_ids)
        n_eval_projects = max(1, int(round(len(project_ids) * eval_fraction)))
        n_eval_projects = min(n_eval_projects, len(project_ids) - 1)
        eval_pids = set(project_ids[:n_eval_projects])
        train = [p for p in pairs if p["proyecto_id"] not in eval_pids]
        eval_ = [p for p in pairs if p["proyecto_id"] in eval_pids]
        rng.shuffle(train)
        rng.shuffle(eval_)
        return train, eval_

    if split_mode == "random":
        shuffled = pairs[:]
        rng.shuffle(shuffled)
        n_eval = max(1, int(len(shuffled) * eval_fraction))
        return shuffled[n_eval:], shuffled[:n_eval]

    raise ValueError(f"Unsupported split_mode: {split_mode!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=DEFAULT_DB, help="Ruta a book.db")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--eval-fraction", type=float, default=EVAL_FRACTION)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--split-mode",
        choices=["group", "random"],
        default="group",
        help="'group' evita data leakage separando por proyecto_id (recomendado)",
    )
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    try:
        pairs = build_pairs(conn)
    finally:
        conn.close()

    train_pairs, eval_pairs = split_pairs(
        pairs,
        eval_fraction=args.eval_fraction,
        seed=args.seed,
        split_mode=args.split_mode,
    )

    train_texts = {p["text"] for p in train_pairs}
    eval_texts = {p["text"] for p in eval_pairs}
    overlap = len(train_texts & eval_texts)
    print(f"Pares generados: {len(pairs)} | split_mode={args.split_mode}")
    print(f"Train: {len(train_pairs)} | Eval: {len(eval_pairs)} | Pasajes compartidos: {overlap}")
    if args.split_mode == "group" and overlap > 0:
        raise RuntimeError(f"Data leakage detectado: {overlap} pasajes compartidos entre train y eval")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, subset in [
        ("embedder_finetune_train.jsonl", train_pairs),
        ("embedder_finetune_eval.jsonl", eval_pairs),
    ]:
        out_path = args.output_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            for pair in subset:
                # Omit internal proyecto_id from trainer input JSONL.
                f.write(json.dumps({"query": pair["query"], "text": pair["text"]}, ensure_ascii=False) + "\n")
        print(f"Escrito: {out_path} ({len(subset)} pares)")


if __name__ == "__main__":
    main()
