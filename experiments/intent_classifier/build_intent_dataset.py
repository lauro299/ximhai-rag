"""Experimento fallido documentado: generación del dataset etiquetado
(frase, intención) para entrenar un clasificador de intención dedicado.

Contexto:
  1. Clasificar intención por similitud zero-shot contra 5-10 frases de ejemplo
     por clase obtuvo 10/15, con márgenes de decisión de 0.002-0.06.
  2. Entrenar un clasificador dedicado con BatchAllTripletLoss (~80 ejemplos sin
     entidades) obtuvo 10/16 por sobreajuste.
  3. Ambos fueron reemplazados en producción por tool-calling nativo del LLM.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUTPUT_DIR = Path("data")
TRAIN_PATH = OUTPUT_DIR / "intent_finetune_train.jsonl"
EVAL_PATH = OUTPUT_DIR / "intent_finetune_eval.jsonl"
EVAL_FRACTION = 0.15
SEED = 42

EXAMPLES: dict[str, list[str]] = {
    "structure": [
        "cuáles son los proyectos del libro",
        "cuáles son los proyectos",
        "lista los proyectos",
        "lista todos los proyectos del libro",
        "muestra los proyectos",
        "muestra todos los proyectos que tiene el libro",
        "qué proyectos tiene el libro",
        "qué proyectos hay",
        "cuál es el índice del libro",
        "cuál es el índice",
        "qué campos formativos hay",
        "cuáles son los campos formativos",
        "nombra los proyectos",
        "nombra todos los proyectos",
        "dime los proyectos del libro",
        "dime qué proyectos hay",
        "cuántos proyectos hay en el libro",
        "enumera todos los proyectos",
        "despliega la lista de proyectos",
        "enséñame todos los proyectos del libro",
    ],
    "content": [
        "qué proyectos tratan sobre un tema en particular",
        "qué proyectos hablan de un tema específico",
        "de qué habla este proyecto",
        "de qué trata este proyecto",
        "qué plantea esta fase del proyecto",
        "qué actividades hay en esta fase",
        "cuáles son las causas que menciona el libro sobre este tema",
        "qué dice el libro sobre este tema",
        "qué es este proyecto",
        "en qué consiste este proyecto",
        "de qué trata este libro",
        "explícame de qué se trata esto",
        "resume este tema",
        "qué opina el libro sobre este asunto",
        "cuál es la relación entre estos dos temas",
        "por qué es importante este tema según el libro",
        "cómo se aborda este problema en el proyecto",
        "qué relación tiene este proyecto con la comunidad",
        "cuál es el objetivo de este proyecto",
        "qué aprendizajes se buscan en este proyecto",
    ],
    "show_verbatim": [
        "muestra esta lectura tal cual aparece en el libro",
        "muéstrame el texto exacto",
        "cita el texto completo, palabra por palabra",
        "cítame el fragmento completo",
        "despliega el contenido de esta fase sin resumir",
        "despliega el texto completo",
        "enséñame el texto completo",
        "enséñame el fragmento tal cual",
        "copia el texto literal, sin resumir",
        "copia el texto exacto del libro",
        "quiero ver el texto exacto, no un resumen",
        "quiero el texto tal cual, sin que lo resumas",
        "reprodúceme el fragmento completo",
        "reproduce el texto sin cambiar nada",
        "dame el texto original tal cual",
        "dame el texto completo, no un resumen",
        "transcribe el fragmento completo",
        "pega aquí el texto completo",
        "muéstrame el párrafo completo sin resumir",
        "necesito el texto literal, no una paráfrasis",
    ],
    "metadata_lookup": [
        "en qué página está esta lectura",
        "en qué página se encuentra este texto",
        "a qué proyecto pertenece esta lectura",
        "a qué proyecto pertenece este texto",
        "de qué proyecto es este texto",
        "de qué proyecto forma parte esta lectura",
        "en qué campo formativo está este proyecto",
        "a qué campo formativo pertenece este proyecto",
        "dónde puedo encontrar esto en el libro",
        "dónde aparece esto en el libro",
        "en qué parte del libro aparece esto",
        "en qué sección del libro está esto",
        "a qué proyecto corresponde este texto",
        "con qué proyecto se relaciona esta lectura",
        "cuál es la página de esta lectura",
        "qué número de página tiene este texto",
        "en qué proyecto está ubicado este texto",
        "bajo qué proyecto se encuentra esta lectura",
        "cuál es el proyecto de origen de este texto",
        "de qué parte del libro viene este texto",
    ],
}


def main() -> None:
    rng = random.Random(SEED)
    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    for label, sentences in EXAMPLES.items():
        shuffled = sentences[:]
        rng.shuffle(shuffled)
        n_eval = max(2, int(len(shuffled) * EVAL_FRACTION))
        for sentence in shuffled[:n_eval]:
            eval_rows.append({"sentence": sentence, "label": label})
        for sentence in shuffled[n_eval:]:
            train_rows.append({"sentence": sentence, "label": label})

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)
    print(f"Filas generadas: {len(train_rows) + len(eval_rows)} ({len(EXAMPLES)} clases)")

    OUTPUT_DIR.mkdir(exist_ok=True)
    for path, subset in [(TRAIN_PATH, train_rows), (EVAL_PATH, eval_rows)]:
        with open(path, "w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{path}: {len(subset)} filas")


if __name__ == "__main__":
    main()
