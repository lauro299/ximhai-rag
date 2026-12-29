"""Utilidades compartidas para validar separación semántica en español.

Nota de copyright: los pares incluidos aquí son sintéticos (redactados para
este repositorio, no copiados del libro de texto de la SEP). En el experimento
original sobre frases reales del libro:
  - MediaPipe USE por defecto: no relacionados (0.911) > similares (0.891) -> rechazado
  - MediaPipe USE multilingüe: fallo al cargar (FlexSentencepieceOp) -> rechazado
  - paraphrase-multilingual-MiniLM-L12-v2: similares 0.46-0.62 vs no relacionados -0.09-0.21

Se puede pasar `--pairs-json` con {"similar": [[a, b], ...], "unrelated": [[a, b], ...]}
para evaluar sobre pares propios.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIMILAR_PAIRS = [
    (
        "El consumo frecuente de bebidas azucaradas y la falta de actividad física "
        "incrementan el riesgo de desarrollar obesidad y enfermedades metabólicas.",
        "Una alimentación equilibrada acompañada de ejercicio diario ayuda a mantener "
        "un peso saludable y prevenir trastornos cardiovasculares.",
    ),
    (
        "El diálogo y la mediación entre estudiantes permiten resolver conflictos en el "
        "aula sin recurrir a agresiones ni exclusión.",
        "Promover acuerdos de convivencia pacífica reduce las situaciones de violencia "
        "escolar y fortalece el respeto mutuo.",
    ),
    (
        "Preservar las lenguas originarias mantiene vivos los saberes comunitarios, la "
        "historia oral y la diversidad cultural de un país.",
        "Cada idioma indígena transmite formas únicas de comprender la naturaleza y la "
        "identidad de los pueblos que lo hablan.",
    ),
    (
        "La biodiversidad de una región depende de la conservación de sus ecosistemas, "
        "especies vegetales, animales y microorganismos.",
        "Proteger los bosques y ríos locales es fundamental para mantener el equilibrio "
        "ecológico y la variedad de formas de vida.",
    ),
]

UNRELATED_PAIRS = [
    (
        "Una alimentación equilibrada acompañada de ejercicio diario ayuda a mantener "
        "un peso saludable y prevenir trastornos cardiovasculares.",
        "Proteger los bosques y ríos locales es fundamental para mantener el equilibrio "
        "ecológico y la variedad de formas de vida.",
    ),
    (
        "Promover acuerdos de convivencia pacífica reduce las situaciones de violencia "
        "escolar y fortalece el respeto mutuo.",
        "Preservar las lenguas originarias mantiene vivos los saberes comunitarios, la "
        "historia oral y la diversidad cultural de un país.",
    ),
    (
        "El uso de gráficas estadísticas facilita visualizar tendencias y comparar datos "
        "obtenidos en una encuesta escolar.",
        "La obesidad y la diabetes están estrechamente relacionadas con el exceso calórico "
        "y el sedentarismo prolongado.",
    ),
    (
        "La biodiversidad de una región depende de la conservación de sus ecosistemas, "
        "especies vegetales, animales y microorganismos.",
        "El diálogo y la mediación entre estudiantes permiten resolver conflictos en el "
        "aula sin recurrir a agresiones ni exclusión.",
    ),
]


def load_pairs(pairs_json: Path | None = None) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if pairs_json is None:
        return SIMILAR_PAIRS, UNRELATED_PAIRS
    data = json.loads(pairs_json.read_text(encoding="utf-8"))
    similar = [(a, b) for a, b in data["similar"]]
    unrelated = [(a, b) for a, b in data["unrelated"]]
    return similar, unrelated


def cosine(va: np.ndarray, vb: np.ndarray) -> float:
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))


def score_pairs(embed_fn, pairs, label: str) -> list[float]:
    print(f"\n-- {label} --")
    scores = []
    for a, b in pairs:
        sim = cosine(embed_fn(a), embed_fn(b))
        scores.append(sim)
        print(f"  {sim:+.4f}  {a[:50]!r} <-> {b[:50]!r}")
    return scores


def report(similar_scores: list[float], unrelated_scores: list[float]) -> bool:
    print("\n-- Resumen --")
    print(f"Similares:       media={np.mean(similar_scores):+.4f}  min={min(similar_scores):+.4f}")
    print(f"No relacionados: media={np.mean(unrelated_scores):+.4f}  max={max(unrelated_scores):+.4f}")
    separated = min(similar_scores) > max(unrelated_scores)
    print(f"\n¿Separación limpia (min similar > max no-relacionado)? {separated}")
    return separated
