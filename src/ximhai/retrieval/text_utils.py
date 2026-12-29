"""Pure text normalization, quoting, FTS query, phase detection, and prompt helpers."""

from __future__ import annotations

import re
import unicodedata

# Palabras funcionales en español a ignorar al armar la consulta FTS5 para que
# no dominen el ranking BM25 sobre las palabras de contenido reales.
STOPWORDS = {
    "que", "como", "cual", "cuales", "donde", "cuando", "quien", "quienes",
    "por", "para", "con", "sin", "las", "los", "del", "una", "uno", "unos",
    "unas", "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
    "debe", "deben", "hay", "son", "ser", "sobre", "entre", "desde", "hacia",
    "segun", "tras", "mas", "pero", "porque", "tiene", "tienen", "puede",
    "pueden", "puedes", "podrias", "podria", "podrian", "quieres", "quiero",
    "dime", "dame", "muestra", "mostrar", "despliega", "desplegar",
    "ensename", "muy", "todo", "toda", "todos", "todas",
}

# Las 22 fases de los tres esquemas pedagógicos del libro (sincronizado con
# ximhai.ingestion.build_index.FASE_ALIASES).
FASE_NAMES = [
    # Esquema "Lenguajes"
    "Identificación", "Recuperación", "Planificación", "Acercamiento",
    "Comprensión y producción", "Reconocimiento", "Integración",
    "Difusión", "Consideración y avances",
    # Esquema "indagación científica"
    "Sensibilización", "Diseño y desarrollo de la indagación",
    "Construcción y comprobación", "Comunicación", "Autorreflexión",
    # Esquema "sociocrítico"
    "Problemática", "Identificamos el problema", "Encontramos el origen",
    "Propuestas a seguir", "Organizamos los pasos", "Seguir el camino",
    "Registro de experiencia", "Valorando mis pasos",
]

QUOTE_RE = re.compile(r'["“”‘’\'«»]([^"“”‘’\'«»]{3,80})["“”‘’\'«»]')
FTS_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

NO_ANSWER_PHRASE = "No encontré esa información en el libro."
NO_ANSWER_RE = re.compile(
    r"no\s+encontr[eé]\s+esa\s+informaci[oó]n|no\s+(lo\s+)?s[eé]\b|"
    r"no\s+tengo\s+(esa\s+)?informaci[oó]n|no\s+cuento\s+con",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lowercases, removes diacritics, and strips punctuation."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


FASE_LOOKUP = {normalize(f): f for f in FASE_NAMES}


def extract_quoted(ask: str) -> str | None:
    """Returns the longest quoted span (more likely a project/reading title than
    a short phase name like 'recuperación')."""
    matches = QUOTE_RE.findall(ask)
    if not matches:
        return None
    return max((m.strip() for m in matches), key=len)


def fts_query(ask: str) -> str:
    """Builds a safe FTS5 OR query from content words (ignoring stopwords, accent-insensitively)."""
    tokens = FTS_TOKEN_RE.findall(ask.lower())
    tokens = [t for t in tokens if len(t) > 2 and normalize(t) not in STOPWORDS]
    return " OR ".join(f'"{t}"' for t in tokens)


def extract_fase(ask: str) -> str | None:
    """Detects whether `ask` names one of the 22 canonical pedagogical phases."""
    ask_norm = normalize(ask)
    for fase_norm, fase in FASE_LOOKUP.items():
        if fase_norm in ask_norm:
            return fase
    return None


def build_prompt(ask: str, contexts: list[tuple[str, str]]) -> str:
    joined_context = "\n\n".join(
        f"### Proyecto: {title}\n{text}" for title, text in contexts
    )
    return (
        "Responde en espanol, usando UNICAMENTE la informacion de los fragmentos. "
        "Si la 'Pregunta' es en realidad un tema o titulo (no una pregunta directa), "
        "resume lo que dicen los fragmentos sobre ese tema. "
        "Si los fragmentos no responden la pregunta ni se relacionan con el tema, "
        f'responde EXACTAMENTE esto y nada mas: "{NO_ANSWER_PHRASE}". '
        "No inventes ni completes con conocimiento propio, y no mezcles otros "
        "idiomas en tu respuesta.\n\n"
        f"Fragmentos:\n{joined_context}\n\nPregunta: {ask}"
    )
