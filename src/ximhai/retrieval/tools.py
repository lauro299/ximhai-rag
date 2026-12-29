"""OpenAI-compatible tool definitions and deterministic/RAG tool executor."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ximhai.llm.client import LLMClient
from ximhai.retrieval.store import BookStore
from ximhai.retrieval.text_utils import NO_ANSWER_PHRASE, NO_ANSWER_RE, build_prompt, extract_fase

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "listar_proyectos",
            "description": (
                "Lista todos los Proyectos y Campos formativos del libro. "
                "Usar cuando piden la ESTRUCTURA completa del libro (ej. "
                "'cuales son los proyectos', 'muestra el indice'), NO cuando "
                "piden contenido filtrado por tema (ej. 'que proyectos "
                "tratan el bullying' -- eso es responder_contenido)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mostrar_texto_citado",
            "description": (
                "Muestra el texto literal de una lectura, poema, fase o "
                "fragmento del libro TAL CUAL aparece, sin resumir ni "
                "parafrasear. Usar cuando piden 'muestra', 'cita', "
                "'despliega', 'enseñame', 'copia' un texto o fase específica."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entidad": {
                        "type": "string",
                        "description": "Nombre de la lectura, poema o Proyecto citado en la pregunta.",
                    },
                    "fase": {
                        "type": "string",
                        "description": (
                            "Nombre de la fase pedagógica si se pide una fase "
                            "específica, tal como la nombra la pregunta (ej. "
                            "Identificación, Recuperación, Sensibilización, "
                            "Problemática -- el libro usa distintos nombres de "
                            "fase según el Proyecto). Omitir si no aplica."
                        ),
                    },
                },
                "required": ["entidad"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buscar_metadato",
            "description": (
                "Busca en qué página o a qué Proyecto pertenece una lectura "
                "o texto específico del libro. Usar para 'en qué página "
                "está X' o 'a qué proyecto pertenece X'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entidad": {
                        "type": "string",
                        "description": "Nombre de la lectura o texto por el que se pregunta.",
                    },
                },
                "required": ["entidad"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "listar_fases_proyecto",
            "description": (
                "Lista TODAS las fases pedagógicas de un Proyecto (con una "
                "breve descripción de cada una) -- no una fase en "
                "particular. Usar para 'qué fases tiene X', 'muestra las "
                "fases de X (con descripción)', 'cuáles son las fases de "
                "X'. Si piden UNA sola fase específica con su contenido "
                "completo, usar mostrar_texto_citado en su lugar."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "proyecto": {
                        "type": "string",
                        "description": "Nombre del Proyecto por el que se pregunta.",
                    },
                },
                "required": ["proyecto"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "responder_contenido",
            "description": (
                "Responde una pregunta de CONTENIDO sobre el libro (qué es X, "
                "de qué trata X, qué plantea una fase de X, qué proyectos "
                "tratan sobre Z). Es la opción por defecto cuando ninguna de "
                "las otras aplica."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pregunta": {
                        "type": "string",
                        "description": (
                            "La pregunta completa y autocontenida (resuelve referencias "
                            "como 'eso' o 'ese proyecto' usando la conversación)."
                        ),
                    }
                },
                "required": ["pregunta"],
            },
        },
    },
]


@dataclass
class ToolResult:
    tool_name: str
    args: dict
    text: str
    latency_ms: float
    metadata: dict = field(default_factory=dict)


class BookToolbox:
    """Executes the 5 book tools against a `BookStore` and optional `LLMClient`."""

    def __init__(self, store: BookStore, llm: LLMClient | None = None, numbered_projects: bool = True) -> None:
        self.store = store
        self.llm = llm
        self.numbered_projects = numbered_projects

    def _resolve_project(self, entity: str) -> dict | None:
        target = self.store.find_by_title(entity)
        if not target:
            matches = self.store.lexical_matches(entity)
            target = matches[0] if matches else None
        return target

    def listar_proyectos(self) -> tuple[str, dict]:
        return self.store.list_projects(numbered=self.numbered_projects), {"mode": "sql"}

    def buscar_metadato(self, entidad: str) -> tuple[str, dict]:
        entidad = (entidad or "").strip()
        if not entidad:
            return NO_ANSWER_PHRASE, {"found": False}
        info = self.store.describe_quote_location(entidad)
        return (info, {"found": True}) if info else (NO_ANSWER_PHRASE, {"found": False})

    def mostrar_texto_citado(self, entidad: str, fase: str = "") -> tuple[str, dict]:
        entidad = (entidad or "").strip()
        if not entidad:
            return NO_ANSWER_PHRASE, {"found": False}

        target = self._resolve_project(entidad)
        if not target:
            return NO_ANSWER_PHRASE, {"found": False}

        extracted = None
        source = None
        fase_arg = (fase or "").strip()
        if fase_arg:
            fase_name = extract_fase(fase_arg)
            if fase_name:
                extracted = self.store.fetch_fase(target["proyecto_id"], fase_name)
                if extracted:
                    source = f"fase:{fase_name}"
        if not extracted:
            extracted = self.store.fetch_around_quote(target["proyecto_id"], entidad)
            if extracted:
                source = "quote_window"

        if extracted:
            return extracted, {"found": True, "proyecto": target["proyecto_title"], "source": source}
        return NO_ANSWER_PHRASE, {"found": False, "proyecto": target["proyecto_title"]}

    def listar_fases_proyecto(self, proyecto: str) -> tuple[str, dict]:
        proyecto = (proyecto or "").strip()
        if not proyecto:
            return NO_ANSWER_PHRASE, {"found": False}

        target = self._resolve_project(proyecto)
        if not target:
            return NO_ANSWER_PHRASE, {"found": False}

        info = self.store.describe_proyecto_fases(target["proyecto_id"])
        if info:
            return f'Fases del proyecto "{target["proyecto_title"]}":\n{info}', {
                "found": True,
                "proyecto": target["proyecto_title"],
            }
        return NO_ANSWER_PHRASE, {"found": False, "proyecto": target["proyecto_title"]}

    def responder_contenido(self, pregunta: str) -> tuple[str, dict]:
        if self.llm is None:
            raise RuntimeError("BookToolbox.responder_contenido requires an LLMClient.")

        status, payload, meta = self.store.search_context(pregunta, full=False)
        meta["expanded_full"] = False
        meta["status"] = status

        if status == "not_found":
            return NO_ANSWER_PHRASE, meta

        if status == "too_broad":
            temas = "\n".join(
                f"- {p}" + (f" (Campo formativo: {c})" if c else "") for p, c in payload
            )
            return (
                "Tu pregunta toca varios temas del libro. Prueba acotarla a uno de estos:\n"
                f"{temas}",
                meta,
            )

        response = self.llm.chat([{"role": "user", "content": build_prompt(pregunta, payload)}])
        answer = response.content or NO_ANSWER_PHRASE
        meta["llm_latency_ms"] = round(response.latency_ms, 2)

        if NO_ANSWER_RE.search(answer):
            full_status, full_payload, full_meta = self.store.search_context(pregunta, full=True)
            if full_status == "ok":
                response_full = self.llm.chat(
                    [{"role": "user", "content": build_prompt(pregunta, full_payload)}]
                )
                answer = response_full.content or NO_ANSWER_PHRASE
                meta["expanded_full"] = True
                meta["total_chars"] = full_meta["total_chars"]
                meta["llm_latency_ms"] = round(response.latency_ms + response_full.latency_ms, 2)

        return answer, meta

    def run_tool(self, name: str, args: dict | None = None, fallback_query: str = "") -> ToolResult:
        t0 = time.perf_counter()
        call_args = dict(args or {})

        try:
            if name == "listar_proyectos":
                text, meta = self.listar_proyectos()
            elif name == "buscar_metadato":
                text, meta = self.buscar_metadato(call_args.get("entidad", ""))
            elif name == "mostrar_texto_citado":
                text, meta = self.mostrar_texto_citado(
                    call_args.get("entidad", ""),
                    call_args.get("fase", ""),
                )
            elif name == "listar_fases_proyecto":
                text, meta = self.listar_fases_proyecto(call_args.get("proyecto", ""))
            elif name == "responder_contenido":
                question = (call_args.get("pregunta") or fallback_query or "").strip()
                call_args["pregunta"] = question
                text, meta = self.responder_contenido(question)
            else:
                text, meta = f"Herramienta desconocida: {name}", {"error": "unknown_tool"}
        except TypeError as exc:
            text, meta = "Argumentos inválidos para la herramienta.", {"error": str(exc)}

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ToolResult(tool_name=name, args=call_args, text=text, latency_ms=latency_ms, metadata=meta)
