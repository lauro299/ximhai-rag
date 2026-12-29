"""Interactive CLI for querying the indexed textbook through any LLM backend."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace

from ximhai.agent.orchestrator import XimhaiAgent
from ximhai.agent.state import ConversationStore
from ximhai.config import Settings
from ximhai.guardrails.safety import LlamaGuardClassifier, SafetyPipeline
from ximhai.llm.client import create_llm_client
from ximhai.retrieval.store import BookStore
from ximhai.retrieval.tools import BookToolbox


def build_agent(settings: Settings, multi_turn: bool = True) -> tuple[XimhaiAgent, BookStore, ConversationStore | None]:
    store = BookStore.from_model(settings.db_path, settings.embedder_model)
    llm = create_llm_client(settings)
    toolbox = BookToolbox(store=store, llm=llm, numbered_projects=True)
    classifier = (
        LlamaGuardClassifier(
            base_url=settings.ollama_url,
            model=settings.guard_model,
            enabled=settings.guard_enabled,
        )
        if settings.guard_enabled
        else None
    )
    safety = SafetyPipeline(classifier=classifier)
    state = ConversationStore(db_path=settings.state_db, max_turns=settings.max_turns) if multi_turn else None
    agent = XimhaiAgent(toolbox=toolbox, llm=llm, safety=safety, state=state)
    return agent, store, state


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI interactivo para el agente RAG Ximhai")
    parser.add_argument("--db", default=None, help="Ruta a book.db")
    parser.add_argument("--embedder", default=None, help="Modelo de embeddings (HF id o ruta local)")
    parser.add_argument(
        "--backend",
        choices=["openai", "ollama", "transformers"],
        default=None,
        help="Backend LLM a utilizar",
    )
    parser.add_argument("--base-url", default=None, help="URL base del servidor OpenAI-compatible o Ollama")
    parser.add_argument("--model", default=None, help="Nombre/id del modelo LLM")
    parser.add_argument("--session", default="cli", help="ID de sesión para historial multi-turno")
    parser.add_argument("--multi-turn", action="store_true", help="Habilita memoria multi-turno en SQLite")
    parser.add_argument("--no-guard", action="store_true", help="Desactiva Llama Guard (mantiene reglas fijas)")
    parser.add_argument("--verbose", action="store_true", help="Imprime trazas de latencia y retrieval por turno")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    settings = Settings.from_env()
    overrides: dict = {}
    if args.db is not None:
        overrides["db_path"] = args.db
    if args.embedder is not None:
        overrides["embedder_model"] = args.embedder
    if args.backend is not None:
        overrides["llm_backend"] = args.backend
    if args.base_url is not None:
        target_field = "ollama_url" if (args.backend or settings.llm_backend) == "ollama" else "llm_base_url"
        overrides[target_field] = args.base_url
    if args.model is not None:
        overrides["llm_model"] = args.model
    if args.no_guard:
        overrides["guard_enabled"] = False
    if overrides:
        settings = replace(settings, **overrides)

    agent, store, state = build_agent(settings, multi_turn=args.multi_turn)
    print(f"Ximhai RAG CLI | backend={settings.llm_backend} model={settings.llm_model} vec={store.vec_enabled}")
    print("Escribe 'salir' para terminar.\n")

    try:
        while True:
            try:
                ask = input("Pregunta: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not ask:
                continue
            if ask.lower() in {"salir", "exit", "quit"}:
                break

            result = agent.respond(ask, session_id=args.session if args.multi_turn else None)
            if args.verbose:
                print(f"[tools] {json.dumps(result.tool_calls, ensure_ascii=False)}")
                print(f"[trace] {json.dumps(result.trace, ensure_ascii=False)}")
            print(f"\nRespuesta:\n{result.reply}\n")
    finally:
        store.close()
        if state is not None:
            state.close()


if __name__ == "__main__":
    main()
