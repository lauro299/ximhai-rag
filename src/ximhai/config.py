"""Centralized configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_DB = "book.db"
DEFAULT_EMBEDDER = "lau299/ximhai-embedder-es"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    db_path: str = DEFAULT_DB
    embedder_model: str = DEFAULT_EMBEDDER
    llm_backend: str = "openai"  # "openai" | "ollama" | "transformers"
    llm_base_url: str = "http://localhost:8081/v1"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "default"
    llm_api_key: str = ""
    enable_thinking: bool = False
    guard_enabled: bool = True
    guard_model: str = "llama-guard3:1b"
    state_db: str = "wa_state.db"
    max_turns: int = 8
    verify_token: str = "change_me"
    whatsapp_token: str = ""
    phone_id: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        backend = os.environ.get("LLM_BACKEND", "openai").strip().lower()
        default_model = {
            "ollama": "llama3.1:8b",
            "transformers": "Qwen/Qwen3-8B",
        }.get(backend, "default")
        return cls(
            db_path=os.environ.get("DB_PATH", DEFAULT_DB),
            embedder_model=os.environ.get("EMBEDDER_MODEL", DEFAULT_EMBEDDER),
            llm_backend=backend,
            llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:8081/v1"),
            ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
            llm_model=os.environ.get("LLM_MODEL", default_model),
            llm_api_key=os.environ.get("LLM_API_KEY", ""),
            enable_thinking=_env_bool("ENABLE_THINKING", False),
            guard_enabled=_env_bool("GUARD_ENABLED", True),
            guard_model=os.environ.get("GUARD_MODEL", "llama-guard3:1b"),
            state_db=os.environ.get("STATE_DB", "wa_state.db"),
            max_turns=int(os.environ.get("MAX_TURNS", "8")),
            verify_token=os.environ.get("VERIFY_TOKEN", "change_me"),
            whatsapp_token=os.environ.get("WHATSAPP_ACCESS_TOKEN", ""),
            phone_id=os.environ.get("PHONE_NUMBER_ID", ""),
        )
