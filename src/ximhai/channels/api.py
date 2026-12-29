"""FastAPI service exposing `/chat`, WhatsApp Cloud API `/webhook`, `/health`, and `/debug`."""

from __future__ import annotations

import collections
import logging
import threading
import time
import traceback

import requests

from ximhai.agent.orchestrator import XimhaiAgent
from ximhai.agent.state import ConversationStore
from ximhai.channels.whatsapp_utils import normalize_mx_phone, split_whatsapp_message
from ximhai.config import Settings
from ximhai.guardrails.safety import LlamaGuardClassifier, SafetyPipeline
from ximhai.llm.client import OllamaClient, create_llm_client
from ximhai.retrieval.store import BookStore
from ximhai.retrieval.tools import BookToolbox

logger = logging.getLogger(__name__)

MSG_ERROR = "Estamos teniendo un problema técnico. Intenta de nuevo en un momento."
MAX_SEEN_IDS = 2000


class _BoundedIdSet:
    """Tracks recently processed webhook message IDs without unbounded memory growth."""

    def __init__(self, maxlen: int = MAX_SEEN_IDS) -> None:
        self._order: collections.deque[str] = collections.deque()
        self._items: set[str] = set()
        self._maxlen = maxlen
        self._lock = threading.Lock()

    def add_if_new(self, msg_id: str) -> bool:
        with self._lock:
            if msg_id in self._items:
                return False
            if len(self._order) >= self._maxlen:
                oldest = self._order.popleft()
                self._items.discard(oldest)
            self._order.append(msg_id)
            self._items.add(msg_id)
            return True


def _build_default_agent(settings: Settings) -> tuple[XimhaiAgent, BookStore, ConversationStore]:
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
    state = ConversationStore(db_path=settings.state_db, max_turns=settings.max_turns)
    agent = XimhaiAgent(toolbox=toolbox, llm=llm, safety=safety, state=state)
    return agent, store, state


def create_app(agent: XimhaiAgent | None = None, settings: Settings | None = None):
    """Creates the FastAPI application with lazy FastAPI imports."""
    from fastapi import BackgroundTasks, FastAPI, Request
    from fastapi.responses import PlainTextResponse
    from pydantic import BaseModel, Field

    cfg = settings or Settings.from_env()
    app = FastAPI(title="Ximhai RAG Agent API", version="0.2.0")

    events: collections.deque[dict] = collections.deque(maxlen=60)
    seen_ids = _BoundedIdSet()
    phone_locks: dict[str, threading.Lock] = {}
    phone_locks_guard = threading.Lock()
    runtime: dict = {"agent": agent}

    def record_event(event_type: str, **data) -> None:
        ev = {"t": time.strftime("%H:%M:%S"), "type": event_type, **data}
        events.append(ev)
        logger.info("%s", ev)

    def get_agent() -> XimhaiAgent:
        if runtime["agent"] is None:
            built_agent, store, state = _build_default_agent(cfg)
            runtime["agent"] = built_agent
            runtime["store"] = store
            runtime["state"] = state
        return runtime["agent"]

    def get_phone_lock(number: str) -> threading.Lock:
        with phone_locks_guard:
            return phone_locks.setdefault(number, threading.Lock())

    def send_whatsapp_message(to: str, text: str) -> None:
        for part in split_whatsapp_message(text):
            response = requests.post(
                f"https://graph.facebook.com/v25.0/{cfg.phone_id}/messages",
                headers={"Authorization": f"Bearer {cfg.whatsapp_token}"},
                json={
                    "messaging_product": "whatsapp",
                    "to": to,
                    "type": "text",
                    "text": {"body": part},
                },
                timeout=30,
            )
            record_event("wa_send", to=to, status=response.status_code, resp=response.text[:300])

    def process_whatsapp_text(number: str, text: str) -> None:
        with get_phone_lock(number):
            try:
                record_event("wa_processing", number=number, text=text[:80])
                result = get_agent().respond(text, session_id=number)
                record_event("wa_trace", number=number, action=result.action, trace=result.trace)
                send_whatsapp_message(number, result.reply)
            except Exception as exc:  # noqa: BLE001
                record_event("wa_error", error=repr(exc), traceback=traceback.format_exc()[-600:])
                try:
                    send_whatsapp_message(number, MSG_ERROR)
                except Exception:  # noqa: BLE001
                    pass

    class ChatRequest(BaseModel):
        message: str = Field(..., min_length=1)
        session_id: str = Field(default="default")

    class ChatResponse(BaseModel):
        reply: str
        action: str
        tool_calls: list[dict]
        trace: dict

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        result = get_agent().respond(req.message, session_id=req.session_id)
        record_event("chat", session_id=req.session_id, action=result.action, trace=result.trace)
        return ChatResponse(
            reply=result.reply,
            action=result.action,
            tool_calls=result.tool_calls,
            trace=result.trace,
        )

    @app.get("/webhook")
    async def verify_webhook(request: Request):
        params = request.query_params
        if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == cfg.verify_token:
            return PlainTextResponse(params.get("hub.challenge", ""))
        return PlainTextResponse("token invalido", status_code=403)

    @app.post("/webhook")
    async def receive_webhook(request: Request, background: BackgroundTasks):
        body = await request.json()
        try:
            value = body["entry"][0]["changes"][0]["value"]
            if "messages" not in value:
                record_event("wa_non_message", keys=list(value.keys()))
                return {"status": "ok"}
            msg = value["messages"][0]
        except (KeyError, IndexError, TypeError):
            record_event("wa_unexpected_payload", body=str(body)[:300])
            return {"status": "ok"}

        if not seen_ids.add_if_new(msg["id"]):
            return {"status": "ok"}

        number = normalize_mx_phone(msg["from"])
        record_event("wa_message", sender=msg["from"], msg_type=msg.get("type"))
        if msg.get("type") != "text":
            background.add_task(send_whatsapp_message, number, "Por ahora solo entiendo mensajes de texto.")
        else:
            background.add_task(process_whatsapp_text, number, msg["text"]["body"])
        return {"status": "ok"}

    @app.get("/debug")
    async def debug():
        return {
            "phone_id_set": bool(cfg.phone_id),
            "token_set": bool(cfg.whatsapp_token),
            "backend": cfg.llm_backend,
            "model": cfg.llm_model,
            "events": list(events),
        }

    @app.get("/health")
    async def health():
        ollama_models: list[str] | str | None = None
        if cfg.llm_backend == "ollama":
            try:
                ollama_models = OllamaClient(base_url=cfg.ollama_url).list_models()
            except Exception as exc:  # noqa: BLE001
                ollama_models = f"OLLAMA_UNAVAILABLE: {exc!r}"[:160]
        ok = not isinstance(ollama_models, str)
        return {
            "ok": ok,
            "backend": cfg.llm_backend,
            "llm_model": cfg.llm_model,
            "guard_model": cfg.guard_model if cfg.guard_enabled else None,
            "db_path": cfg.db_path,
            "ollama_models": ollama_models,
        }

    return app


def get_app():
    """Convenience factory for `uvicorn ximhai.channels.api:get_app --factory`."""
    return create_app()
