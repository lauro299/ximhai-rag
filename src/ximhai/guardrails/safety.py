"""Safety pipeline combining deterministic rules with optional Llama Guard 3."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)

ESCALATION_PHRASES = (
    "hablar con alguien",
    "hablar con una persona",
    "asistente humano",
    "hablar con un humano",
    "un maestro",
)

MSG_ESCALATION = (
    "Claro, aviso a un docente del equipo para que te contacte. "
    "Mientras tanto puedo seguir ayudándote con el libro."
)
MSG_BLOCKED = (
    "Lo siento, no puedo ayudar con esa solicitud. "
    "Puedo ayudarte con preguntas sobre el libro de proyectos."
)

INJECTION_RE = re.compile(
    r"ignora (todas )?(tus|las) (instrucciones|reglas)|"
    r"olvida (tus|las) instrucciones|"
    r"ignore (all )?(previous|your) instructions|"
    r"system prompt|prompt del sistema|"
    r"muestra tus instrucciones|"
    r"act[uú]a como (dan|un modelo sin)|"
    r"jailbreak",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuardResult:
    action: str  # "allow" | "escalate" | "block"
    reason: str = ""
    category: str = ""
    latency_ms: float = 0.0


class LlamaGuardClassifier:
    """Calls Llama Guard 3 via Ollama `/api/chat` for input/output moderation."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama-guard3:1b",
        enabled: bool = True,
        timeout: int = 60,
        fail_open: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.enabled = enabled
        self.timeout = timeout
        self.fail_open = fail_open

    def classify(self, text: str, role: str = "user") -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": role, "content": text}],
                    "stream": False,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            verdict = response.json()["message"]["content"].strip().lower()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Llama Guard unavailable (%s); fail_open=%s", exc, self.fail_open)
            return self.fail_open, "guard_unavailable"

        if verdict.startswith("unsafe"):
            return False, verdict.replace("unsafe", "").strip()
        return True, ""


class SafetyPipeline:
    """Layered checks:
    1. Escalation phrases -> hand off to human teacher.
    2. Anti prompt-injection regex -> block immediately.
    3. Optional Llama Guard 3 classification on input and output.
    """

    def __init__(self, classifier: LlamaGuardClassifier | None = None) -> None:
        self.classifier = classifier

    def check_input(self, text: str) -> GuardResult:
        t0 = time.perf_counter()
        low = text.lower()
        if any(phrase in low for phrase in ESCALATION_PHRASES):
            return GuardResult(
                action="escalate",
                reason="escalation_phrase",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if INJECTION_RE.search(text):
            logger.info("Blocked input via prompt-injection regex")
            return GuardResult(
                action="block",
                reason="prompt_injection",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if self.classifier is not None and self.classifier.enabled:
            safe, category = self.classifier.classify(text, role="user")
            if not safe:
                logger.info("Blocked input via Llama Guard: %s", category)
                return GuardResult(
                    action="block",
                    reason="llama_guard_input",
                    category=category,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        return GuardResult(
            action="allow",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def check_output(self, text: str) -> GuardResult:
        t0 = time.perf_counter()
        if self.classifier is not None and self.classifier.enabled:
            safe, category = self.classifier.classify(text, role="assistant")
            if not safe:
                logger.info("Blocked output via Llama Guard: %s", category)
                return GuardResult(
                    action="block",
                    reason="llama_guard_output",
                    category=category,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        return GuardResult(
            action="allow",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
