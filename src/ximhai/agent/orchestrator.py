"""Agent turn orchestrator combining guardrails, multi-turn memory, LLM routing, and tools."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from ximhai.agent.state import ConversationStore
from ximhai.guardrails.safety import MSG_BLOCKED, MSG_ESCALATION, SafetyPipeline
from ximhai.llm.client import LLMClient
from ximhai.retrieval.text_utils import NO_ANSWER_PHRASE
from ximhai.retrieval.tools import TOOLS, BookToolbox

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Eres el asistente del libro 'Nuestro libro de proyectos' "
    "(Colección Ximhai, 1er grado de secundaria, SEP). Ayudas a estudiantes y "
    "docentes a encontrar proyectos, fases, lecturas y contenido del libro. "
    "Responde en español, breve y claro (formato de chat, sin tablas). "
    "Para CUALQUIER dato del libro usa las herramientas; nunca inventes "
    "páginas, títulos ni contenido. Si una herramienta dice que no encontró "
    "la información, dilo honestamente. Si el usuario hace una pregunta "
    "ambigua ('y la segunda fase?') resuélvela con la conversación previa. "
    "Si el usuario se refiere a un proyecto por número ('el 3', 'el proyecto 12'), "
    "busca ese número en la lista numerada de la conversación y pasa a la herramienta "
    "el TITULO EXACTO de ese proyecto (nunca el nombre de un campo formativo). "
    "No des tareas hechas de otros temas ni hables de asuntos ajenos al libro."
)


@dataclass
class AgentTurnResult:
    reply: str
    action: str  # "answer" | "escalate" | "block"
    tool_calls: list[dict] = field(default_factory=list)
    trace: dict = field(default_factory=dict)


class XimhaiAgent:
    """Orchestrates one conversational turn with structured observability trace."""

    def __init__(
        self,
        toolbox: BookToolbox,
        llm: LLMClient,
        safety: SafetyPipeline | None = None,
        state: ConversationStore | None = None,
        max_tool_rounds: int = 3,
    ) -> None:
        self.toolbox = toolbox
        self.llm = llm
        self.safety = safety
        self.state = state
        self.max_tool_rounds = max_tool_rounds

    def respond(self, message: str, session_id: str | None = None) -> AgentTurnResult:
        t0 = time.perf_counter()
        trace: dict = {
            "guard_in_ms": 0.0,
            "llm_route_ms": 0.0,
            "tools": [],
            "guard_out_ms": 0.0,
            "total_ms": 0.0,
        }

        if self.safety is not None:
            in_check = self.safety.check_input(message)
            trace["guard_in_ms"] = in_check.latency_ms
            if in_check.action == "escalate":
                if self.state is not None and session_id:
                    self.state.save(session_id, "user", message)
                    self.state.save(session_id, "assistant", MSG_ESCALATION)
                trace["guard_in_reason"] = in_check.reason
                trace["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return AgentTurnResult(reply=MSG_ESCALATION, action="escalate", trace=trace)
            if in_check.action == "block":
                # Do not persist blocked inputs so they cannot poison future turns.
                trace["guard_in_reason"] = in_check.reason
                trace["guard_in_category"] = in_check.category
                trace["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return AgentTurnResult(reply=MSG_BLOCKED, action="block", trace=trace)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if self.state is not None and session_id:
            messages.extend(self.state.history(session_id))
        messages.append({"role": "user", "content": message})

        llm_response = self.llm.chat(messages, tools=TOOLS, max_tokens=500, temperature=0.2)
        trace["llm_route_ms"] = round(llm_response.latency_ms, 2)
        if llm_response.usage:
            trace["route_usage"] = llm_response.usage

        tool_call_records: list[dict] = []
        if llm_response.tool_calls:
            # Tool output IS the answer so deterministic textbook content is not
            # rewritten/summarized by the LLM, and numbered lists stay intact in
            # history for follow-up references like "el 3".
            outputs: list[str] = []
            for call in llm_response.tool_calls[: self.max_tool_rounds]:
                result = self.toolbox.run_tool(call.name, call.arguments, fallback_query=message)
                outputs.append(result.text)
                record = {"name": result.tool_name, "arguments": result.args}
                tool_call_records.append(record)
                trace["tools"].append(
                    {
                        "name": result.tool_name,
                        "latency_ms": result.latency_ms,
                        "metadata": result.metadata,
                    }
                )
                logger.debug("Executed tool %s(%s) in %.1f ms", result.tool_name, result.args, result.latency_ms)
            reply = "\n\n".join(outputs).strip()
        else:
            reply = (llm_response.content or "").strip()

        reply = reply or NO_ANSWER_PHRASE
        action = "answer"

        if self.safety is not None:
            out_check = self.safety.check_output(reply)
            trace["guard_out_ms"] = out_check.latency_ms
            if out_check.action == "block":
                trace["guard_out_reason"] = out_check.reason
                trace["guard_out_category"] = out_check.category
                reply = MSG_BLOCKED
                action = "block"

        if self.state is not None and session_id and action != "block":
            self.state.save(session_id, "user", message)
            self.state.save(session_id, "assistant", reply)

        trace["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgentTurnResult(reply=reply, action=action, tool_calls=tool_call_records, trace=trace)
