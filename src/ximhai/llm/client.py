"""Unified LLM client abstractions with native tool-calling support.

Supports three interchangeable backends:
  - OpenAICompatibleClient: llama-server, vLLM, LM Studio, or cloud APIs (/v1/chat/completions)
  - OllamaClient: Ollama local server (/api/chat)
  - TransformersLocalClient: in-process Hugging Face model (optional GPU/CPU fallback)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import requests

from ximhai.config import Settings

logger = logging.getLogger(__name__)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: float = 0.0
    usage: dict | None = None
    raw: dict | None = None


class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 300,
        temperature: float = 0.2,
    ) -> LLMResponse: ...


def _parse_tool_arguments(raw_args) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        raw_args = raw_args.strip()
        if not raw_args:
            return {}
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            logger.warning("Failed to parse tool_call arguments JSON: %r", raw_args[:200])
            return {}
    return {}


class OpenAICompatibleClient:
    """HTTP client for OpenAI-compatible `/v1/chat/completions` endpoints.

    Tested design pattern against llama.cpp's `llama-server` (e.g. Gemma 4 GGUF,
    where the server normalizes Gemma's native tool tags into standard OpenAI
    `tool_calls`). Setting `disable_thinking=True` prevents reasoning models from
    spending the entire token budget on `reasoning_content` before emitting a
    tool call or final answer.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8081/v1",
        model: str = "default",
        api_key: str = "",
        disable_thinking: bool = True,
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.disable_thinking = disable_thinking
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 300,
        temperature: float = 0.2,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.model and self.model != "default":
            payload["model"] = self.model
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            payload["tools"] = tools

        t0 = time.perf_counter()
        response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        response.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        data = response.json()
        message = data["choices"][0]["message"]
        parsed_calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            if name:
                parsed_calls.append(ToolCall(name=name, arguments=_parse_tool_arguments(fn.get("arguments"))))

        return LLMResponse(
            content=(message.get("content") or "").strip(),
            tool_calls=parsed_calls,
            latency_ms=latency_ms,
            usage=data.get("usage"),
            raw=data,
        )


class OllamaClient:
    """HTTP client for Ollama's `/api/chat` endpoint with native tool-calling."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1:8b",
        timeout: int = 300,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 300,
        temperature: float = 0.2,
    ) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if tools:
            payload["tools"] = tools

        t0 = time.perf_counter()
        response = requests.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        data = response.json()
        message = data.get("message") or {}
        parsed_calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            if name:
                parsed_calls.append(ToolCall(name=name, arguments=_parse_tool_arguments(fn.get("arguments"))))

        usage = None
        if "prompt_eval_count" in data or "eval_count" in data:
            usage = {
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "completion_tokens": data.get("eval_count", 0),
            }

        return LLMResponse(
            content=(message.get("content") or "").strip(),
            tool_calls=parsed_calls,
            latency_ms=latency_ms,
            usage=usage,
            raw=data,
        )

    def list_models(self, timeout: int = 3) -> list[str]:
        response = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]


class TransformersLocalClient:
    """In-process Hugging Face client (lazy-imports torch & transformers)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-8B",
        enable_thinking: bool = False,
        device: str | None = None,
    ) -> None:
        import torch
        from huggingface_hub import login
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()

        token = os.environ.get("HUGGINGFACE_TOKEN")
        if token:
            login(token=token)

        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32

        logger.info("Loading local model %s on %s (%s)", model_name, self.device, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 300,
        temperature: float = 0.2,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        template_kwargs = {
            "add_generation_prompt": True,
            "enable_thinking": self.enable_thinking,
            "return_tensors": "pt",
            "return_dict": True,
        }
        if tools:
            template_kwargs["tools"] = tools

        inputs = self.tokenizer.apply_chat_template(messages, **template_kwargs).to(self.device)
        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "repetition_penalty": 1.1,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature

        outputs = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tool_calls: list[ToolCall] = []
        if tools:
            for match in TOOL_CALL_RE.finditer(raw_text):
                try:
                    call = json.loads(match.group(1))
                    name = call.get("name", "")
                    if name:
                        tool_calls.append(
                            ToolCall(name=name, arguments=_parse_tool_arguments(call.get("arguments")))
                        )
                except json.JSONDecodeError:
                    logger.warning("Failed to parse <tool_call> JSON: %r", match.group(1)[:200])

        return LLMResponse(
            content=raw_text,
            tool_calls=tool_calls,
            latency_ms=latency_ms,
        )


def create_llm_client(settings: Settings) -> LLMClient:
    """Instantiate the configured LLM backend from Settings."""
    backend = settings.llm_backend.lower()
    if backend == "openai":
        return OpenAICompatibleClient(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            disable_thinking=not settings.enable_thinking,
        )
    if backend == "ollama":
        return OllamaClient(
            base_url=settings.ollama_url,
            model=settings.llm_model,
        )
    if backend == "transformers":
        return TransformersLocalClient(
            model_name=settings.llm_model,
            enable_thinking=settings.enable_thinking,
        )
    raise ValueError(f"Unsupported LLM_BACKEND: {settings.llm_backend!r} (expected openai, ollama, or transformers)")
