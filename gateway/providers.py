"""Upstream LLM providers. Every provider speaks OpenAI chat-completions format to the gateway.

* ``openai``  - any OpenAI-compatible endpoint: OpenAI, Ollama (``/v1``), vLLM, LM Studio, Groq...
* ``gemini``  - Google Gemini ``generateContent``, translated to and from OpenAI format.
* ``mock``    - deterministic local echo model for tests, demos and benchmarks.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import Any, Protocol

import httpx


class ProviderError(Exception):
    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


class Provider(Protocol):
    name: str

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


def _completion(model: str, message: dict[str, Any], finish_reason: str = "stop", usage: dict | None = None) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


class OpenAIProvider:
    name = "openai"

    def __init__(self, base_url: str, api_key: str | None, timeout: float = 60.0, client: httpx.AsyncClient | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = client or httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = await self.client.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ProviderError(f"upstream unreachable: {exc.__class__.__name__}") from exc
        if resp.status_code >= 400:
            raise ProviderError(f"upstream returned {resp.status_code}: {resp.text[:300]}", status=resp.status_code)
        return resp.json()

    async def aclose(self) -> None:
        await self.client.aclose()


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str | None,
        base_url: str | None = None,
        default_model: str = "gemini-2.5-flash",
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        base = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        headers = {"x-goog-api-key": api_key} if api_key else {}
        self.client = client or httpx.AsyncClient(base_url=base, headers=headers, timeout=timeout)
        self.default_model = default_model

    @staticmethod
    def to_gemini(body: dict[str, Any]) -> dict[str, Any]:
        system: list[str] = []
        contents: list[dict[str, Any]] = []
        call_names: dict[str, str] = {}
        for msg in body.get("messages", []):
            role = msg.get("role")
            text = _text_of(msg.get("content"))
            if role in ("system", "developer"):
                system.append(text)
            elif role == "assistant":
                parts: list[dict[str, Any]] = [{"text": text}] if text else []
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function", {})
                    call_names[call.get("id", "")] = fn.get("name", "")
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    parts.append({"functionCall": {"name": fn.get("name"), "args": args}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif role == "tool":
                name = call_names.get(msg.get("tool_call_id", ""), msg.get("name", "tool"))
                contents.append({"role": "user", "parts": [{"functionResponse": {"name": name, "response": {"content": text}}}]})
            else:
                contents.append({"role": "user", "parts": [{"text": text}]})
        out: dict[str, Any] = {"contents": contents}
        if system:
            out["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
        tools = [t["function"] for t in body.get("tools") or [] if isinstance(t, dict) and "function" in t]
        if tools:
            out["tools"] = [
                {"functionDeclarations": [{k: v for k, v in fn.items() if k in ("name", "description", "parameters")} for fn in tools]}
            ]
        gen = {}
        for src, dst in (
            ("temperature", "temperature"),
            ("top_p", "topP"),
            ("max_tokens", "maxOutputTokens"),
            ("max_completion_tokens", "maxOutputTokens"),
            ("stop", "stopSequences"),
        ):
            if body.get(src) is not None:
                gen[dst] = body[src] if not (src == "stop" and isinstance(body[src], str)) else [body[src]]
        if gen:
            out["generationConfig"] = gen
        return out

    @staticmethod
    def from_gemini(data: dict[str, Any], model: str) -> dict[str, Any]:
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            return _completion(model, {"role": "assistant", "content": f"[upstream returned no answer: {reason}]"}, "content_filter")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
        calls = [
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": p["functionCall"].get("name"), "arguments": json.dumps(p["functionCall"].get("args", {}))},
            }
            for p in parts
            if "functionCall" in p
        ]
        message: dict[str, Any] = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = calls
        meta = data.get("usageMetadata") or {}
        usage = {
            "prompt_tokens": meta.get("promptTokenCount", 0),
            "completion_tokens": meta.get("candidatesTokenCount", 0),
            "total_tokens": meta.get("totalTokenCount", 0),
        }
        finish = (
            "tool_calls" if calls else {"MAX_TOKENS": "length", "SAFETY": "content_filter"}.get(candidates[0].get("finishReason"), "stop")
        )
        return _completion(model, message, finish, usage)

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        model = body.get("model") or self.default_model
        if not model.startswith("gemini"):
            model = self.default_model
        try:
            resp = await self.client.post(f"/models/{model}:generateContent", json=self.to_gemini(body))
        except httpx.HTTPError as exc:
            raise ProviderError(f"upstream unreachable: {exc.__class__.__name__}") from exc
        if resp.status_code >= 400:
            raise ProviderError(f"upstream returned {resp.status_code}: {resp.text[:300]}", status=resp.status_code)
        return self.from_gemini(resp.json(), model)

    async def aclose(self) -> None:
        await self.client.aclose()


_CALL_DIRECTIVE = re.compile(r"#call:([\w.\-]+)\((\{.*?\})?\)", re.S)


def _estimate_tokens(text: str) -> int:
    return max(1, -(-len(text) // 4)) if text else 0  # ~4 characters per token, rounded up


class MockProvider:
    """A deterministic stand-in for a model, for tests and demos.

    * ``#call:tool_name({"arg": 1})`` in the last user message makes it emit that tool call,
      which is how tests and demos exercise the tool policy without a real model.
    * After tool results come back (the last message has role ``tool``), it answers with
      them instead, so an agent loop ends just as it would with a real model.
    * Otherwise it echoes the last user message, showing exactly what reached the model.
    * Token counts in ``usage`` are estimated at ~4 characters per token."""

    name = "mock"

    def __init__(self, latency_ms: float = 0.0) -> None:
        self.latency_ms = latency_ms
        self.last_request: dict[str, Any] | None = None

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        self.last_request = body
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        messages = body.get("messages", [])
        model = body.get("model") or "mock-1"
        if messages and messages[-1].get("role") == "tool":
            results = []
            for m in reversed(messages):
                if m.get("role") != "tool":
                    break
                results.append(_text_of(m.get("content")))
            summary = "; ".join(reversed(results))
            return self._reply(body, model, {"role": "assistant", "content": f"Here is what the tools returned: {summary}"})
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), {})
        text = _text_of(last_user.get("content"))
        calls = _CALL_DIRECTIVE.findall(text)
        if calls:
            tool_calls = [
                {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args or "{}"}}
                for i, (name, args) in enumerate(calls)
            ]
            return self._reply(body, model, {"role": "assistant", "content": None, "tool_calls": tool_calls}, "tool_calls")
        return self._reply(body, model, {"role": "assistant", "content": f"Echo: {text}"})

    @staticmethod
    def _reply(body: dict[str, Any], model: str, message: dict[str, Any], finish: str = "stop") -> dict[str, Any]:
        """A completion with token counts estimated from text length, like a real provider's usage block."""
        prompt = sum(_estimate_tokens(_text_of(m.get("content"))) for m in body.get("messages", []))
        out = _estimate_tokens(message.get("content") or json.dumps(message.get("tool_calls") or ""))
        usage = {"prompt_tokens": prompt, "completion_tokens": out, "total_tokens": prompt + out}
        return _completion(model, message, finish, usage)

    async def aclose(self) -> None:
        return None


def build_provider(
    kind: str, base_url: str | None, api_key: str | None, timeout: float, mock_latency_ms: float = 0.0, default_model: str | None = None
) -> Provider:
    kind = kind.lower()
    if kind == "mock":
        return MockProvider(latency_ms=mock_latency_ms)
    if kind in ("openai", "ollama"):
        default = "http://localhost:11434/v1" if kind == "ollama" else "https://api.openai.com/v1"
        return OpenAIProvider(base_url or default, api_key, timeout)
    if kind == "gemini":
        return GeminiProvider(api_key, base_url, default_model or "gemini-2.5-flash", timeout)
    raise ValueError(f"unknown provider {kind!r} (expected openai, ollama, gemini or mock)")
