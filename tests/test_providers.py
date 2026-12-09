import json

import httpx
import pytest

from gateway.providers import GeminiProvider, OpenAIProvider, ProviderError, build_provider


def _client(handler, base):
    return httpx.AsyncClient(base_url=base, transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_openai_provider_forwards_body():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    p = OpenAIProvider("http://up/v1", "k", client=_client(handler, "http://up/v1"))
    out = await p.chat({"model": "gpt", "messages": [{"role": "user", "content": "hi"}]})
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["model"] == "gpt"
    assert out["choices"][0]["message"]["content"] == "ok"


@pytest.mark.asyncio
async def test_openai_provider_error():
    p = OpenAIProvider("http://up", None, client=_client(lambda r: httpx.Response(429, text="slow down"), "http://up"))
    with pytest.raises(ProviderError) as exc:
        await p.chat({"messages": []})
    assert exc.value.status == 429


def test_gemini_request_translation():
    body = {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "31C"},
        ],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object"}}}],
        "temperature": 0.2,
        "max_tokens": 100,
    }
    g = GeminiProvider.to_gemini(body)
    assert g["systemInstruction"]["parts"][0]["text"] == "Be brief."
    assert [c["role"] for c in g["contents"]] == ["user", "model", "user"]
    assert g["contents"][1]["parts"][0]["functionCall"] == {"name": "get_weather", "args": {"city": "Pune"}}
    assert g["contents"][2]["parts"][0]["functionResponse"]["name"] == "get_weather"
    assert g["tools"][0]["functionDeclarations"][0]["name"] == "get_weather"
    assert g["generationConfig"] == {"temperature": 0.2, "maxOutputTokens": 100}


def test_gemini_response_translation():
    data = {
        "candidates": [
            {"content": {"parts": [{"text": "Calling."}, {"functionCall": {"name": "f", "args": {"a": 1}}}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4, "totalTokenCount": 7},
    }
    out = GeminiProvider.from_gemini(data, "gemini-2.5-flash")
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Calling."
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["usage"]["total_tokens"] == 7


def test_gemini_blocked_prompt():
    out = GeminiProvider.from_gemini({"promptFeedback": {"blockReason": "SAFETY"}}, "g")
    assert out["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.asyncio
async def test_gemini_provider_calls_model_endpoint():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}]})

    base = "https://g/v1beta"
    p = GeminiProvider("k", base, client=_client(handler, base))
    out = await p.chat({"model": "gpt-4o", "messages": [{"role": "user", "content": "x"}]})
    assert seen["path"] == "/v1beta/models/gemini-2.5-flash:generateContent"  # non-gemini model -> default
    assert out["choices"][0]["message"]["content"] == "hi"


def test_build_provider():
    assert build_provider("mock", None, None, 1).name == "mock"
    assert build_provider("ollama", None, None, 1).client.base_url.host == "localhost"
    with pytest.raises(ValueError):
        build_provider("nope", None, None, 1)
