from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gateway.config import Settings
from gateway.main import create_app
from gateway.policy import Policy
from gateway.providers import MockProvider

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "policies" / "default.yaml"


@pytest.fixture
def policy() -> Policy:
    return Policy.from_file(POLICY_PATH)


@pytest.fixture
def mock_provider() -> MockProvider:
    return MockProvider()


@pytest.fixture
def make_client(tmp_path):
    def _make(provider=None, policy: Policy | None = None, **settings_kwargs) -> TestClient:
        settings = Settings(policy_path=str(POLICY_PATH), audit_log_path=str(tmp_path / "audit.jsonl"), **settings_kwargs)
        return TestClient(create_app(settings, provider=provider or MockProvider(), policy=policy))

    return _make


@pytest.fixture
def client(make_client, mock_provider) -> TestClient:
    return make_client(provider=mock_provider)


def chat(client: TestClient, content, agent: str | None = "support-bot", role: str = "user", user: str = "u-1", **extra):
    headers = {"X-User-Id": user}
    if agent:
        headers["X-Agent-Id"] = agent
    messages = extra.pop("messages", None) or [{"role": role, "content": content}]
    if role == "tool" and "messages" not in extra:
        messages = [
            {"role": "user", "content": "Summarise the result."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_kb", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": content},
        ]
    return client.post("/v1/chat/completions", headers=headers, json={"model": "test-model", "messages": messages, **extra})
