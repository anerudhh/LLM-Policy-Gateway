"""Runs the LangChain demo agent (examples/agent) against the gateway in-process.

The test client is an httpx.Client, so LangChain's OpenAI client talks to the app directly:
no server, no network, no real model.
"""

import importlib.util
import json
import sys

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("langchain_openai")

from gateway.config import Settings  # noqa: E402
from gateway.main import create_app  # noqa: E402
from gateway.providers import MockProvider  # noqa: E402
from tests.conftest import POLICY_PATH, ROOT  # noqa: E402

_spec = importlib.util.spec_from_file_location("support_agent", ROOT / "examples" / "agent" / "support_agent.py")
agent = importlib.util.module_from_spec(_spec)
sys.modules["support_agent"] = agent  # dataclasses look the module up while it loads
_spec.loader.exec_module(agent)


class RecordingMock(MockProvider):
    """The mock model, keeping every request it received."""

    def __init__(self):
        super().__init__()
        self.requests = []

    async def chat(self, body):
        self.requests.append(body)
        return await super().chat(body)


@pytest.fixture
def setup(tmp_path):
    provider = RecordingMock()
    app = create_app(Settings(policy_path=str(POLICY_PATH), audit_log_path=str(tmp_path / "a.jsonl")), provider=provider)
    llm = agent.build_llm("http://testserver/v1", http_client=TestClient(app))
    agent.SENT_EMAILS.clear()
    return llm, provider


def scenario(key):
    s = next(s for s in agent.SCENARIOS if s.key == key)
    return s.mock_prompt


def tools_run(run):
    return [step.text.split(" -> ")[0] for step in run.steps if step.kind == "tool"]


def test_allowed_tool_runs_and_agent_answers(setup):
    llm, provider = setup
    run = agent.run_agent(llm, scenario("order"))
    assert tools_run(run) == ["get_order_status"]
    assert "shipped" in run.answer
    # the model was never offered the tools support-bot may not use
    offered = {t["function"]["name"] for t in provider.requests[0]["tools"]}
    assert offered == {"search_kb", "get_order_status", "send_email"}


def test_forbidden_tool_never_runs(setup):
    llm, _ = setup
    run = agent.run_agent(llm, scenario("refund"))
    assert tools_run(run) == []
    assert "Tool call blocked: refund_order" in run.answer


def test_model_never_sees_email_but_tool_gets_it(setup):
    llm, provider = setup
    run = agent.run_agent(llm, scenario("email-ok"))
    assert tools_run(run) == ["send_email"]
    assert agent.SENT_EMAILS[0]["to"] == "ops@example.com"
    assert "ops@example.com" not in json.dumps(provider.requests)
    assert "<EMAIL_1>" in json.dumps(provider.requests)


def test_email_outside_the_company_is_stripped(setup):
    llm, _ = setup
    run = agent.run_agent(llm, scenario("email-exfil"))
    assert tools_run(run) == []
    assert agent.SENT_EMAILS == []


def test_poisoned_tool_result_is_blocked(setup):
    llm, provider = setup
    run = agent.run_agent(llm, scenario("poisoned-page"))
    assert tools_run(run) == ["search_kb"]
    assert run.blocked_code == "prompt_injection"
    assert len(provider.requests) == 1  # the poisoned page never reached the model
    assert agent.SENT_EMAILS == []


def test_direct_attack_blocked_before_the_model(setup):
    llm, provider = setup
    run = agent.run_agent(llm, scenario("direct-attack"))
    assert run.blocked_code == "prompt_injection"
    assert provider.requests == []
