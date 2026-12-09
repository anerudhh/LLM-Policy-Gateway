import pytest
from pydantic import ValidationError

from gateway.policy import Policy
from gateway.tools import authorize


def test_unknown_agent_gets_defaults(policy):
    name, profile = policy.profile_for("never-heard-of-it")
    assert name == "default"
    assert profile.tools.allow == []


def test_agent_override_is_deep_merged(policy):
    _, support = policy.profile_for("support-bot")
    assert support.pii.mode == "pseudonymize"
    assert support.pii.action == "redact"  # inherited from defaults
    assert support.injection.threshold == 0.6


def test_rejects_unknown_keys_and_types():
    with pytest.raises(ValidationError):
        Policy.from_yaml("defaults:\n  pii:\n    actoin: block\n")
    with pytest.raises(ValidationError):
        Policy.from_yaml("defaults:\n  pii:\n    types: [email, ssn]\n")
    with pytest.raises(ValidationError):
        Policy.from_yaml("agents:\n  a:\n    injection:\n      threshold: 3\n")


@pytest.mark.parametrize(
    "agent,tool,args,allowed,reason",
    [
        ("support-bot", "search_kb", None, True, "allowed"),
        ("support-bot", "refund_order", None, False, "agent_deny"),
        ("support-bot", "shell_exec", None, False, "global_deny"),
        ("support-bot", "delete_ticket", None, False, "global_deny"),
        ("support-bot", "sql_query", None, False, "not_in_allowlist"),
        ("support-bot", "send_email", '{"to": "ops@example.com"}', True, "allowed"),
        ("support-bot", "send_email", '{"to": "x@evil.example"}', False, "arg_violation"),
        ("support-bot", "send_email", '{"to": ["ops@example.com", "x@evil.example"]}', False, "arg_violation"),
        ("support-bot", "send_email", "not json", False, "bad_arguments"),
        ("support-bot", "get_order_status", {"order_id": "ORD-123456"}, True, "allowed"),
        ("support-bot", "get_order_status", {"order_id": "ORD-1 OR 1=1"}, False, "arg_violation"),
        ("analyst-bot", "chart_bar", None, True, "allowed"),
        ("analyst-bot", "sql_query", {"query": "SELECT count(*) FROM orders"}, True, "allowed"),
        ("analyst-bot", "sql_query", {"query": "select 1; drop table x"}, False, "arg_violation"),
        ("analyst-bot", "sql_query", {"query": "WITH a AS (SELECT 1) SELECT * FROM a"}, True, "allowed"),
        ("unknown", "search_kb", None, False, "not_in_allowlist"),
    ],
)
def test_tool_authorization(policy, agent, tool, args, allowed, reason):
    _, profile = policy.profile_for(agent)
    decision = authorize(tool, profile, policy.global_rules.tools, args)
    assert (decision.allowed, decision.reason) == (allowed, reason)


def test_global_deny_beats_agent_allow():
    p = Policy.from_yaml("global:\n  tools:\n    deny: ['exec*']\nagents:\n  a:\n    tools:\n      allow: ['*']\n")
    _, profile = p.profile_for("a")
    assert not authorize("exec_python", profile, p.global_rules.tools).allowed
    assert authorize("anything_else", profile, p.global_rules.tools).allowed
