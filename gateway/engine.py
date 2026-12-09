"""Applies a policy to an OpenAI-style chat request on the way in and the response on the way out."""

from __future__ import annotations

import copy
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import injection, tools
from .pii import Redactor
from .policy import Policy, Profile

# Most severe first.
_DECISION_RANK = ["block", "flag", "tool_filtered", "redact", "allow"]


class PolicyViolation(Exception):
    def __init__(self, code: str, message: str, ctx: RequestContext, status: int = 403) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.ctx = ctx
        self.status = status

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "type": "policy_violation",
                "code": self.code,
                "message": self.message,
                "request_id": self.ctx.request_id,
            }
        }


@dataclass
class RequestContext:
    request_id: str
    user: str
    agent: str  # resolved profile name ("default" for unknown agents)
    agent_claimed: str | None
    profile: Profile
    redactor: Redactor
    decision: str = "allow"
    reasons: list[str] = field(default_factory=list)
    injection: injection.InjectionResult = field(default_factory=injection.InjectionResult)
    pii_in: Counter = field(default_factory=Counter)
    pii_out: Counter = field(default_factory=Counter)
    tools_removed: list[tools.ToolDecision] = field(default_factory=list)
    tool_calls_blocked: list[tools.ToolDecision] = field(default_factory=list)
    policy_seconds: float = 0.0

    def escalate(self, decision: str, reason: str) -> None:
        if _DECISION_RANK.index(decision) < _DECISION_RANK.index(self.decision):
            self.decision = decision
        if reason not in self.reasons:
            self.reasons.append(reason)

    def audit_fields(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "user": self.user,
            "agent": self.agent_claimed or self.agent,
            "policy_profile": self.agent,
            "decision": self.decision,
            "reasons": self.reasons,
            "injection_score": self.injection.score,
            "injection_signals": sorted(self.injection.signals),
            "pii_in": dict(self.pii_in),
            "pii_out": dict(self.pii_out),
            "tools_removed": [d.as_dict() for d in self.tools_removed],
            "tool_calls_blocked": [d.as_dict() for d in self.tool_calls_blocked],
            "policy_overhead_ms": round(self.policy_seconds * 1000, 3),
        }


def _map_text(content: Any, fn: Callable[[str], str]) -> Any:
    """Apply ``fn`` to the text in a message's content (string or list of parts)."""
    if isinstance(content, str):
        return fn(content)
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part = {**part, "text": fn(part["text"])}
            out.append(part)
        return out
    return content


def _texts(content: Any) -> list[str]:
    seen: list[str] = []
    _map_text(content, lambda t: seen.append(t) or t)
    return seen


def _tool_name(tool: dict[str, Any]) -> str:
    if isinstance(tool.get("function"), dict):
        return str(tool["function"].get("name", ""))
    return str(tool.get("name", ""))


class Engine:
    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    # ------------------------------------------------------------------ in
    def new_context(self, user: str | None, agent: str | None, request_id: str | None = None) -> RequestContext:
        name, profile = self.policy.profile_for(agent)
        return RequestContext(
            request_id=request_id or uuid.uuid4().hex,
            user=user or "anonymous",
            agent=name,
            agent_claimed=agent,
            profile=profile,
            redactor=Redactor(types=profile.pii.types, mode=profile.pii.mode),
        )

    def inspect_request(self, body: dict[str, Any], ctx: RequestContext) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return self._inspect_request(body, ctx)
        finally:
            ctx.policy_seconds += time.perf_counter() - started

    def _inspect_request(self, body: dict[str, Any], ctx: RequestContext) -> dict[str, Any]:
        body = copy.deepcopy(body)
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise PolicyViolation("invalid_request", "'messages' must be a non-empty list", ctx, status=400)
        profile = ctx.profile

        # 1. Prompt injection, scanned on the original (un-redacted) untrusted text.
        if profile.injection.action != "allow":
            scan_roles = set(profile.injection.scan_roles)
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") in scan_roles:
                    for text in _texts(msg.get("content")):
                        ctx.injection.merge(injection.scan(text))
            if ctx.injection.score >= profile.injection.threshold:
                if profile.injection.action == "block":
                    ctx.escalate("block", "prompt_injection")
                    raise PolicyViolation(
                        "prompt_injection",
                        f"Request blocked: likely prompt injection (score {ctx.injection.score:.2f}, "
                        f"signals: {', '.join(sorted(ctx.injection.signals))}).",
                        ctx,
                    )
                ctx.escalate("flag", "prompt_injection")

        # 2. PII: redact everything that leaves for the model, including tool-call arguments.
        pii = profile.pii
        redactor = ctx.redactor
        # With action=allow we only count PII, so scan a copy and forward the original.
        target = messages if pii.action != "allow" else copy.deepcopy(messages)
        for msg in target:
            if not isinstance(msg, dict):
                continue
            msg["content"] = _map_text(msg.get("content"), redactor.redact)
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") if isinstance(call, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = redactor.redact(fn["arguments"])
        ctx.pii_in.update(redactor.counts)
        if redactor.counts:
            found = ", ".join(f"{k}={v}" for k, v in sorted(redactor.counts.items()))
            if pii.action == "block":
                ctx.escalate("block", "pii_detected")
                raise PolicyViolation("pii_detected", f"Request blocked: personal data found ({found}).", ctx)
            if pii.action == "redact":
                ctx.escalate("redact", "pii_redacted")

        # 3. Tools the agent offers to the model: drop the ones it may not use.
        for key in ("tools", "functions"):
            offered = body.get(key)
            if not isinstance(offered, list):
                continue
            kept = []
            for tool in offered:
                decision = tools.authorize(_tool_name(tool), profile, self.policy.global_rules.tools)
                if decision.allowed:
                    kept.append(tool)
                else:
                    ctx.tools_removed.append(decision)
            if kept:
                body[key] = kept
            else:
                body.pop(key)
        if ctx.tools_removed:
            ctx.escalate("tool_filtered", "tools_removed")
            removed = {d.tool for d in ctx.tools_removed}
            forced = body.get("tool_choice")
            forced_name = _tool_name(forced) if isinstance(forced, dict) else None
            if forced_name and forced_name in removed:
                ctx.escalate("block", "tool_denied")
                raise PolicyViolation("tool_denied", f"Agent may not call tool '{forced_name}'.", ctx)
            if "tools" not in body:
                body.pop("tool_choice", None)
        return body

    # ----------------------------------------------------------------- out
    def inspect_response(self, response: dict[str, Any], ctx: RequestContext) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return self._inspect_response(response, ctx)
        finally:
            ctx.policy_seconds += time.perf_counter() - started

    def _inspect_response(self, response: dict[str, Any], ctx: RequestContext) -> dict[str, Any]:
        response = copy.deepcopy(response)
        pii = ctx.profile.pii
        out_redactor = Redactor(types=pii.types, mode="mask")
        restore = ctx.redactor.restore if pii.mode == "pseudonymize" else (lambda t: t)

        for choice in response.get("choices") or []:
            message = choice.get("message")
            if not isinstance(message, dict):
                continue

            # Tool calls the model wants to make.
            calls = message.get("tool_calls") or []
            kept = []
            for call in calls:
                fn = call.get("function") or {}
                # Put pseudonymized values back first: the tool needs the real
                # address, and argument rules must judge the real value too.
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = restore(fn["arguments"])
                decision = tools.authorize(
                    str(fn.get("name", "")), ctx.profile, self.policy.global_rules.tools, fn.get("arguments") or "{}"
                )
                if decision.allowed:
                    kept.append(call)
                else:
                    ctx.tool_calls_blocked.append(decision)
            if calls and len(kept) != len(calls):
                ctx.escalate("tool_filtered", "tool_call_blocked")
                blocked = ", ".join(sorted({d.tool for d in ctx.tool_calls_blocked}))
                if kept:
                    message["tool_calls"] = kept
                else:
                    message.pop("tool_calls", None)
                    note = f"[policy] Tool call blocked: {blocked}."
                    message["content"] = f"{message['content']}\n\n{note}" if message.get("content") else note
                    choice["finish_reason"] = "stop"

            # Text the user will see: new PII from the model is masked,
            # pseudonymized user data is put back.
            if pii.scan_responses and pii.action != "allow":
                message["content"] = _map_text(message.get("content"), out_redactor.redact)
            message["content"] = _map_text(message.get("content"), restore)

        if out_redactor.counts:
            ctx.pii_out.update(out_redactor.counts)
            ctx.escalate("redact", "pii_redacted_in_response")
        return response

    # ---------------------------------------------------------- standalone
    def authorize_tool(self, agent: str | None, tool: str, arguments: Any = None) -> tuple[str, tools.ToolDecision]:
        name, profile = self.policy.profile_for(agent)
        return name, tools.authorize(tool, profile, self.policy.global_rules.tools, arguments)
