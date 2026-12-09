"""Tool-call authorization: global denylist, per-agent allow/deny globs, argument rules."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .policy import Profile, ToolPolicy, matches_any


@dataclass(frozen=True)
class ToolDecision:
    tool: str
    allowed: bool
    reason: str  # allowed | global_deny | agent_deny | not_in_allowlist | arg_violation | bad_arguments

    def as_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "allowed": self.allowed, "reason": self.reason}


def authorize(
    tool: str,
    profile: Profile,
    global_tools: ToolPolicy,
    arguments: dict[str, Any] | str | None = None,
) -> ToolDecision:
    """Decide whether ``tool`` may be called. Pass ``arguments`` to also check arg rules."""
    if matches_any(tool, global_tools.deny):
        return ToolDecision(tool, False, "global_deny")
    policy = profile.tools
    if matches_any(tool, policy.deny):
        return ToolDecision(tool, False, "agent_deny")
    if not matches_any(tool, policy.allow):
        return ToolDecision(tool, False, "not_in_allowlist")

    if arguments is None:
        return ToolDecision(tool, True, "allowed")
    rule = next((r for pattern, r in policy.rules.items() if matches_any(tool, [pattern])), None)
    if rule is None or not rule.args:
        return ToolDecision(tool, True, "allowed")

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return ToolDecision(tool, False, "bad_arguments")
    if not isinstance(arguments, dict):
        return ToolDecision(tool, False, "bad_arguments")

    for arg, pattern in rule.args.items():
        value = arguments.get(arg)
        if value is None:
            continue  # absence is the tool's problem; we only constrain values given
        values = value if isinstance(value, list) else [value]
        for v in values:
            if not re.fullmatch(pattern, str(v)):
                return ToolDecision(tool, False, "arg_violation")
    return ToolDecision(tool, True, "allowed")
