"""Policy model, YAML loading and per-agent profile resolution.

A policy file has three layers:

* ``defaults``  - the profile every agent starts from.
* ``agents``    - per-agent overrides, deep-merged on top of ``defaults``.
* ``global``    - rules no agent can override (e.g. a global tool denylist).

Unknown agents get the plain ``defaults`` profile, so a new agent is never
more privileged than the baseline.
"""

from __future__ import annotations

import copy
import fnmatch
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .pii import PII_TYPES_ALL as PII_TYPES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PIIPolicy(_Strict):
    # redact: mask before the model sees it; block: reject the request;
    # allow: let it through (still counted in metrics/logs).
    action: Literal["redact", "block", "allow"] = "redact"
    # mask: replace with [EMAIL]; pseudonymize: replace with <EMAIL_1> and put
    # the original back into the model's answer so the user sees a coherent reply.
    mode: Literal["mask", "pseudonymize"] = "mask"
    types: list[str] = Field(default_factory=lambda: list(PII_TYPES))
    scan_responses: bool = True

    @field_validator("types")
    @classmethod
    def _known_types(cls, v: list[str]) -> list[str]:
        unknown = set(v) - set(PII_TYPES)
        if unknown:
            raise ValueError(f"unknown PII types: {sorted(unknown)}")
        return v


class InjectionPolicy(_Strict):
    # block: reject; flag: forward but mark in logs/headers; allow: skip.
    action: Literal["block", "flag", "allow"] = "block"
    threshold: float = Field(0.6, ge=0.0, le=1.0)
    # Which message roles are untrusted and get scanned. Tool output is where
    # indirect injections (poisoned web pages, emails, docs) show up.
    scan_roles: list[str] = Field(default_factory=lambda: ["user", "tool", "function"])


class ToolRule(_Strict):
    # Each argument must fully match its regex, e.g. {"to": ".*@example\\.com"}.
    args: dict[str, str] = Field(default_factory=dict)

    @field_validator("args")
    @classmethod
    def _compiles(cls, v: dict[str, str]) -> dict[str, str]:
        for name, pattern in v.items():
            try:
                re.compile(pattern)
            except re.error as exc:  # pragma: no cover - message path
                raise ValueError(f"bad regex for arg {name!r}: {exc}") from exc
        return v


class ToolPolicy(_Strict):
    # Glob patterns. Deny always wins over allow. Empty allow = nothing allowed.
    allow: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)
    rules: dict[str, ToolRule] = Field(default_factory=dict)


class Profile(_Strict):
    pii: PIIPolicy = Field(default_factory=PIIPolicy)
    injection: InjectionPolicy = Field(default_factory=InjectionPolicy)
    tools: ToolPolicy = Field(default_factory=ToolPolicy)


class GlobalRules(_Strict):
    tools: ToolPolicy = Field(default_factory=ToolPolicy)


class PolicyFile(_Strict):
    version: int = 1
    defaults: dict[str, Any] = Field(default_factory=dict)
    agents: dict[str, dict[str, Any]] = Field(default_factory=dict)
    global_: GlobalRules = Field(default_factory=GlobalRules, alias="global")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def matches_any(name: str, patterns: list[str]) -> str | None:
    """Return the first glob pattern that matches ``name`` (case-insensitive)."""
    lowered = name.lower()
    for pattern in patterns:
        if fnmatch.fnmatchcase(lowered, pattern.lower()):
            return pattern
    return None


class Policy:
    """A loaded, validated policy with every agent profile pre-resolved."""

    DEFAULT_AGENT = "default"

    def __init__(self, raw: dict[str, Any], source: str = "<memory>") -> None:
        parsed = PolicyFile.model_validate(raw or {})
        self.source = source
        self.version = parsed.version
        self.global_rules = parsed.global_
        self.default_profile = Profile.model_validate(parsed.defaults)
        self.profiles: dict[str, Profile] = {
            name: Profile.model_validate(_deep_merge(parsed.defaults, override or {})) for name, override in parsed.agents.items()
        }

    @classmethod
    def from_file(cls, path: str | Path) -> Policy:
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls(raw, source=str(path))

    @classmethod
    def from_yaml(cls, text: str) -> Policy:
        return cls(yaml.safe_load(text))

    def profile_for(self, agent: str | None) -> tuple[str, Profile]:
        if agent and agent in self.profiles:
            return agent, self.profiles[agent]
        return self.DEFAULT_AGENT, self.default_profile

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "version": self.version,
            "agents": sorted(self.profiles),
            "global_tool_deny": self.global_rules.tools.deny,
        }
