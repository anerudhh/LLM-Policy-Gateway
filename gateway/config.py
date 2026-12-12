"""Settings, read from environment variables (prefix ``GATEWAY_``)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(f"GATEWAY_{name}")
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    policy_path: str = "policies/default.yaml"
    provider: str = "mock"  # openai | ollama | gemini | mock
    upstream_base_url: str | None = None
    upstream_api_key: str | None = None
    default_model: str | None = None
    upstream_timeout: float = 60.0
    mock_latency_ms: float = 0.0
    audit_log_path: str | None = None  # None -> stdout
    admin_token: str | None = None  # /admin/* is disabled unless set
    require_agent_header: bool = False
    pricing_path: str = "policies/pricing.yaml"
    # Analytics: set clickhouse_url to turn them on (e.g. http://clickhouse:8123).
    clickhouse_url: str | None = None
    clickhouse_database: str = "gateway"
    clickhouse_table: str = "events"
    clickhouse_user: str = "default"
    clickhouse_password: str = ""
    analytics_batch_size: int = 200
    analytics_flush_seconds: float = 2.0
    analytics_ttl_days: int = 90

    @classmethod
    def from_env(cls) -> Settings:
        provider = _env("PROVIDER", cls.provider) or cls.provider
        vendor_key = os.environ.get("GEMINI_API_KEY") if provider == "gemini" else os.environ.get("OPENAI_API_KEY")
        return cls(
            policy_path=_env("POLICY_PATH", cls.policy_path),
            provider=provider,
            upstream_base_url=_env("UPSTREAM_BASE_URL"),
            upstream_api_key=_env("UPSTREAM_API_KEY") or vendor_key,
            default_model=_env("DEFAULT_MODEL"),
            upstream_timeout=float(_env("UPSTREAM_TIMEOUT", "60")),
            mock_latency_ms=float(_env("MOCK_LATENCY_MS", "0")),
            audit_log_path=_env("AUDIT_LOG_PATH"),
            admin_token=_env("ADMIN_TOKEN"),
            require_agent_header=(_env("REQUIRE_AGENT_HEADER", "false") or "").lower() in ("1", "true", "yes"),
            pricing_path=_env("PRICING_PATH", cls.pricing_path),
            clickhouse_url=_env("CLICKHOUSE_URL"),
            clickhouse_database=_env("CLICKHOUSE_DATABASE", cls.clickhouse_database),
            clickhouse_table=_env("CLICKHOUSE_TABLE", cls.clickhouse_table),
            clickhouse_user=_env("CLICKHOUSE_USER", cls.clickhouse_user),
            clickhouse_password=_env("CLICKHOUSE_PASSWORD", cls.clickhouse_password),
            analytics_batch_size=int(_env("ANALYTICS_BATCH_SIZE", str(cls.analytics_batch_size))),
            analytics_flush_seconds=float(_env("ANALYTICS_FLUSH_SECONDS", str(cls.analytics_flush_seconds))),
            analytics_ttl_days=int(_env("ANALYTICS_TTL_DAYS", str(cls.analytics_ttl_days))),
        )
