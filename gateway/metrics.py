"""Prometheus metrics. Labels are kept low-cardinality: never label by user id."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram

_LATENCY_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
_OVERHEAD_BUCKETS = (0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "gateway_requests_total", "Requests handled, by agent and final decision", ["agent", "decision"], registry=r
        )
        self.blocked = Counter("gateway_blocked_total", "Requests or tool calls blocked, by reason", ["agent", "reason"], registry=r)
        self.policy_hits = Counter("gateway_policy_hits_total", "Policy rules that fired", ["policy", "rule", "direction"], registry=r)
        self.pii = Counter("gateway_pii_redactions_total", "PII items found", ["type", "direction"], registry=r)
        self.injection_score = Histogram(
            "gateway_injection_score",
            "Max injection score per request",
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=r,
        )
        self.latency = Histogram(
            "gateway_request_duration_seconds", "End-to-end request latency", ["agent"], buckets=_LATENCY_BUCKETS, registry=r
        )
        self.policy_latency = Histogram(
            "gateway_policy_overhead_seconds", "Time spent in policy checks (request + response)", buckets=_OVERHEAD_BUCKETS, registry=r
        )
        self.upstream_latency = Histogram(
            "gateway_upstream_duration_seconds",
            "Time spent waiting on the LLM provider",
            ["provider"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.upstream_errors = Counter("gateway_upstream_errors_total", "Provider errors", ["provider"], registry=r)
        self.policy_loads = Counter("gateway_policy_loads", "Successful policy (re)loads", registry=r)
        self.tokens = Counter("gateway_tokens_total", "Tokens reported by the provider", ["agent", "kind"], registry=r)
        self.cost = Counter("gateway_cost_usd_total", "Estimated spend in USD (models with a known price)", ["agent"], registry=r)
        self.analytics_events = Counter(
            "gateway_analytics_events_total", "Analytics events by outcome: written, failed (retried), dropped", ["result"], registry=r
        )
