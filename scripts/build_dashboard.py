"""Generates deploy/grafana/dashboards/gateway.json. Run after editing panels here."""

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
# Fixed colour per decision (colour follows the entity, never its rank).
DECISION_COLORS = {"allow": "#338ced", "redact": "#00a888", "tool_filtered": "#9887ef", "flag": "#fbb315", "block": "#dc3c3d"}
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

_id = 0


def pid():
    global _id
    _id += 1
    return _id


def target(expr, legend="", ref="A"):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "range": True}


def stat(title, expr, unit, x, y, w=4, thresholds=None, decimals=None, desc=""):
    steps = thresholds or [{"color": "text", "value": None}]
    return {
        "id": pid(),
        "type": "stat",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": 4},
        "targets": [target(expr)],
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "decimals": decimals,
                "color": {"mode": "thresholds"},
                "thresholds": {"mode": "absolute", "steps": steps},
            },
            "overrides": [],
        },
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"]},
            "colorMode": "value",
            "graphMode": "area",
            "textMode": "value",
            "justifyMode": "center",
        },
    }


def series(title, targets, unit, x, y, w=12, h=8, stack=False, colors=None, desc="", draw="line"):
    overrides = [
        {"matcher": {"id": "byName", "options": name}, "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]}
        for name, color in (colors or {}).items()
    ]
    return {
        "id": pid(),
        "type": "timeseries",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "color": {"mode": "palette-classic"},
                "custom": {
                    "drawStyle": draw,
                    "lineWidth": 2,
                    "fillOpacity": 25 if stack else 0,
                    "stacking": {"mode": "normal" if stack else "none"},
                    "showPoints": "never",
                    "axisSoftMin": 0,
                    "gradientMode": "none",
                },
            },
            "overrides": overrides,
        },
        "options": {
            "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
    }


def bars(title, expr, legend, unit, x, y, w=12, h=8, desc=""):
    return {
        "id": pid(),
        "type": "barchart",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{**target(expr, legend), "instant": True, "range": False, "format": "table"}],
        "fieldConfig": {
            "defaults": {"unit": unit, "color": {"mode": "fixed", "fixedColor": SERIES[0]}, "custom": {"lineWidth": 0, "fillOpacity": 90}},
            "overrides": [],
        },
        "options": {
            "orientation": "horizontal",
            "showValue": "auto",
            "barWidth": 0.6,
            "legend": {"showLegend": False},
            "tooltip": {"mode": "single"},
            "xTickLabelMaxLength": 40,
        },
    }


RANGE = "$__rate_interval"
panels = [
    stat("Requests / s", f"sum(rate(gateway_requests_total[{RANGE}]))", "reqps", 0, 0, decimals=1),
    stat(
        "Blocked",
        f'sum(rate(gateway_requests_total{{decision="block"}}[{RANGE}])) / clamp_min(sum(rate(gateway_requests_total[{RANGE}])), 1e-9)',
        "percentunit",
        4,
        0,
        decimals=1,
        desc="Share of requests rejected (injection, PII block, denied tool, upstream error).",
    ),
    stat(
        "Policy time p50",
        f"histogram_quantile(0.5, sum by (le) (rate(gateway_policy_overhead_seconds_bucket[{RANGE}])))",
        "s",
        8,
        0,
        decimals=2,
        desc="Time spent in policy checks only, excluding the model.",
    ),
    stat(
        "Policy time p95",
        f"histogram_quantile(0.95, sum by (le) (rate(gateway_policy_overhead_seconds_bucket[{RANGE}])))",
        "s",
        12,
        0,
        decimals=2,
    ),
    stat("PII items redacted (1h)", "sum(increase(gateway_pii_redactions_total[1h]))", "short", 16, 0, decimals=0),
    stat("Tool calls blocked (1h)", 'sum(increase(gateway_blocked_total{reason="tool_call"}[1h]))', "short", 20, 0, decimals=0),
    series(
        "Requests by decision",
        [target(f"sum by (decision) (rate(gateway_requests_total[{RANGE}]))", "{{decision}}")],
        "reqps",
        0,
        4,
        stack=True,
        colors=DECISION_COLORS,
        desc="allow: untouched; redact: PII masked; tool_filtered: tools stripped; flag: suspicious but forwarded; block: rejected.",
    ),
    series(
        "Blocked by reason", [target(f"sum by (reason) (rate(gateway_blocked_total[{RANGE}]))", "{{reason}}")], "reqps", 12, 4, stack=True
    ),
    bars(
        "Top policy rules fired (time range)",
        'topk(12, sum by (rule_name) (label_join(increase(gateway_policy_hits_total[$__range]), "rule_name", " / ", "policy", "rule")))',
        "{{rule_name}}",
        "short",
        0,
        12,
        desc="Which rules do the work: injection signals, PII types, tool denials.",
    ),
    series(
        "PII redactions by type",
        [target(f"sum by (type) (rate(gateway_pii_redactions_total[{RANGE}]))", "{{type}}")],
        "ops",
        12,
        12,
        stack=True,
    ),
    series(
        "End-to-end latency",
        [
            target(f"histogram_quantile(0.5, sum by (le) (rate(gateway_request_duration_seconds_bucket[{RANGE}])))", "p50", "A"),
            target(f"histogram_quantile(0.95, sum by (le) (rate(gateway_request_duration_seconds_bucket[{RANGE}])))", "p95", "B"),
            target(f"histogram_quantile(0.99, sum by (le) (rate(gateway_request_duration_seconds_bucket[{RANGE}])))", "p99", "C"),
        ],
        "s",
        0,
        20,
        w=8,
        colors={"p50": SERIES[0], "p95": SERIES[1], "p99": SERIES[2]},
    ),
    series(
        "Upstream (model) latency",
        [
            target(f"histogram_quantile(0.5, sum by (le) (rate(gateway_upstream_duration_seconds_bucket[{RANGE}])))", "p50", "A"),
            target(f"histogram_quantile(0.95, sum by (le) (rate(gateway_upstream_duration_seconds_bucket[{RANGE}])))", "p95", "B"),
        ],
        "s",
        8,
        20,
        w=8,
        colors={"p50": SERIES[0], "p95": SERIES[1]},
    ),
    series(
        "Policy overhead",
        [
            target(f"histogram_quantile(0.5, sum by (le) (rate(gateway_policy_overhead_seconds_bucket[{RANGE}])))", "p50", "A"),
            target(f"histogram_quantile(0.95, sum by (le) (rate(gateway_policy_overhead_seconds_bucket[{RANGE}])))", "p95", "B"),
        ],
        "s",
        16,
        20,
        w=8,
        colors={"p50": SERIES[0], "p95": SERIES[1]},
        desc="Separate panel from model latency on purpose: the scales differ by ~100x.",
    ),
    series("Requests by agent", [target(f"sum by (agent) (rate(gateway_requests_total[{RANGE}]))", "{{agent}}")], "reqps", 0, 28),
    series(
        "Injection signals fired (top 6)",
        [target(f'topk(6, sum by (rule) (rate(gateway_policy_hits_total{{policy="injection"}}[{RANGE}])))', "{{rule}}")],
        "ops",
        12,
        28,
        desc="Which detector signals are firing. A request can fire several.",
    ),
]

dashboard = {
    "uid": "llm-policy-gateway",
    "title": "LLM Policy Gateway",
    "tags": ["llm", "security"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "10s",
    "time": {"from": "now-30m", "to": "now"},
    "editable": True,
    "graphTooltip": 1,
    "panels": panels,
}

out = Path(__file__).resolve().parent.parent / "deploy" / "grafana" / "dashboards" / "gateway.json"
out.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {out} ({len(panels)} panels)")
