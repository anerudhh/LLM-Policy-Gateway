"""Generates deploy/grafana/dashboards/security-analytics.json (ClickHouse panels).

The Prometheus dashboard (build_dashboard.py) shows live rates. This one queries the
ClickHouse events table, so it can answer questions about any past time range: who
gets blocked, which rules fire, and what each agent spends.

$__timeFilter(ts) and $__timeInterval(ts) are Grafana ClickHouse-plugin macros: they
become the dashboard's time range and a bucket size that fits it.
"""

import json
from pathlib import Path

DS = {"type": "grafana-clickhouse-datasource", "uid": "clickhouse"}
T = "gateway.events"
# The same colours as the Prometheus dashboard, so a decision looks the same everywhere.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
ROW_LIMIT_NOTE = "Shows at most the top rows; see deploy/clickhouse/queries.sql for more questions."

_id = 0


def pid():
    global _id
    _id += 1
    return _id


def q(sql, fmt):
    # format 0 = time series, 1 = table (the plugin's query formats)
    kind = "timeseries" if fmt == 0 else "table"
    return {"datasource": DS, "editorType": "sql", "format": fmt, "queryType": kind, "rawSql": " ".join(sql.split()), "refId": "A"}


def stat(title, sql, unit, x, y, w=4, decimals=None, desc=""):
    return {
        "id": pid(),
        "type": "stat",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": 4},
        "targets": [q(sql, 1)],
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "decimals": decimals,
                "color": {"mode": "thresholds"},
                "thresholds": {"mode": "absolute", "steps": [{"color": "text", "value": None}]},
            },
            "overrides": [],
        },
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "none", "textMode": "value"},
    }


def timeseries(title, sql, unit, x, y, w=12, h=8, desc=""):
    return {
        "id": pid(),
        "type": "timeseries",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [q(sql, 0)],
        # Turns (time, category, value) rows into one series per category, whichever shape the plugin returns.
        "transformations": [{"id": "prepareTimeSeries", "options": {"format": "multi"}}],
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "color": {"mode": "palette-classic"},
                "custom": {
                    "drawStyle": "bars",
                    "lineWidth": 1,
                    "fillOpacity": 80,
                    "stacking": {"mode": "normal"},
                    "showPoints": "never",
                    "axisSoftMin": 0,
                },
            },
            "overrides": [],
        },
        "options": {
            "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
    }


def table(title, sql, x, y, w=12, h=8, desc="", units=None):
    overrides = [
        {"matcher": {"id": "byName", "options": col}, "properties": [{"id": "unit", "value": unit}]} for col, unit in (units or {}).items()
    ]
    return {
        "id": pid(),
        "type": "table",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [q(sql, 1)],
        "fieldConfig": {"defaults": {"custom": {"align": "auto"}}, "overrides": overrides},
        "options": {"showHeader": True, "cellHeight": "sm"},
    }


def bars(title, sql, unit, x, y, w=12, h=8, desc=""):
    return {
        "id": pid(),
        "type": "barchart",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [q(sql, 1)],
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


F = "$__timeFilter(ts)"
panels = [
    stat("Events stored", f"SELECT count() FROM {T} WHERE {F}", "short", 0, 0, decimals=0),
    stat(
        "Blocked",
        f"SELECT countIf(decision = 'block') / count() FROM {T} WHERE {F} AND event = 'llm_request'",
        "percentunit",
        4,
        0,
        decimals=1,
    ),
    stat("Unique users", f"SELECT uniqExact(user) FROM {T} WHERE {F} AND event = 'llm_request'", "short", 8, 0, decimals=0),
    stat(
        "Tokens",
        f"SELECT sum(prompt_tokens + completion_tokens) FROM {T} WHERE {F}",
        "short",
        12,
        0,
        desc="Prompt + completion tokens reported by the provider (estimated for the mock model).",
    ),
    stat(
        "Spend",
        f"SELECT sum(cost_usd) FROM {T} WHERE {F}",
        "currencyUSD",
        16,
        0,
        decimals=4,
        desc="Estimated from policies/pricing.yaml. Models without a price are not counted.",
    ),
    stat(
        "Unpriced requests",
        f"SELECT countIf(status = 200 AND cost_usd IS NULL) FROM {T} WHERE {F}",
        "short",
        20,
        0,
        decimals=0,
        desc="Answered requests whose model has no entry in pricing.yaml, so their cost is unknown.",
    ),
    timeseries(
        "Blocked requests by reason",
        f"""SELECT $__timeInterval(ts) AS time, arrayJoin(reasons) AS reason, count() AS blocked
            FROM {T} WHERE {F} AND decision = 'block' GROUP BY time, reason ORDER BY time""",
        "short",
        0,
        4,
    ),
    timeseries(
        "Spend by agent",
        f"""SELECT $__timeInterval(ts) AS time, agent, sum(cost_usd) AS spend
            FROM {T} WHERE {F} AND status = 200 GROUP BY time, agent ORDER BY time""",
        "currencyUSD",
        12,
        4,
    ),
    table(
        "Users blocked most",
        f"""SELECT user, countIf(decision = 'block') AS blocked, count() AS requests,
                   round(100 * blocked / requests, 1) AS block_rate_pct, round(max(injection_score), 2) AS max_injection_score
            FROM {T} WHERE {F} AND event = 'llm_request'
            GROUP BY user HAVING blocked > 0 ORDER BY blocked DESC LIMIT 10""",
        0,
        12,
        desc="Possible attackers, or rules that are too strict for a legitimate user. " + ROW_LIMIT_NOTE,
    ),
    table(
        "Tokens and spend by agent",
        f"""SELECT agent, count() AS requests, sum(prompt_tokens) AS prompt_tokens, sum(completion_tokens) AS completion_tokens,
                   sum(cost_usd) AS spend_usd, countIf(status = 200 AND cost_usd IS NULL) AS unpriced
            FROM {T} WHERE {F} AND event = 'llm_request' GROUP BY agent ORDER BY spend_usd DESC""",
        12,
        12,
        units={"spend_usd": "currencyUSD"},
    ),
    bars(
        "Injection signals fired",
        f"""SELECT arrayJoin(injection_signals) AS signal, count() AS hits
            FROM {T} WHERE {F} GROUP BY signal ORDER BY hits DESC LIMIT 12""",
        "short",
        0,
        20,
        desc="Which detector rules fire most. A request can fire several.",
    ),
    bars(
        "Personal data found (requests)",
        f"""SELECT type, sum(n) AS found FROM {T} ARRAY JOIN mapKeys(pii_in) AS type, mapValues(pii_in) AS n
            WHERE {F} GROUP BY type ORDER BY found DESC""",
        "short",
        12,
        20,
    ),
    table(
        "Tool calls stopped by the policy",
        f"""SELECT agent, arrayJoin(tools_blocked) AS tool, count() AS blocked
            FROM {T} WHERE {F} GROUP BY agent, tool ORDER BY blocked DESC LIMIT 20""",
        0,
        28,
        w=8,
    ),
    table(
        "Latest blocked requests",
        f"""SELECT ts, user, agent, arrayStringConcat(reasons, ', ') AS reasons, round(injection_score, 2) AS score,
                   arrayStringConcat(injection_signals, ', ') AS signals, arrayStringConcat(tools_blocked, ', ') AS tools
            FROM {T} WHERE {F} AND decision = 'block' ORDER BY ts DESC LIMIT 50""",
        8,
        28,
        w=16,
        desc="Each row is one blocked request; the request_id links it to the JSON audit log.",
    ),
]

dashboard = {
    "uid": "llm-gateway-analytics",
    "title": "LLM Gateway: Security analytics",
    "tags": ["llm", "security", "clickhouse"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "30s",
    "time": {"from": "now-24h", "to": "now"},
    "editable": True,
    "graphTooltip": 1,
    "panels": panels,
}

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "deploy" / "grafana" / "dashboards" / "security-analytics.json"
    out.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(panels)} panels)")
