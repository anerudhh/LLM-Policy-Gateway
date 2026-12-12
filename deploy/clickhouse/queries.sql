-- Questions you can answer from the gateway's ClickHouse events table.
-- Run them in a terminal with:
--   docker compose exec clickhouse clickhouse-client --user gateway --password <password> --database gateway
-- The Grafana "Security analytics" dashboard uses the same queries with a time-range filter.

-- 1. What happened in the last 24 hours, by decision
SELECT decision, count() AS requests
FROM events
WHERE event = 'llm_request' AND ts > now() - INTERVAL 1 DAY
GROUP BY decision
ORDER BY requests DESC;

-- 2. Why requests were blocked, hour by hour
SELECT toStartOfHour(ts) AS hour, arrayJoin(reasons) AS reason, count() AS blocked
FROM events
WHERE decision = 'block' AND ts > now() - INTERVAL 1 DAY
GROUP BY hour, reason
ORDER BY hour, blocked DESC;

-- 3. Users who trip the rules most (possible attackers, or rules that are too strict)
SELECT user,
       countIf(decision = 'block') AS blocked,
       count() AS total,
       round(100 * blocked / total, 1) AS block_rate_pct,
       max(injection_score) AS max_injection_score
FROM events
WHERE event = 'llm_request' AND ts > now() - INTERVAL 7 DAY
GROUP BY user
HAVING blocked > 0
ORDER BY blocked DESC
LIMIT 10;

-- 4. Spend and token usage per agent (cost is NULL for models with no price in pricing.yaml)
SELECT agent,
       sum(prompt_tokens) AS prompt_tokens,
       sum(completion_tokens) AS completion_tokens,
       round(sum(cost_usd), 4) AS spend_usd,
       countIf(status = 200 AND cost_usd IS NULL) AS unpriced_requests
FROM events
WHERE event = 'llm_request' AND ts > now() - INTERVAL 30 DAY
GROUP BY agent
ORDER BY spend_usd DESC;

-- 5. Daily spend per model
SELECT toDate(ts) AS day, model, round(sum(cost_usd), 4) AS spend_usd, sum(prompt_tokens + completion_tokens) AS tokens
FROM events
WHERE status = 200 AND ts > now() - INTERVAL 30 DAY
GROUP BY day, model
ORDER BY day, spend_usd DESC;

-- 6. Which injection signals fire most
SELECT arrayJoin(injection_signals) AS signal, count() AS hits, round(avg(injection_score), 2) AS avg_score
FROM events
WHERE ts > now() - INTERVAL 7 DAY
GROUP BY signal
ORDER BY hits DESC
LIMIT 15;

-- 7. Personal data found, by type and direction
SELECT 'request' AS direction, type, sum(n) AS found
FROM events ARRAY JOIN mapKeys(pii_in) AS type, mapValues(pii_in) AS n
WHERE ts > now() - INTERVAL 7 DAY
GROUP BY type
UNION ALL
SELECT 'response' AS direction, type, sum(n) AS found
FROM events ARRAY JOIN mapKeys(pii_out) AS type, mapValues(pii_out) AS n
WHERE ts > now() - INTERVAL 7 DAY
GROUP BY type
ORDER BY found DESC;

-- 8. Tool calls the model tried to make but the policy stopped, per agent
SELECT agent, arrayJoin(tools_blocked) AS tool, count() AS blocked
FROM events
WHERE ts > now() - INTERVAL 7 DAY
GROUP BY agent, tool
ORDER BY blocked DESC;

-- 9. Latency percentiles per agent: total, model, and the gateway's own policy time
SELECT agent,
       round(quantile(0.5)(latency_ms), 1) AS p50_ms,
       round(quantile(0.95)(latency_ms), 1) AS p95_ms,
       round(quantile(0.95)(upstream_ms), 1) AS model_p95_ms,
       round(quantile(0.95)(policy_ms), 3) AS policy_p95_ms
FROM events
WHERE event = 'llm_request' AND status = 200 AND ts > now() - INTERVAL 1 DAY
GROUP BY agent
ORDER BY p95_ms DESC;

-- 10. The latest blocked requests, for investigation
SELECT ts, user, agent, reasons, injection_score, injection_signals, tools_blocked
FROM events
WHERE decision = 'block'
ORDER BY ts DESC
LIMIT 20;
