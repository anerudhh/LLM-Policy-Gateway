"""Historical analytics: every gateway decision as a row in ClickHouse.

Prometheus answers "what is happening right now" (rates, latency percentiles).
ClickHouse keeps every event, so you can ask questions about the past:
which users trip the injection rules most, what each agent costs per day,
which tools get blocked and when.

Design rules:

* Requests never wait for analytics. ``emit`` appends to an in-memory buffer and
  returns; a background task writes batches over ClickHouse's HTTP interface.
* Enforcement never depends on analytics. If ClickHouse is down, the gateway keeps
  serving, retries the batch, and counts what it had to drop. The JSON audit log
  still has every event.
* The buffer is bounded, so an outage can't grow memory without limit.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections import deque
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

log = logging.getLogger("gateway.analytics")

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# One row per gateway decision. LowCardinality suits columns with few distinct values
# (agents, decisions, signal names); the table is partitioned by month and expires
# rows after `ttl_days`. Sorting by (agent, ts) fits the usual question: "for this
# agent, over this time range, ...".
SCHEMA = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    ts                DateTime64(3, 'UTC'),
    event             LowCardinality(String),
    request_id        String,
    user              String,
    agent             LowCardinality(String),
    policy_profile    LowCardinality(String),
    decision          LowCardinality(String),
    reasons           Array(LowCardinality(String)),
    status            UInt16,
    injection_score   Float32,
    injection_signals Array(LowCardinality(String)),
    pii_in            Map(LowCardinality(String), UInt32),
    pii_out           Map(LowCardinality(String), UInt32),
    tools_removed     Array(LowCardinality(String)),
    tools_blocked     Array(LowCardinality(String)),
    provider          LowCardinality(String),
    model             LowCardinality(String),
    prompt_tokens     UInt32,
    completion_tokens UInt32,
    cost_usd          Nullable(Float64),
    latency_ms        Float32,
    upstream_ms       Float32,
    policy_ms         Float32
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (agent, ts)
TTL toDateTime(ts) + INTERVAL {ttl_days} DAY
"""


def event_row(record: dict[str, Any], event: str = "llm_request") -> dict[str, Any]:
    """Turn an audit record (see main.record) into a row matching SCHEMA."""
    return {
        "ts": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "event": event,
        "request_id": record.get("request_id") or "",
        "user": record.get("user") or "",
        "agent": record.get("agent") or "",
        "policy_profile": record.get("policy_profile") or "",
        "decision": record.get("decision") or "",
        "reasons": list(record.get("reasons") or []),
        "status": int(record.get("status") or 0),
        "injection_score": float(record.get("injection_score") or 0.0),
        "injection_signals": list(record.get("injection_signals") or []),
        "pii_in": dict(record.get("pii_in") or {}),
        "pii_out": dict(record.get("pii_out") or {}),
        "tools_removed": sorted({d["tool"] for d in record.get("tools_removed") or []}),
        "tools_blocked": sorted({d["tool"] for d in record.get("tool_calls_blocked") or []}),
        "provider": record.get("provider") or "",
        "model": record.get("model") or "",
        "prompt_tokens": int(record.get("prompt_tokens") or 0),
        "completion_tokens": int(record.get("completion_tokens") or 0),
        # No key = the model was never called (blocked, or provider error): nothing spent.
        # None = the model was called but has no price in pricing.yaml: cost unknown.
        "cost_usd": record.get("cost_usd", 0.0),
        "latency_ms": float(record.get("latency_ms") or 0.0),
        "upstream_ms": float(record.get("upstream_ms") or 0.0),
        "policy_ms": float(record.get("policy_overhead_ms") or 0.0),
    }


class EventSink(Protocol):
    def emit(self, row: dict[str, Any]) -> None: ...

    async def start(self) -> None: ...

    async def aclose(self) -> None: ...


class NullSink:
    """Used when no ClickHouse URL is configured: analytics are off."""

    def emit(self, row: dict[str, Any]) -> None:
        return None

    async def start(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


class ClickHouseSink:
    def __init__(
        self,
        url: str,
        database: str = "gateway",
        table: str = "events",
        user: str = "default",
        password: str = "",
        batch_size: int = 200,
        flush_interval: float = 2.0,
        max_buffer: int = 10_000,
        ttl_days: int = 90,
        client: httpx.AsyncClient | None = None,
        metrics: Any = None,
    ) -> None:
        for name in (database, table):
            if not _IDENT.match(name):
                raise ValueError(f"invalid ClickHouse identifier: {name!r}")
        self.database, self.table, self.ttl_days = database, table, int(ttl_days)
        self.batch_size, self.flush_interval, self.max_buffer = batch_size, flush_interval, max_buffer
        headers = {"X-ClickHouse-User": user, "X-ClickHouse-Key": password}
        self.client = client or httpx.AsyncClient(base_url=url.rstrip("/"), headers=headers, timeout=10.0)
        self.metrics = metrics
        self._buffer: deque[dict[str, Any]] = deque()
        self._task: asyncio.Task | None = None
        self._wake: asyncio.Event | None = None
        self._schema_ready = False
        self._failing = False
        self.written = self.dropped = self.failed_batches = 0

    # ------------------------------------------------------------ public API
    def emit(self, row: dict[str, Any]) -> None:
        """Queue one event. Never blocks and never raises."""
        if len(self._buffer) >= self.max_buffer:
            self._count("dropped")
            return
        self._buffer.append(row)
        self._ensure_task()
        if len(self._buffer) >= self.batch_size and self._wake is not None:
            self._wake.set()

    async def start(self) -> None:
        """Create the table at startup if ClickHouse is reachable; otherwise retry on first flush."""
        try:
            await self.ensure_schema()
        except httpx.HTTPError as exc:
            log.warning("ClickHouse not ready at startup (%s); will retry", exc)
        self._ensure_task()

    async def flush(self) -> int:
        """Write queued events. Returns how many were written."""
        written = 0
        while self._buffer:
            batch = [self._buffer.popleft() for _ in range(min(self.batch_size, len(self._buffer)))]
            try:
                await self.ensure_schema()
                body = "\n".join(json.dumps(r, separators=(",", ":")) for r in batch)
                await self._query(f"INSERT INTO {self.database}.{self.table} FORMAT JSONEachRow", body)
            except httpx.HTTPError as exc:
                self._requeue(batch)
                self.failed_batches += 1
                if self.metrics:
                    self.metrics.analytics_events.labels("failed").inc(len(batch))
                if not self._failing:
                    log.warning("ClickHouse write failed (%s); events kept in memory and retried", exc)
                    self._failing = True
                return written
            written += len(batch)
            self._count("written", len(batch))
            if self._failing:
                log.info("ClickHouse writes recovered")
                self._failing = False
        return written

    async def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        await self._query(f"CREATE DATABASE IF NOT EXISTS {self.database}")
        await self._query(SCHEMA.format(db=self.database, table=self.table, ttl_days=self.ttl_days))
        self._schema_ready = True

    async def aclose(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        try:
            await self.flush()  # best effort: whatever is still queued
        finally:
            await self.client.aclose()

    # -------------------------------------------------------------- internals
    async def _query(self, sql: str, data: str | None = None) -> None:
        if data is None:
            resp = await self.client.post("/", content=sql)
        else:
            params = {"query": sql, "input_format_skip_unknown_fields": "1", "date_time_input_format": "best_effort"}
            resp = await self.client.post("/", params=params, content=data)
        if resp.status_code >= 400:
            raise httpx.HTTPStatusError(f"ClickHouse {resp.status_code}: {resp.text[:300]}", request=resp.request, response=resp)

    def _requeue(self, batch: list[dict[str, Any]]) -> None:
        """Put a failed batch back at the front, as far as the buffer limit allows."""
        room = self.max_buffer - len(self._buffer)
        keep, lost = batch[:room], batch[room:]
        self._buffer.extendleft(reversed(keep))
        if lost:
            self._count("dropped", len(lost))

    def _count(self, result: str, n: int = 1) -> None:
        if result == "written":
            self.written += n
        elif result == "dropped":
            self.dropped += n
        if self.metrics:
            self.metrics.analytics_events.labels(result).inc(n)

    def _ensure_task(self) -> None:
        if self._task and not self._task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no event loop (e.g. called from sync code); the next emit in the app starts it
        self._wake = asyncio.Event()
        self._task = loop.create_task(self._run())

    async def _run(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self.flush_interval)
            self._wake.clear()
            try:
                await self.flush()
            except Exception:  # never let the background writer die
                log.exception("unexpected analytics error")
