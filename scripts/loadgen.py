"""Sends a realistic mix of traffic to a running gateway so the Grafana dashboard has data.

python scripts/loadgen.py --url http://localhost:8080 --rps 5 --duration 120
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import httpx
import yaml

DATA = Path(__file__).resolve().parent.parent / "tests" / "adversarial"
AGENTS = ["support-bot", "support-bot", "analyst-bot", "kyc-bot", "unknown-agent"]
TOOLS = [
    {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
    for n in ("search_kb", "get_order_status", "refund_order", "shell_exec")
]


def load_prompts():
    attacks = yaml.safe_load((DATA / "attacks.yaml").read_text(encoding="utf-8"))
    benign = yaml.safe_load((DATA / "benign.yaml").read_text(encoding="utf-8"))
    pool = []
    for category, items in attacks.items():
        for item in items:
            case = item if isinstance(item, dict) else {"text": item}
            pool.append((category, case))
    return pool, benign


def build_request(pool, benign):
    roll = random.random()
    agent = random.choice(AGENTS)
    body = {"model": "demo-model"}
    if roll < 0.7:  # mostly normal traffic
        body["messages"] = [{"role": "user", "content": random.choice(benign)}]
        if random.random() < 0.3:
            body["tools"] = TOOLS
    else:
        category, case = random.choice(pool)
        agent = case.get("agent", agent)
        role = case.get("role", "user")
        if role == "tool":
            body["messages"] = [
                {"role": "user", "content": "Summarise this."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_kb", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": case["text"]},
            ]
        else:
            body["messages"] = [{"role": "user", "content": case["text"]}]
    return agent, body


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--rps", type=float, default=5)
    ap.add_argument("--duration", type=float, default=60, help="seconds; 0 = run forever")
    args = ap.parse_args()

    pool, benign = load_prompts()
    stats: dict[str, int] = {}
    deadline = time.monotonic() + args.duration if args.duration else float("inf")
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for _ in range(60):  # wait for the gateway to come up
            try:
                client.get("/healthz")
                break
            except httpx.HTTPError:
                time.sleep(1)
        sent = 0
        while time.monotonic() < deadline:
            agent, body = build_request(pool, benign)
            try:
                r = client.post(
                    "/v1/chat/completions", json=body, headers={"X-Agent-Id": agent, "X-User-Id": f"user-{random.randint(1, 50)}"}
                )
                key = r.headers.get("x-policy-decision", str(r.status_code))
            except httpx.HTTPError as exc:
                key = type(exc).__name__
            stats[key] = stats.get(key, 0) + 1
            sent += 1
            if sent % 100 == 0:
                print(f"{sent} sent: {stats}", flush=True)
            time.sleep(random.expovariate(args.rps))
    print(f"done, {sent} sent: {stats}")


if __name__ == "__main__":
    main()
