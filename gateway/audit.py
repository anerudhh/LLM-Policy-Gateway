"""Structured JSON-lines audit log. Records decisions, never raw prompt text."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

_logger = logging.getLogger("gateway.audit")


def configure(path: str | None = None) -> None:
    _logger.setLevel(logging.INFO)
    _logger.propagate = False
    _logger.handlers.clear()
    handler: logging.Handler
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    else:
        handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)


def log(record: dict[str, Any]) -> None:
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z", "event": "llm_request", **record}
    _logger.info(json.dumps(record, separators=(",", ":"), default=str))
