"""Structured, secret-redacting logging and progress counters."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter
from datetime import datetime
from typing import Any, Mapping

from park_anomaly.compat import UTC

SECRET_PATTERN = re.compile(r"(?i)(bearer\s+\S+|sk-[a-z0-9_-]{8,}|api[_-]?key\s*[:=]\s*\S+)")


def redact(value: Any) -> Any:
    """Recursively remove authorization material from diagnostic values."""
    if isinstance(value, Mapping):
        return {
            str(key): "**********" if _secret_key(str(key)) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return SECRET_PATTERN.sub("**********", value)
    return value


def _secret_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return normalized in {"api_key", "authorization", "access_token", "secret"}


class JsonFormatter(logging.Formatter):
    """Emit one safe JSON object per log record."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        extra = getattr(record, "event", None)
        if extra is not None:
            payload["event"] = redact(extra)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(level: str = "INFO") -> None:
    """Configure the package root logger exactly once."""
    logger = logging.getLogger("park_anomaly")
    logger.setLevel(level.upper())
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False


class ProgressMonitor:
    """Thread-safe counters for pipeline status and periodic progress logging."""

    def __init__(self) -> None:
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()
        self.started_at = time.monotonic()

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[name] += amount

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            counts: dict[str, float | int] = dict(self._counts)
        elapsed = max(time.monotonic() - self.started_at, 1e-6)
        counts["elapsed_seconds"] = round(elapsed, 3)
        counts["frames_per_second"] = round(counts.get("frames", 0) / elapsed, 3)
        return counts
