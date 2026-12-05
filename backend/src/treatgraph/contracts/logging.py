"""Structured JSON logging utilities for TreatGraph offline pipeline stages."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, TextIO


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    _EXTRA_FIELDS = (
        "stage",
        "run_id",
        "error_code",
        "records_processed",
        "records_rejected",
        "duration_ms",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "stage": getattr(record, "stage", None),
            "run_id": getattr(record, "run_id", None),
            "message": record.getMessage(),
        }
        for field in self._EXTRA_FIELDS[2:]:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
        return json.dumps(payload, separators=(",", ":"), sort_keys=False)


def get_logger(
    name: str,
    *,
    stream: TextIO | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a logger configured with single-line structured JSON output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger


def log_stage_event(
    logger: logging.Logger,
    level: int,
    message: str,
    *,
    stage: str,
    run_id: str,
    error_code: str | None = None,
    records_processed: int | None = None,
    records_rejected: int | None = None,
    duration_ms: float | None = None,
) -> None:
    """Emit a structured JSON log entry for a pipeline stage."""
    extra: dict[str, Any] = {
        "stage": stage,
        "run_id": run_id,
        "error_code": error_code,
        "records_processed": records_processed,
        "records_rejected": records_rejected,
        "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
    }
    logger.log(level, message, extra=extra)
