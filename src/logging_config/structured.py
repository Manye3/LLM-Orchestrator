"""Structured logging with consistent schema across the entire system.

Schema per log entry:
- timestamp: ISO 8601
- agent_id: which agent or "orchestrator" or "system"
- event_type: routing_decision | agent_start | agent_complete | tool_call | etc.
- input_hash: SHA-256 of input (first 16 chars)
- output_hash: SHA-256 of output (first 16 chars)
- latency_ms: execution time
- token_count: tokens consumed
- policy_violations: list of violations if any
"""

from __future__ import annotations
import logging
import json
import sys
from datetime import datetime, timezone


class StructuredFormatter(logging.Formatter):
    """JSON formatter that outputs structured log entries."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add structured fields from extra
        for field in [
            "agent_id", "event_type", "input_hash", "output_hash",
            "latency_ms", "token_count", "policy_violations",
            "tool", "status", "attempt", "remaining", "max_budget",
            "consumed", "overflow", "error",
        ]:
            if hasattr(record, field):
                log_entry[field] = getattr(record, field)

        return json.dumps(log_entry)


def setup_logging(level: str = "INFO"):
    """Configure structured logging for the entire application."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler with structured format
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredFormatter())
    root_logger.addHandler(handler)

    # Suppress noisy third-party loggers
    for noisy in ["uvicorn.access", "httpx", "httpcore"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root_logger
