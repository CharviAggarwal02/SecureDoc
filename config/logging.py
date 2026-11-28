"""Structured logging with correlation IDs and secret redaction."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

_correlation_ctx: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar(
    "securedoc_correlation",
    default={},
)

_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(api[_-]?key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"(sk-[A-Za-z0-9]{10,})"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
]


def redact_secrets(message: str) -> str:
    """Mask potential API keys or bearer tokens from log strings."""
    redacted = message
    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx < 2:
            redacted = pattern.sub(r"\1***REDACTED***", redacted)
        else:
            redacted = pattern.sub("***REDACTED***", redacted)
    return redacted


@contextmanager
def correlation_context(**fields: str | None) -> Iterator[dict[str, str]]:
    """Bind correlation identifiers (request_id, tenant_id, document_id, etc.) for logs."""
    current = dict(_correlation_ctx.get())
    if "request_id" not in current and not fields.get("request_id"):
        current["request_id"] = str(uuid.uuid4())
    for key, value in fields.items():
        if value:
            current[key] = str(value)
    token = _correlation_ctx.set(current)
    try:
        yield current
    finally:
        _correlation_ctx.reset(token)


def get_correlation_context() -> dict[str, str]:
    """Return current correlation context dictionary."""
    return dict(_correlation_ctx.get())


class SecretRedactingFilter(logging.Filter):
    """Attach correlation IDs and redact secrets from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _correlation_ctx.get()
        for key in (
            "request_id",
            "tenant_id",
            "document_id",
            "ingestion_job_id",
            "conversation_id",
        ):
            if not hasattr(record, key):
                setattr(record, key, ctx.get(key, "-"))
        record.msg = redact_secrets(str(record.msg))
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


class JsonLogFormatter(logging.Formatter):
    """JSON structured formatter for production-friendly logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
            "request_id": getattr(record, "request_id", "-"),
            "tenant_id": getattr(record, "tenant_id", "-"),
            "document_id": getattr(record, "document_id", "-"),
            "ingestion_job_id": getattr(record, "ingestion_job_id", "-"),
            "conversation_id": getattr(record, "conversation_id", "-"),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """Configure root logging for SecureDoc idempotently."""
    root = logging.getLogger("securedoc")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False

    if root.handlers:
        for handler in root.handlers:
            handler.setLevel(root.level)
        return

    handler = logging.StreamHandler()
    handler.setLevel(root.level)
    handler.addFilter(SecretRedactingFilter())
    if json_logs:
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | req=%(request_id)s "
                "tenant=%(tenant_id)s doc=%(document_id)s job=%(ingestion_job_id)s "
                "conv=%(conversation_id)s | %(message)s"
            )
        )
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Get a logger namespaced under securedoc."""
    if not name.startswith("securedoc"):
        name = f"securedoc.{name}"
    return logging.getLogger(name)
