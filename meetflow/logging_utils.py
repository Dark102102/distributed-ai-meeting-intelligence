"""Logging with meeting/chunk identifiers on every line, so one job can be traced across services."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

_configured = False


def configure_logging(level: str | None = None) -> None:
    global _configured
    if _configured:
        return
    service = os.environ.get("SERVICE_NAME", "meetflow")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(f"%(asctime)s %(levelname)s service={service} %(name)s | %(message)s")
    )
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(level or os.environ.get("LOG_LEVEL", "INFO"))
    _configured = True


class ContextAdapter(logging.LoggerAdapter):
    """Prefixes messages with key=value context such as meeting_id and chunk_id."""

    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        ctx = " ".join(f"{k}={v}" for k, v in (self.extra or {}).items() if v is not None)
        return (f"{ctx} {msg}" if ctx else msg), kwargs


def get_logger(name: str, **context: Any) -> ContextAdapter:
    return ContextAdapter(logging.getLogger(name), context)
