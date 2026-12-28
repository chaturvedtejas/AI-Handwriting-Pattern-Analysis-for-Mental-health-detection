"""What a public server needs around the measurements: logs, limits and error reports.

Nothing about the writer is logged: no image, file name, stroke, answer or score.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

LOG = logging.getLogger("hpa")
MAX_AT_ONCE = 2  # measuring one photo can need several hundred megabytes
WAIT_SECONDS = 20.0


class Busy(RuntimeError):
    """Too many photos are being measured already."""


class _JsonLines(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            # The place and type of an error, not its message, which could quote user input.
            kind, _, trace = record.exc_info
            while trace and trace.tb_next:
                trace = trace.tb_next
            line["error"] = kind.__name__
            if trace:
                line["at"] = f"{trace.tb_frame.f_code.co_name}:{trace.tb_lineno}"
        return json.dumps(line)


def set_up_logging() -> None:
    """Write one JSON object per line to standard error. Safe to call repeatedly."""
    if not LOG.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JsonLines())
        LOG.addHandler(handler)
        LOG.setLevel(logging.INFO)
        LOG.propagate = False


def log(event: str, **fields) -> None:
    LOG.info(event, extra={"fields": fields})


def log_error() -> str:
    """Log the current exception and return a short code the user can quote."""
    code = uuid.uuid4().hex[:8]
    LOG.error("unexpected_error", exc_info=True, extra={"fields": {"code": code}})
    return code


class Gate:
    """Lets a few measurements run at once and turns the rest away politely."""

    def __init__(self, at_once: int = MAX_AT_ONCE, wait: float = WAIT_SECONDS):
        self._slots = threading.BoundedSemaphore(at_once)
        self._wait = wait

    @contextmanager
    def measuring(self, kind: str) -> Iterator[dict]:
        """Hold a slot and log how long the work took. The caller may add fields."""
        asked = time.perf_counter()
        if not self._slots.acquire(timeout=self._wait):
            log("busy", kind=kind)
            raise Busy
        started = time.perf_counter()
        fields: dict = {"outcome": "failed"}
        try:
            yield fields
        finally:
            self._slots.release()
            log(
                "measured",
                kind=kind,
                waited_ms=round(1000 * (started - asked)),
                took_ms=round(1000 * (time.perf_counter() - started)),
                **fields,
            )
