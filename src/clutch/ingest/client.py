"""Polite, retrying wrapper around nba_api endpoint calls."""

from __future__ import annotations

import gzip
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from clutch import config

log = logging.getLogger(__name__)

_last_call = 0.0


def throttle() -> None:
    """Sleep so that consecutive requests are at least REQUEST_DELAY seconds apart."""
    global _last_call
    wait = config.REQUEST_DELAY - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def call_with_retry(
    make_endpoint: Callable[[], Any], *, retries: int = 5, base_backoff: float = 5.0
) -> dict:
    """Run an nba_api endpoint constructor and return its raw JSON dict.

    stats.nba.com tends to time out rather than return a clean error when it
    throttles you, so every failure is retried with exponential backoff.
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        throttle()
        try:
            return make_endpoint().get_dict()
        except Exception as exc:  # network errors, timeouts, JSON decode errors
            last_exc = exc
            sleep = base_backoff * 2**attempt
            log.warning("attempt %d/%d failed (%s); sleeping %.0fs",
                        attempt + 1, retries, type(exc).__name__, sleep)
            time.sleep(sleep)
    raise RuntimeError(f"giving up after {retries} attempts") from last_exc


def write_json_gz(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    tmp.replace(path)  # atomic: a crash never leaves a half-written cache file


def read_json_gz(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
