"""Identifiers and timestamps."""

from __future__ import annotations

import secrets
import threading
import time
from datetime import datetime, timezone

_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"  # Crockford base32, lower case


def _b32(value: int, width: int) -> str:
    out = []
    for _ in range(width):
        out.append(_ALPHABET[value & 31])
        value >>= 5
    return "".join(reversed(out))


_lock = threading.Lock()
_last = (0, 0)   # (millisecond, tail) of the last id handed out by this process


def new_id(prefix: str) -> str:
    """Time-sortable id: ``<prefix>_<10 chars of ms timestamp><12 chars of tail>``.

    Ids made by one process sort in creation order, even within the same millisecond:
    the tail is random for the first id of a millisecond and is incremented after that.
    Timestamps have millisecond precision, so queries that mean "in creation order"
    break ties by id. Guards frozen in migration 019 (``review_count``) and
    ``literature_report.newest`` read "the row written last" as the largest id, so this format
    must keep sorting by time; changing it needs a new migration.
    """
    global _last
    if not prefix or not prefix.isalnum():
        raise ValueError("prefix must be a non-empty alphanumeric string")
    with _lock:
        millis = int(time.time() * 1000)
        last_millis, last_tail = _last
        if millis <= last_millis:
            millis, tail = last_millis, last_tail + 1
        else:
            tail = secrets.randbits(58)          # two spare bits of headroom for the increments
        _last = (millis, tail)
    return f"{prefix}_{_b32(millis, 10)}{_b32(tail, 12)}"


def written_before(row_id: str, other_id: str) -> bool:
    """Was row ``row_id`` written before row ``other_id``, whatever their tables?

    Ids are ``<prefix>_<time><tail>`` (``new_id``) and sort in the order rows were written; the
    part after the prefix compares across tables.
    """
    return row_id.split("_", 1)[-1] < other_id.split("_", 1)[-1]


def utcnow() -> str:
    """Current UTC time, ISO-8601 with a trailing Z, millisecond precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def month_of(timestamp: str) -> str:
    """``YYYY-MM`` of an ISO-8601 timestamp."""
    return timestamp[:7]
