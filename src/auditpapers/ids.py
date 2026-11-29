"""Identifiers and timestamps."""

from __future__ import annotations

import secrets
import time
from datetime import datetime, timezone

_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"  # Crockford base32, lower case


def _b32(value: int, width: int) -> str:
    out = []
    for _ in range(width):
        out.append(_ALPHABET[value & 31])
        value >>= 5
    return "".join(reversed(out))


def new_id(prefix: str) -> str:
    """Time-sortable id: ``<prefix>_<10 chars of ms timestamp><12 random chars>``."""
    if not prefix or not prefix.isalnum():
        raise ValueError("prefix must be a non-empty alphanumeric string")
    millis = int(time.time() * 1000)
    return f"{prefix}_{_b32(millis, 10)}{_b32(secrets.randbits(60), 12)}"


def utcnow() -> str:
    """Current UTC time, ISO-8601 with a trailing Z, millisecond precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def month_of(timestamp: str) -> str:
    """``YYYY-MM`` of an ISO-8601 timestamp."""
    return timestamp[:7]
