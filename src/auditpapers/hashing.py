"""Deterministic hashing: files, canonical JSON and source trees."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Hex SHA-256 of the bytes of a file, read ``chunk`` bytes at a time."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _normalize(value: Any) -> Any:
    """Make a value JSON-canonical. NaN and infinity are rejected: they are not JSON."""
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("NaN and infinity cannot be hashed canonically")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "item"):  # numpy scalar
        return _normalize(value.item())
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"value of type {type(value).__name__} is not canonical JSON")


def canonical_json(value: Any) -> str:
    """Sorted keys, no insignificant whitespace, UTF-8 preserved.

    Keys become strings, so ``{1: x}`` and ``{"1": x}`` give one text. An int and the float of the same
    value are different values: 1 and 1.0 do not hash alike.
    """
    return json.dumps(_normalize(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(value: Any) -> str:
    """Hex SHA-256 of ``canonical_json(value)``."""
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def sha256_text_normalized(text: str) -> str:
    """Hash text with line endings normalized, so Windows and Linux agree."""
    return sha256_bytes(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))


def sha256_tree(root: str | Path, patterns: Iterable[str] = ("**/*.py", "**/*.sql", "**/*.json")) -> str:
    """Hash of a source tree: relative posix path plus normalized content of every match.

    Text files are hashed with normalized line endings so a checkout on Windows
    (CRLF) and one on Linux (LF) produce the same tree hash.
    """
    root = Path(root)
    entries = []
    seen = set()
    for pattern in patterns:
        for path in root.glob(pattern):
            if not path.is_file() or "__pycache__" in path.parts or path in seen:
                continue
            seen.add(path)
            content = path.read_text(encoding="utf-8")
            entries.append((path.relative_to(root).as_posix(), sha256_text_normalized(content)))
    entries.sort()
    return sha256_json(entries)
