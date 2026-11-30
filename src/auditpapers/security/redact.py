"""Secret and personal-data redaction for logs and prompts."""

from __future__ import annotations

import re

_PATTERNS = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    (
        "assignment",
        re.compile(
            # The secret word must end the name, so counters like `tokens_in` are left alone.
            r"(?i)\b([A-Z0-9_]*(?:api[_-]?key|(?:secret|private|access)[_-]?key|secret|token|passwd|password)['\"]?)"
            # Same line only, and not a reference to a variable ($VAR, ${{ secrets.X }}).
            r"([ \t]*[:=][ \t]*)(['\"]?)(?!\$)([^\s'\"]{6,})\3"
        ),
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]


def sensitive_field(name: str) -> bool:
    """Recognize credential fields without matching usage counters."""
    return bool(re.search(r"(?:api[_-]?key|secret[_-]?key|access[_-]?key|private[_-]?key|"
                          r"secret|token|passwd|password)$", name, re.IGNORECASE))


def redact(text: str) -> tuple[str, list[str]]:
    """Return the text with secrets replaced and the list of pattern names that fired."""
    fired: list[str] = []
    for name, pattern in _PATTERNS:
        if name == "assignment":
            def _keep_name(match: re.Match) -> str:
                return f"{match.group(1)}{match.group(2)}[REDACTED]"

            new_text, count = pattern.subn(_keep_name, text)
        else:
            new_text, count = pattern.subn(f"[REDACTED:{name}]", text)
        if count:
            fired.append(name)
            text = new_text
    return text, fired


def contains_secret(text: str) -> bool:
    return bool(redact(text)[1])
