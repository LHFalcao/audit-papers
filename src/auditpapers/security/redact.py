"""Secret and personal-data redaction for what is kept, shown or handed on.

Two kinds of rule:

  shape   a value whose form gives it away: a vendor's token prefix, a JSON web token, a
          private key block (to the end of the text when its last line was cut off), the
          password in a URL, a Basic or Bearer authorization, an e-mail address;
  name    a value written after a name that says it is a credential (`api_key=...`,
          `password: ...`, `KAGGLE_KEY=...`), on the same line.

The value goes and what tells a reader where it was stays: the name, the header, the
scheme and the user of a URL. A reference to a variable (`$VAR`, `${{ secrets.X }}`) is
left alone by both rules. A template (`<password>`, `{password}`) and the placeholder
CHANGE_ME are left alone only as the password of a URL: after a name they are redacted,
which hides more than needed and never less.

`sensitive_field` judges the name of a field (a key of a dictionary, an argument of a
tool) whose whole value is dropped. It matches the end of a name against a closed list,
not a word anywhere in it: `auth_context`, which every send records, and the keys of
plans and jobs are not credentials, and counters like `tokens_in` are left alone. A
name is not widened in free text where ordinary code would match it (`credential` is a
field name only: `credential=os.environ.get(...)` is code).

Text is redacted before it is cut: a value cut first can be too short to be recognized,
and its first characters stay. `redact_and_cut` does both, and reads only READ_PAST_CUT
characters past the cut: some patterns take time that grows faster than the length of a
long text without spaces, and a secret that starts before the cut ends within that many
characters (a private key block is redacted to the end of what is read). The CLI adapters
and the router use it for what a vendor or a model said (providers/cli_adapters.py,
providers/router.py).

STATUS: tested with made-up values of every shape listed (tests/test_agents_redact.py,
tests/test_review_security.py, tests/test_core.py). A shape that is not listed passes,
and so does a password of fewer than six characters after a name or in a URL. The
summary of a tool call (tool_log.summarize_input) redacts each value before cutting it
too, reading as far past the cut.
"""

from __future__ import annotations

import re

_PLACEHOLDER = r"(?![$<{\[]|change[_-]?me\b)"      # a reference, a template, [REDACTED], CHANGE_ME

# An e-mail address. Named because hygiene.py judges addresses with this same pattern (it allows
# some domains) and then sets aside the label "email" of `redact`: the two must be one pattern.
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# (name, pattern). A pattern with a group keeps that group as written and drops the rest
# of the match; one without a group is replaced whole by [REDACTED:<name>].
_PATTERNS = [
    # The vendor with the longer prefix first: the other pattern matches its keys too.
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("kaggle_token", re.compile(r"\bKGAT_[A-Za-z0-9]{16,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("google_oauth_token", re.compile(r"\bya29\.[0-9A-Za-z._-]{20,}")),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("npm_token", re.compile(r"\bnpm_[A-Za-z0-9]{30,}")),
    ("stripe_key", re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("json_web_token", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*")),
    ("basic_authorization", re.compile(
        r"(?i)\b(authorization['\"]?[ \t]*[:=][ \t]*['\"]?basic[ \t]+)[A-Za-z0-9+/]{4,}={0,2}")),
    # A private key whose last line was cut off is a secret to the end of the text.
    ("private_key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)")),
    # The password of a URL, whatever the host: an address, a name without a dot.
    ("url_password", re.compile(
        r"(?i)\b([a-z][a-z0-9+.-]*://[^\s:/?#@'\"]+:)" + _PLACEHOLDER + r"[^\s/?#@'\"]{6,}(?=@)")),
    (
        "assignment",
        re.compile(
            # The secret word must end the name, so counters like `tokens_in` are left alone.
            r"(?i)\b([A-Z0-9_]*(?:api[_-]?key|(?:secret|private|access|kaggle)[_-]?key|secret|token|"
            r"passwd|password|pwd)\\*['\"]?"
            # Same line only, and not a reference to a variable ($VAR, ${{ secrets.X }}). The quotes
            # may be escaped: JSON inside a JSON string is how a vendor's error usually arrives. The
            # value may hold a backslash (it always could): before an escaped closing quote the
            # search gives the last backslash back to the quote by itself.
            r"[ \t]*[:=][ \t]*)(\\*['\"]?)(?!\$)[^\s'\"]{6,}\2"
        ),
    ),
    (
        "assignment",
        re.compile(
            # Passwords/passphrases may be quoted strings containing spaces. It shares the name
            # "assignment" with the entry above on purpose: both are a value after a credential's name.
            r"(?i)\b([A-Z0-9_]*(?:passwd|password|pwd)\\*['\"]?"
            r"[ \t]*[:=][ \t]*)(\\*['\"])(?!\$)[^'\"\r\n]{6,}\2"
        ),
    ),
    ("email", EMAIL),
]

# The end of a field's name that makes its value a credential. A closed list (see above).
_SENSITIVE_FIELD = re.compile(
    r"(?:api[_-]?key|secret[_-]?key|access[_-]?key|private[_-]?key|kaggle[_-]?key|secret|token|"
    r"passwd|password|pwd|credentials?|db[_-]?url|database[_-]?url)$", re.IGNORECASE)


def sensitive_field(name: str) -> bool:
    """Recognize credential fields without matching usage counters."""
    return bool(_SENSITIVE_FIELD.search(name))


def _keep_first_group(match: re.Match) -> str:
    return f"{match.group(1)}[REDACTED]"


def redact(text: str) -> tuple[str, list[str]]:
    """Return the text with secrets replaced and the list of pattern names that fired."""
    fired: list[str] = []
    for name, pattern in _PATTERNS:
        replacement = _keep_first_group if pattern.groups else f"[REDACTED:{name}]"
        new_text, count = pattern.subn(replacement, text)
        if count:
            fired.append(name)
            text = new_text
    return text, fired


# How far past a cut `redact_and_cut` reads: longer than any token shape above, so a
# secret that straddles the cut is whole in what is redacted.
READ_PAST_CUT = 4096


def redact_and_cut(text: str, limit: int) -> str:
    """The first `limit` characters of the text once redacted, read from its start only."""
    return redact(text[:limit + READ_PAST_CUT])[0][:limit]


def contains_secret(text: str) -> bool:
    """True when any rule fires, the e-mail one included."""
    return bool(redact(text)[1])
