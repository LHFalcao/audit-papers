"""The environment an agent's process starts with: an allow-list.

A vendor CLI started for an agent, for a session or for one structured call, gets what it
needs to start, find its login and write temporary files, and nothing else: no key, no
token and none of this project's own variables. An API key in particular would move the
call from the subscription to paid calls that no budget authorized (in print mode Claude
Code uses an exported ANTHROPIC_API_KEY whenever there is one), and a database URL or a
registry key has no business within a model's reach.

    agent_environment(extra={"NAME": "value"}) -> dict

The caller adds by name what one start needs (the session's own switches, the folder a
test's stand-in reads its script from). Nothing else is passed on.

STATUS: the names are the ones the real Claude Code sessions of 2026-12-05 ran with,
plus CODEX_HOME, where a Codex login may live. A session starts with this same list
(session/runner.py's `session_environment` calls `agent_environment`); no real session
has run since CODEX_HOME was added to it.
The structured adapters were tested under it with a stand-in executable only; no real
`claude` or `codex` structured call has run under it yet.
"""

from __future__ import annotations

import os

KEEP = frozenset({
    "PATH", "PATHEXT", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR",
    "COMSPEC", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "USER", "USERNAME",
    "LOGNAME", "SHELL", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    "CLAUDE_CONFIG_DIR", "CODEX_HOME", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS",
})


def agent_environment(base: dict | None = None, extra: dict | None = None) -> dict:
    """The allow-listed part of `base` (this process's environment by default), plus `extra`."""
    source = os.environ if base is None else base
    kept = {name: value for name, value in source.items() if name.upper() in KEEP}
    kept.update(extra or {})
    return kept
