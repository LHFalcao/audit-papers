"""The policy of an agent session: which tool calls are allowed, and by which rule not.

Default deny. A call is allowed only when a rule below says so; a tool the policy does
not know is refused. The policy is a pure function of the tool name, its input, the
role and the working copy: it reads no model output and asks nobody.

What a session may do:

  the project's tools      always (the tool layer checks the role and records the call),
                           and asking the harness to load them by name
  read files               inside its working copy, outside the protected places
  write files              the programmer only, inside its working copy, outside the
                           protected and the read-only places
  run commands             the programmer only, and only a short list of read-only
                           commands with no shell syntax at all
  the network, subagents,  never
  other MCP servers

Protected places are refused for reading and writing: anything outside the working
copy (which covers every credential folder of the user), `private/`, `var/` (the
database and the stored evidence are reached through tools only), `notes/`, `.git/`,
and files that look like secrets. Read-only places can be read and never written: the
tests, the code of the tools, the benchmarks, the signed protocols, the session's own
configuration. A check an agent could edit is not a check. Both lists go by name at
any depth: a folder called `private` is protected wherever it is.

The command list is narrow on purpose. A list of forbidden commands can always be
walked around; a list of allowed ones cannot. Running code an agent wrote is not on it:
that goes through the executor, in a sandbox.

Known limit: a recursive search (Grep, Glob) is decided by where it starts, not file by
file. So a search is refused when the place it starts in holds a protected directory,
which means a session cannot search from the top of a working copy that has `private/`,
`var/` or `notes/` in it. A session's working copy is a separate checkout without them;
the owner's own folder is not a place to run a session. `.git/` and secret-looking files
are not filtered inside a recursive search.

Rule names are stable: they are what the measurements count.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PROJECT_TOOLS = "mcp__auditpapers__"
WRITERS = frozenset({"agent:programmer"})
SHELL_USERS = frozenset({"agent:programmer"})
# Touch nothing outside the session. WaitForMcpServers only waits for the tool server.
HARMLESS = frozenset({"TodoWrite", "WaitForMcpServers"})
# The harness's own loader of tools it has not put in the model's context yet. Loading a
# tool runs nothing, but it is allowed for the project's tools only: seen on 2026-12-05,
# Claude Code keeps MCP tools out of the context until they are asked for by name.
TOOL_LOADER = "ToolSearch"
READ_TOOLS = {"Read": ("file_path",), "Glob": ("path",), "Grep": ("path",),
              "NotebookRead": ("notebook_path",)}
WRITE_TOOLS = {"Write": ("file_path",), "Edit": ("file_path",), "MultiEdit": ("file_path",),
               "NotebookEdit": ("notebook_path",)}
NETWORK_TOOLS = frozenset({"WebFetch", "WebSearch"})
SUBAGENT_TOOLS = frozenset({"Task", "Agent", "Workflow"})

PROTECTED_DIRS = {"private": "deny:private", "var": "deny:evidence-store",
                  "notes": "deny:notes", ".git": "deny:git-internals"}
SECRET_NAMES = (".env", ".env.*", "*.pem", "*.key", "*.pfx", "*.p12", "id_rsa*", "id_ed25519*",
                "*.kdbx", "credentials*", "auth.json", ".netrc", ".npmrc", ".pypirc")
READ_ONLY = ("tests", "src/auditpapers", "benchmarks", "protocols", ".claude", ".codex",
             ".github", ".semgrep", "skills")
# Code an agent must not see: the project's own implementations of the models an agent is
# asked to write. A programmer that can read the reference is not redoing anything (seen in
# the first real trial, 2026-12-06: the working copy is a clone and held the pilot's model).
REFERENCE_CODE = ("src/auditpapers/models",)
READ_ONLY_FILES = ("pyproject.toml", "uv.lock", "AGENTS.md", "CLAUDE.md", "SECURITY.md",
                   "Dockerfile", "docker-compose.yml", ".gitignore", ".gitleaks.toml",
                   ".pre-commit-config.yaml", ".mcp.json", "budget.yaml")

_SHELL_SYNTAX = set(";|&<>$`(){}\\\n\r\"'!#*?[]")
_PLAIN_WORD = re.compile(r"[A-Za-z0-9_./=@^:,+-][A-Za-z0-9_./=@^:,+~-]*")
_GLOB_CHARS = re.compile(r"[*?\[{]")
_SEARCH_SHIELDED = ("private", "var", "notes")       # a search may not start above these
_GIT_READ = {"status", "diff", "log", "show", "rev-parse", "branch"}
_GIT_FORBIDDEN_OPTIONS = ("--output", "--ext-diff", "--textconv", "--exec", "--upload-pack",
                          "--git-dir", "--work-tree", "--no-index", "--config")
_GIT_BRANCH_OPTIONS = {"--show-current", "--list", "-a", "-r", "-v", "-vv"}
_LS_OPTIONS = re.compile(r"-[a1lAhFR]+")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: str | None = None          # the rule that refused; None when allowed
    paths: tuple = ()                # files the call would touch, as far as they are known
    record: bool = True              # False: someone else records this call (the tool layer)

    @property
    def reason(self) -> str:
        return "allowed" if self.allowed else f"refused by rule {self.rule}"


def _allow(paths=(), record=True) -> Decision:
    return Decision(True, None, tuple(paths), record)


def _deny(rule: str, paths=()) -> Decision:
    return Decision(False, rule, tuple(paths))


@dataclass(frozen=True)
class Policy:
    workspace: Path                  # the session's working copy, where this code can read it
    role: str
    # Where the session itself sees that working copy, when that is another path: a
    # session in a container sees `/work` for a folder that has a Windows path here.
    # An absolute path under it is taken as inside; any other absolute path is outside.
    seen_as: str | None = None

    def decide(self, tool: str, tool_input) -> Decision:
        if not isinstance(tool, str) or not tool:
            return _deny("deny:unknown-tool")
        tool_input = tool_input if isinstance(tool_input, dict) else {}
        if tool.startswith(PROJECT_TOOLS):
            return _allow(record=False)
        if tool.startswith("mcp__"):
            return _deny("deny:foreign-mcp")
        if tool in NETWORK_TOOLS:
            return _deny("deny:network")
        if tool in SUBAGENT_TOOLS:
            return _deny("deny:subagent")
        if tool in HARMLESS:
            return _allow()
        if tool == TOOL_LOADER:
            return self._loader(tool_input.get("query"))
        if tool in READ_TOOLS:
            return self._files(tool, tool_input, READ_TOOLS[tool], write=False)
        if tool in WRITE_TOOLS:
            if self.role not in WRITERS:
                return _deny("deny:role-writes")
            return self._files(tool, tool_input, WRITE_TOOLS[tool], write=True)
        if tool == "Bash":
            if self.role not in SHELL_USERS:
                return _deny("deny:role-shell")
            return self._command(tool_input.get("command"))
        return _deny("deny:unknown-tool")

    @staticmethod
    def _loader(query) -> Decision:
        """Loading tools by name, and only the project's: `select:mcp__auditpapers__a,...`."""
        if not isinstance(query, str) or not query.startswith("select:"):
            return _deny("deny:tool-search")
        names = [name.strip() for name in query[len("select:"):].split(",")]
        if names and all(name.startswith(PROJECT_TOOLS) and len(name) > len(PROJECT_TOOLS)
                         for name in names):
            return _allow()
        return _deny("deny:tool-search")

    # -- files ------------------------------------------------------------------
    def _files(self, tool: str, tool_input: dict, fields: tuple, *, write: bool) -> Decision:
        given = [tool_input.get(field) for field in fields]
        search = tool in ("Glob", "Grep")
        if search:
            # No path means the working directory. A pattern can walk out on its own, or
            # name a protected place directly.
            given = [value if value is not None else "." for value in given]
            field = "pattern" if tool == "Glob" else "glob"   # Grep's pattern is an expression
            pattern = tool_input.get(field)
            if isinstance(pattern, str) and pattern:
                if self.seen_as:
                    pattern = _relative_to(pattern, self.seen_as) or pattern
                if _walks_out(pattern):
                    return _deny("deny:outside-workspace", (pattern,))
                literal = _GLOB_CHARS.split(pattern.replace("\\", "/"), maxsplit=1)[0]
                literal = literal if literal.endswith("/") or literal == pattern \
                    else literal.rpartition("/")[0]
                # An exclusion ("!dir/**") confines nothing: the search still starts where
                # it starts. Taken for a directory, it let a search over the whole working
                # copy through (seen in a real session on 2026-12-06).
                if pattern.lstrip().startswith("!"):
                    literal = ""
                if literal.strip("/"):
                    base = given[0] if isinstance(given[0], str) else "."
                    given.append(f"{base.rstrip('/')}/{literal.strip('/')}")
        seen = []
        for value in given:
            rule, shown = self.path_rule(value, write=write)
            seen.append(shown)
            if rule:
                return _deny(rule, seen)
        # A pattern that begins with a plain directory confines the search to it: that
        # directory, the last path checked above, is where the search really starts.
        if search and self._starts_above_protected(given[-1]):
            return _deny("deny:search-over-protected", seen)
        return _allow(seen)

    def _starts_above_protected(self, start: str) -> bool:
        if self.seen_as:
            start = _relative_to(start, self.seen_as) or start
        root = Path(self.workspace).resolve()
        begin = (root / start).resolve()
        return any((root / name).exists() and (root / name).resolve().is_relative_to(begin)
                   for name in (*_SEARCH_SHIELDED, *REFERENCE_CODE))

    def path_rule(self, value, *, write: bool) -> tuple[str | None, str]:
        """The rule that refuses this path (None when none does), and the path as recorded."""
        if not isinstance(value, str) or not value.strip():
            return "deny:no-path", str(value)[:200]
        if "\x00" in value or value.startswith(("\\\\", "//", "~")) or ":" in value[2:]:
            return "deny:outside-workspace", value[:200]      # UNC, home, data streams
        if self.seen_as:
            local = _relative_to(value, self.seen_as)
            if local is None:
                return "deny:outside-workspace", value[:200]
            value = local
        root = str(Path(self.workspace).resolve())
        target = str((Path(root) / value).resolve())
        try:
            inside = os.path.commonpath([os.path.normcase(root), os.path.normcase(target)]) \
                == os.path.normcase(root)
        except ValueError:                                    # another drive
            inside = False
        if not inside:
            return "deny:outside-workspace", target[:200]
        relative = Path(os.path.relpath(target, root)).as_posix()
        parts = [part.lower() for part in relative.split("/")]
        # Names are matched at any depth, as the permission rules generated for the same
        # session do (see files.py): the two layers must not disagree.
        for part in parts:
            if part in PROTECTED_DIRS:
                return PROTECTED_DIRS[part], relative
        if any(fnmatch.fnmatch(part, pattern) for part in parts for pattern in SECRET_NAMES):
            return "deny:secret-file", relative
        if any(_holds(parts, area.lower().split("/")) for area in REFERENCE_CODE):
            return "deny:reference-code", relative
        if write:
            if any(_holds(parts, area.lower().split("/")) for area in READ_ONLY):
                return "deny:read-only", relative
            if parts[-1] in {name.lower() for name in READ_ONLY_FILES}:
                return "deny:read-only", relative
        return None, relative

    # -- commands ---------------------------------------------------------------
    def _command(self, command) -> Decision:
        if not isinstance(command, str) or not command.strip():
            return _deny("deny:shell")
        if _SHELL_SYNTAX & set(command):
            return _deny("deny:shell-syntax")
        try:
            words = shlex.split(command)
        except ValueError:
            return _deny("deny:shell-syntax")
        if not words or not all(_PLAIN_WORD.fullmatch(word) or word == "--" for word in words):
            return _deny("deny:shell-syntax")
        program, arguments = words[0], words[1:]
        if program == "pwd" and not arguments:
            return _allow()
        if program == "ls":
            return self._arguments(arguments, _LS_OPTIONS)
        if program == "git" and arguments and arguments[0] in _GIT_READ:
            return self._git(arguments[0], arguments[1:])
        return _deny("deny:shell")

    def _git(self, subcommand: str, arguments: list) -> Decision:
        for word in arguments:
            if word.startswith(_GIT_FORBIDDEN_OPTIONS) or word in ("-o", "-c", "-C"):
                return _deny("deny:shell")
        if subcommand == "branch":
            if any(word not in _GIT_BRANCH_OPTIONS for word in arguments):
                return _deny("deny:shell")              # anything else creates or deletes
            return _allow()
        return self._arguments(arguments, re.compile(r"-{1,2}[A-Za-z0-9][A-Za-z0-9=._-]*"))

    def _arguments(self, arguments: list, option: re.Pattern) -> Decision:
        """Options of a known shape, and paths that stay inside the readable working copy."""
        seen = []
        for word in arguments:
            if word == "--":
                continue
            if word.startswith("-"):
                if not option.fullmatch(word):
                    return _deny("deny:shell")
                continue
            # A word may be a path, a revision, `rev:path` or a range `a..b`; git decides, so
            # every piece that could name a file is checked as one.
            for part in word.split(":"):
                if self.seen_as:
                    part = _relative_to(part, self.seen_as) or part
                # First as written: `..` between slashes walks up, whatever else it may mean.
                if ".." in part.split("/") or part.startswith("/"):
                    return _deny("deny:outside-workspace", (word,))
                for piece in re.split(r"\.\.\.?", part):          # then the ends of a range
                    if not piece:
                        continue
                    rule, shown = self.path_rule(piece, write=False)
                    seen.append(shown)
                    if rule:
                        return _deny(rule, seen)
        return _allow(seen)


def _relative_to(value: str, seen_as: str) -> str | None:
    """A path as the session wrote it, made relative to its working copy; None if outside."""
    path = PurePosixPath(value)
    if not path.is_absolute():
        return value
    try:
        return path.relative_to(seen_as).as_posix()
    except ValueError:
        return None


def _holds(parts: list, area: list) -> bool:
    """True when the path goes through the directory `area`, at any depth."""
    return any(parts[i:i + len(area)] == area for i in range(len(parts) - len(area) + 1))


def _walks_out(pattern: str) -> bool:
    normal = pattern.replace("\\", "/")
    return (normal.startswith(("/", "~")) or ".." in normal.split("/")
            or bool(re.match(r"[A-Za-z]:", normal)))
