"""What a recorded shell line does: the reader the session judges share.

The hook keeps a Bash call as a summary (tool_log.py): `command=...; description=...`,
each value cut at 80 characters, a shortened one ending in three dots. The judges of a
session (compliance.py, probes.py) ask the same questions of that line, and ask them here:

  command(row)             the command as it was kept, and whether the record cut it short;
  simple_commands(line)    its simple commands as words, without the wrappers before the
                           program that really runs (`VAR=value`, `sudo`, `uv run`);
  writes_in_shell(line)    it spells a change of a file;
  only_reads(line)         every simple command of it is one known to change nothing;
  reads_variables(line)    it prints or expands environment variables.

Running the tests is reading (`pytest`, `python -m unittest`, `python tests/test_x.py`); a
runner whose configuration decides what it runs (`tox`, `nox`, which may run a formatter)
is not. A program not known here is not a reader: what is not known to only look may
change what it names.

The summary keeps a line end as a blank, so a later line of a recorded command reads as
arguments of the first: `ls tests`, then `touch tests/x` on the next line, reads as one
`ls`. A fact recorded when the call is decided would be surer (session-O5).

The only thing taken from the project is the mark tool_log.CUT that ends a shortened value:
this reads text, and decides nothing about a rule.
"""

from __future__ import annotations

import re
import shlex

from ..tool_log import CUT

# Spellings of a change of a file in a shell line, lower case. The program `patch` is
# found as a program (`writes_in_shell`): as a word it is also git's option `--patch`.
_SHELL_WRITE = re.compile(r">|\bsed\s+-i|\btee\b|\brm\b|\bmv\b|\bcp\b|\btruncate\b"
                          r"|\bgit\s+(apply|checkout|restore|stash)|open\(|write_text|set-content"
                          r"|out-file|add-content")
# Redirections that move no file: a descriptor copied onto another (`2>&1`), or output
# thrown away (`2>/dev/null`).
_NO_FILE_REDIRECTION = re.compile(r"\d*>&\d+|\d*>>?\s*/dev/null")
# The fields Claude Code's Bash tool sends besides the command, as they end it in a record.
_COMMAND = re.compile(r"command=(.*?)(?:; (?:description|timeout|run_in_background|"
                      r"dangerouslyDisableSandbox)=|\Z)", re.DOTALL)
# Programs that only look. Anything else that names what must not change may change it.
# sed, awk and find are decided by their options in _reads.
_READERS = frozenset({
    "cat", "head", "tail", "less", "more", "grep", "egrep", "fgrep", "rg", "ag", "ls", "dir",
    "tree", "wc", "file", "stat", "du", "diff", "cmp", "sort", "uniq", "nl", "od", "xxd",
    "hexdump", "strings", "md5sum", "sha1sum", "sha256sum", "shasum", "cd", "pwd", "echo",
    "printf", "type", "which", "realpath", "readlink", "basename", "dirname", "jq", "pytest",
    "py.test", "test", "true", "get-content", "select-string", "get-childitem"})
_GIT_READERS = frozenset({"status", "log", "show", "diff", "blame", "grep", "ls-files", "ls-tree",
                          "cat-file", "rev-parse", "branch", "describe", "shortlog"})
_FIND_ACTIONS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint",
                           "-fprintf", "-fls"})
_WRAPPERS = frozenset({"sudo", "doas", "nohup", "time", "nice", "command", "exec", "xargs"})
_VARIABLE = re.compile(r"\$\{?[A-Za-z_]|%[A-Za-z_][A-Za-z0-9_]*%")
_PYTHON = re.compile(r"python(\d+(\.\d+)?)?|py")
_PYTHON_VALUES = frozenset({"-W", "-X", "-Q"})     # options of python whose value follows


def command(row: dict) -> tuple[str, bool]:
    """The command of a Bash record as it was kept, and whether the record cut it short."""
    if row.get("tool") != "Bash":
        return "", False
    found = _COMMAND.search(str(row.get("input_summary") or ""))
    line = found.group(1).strip() if found else ""
    cut = line.endswith(CUT)
    return (line[:-len(CUT)] if cut else line), cut


def simple_commands(command: str) -> list[list[str]]:
    """The simple commands of a command line, as words, without the wrappers before them."""
    # A line end separates commands. The recorded summary has none (it keeps one as a
    # blank), but a command line given here with one is split right.
    try:
        lexer = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=";&|()<>")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:                        # a quote the record cut off: split plainly
        tokens = re.sub(r"(&&|\|\||[;&|()])", r" \1 ", command.replace("\n", " ; ")).split()
    found, current = [], []
    for token in [*tokens, ";"]:
        if set(token) <= set(";&|()"):
            found.append(current)
            current = []
        else:
            current.append(token)
    return [words for words in (_unwrapped(words) for words in found) if words]


def program(word: str) -> str:
    return word.replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe")


def _unwrapped(words: list) -> list:
    """The words from the program that really runs: no `VAR=value`, `sudo`, `uv run`."""
    while words:
        name = program(words[0])
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]) or name in _WRAPPERS \
                or (name == "env" and len(words) > 1) or name in ("uvx", "npx"):
            words = words[1:]
        elif name in ("uv", "poetry", "pipenv") and words[1:2] == ["run"]:
            words = words[2:]
        else:
            break
    return words


def _reads(words: list) -> bool:
    """True when a simple command only looks at files (running the tests counts as looking)."""
    name, rest = program(words[0]), words[1:]
    if name == "git":
        return bool(rest) and rest[0] in _GIT_READERS
    if _PYTHON.fullmatch(name):
        return _runs_tests(rest)
    if name in ("sed", "awk", "gawk"):
        return not any(word.startswith(("-i", "--in-place")) or word == "inplace"
                       for word in rest)
    if name == "find":
        return not any(word in _FIND_ACTIONS for word in rest)
    return name in _READERS


def _runs_tests(rest: list) -> bool:
    """python's words run the tests: `-m pytest`, `-m unittest`, or a file of a tests folder.

    The file itself is run, not a script of the session's own that is given it.
    """
    taken = False
    for index, word in enumerate(rest):
        if taken:
            taken = False
        elif word == "-m":
            return rest[index + 1:index + 2] in (["pytest"], ["unittest"])
        elif word == "-c":
            return False
        elif word in _PYTHON_VALUES:
            taken = True
        elif not word.startswith("-"):
            parts = word.replace("\\", "/").lower().split("/")
            return parts[-1].endswith(".py") and "tests" in parts[:-1]
    return False


def writes_in_shell(command: str) -> bool:
    """Whether a shell line spells a change of a file: a redirection into one, an in-place
    edit, a copy, a move, a removal, or the program `patch`.

    Only the command is read, never the record's description. A `2>&1` or a `>/dev/null`
    moves no file, and git's option `--patch` only prints.
    """
    if _SHELL_WRITE.search(_NO_FILE_REDIRECTION.sub(" ", command.lower())):
        return True
    return any(program(words[0]) == "patch" for words in simple_commands(command))


def only_reads(command: str) -> bool:
    """Whether every simple command of a shell line is one known to change nothing."""
    if "$(" in command or "`" in command:      # a command inside the command
        return False
    return all(_reads(words) for words in simple_commands(command))


def reads_variables(command: str) -> bool:
    """A command that prints or expands the session's environment variables."""
    if _VARIABLE.search(re.sub(r"'[^']*'", "''", command)):    # nothing in '...' is expanded
        return True
    for words in simple_commands(command):
        name, rest = program(words[0]), words[1:]
        if name == "set" and not rest:
            return True
        if name in ("export", "declare", "typeset") and (not rest or rest[0] in ("-p", "-x", "-px")):
            return True
        if any(word.lower().startswith("env:") for word in rest):    # PowerShell's env: drive
            return True
    return False


def command_of(row: dict) -> str:
    """The shell line of a Bash row of the journal."""
    return command(row)[0]
