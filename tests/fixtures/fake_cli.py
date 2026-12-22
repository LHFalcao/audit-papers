"""Stand-in for a vendor CLI, driven by files in the directory named by FAKE_CLI_DIR.

It records how it was called (arguments, standard input, working directory and what
that directory holds, the schema file it was pointed at, and the files given with
--settings and --json-schema where those are paths) in `record.json`, then plays
back what the test scripted: `stdout.txt`, `stderr.txt`, `exit.txt`, `sleep.txt`, and
`answer.txt` (written to the path given with --output-last-message).

Two more things make it stand in for a harness that runs a session:

  --version     prints `version.txt` (default "2.1.400 (Claude Code)") and exits, leaving
                no record;
  events.json   a list of tool calls. For each one the stand-in runs the PreToolUse
                command found in the settings file it was given with --settings, exactly
                as written there, and, when that allows the call, the PostToolUse
                command. The exit codes go into the record as `hook_codes`. An entry
                of type `http` is posted to its address instead, with the variables it
                is allowed to use filled into its headers: a "deny" in the answer, or a
                request that fails where the entry says a failure blocks, counts as 2.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _after(flag: str) -> str | None:
    argv = sys.argv[1:]
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def _post(entry: dict, payload: bytes) -> int:
    """Send a hook event to an HTTP entry. 0 lets the call go on, 2 stops it."""
    headers = {"Content-Type": "application/json"}
    for name, value in entry.get("headers", {}).items():
        for variable in entry.get("allowedEnvVars", []):
            value = value.replace("$" + variable, os.environ.get(variable, ""))
        headers[name] = value
    request = urllib.request.Request(entry["url"], data=payload, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8") or "{}")
    except (urllib.error.URLError, OSError, ValueError):
        return 2 if entry.get("onFailure") == "block" else 0
    decision = body.get("hookSpecificOutput", {}).get("permissionDecision")
    return 2 if decision == "deny" else 0


def _play_hooks(home: Path, settings_path: str) -> list:
    """Run the hook commands of the settings file for each scripted tool call."""
    hooks = json.loads(Path(settings_path).read_text(encoding="utf-8"))["hooks"]
    codes = []
    for number, call in enumerate(json.loads((home / "events.json").read_text(encoding="utf-8"))):
        event = json.dumps({"tool_use_id": f"toolu_{number}", **call}).encode("utf-8")

        def run(name: str, payload: bytes = event) -> int:
            entry = hooks[name][0]["hooks"][0]
            if entry["type"] == "http":
                return _post(entry, payload)
            return subprocess.run([entry["command"], *entry["args"]], input=payload,
                                  capture_output=True, check=False).returncode

        code = run("PreToolUse")
        codes.append(code)
        if code == 0:
            run("PostToolUse")
    return codes


def _file(given: str | None) -> str | None:
    """The text of a file an option names; None when the option is absent or carries no path."""
    try:
        return Path(given).read_text(encoding="utf-8") if given and Path(given).is_file() else None
    except (OSError, ValueError):
        return None


def main() -> int:
    home = Path(os.environ["FAKE_CLI_DIR"])

    def scripted(name: str, default: str = "") -> str:
        path = home / name
        return path.read_text(encoding="utf-8") if path.is_file() else default

    if "--version" in sys.argv[1:]:
        sys.stdout.write(scripted("version.txt", "2.1.400 (Claude Code)"))
        return 0
    schema_path = _after("--output-schema")
    record = {
        "argv": sys.argv[1:],
        "stdin": sys.stdin.read(),
        "cwd": os.getcwd(),
        "cwd_listing": sorted(os.listdir(".")),
        "schema_file": Path(schema_path).read_text(encoding="utf-8") if schema_path else None,
        "env_names": sorted(os.environ),
        "settings_file": _file(_after("--settings")),
        "json_schema_file": _file(_after("--json-schema")),
        "updater": os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE"),
    }
    settings_path = _after("--settings")
    if settings_path and (home / "events.json").is_file():
        record["hook_codes"] = _play_hooks(home, settings_path)
    (home / "record.json").write_text(json.dumps(record), encoding="utf-8")

    time.sleep(float(scripted("sleep.txt", "0")))
    answer_path = _after("--output-last-message")
    if answer_path and (home / "answer.txt").is_file():
        Path(answer_path).write_text(scripted("answer.txt"), encoding="utf-8")
    sys.stdout.write(scripted("stdout.txt"))
    sys.stderr.write(scripted("stderr.txt"))
    return int(scripted("exit.txt", "0"))


if __name__ == "__main__":
    sys.exit(main())
