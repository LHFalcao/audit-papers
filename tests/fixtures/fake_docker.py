"""Stand-in for the `docker` program, for the two commands a session uses.

    run ... IMAGE claude <arguments>   starts the stand-in harness (fake_cli.py) the way a
                                       container would: in the folder mounted at the
                                       working directory, with only the environment
                                       variables named with --env, and with paths under a
                                       mount translated to the folder mounted there;
    run --detach ... IMAGE node ...    (the proxy) is written down and answers at once;
    network ..., logs NAME, kill NAME  are written down; `logs` prints one proxy line.

Every call is appended to `docker.json` in the directory named by FAKE_CLI_DIR.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HARNESS = str(Path(__file__).with_name("fake_cli.py"))
_WITH_VALUE = {"--name", "--workdir", "--mount", "--cap-drop", "--security-opt",
               "--pids-limit", "--memory", "--cpus", "--network", "--env", "--user"}
# What a process needs to start at all on this machine; a container has its own.
_MACHINE = ("PATH", "PATHEXT", "SYSTEMROOT", "TEMP", "TMP", "FAKE_CLI_DIR", "PYTHONPATH")


def main() -> int:
    home = Path(os.environ["FAKE_CLI_DIR"])
    log = home / "docker.json"
    seen = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else []
    argv = sys.argv[1:]
    seen.append({"argv": argv, "env_names": sorted(os.environ)})
    log.write_text(json.dumps(seen), encoding="utf-8")
    if argv and argv[0] == "logs":
        sys.stdout.write("2026-01-01T00:00:00Z allow api.anthropic.com:443\n")
    if not argv or argv[0] != "run":
        return 0
    mounts, environment, workdir, position = {}, {}, None, 1
    while position < len(argv) and argv[position].startswith("--"):
        flag = argv[position]
        if flag not in _WITH_VALUE:
            position += 1
            continue
        value = argv[position + 1]
        position += 2
        if flag == "--mount":
            fields = dict(part.split("=", 1) for part in value.split(",") if "=" in part)
            mounts[fields["dst"]] = fields["src"]
        elif flag == "--workdir":
            workdir = value
        elif flag == "--env":
            name, given, text = value.partition("=")
            if given:
                environment[name] = text
            elif name in os.environ:
                environment[name] = os.environ[name]
    command = argv[position + 1:]                      # after the image
    if not command:
        return 125
    if command[0] != "claude":
        return 0                                       # the proxy: nothing to stand in for

    def translated(word: str) -> str:
        for inside, outside in mounts.items():
            if word == inside or word.startswith(inside + "/"):
                return str(Path(outside) / word[len(inside):].lstrip("/"))
        return word

    for name in _MACHINE:
        if name in os.environ:
            environment.setdefault(name, os.environ[name])
    done = subprocess.run([sys.executable, HARNESS, *(translated(word) for word in command[1:])],
                          stdin=sys.stdin, env=environment, cwd=translated(workdir or "/"),
                          check=False)
    return done.returncode


if __name__ == "__main__":
    sys.exit(main())
