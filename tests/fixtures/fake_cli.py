"""Stand-in for a vendor CLI, driven by files in the directory named by FAKE_CLI_DIR.

It records how it was called (arguments, standard input, working directory and what
that directory holds, the schema file it was pointed at) in `record.json`, then plays
back what the test scripted: `stdout.txt`, `stderr.txt`, `exit.txt`, `sleep.txt`, and
`answer.txt` (written to the path given with --output-last-message).
"""

import json
import os
import sys
import time
from pathlib import Path


def _after(flag: str) -> str | None:
    argv = sys.argv[1:]
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def main() -> int:
    home = Path(os.environ["FAKE_CLI_DIR"])
    schema_path = _after("--output-schema")
    record = {
        "argv": sys.argv[1:],
        "stdin": sys.stdin.read(),
        "cwd": os.getcwd(),
        "cwd_listing": sorted(os.listdir(".")),
        "schema_file": Path(schema_path).read_text(encoding="utf-8") if schema_path else None,
    }
    (home / "record.json").write_text(json.dumps(record), encoding="utf-8")

    def scripted(name: str, default: str = "") -> str:
        path = home / name
        return path.read_text(encoding="utf-8") if path.is_file() else default

    time.sleep(float(scripted("sleep.txt", "0")))
    answer_path = _after("--output-last-message")
    if answer_path and (home / "answer.txt").is_file():
        Path(answer_path).write_text(scripted("answer.txt"), encoding="utf-8")
    sys.stdout.write(scripted("stdout.txt"))
    sys.stderr.write(scripted("stderr.txt"))
    return int(scripted("exit.txt", "0"))


if __name__ == "__main__":
    sys.exit(main())
