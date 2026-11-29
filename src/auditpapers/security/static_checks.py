"""Static checks for generated experiment code.

A deny-list of imports and calls that experiment code has no reason to use:
network access, process spawning, dynamic code execution, deserialization of
arbitrary objects and destructive file operations. It also flags code that
re-implements a deterministic tool (metrics, hashing) instead of calling it.

This is an extra layer. Generated code still runs only inside the sandbox.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass

FORBIDDEN_IMPORTS = {
    "socket", "ssl", "http", "urllib", "requests", "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib",
    "paramiko", "subprocess", "pty", "ctypes", "multiprocessing.connection", "webbrowser", "pickle",
    "marshal", "shelve", "importlib", "runpy", "kaggle", "boto3", "google.cloud",
}
FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "os.system", "os.popen", "os.execv", "os.execve", "os.spawnl",
    "os.remove", "os.unlink", "os.rmdir", "shutil.rmtree", "os.environ.get", "os.getenv", "os.putenv",
    "os.chmod", "os.chown", "open_connection",
}
REIMPLEMENTED_TOOLS = {"mse", "mae", "rmse", "smape", "mase", "sha256", "sha256_file", "hash_file"}


@dataclass(frozen=True)
class StaticFinding:
    kind: str
    line: int
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _forbidden_module(name: str) -> bool:
    return any(name == item or name.startswith(item + ".") for item in FORBIDDEN_IMPORTS)


def check_code(code: str) -> list[StaticFinding]:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [StaticFinding("syntax", error.lineno or 0, f"code does not parse: {error.msg}")]
    found: list[StaticFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _forbidden_module(alias.name):
                    found.append(StaticFinding("forbidden_import", node.lineno, f"import of '{alias.name}' is not allowed"))
        elif isinstance(node, ast.ImportFrom):
            if node.module and _forbidden_module(node.module):
                found.append(StaticFinding("forbidden_import", node.lineno, f"import from '{node.module}' is not allowed"))
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name in FORBIDDEN_CALLS or name.split(".")[-1] in ("eval", "exec", "__import__"):
                found.append(StaticFinding("forbidden_call", node.lineno, f"call to '{name}' is not allowed"))
        elif isinstance(node, ast.Subscript) and _dotted(node.value) == "os.environ":
            found.append(StaticFinding("forbidden_call", node.lineno, "reading os.environ is not allowed"))
        elif isinstance(node, ast.FunctionDef) and node.name.lower() in REIMPLEMENTED_TOOLS:
            found.append(StaticFinding(
                "reimplemented_tool", node.lineno,
                f"'{node.name}' re-implements a deterministic tool; call auditpapers.metrics / auditpapers.hashing",
            ))
    return sorted(found, key=lambda f: (f.line, f.kind))
