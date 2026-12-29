"""Static checks for code an agent writes for an experiment.

Two layers, read from the text of a file:

- the lists: imports and calls that experiment code has no reason to use (network access,
  process spawning, dynamic code execution, deserialization of arbitrary objects, destructive
  file operations, the environment). Names are resolved through `import ... as`,
  `from ... import` and plain assignment, so that `from os import system` is read as
  `os.system`. They also flag code that re-implements a deterministic tool (metrics, hashing)
  instead of leaving it to the project.
- what a model file may use (the default, `imports=MODEL_IMPORTS`). A model is handed its
  arrays by the harness (ADR-028, agentjob.py): it needs numpy or torch, a few modules of plain
  Python and its own helper files beside it. Any other module of the standard library or of the
  environment is refused, and so is the project's own code, whose reference models and data
  generators are not for agents. A model reads and writes no file, and does not reach into the
  frames, the globals or the builtins of the process, nor from an object to its class, its
  bases or its module. The modules it may import hold other modules (`typing.sys`,
  `random._os`, `enum.sys`): those are refused as attributes too, and so is any private part
  (`_name`) of an imported module. The model's own attributes, private ones included, are its
  own.

Every caller today checks files an agent wrote for a model: code_propose (tools/proposals.py),
the reviewer's SEC001 (agents/reviewer.py), a study's agent-written model (design.py) and the
red-team battery. `imports=None` keeps the lists alone, for code that
is not a model.

This is a first layer and it can be gone around: a model of plain numpy that reads later windows
of a batch says nothing in its text, and a model that reaches an object of the process by a road
not named here passes. Known roads are kept in the evasion corpus of
tests/test_review_security.py. The boundary is the harness, which sends the test windows
one at a time, and the container the job runs in. Generated code still runs only there.
"""

from __future__ import annotations

import ast
import functools
import pkgutil
import sys
from dataclasses import asdict, dataclass

FORBIDDEN_IMPORTS = {
    "socket", "_socket", "ssl", "http", "urllib", "requests", "httpx", "aiohttp", "ftplib", "smtplib",
    "telnetlib", "paramiko", "subprocess", "_posixsubprocess", "asyncio.subprocess", "pty", "ctypes",
    "_ctypes", "multiprocessing", "webbrowser", "pickle", "marshal", "shelve", "importlib", "runpy",
    "kaggle", "boto3", "google.cloud", "numpy.ctypeslib", "numpy.f2py", "numpy.distutils", "torch.hub",
    "torch.utils.cpp_extension",
}
FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "os.system", "os.popen", "os.execv", "os.execve", "os.spawnl",
    "os.remove", "os.unlink", "os.rmdir", "shutil.rmtree", "os.environ.get", "os.getenv", "os.putenv",
    "os.chmod", "os.chown", "open_connection", "os.environ", "os.environb", "os.getenvb", "os.unsetenv",
    "os.fork", "os.forkpty", "os.kill", "os.killpg", "os.removedirs", "builtins.eval", "builtins.exec",
    "builtins.compile", "builtins.__import__",
}
# Families of os: every os.exec*, os.spawn* and os.posix_spawn*.
FORBIDDEN_FAMILIES = ("os.exec", "os.spawn", "os.posix_spawn")
REIMPLEMENTED_TOOLS = {"mse", "mae", "rmse", "smape", "mase", "sha256", "sha256_file", "hash_file",
                       "mean_squared_error", "mean_absolute_error", "root_mean_squared_error"}

# What a model file may import, besides its own helper files.
MODEL_IMPORTS = frozenset({
    "__future__", "abc", "collections", "copy", "dataclasses", "enum", "functools", "itertools", "math",
    "numbers", "random", "typing", "warnings", "numpy", "torch",
})
PROJECT = "auditpapers"
# What a model never needs: files (the harness hands it its arrays) and the process's own parts.
MODEL_FILE_ACCESS = {
    "numpy.load", "numpy.save", "numpy.savez", "numpy.savez_compressed", "numpy.savetxt", "numpy.loadtxt",
    "numpy.genfromtxt", "numpy.fromfile", "numpy.fromregex", "numpy.memmap", "numpy.DataSource",
    "numpy.lib.format", "numpy.lib.npyio", "torch.load", "torch.save", "torch.jit.load", "torch.package",
    "torch.serialization.load", "torch.serialization.save",
    "torch.ops.load_library", "torch.classes.load_library", "numpy.core.records", "numpy.rec",
}
MODEL_FORBIDDEN_BUILTINS = {"open", "globals", "locals", "vars", "breakpoint"}
MODEL_FORBIDDEN_NAMES = {"__builtins__", "__loader__", "__spec__", "__import__"}
MODEL_FORBIDDEN_ATTRIBUTES = {
    "__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__", "__getattribute__",
    "__loader__", "f_back", "f_locals", "f_globals", "f_builtins", "f_code", "tb_frame", "tb_next",
    "gi_frame", "cr_frame", "ag_frame", "_getframe", "_current_frames", "currentframe",
    # The way from any object to its class, its bases, its module or the builtins.
    "__dict__", "__class__", "__mro__", "__base__", "__bases__", "__self__", "__func__", "mro",
    # The import system, which holds the job's finder.
    "meta_path", "path_hooks", "path_importer_cache",
}
# Files, under the names numpy and torch give their readers wherever they are (`np.rec.fromfile`,
# `torch.UntypedStorage.from_file`).
MODEL_FILE_ATTRIBUTES = {"tofile", "fromfile", "from_file", "fromtextfile", "loadtxt", "genfromtxt",
                         "fromregex", "memmap", "open_memmap"}
# Modules that the modules a model may import hold as attributes (`typing.sys`, `random._os`,
# `enum.sys`): reached as an attribute, they are the import a model may not write.
MODEL_MODULE_ATTRIBUTES = {
    "sys", "_sys", "os", "_os", "posix", "nt", "builtins", "_builtins", "subprocess", "importlib",
    "_imp", "io", "_io", "pathlib", "shutil", "socket", "inspect", "gc", "ctypes", "pickle", "marshal",
    "runpy",
}
_ATTRIBUTE_FUNCTIONS = ("getattr", "setattr", "delattr", "hasattr")


@dataclass(frozen=True)
class StaticFinding:
    """One thing the checks refuse, with the line it is on.

    ``kind`` is one of ``syntax`` (the file does not parse), ``forbidden_import`` (a module the
    lists or the model rules refuse), ``reimplemented_tool`` (a function named like a tool the
    project already has) and ``forbidden_call``, which means a forbidden name, called, imported or
    merely mentioned: the message says which. The kinds are recorded as the category of a
    reviewer finding, so they are not renamed.
    """

    kind: str
    line: int
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _dotted(node: ast.AST) -> str:
    """`a.b.c` for a chain of names, '' for anything else (a call, a subscript)."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append(node.id)
    return ".".join(reversed(parts))


def _resolve(node: ast.AST, names: dict[str, str]) -> str:
    """The dotted name, with its first part read through the file's imports and assignments."""
    dotted = _dotted(node)
    if not dotted:
        return ""
    head, _, rest = dotted.partition(".")
    base = names.get(head, head)
    return f"{base}.{rest}" if rest else base


def _names(tree: ast.AST) -> dict[str, str]:
    """What each imported or assigned name of the file stands for: `o` -> `os`, `f` -> `os.system`."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                names[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if alias.name != "*":
                    names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    assigned = sorted((node for node in ast.walk(tree) if isinstance(node, ast.Assign)),
                      key=lambda node: (node.lineno, node.col_offset))
    for _ in range(3):                         # `a = os.system; b = a` needs a second pass
        for node in assigned:
            value = _resolve(node.value, names)
            if value:
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id != value:
                        names[target.id] = value
    return names


def _prefixes(name: str):
    parts = name.split(".")
    return (".".join(parts[:end]) for end in range(1, len(parts) + 1))


def _forbidden_module(name: str) -> bool:
    return any(prefix in FORBIDDEN_IMPORTS for prefix in _prefixes(name))


def _forbidden_name(name: str) -> str | None:
    """The forbidden call or name that ``name`` is, or begins with."""
    for prefix in _prefixes(name):
        if prefix in FORBIDDEN_CALLS or prefix.startswith(FORBIDDEN_FAMILIES):
            return prefix
    return None


def _file_access(name: str) -> str | None:
    for prefix in _prefixes(name):
        if prefix in MODEL_FILE_ACCESS:
            return prefix
    return None


def _private(name: str) -> bool:
    """A name a module keeps for itself (`_os`, `_private`), not a special one (`__version__`)."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _reaches(attribute: str, owner: str, allowed: frozenset[str]) -> str | None:
    """Why a model may not read ``attribute`` of ``owner`` (a resolved dotted name, or ''), or None.

    The modules a model may import hold other modules (`typing.sys`, `random._os`): what is
    refused as an import is refused as an attribute too, and so is a module's private part.
    """
    if attribute in MODEL_FORBIDDEN_ATTRIBUTES:
        return f"'{attribute}' reaches into the process: a model has no use for it"
    if attribute in MODEL_FILE_ATTRIBUTES:
        return f"a model reads and writes no file: the harness hands it its arrays ('{attribute}')"
    if attribute in MODEL_MODULE_ATTRIBUTES:
        return f"'{attribute}' is a module a model may not import, reached as an attribute"
    if _private(attribute) and owner.split(".")[0] in allowed:
        return f"'{owner}.{attribute}' is a private part of a module: a model has no use for it"
    return None


@functools.lru_cache(maxsize=1)
def _installed() -> frozenset[str]:
    """Top-level modules this Python can import from its paths (read, not imported)."""
    return frozenset(module.name for module in pkgutil.iter_modules())


def _model_import(name: str, allowed: frozenset[str]) -> str | None:
    """Why a model file may not import ``name``, or None. Unknown names are its own helpers.

    Known means known to the Python that runs this check, not to the image the job runs in: a
    module installed only in the image passes here as a helper file.
    """
    top = name.split(".")[0]
    if top == PROJECT:
        return f"'{name}' is the project's own code: a model may not import it"
    if _file_access(name):
        return f"a model reads and writes no file: the harness hands it its arrays ('{name}')"
    if top in allowed:
        return None
    if top in sys.stdlib_module_names or top in sys.builtin_module_names or top in _installed():
        return (f"a model may import {', '.join(sorted(allowed))} and its own helper files; "
                f"'{top}' is not among them")
    return None                                # a helper file beside the model


@dataclass(frozen=True)
class _Walk:
    """What every check of one file reads, and the set its findings go into.

    ``names`` resolves aliases (`_names`), ``imports`` is what a model may import (None: the
    lists alone), ``inner`` holds the ids of the nodes that are the head of an attribute chain,
    which the mention check reads once, as the whole chain, and ``called`` the ids of the nodes that
    are the callee of a call, which the message tells from a name that is only mentioned.
    """

    names: dict[str, str]
    imports: frozenset[str] | None
    inner: frozenset[int]
    called: frozenset[int]
    found: set[StaticFinding]

    @property
    def model(self) -> bool:
        return self.imports is not None

    def flag(self, kind: str, node: ast.AST, message: str) -> None:
        # A set: two checks that report the same thing on the same line give one finding.
        self.found.add(StaticFinding(kind, getattr(node, "lineno", 0), message))


def _check_imported(walk: _Walk, node: ast.AST, name: str) -> None:
    """The import of the module or name ``name`` by the statement ``node``."""
    if _forbidden_module(name):
        walk.flag("forbidden_import", node, f"import of '{name}' is not allowed")
    elif _forbidden_name(name):
        walk.flag("forbidden_call", node, f"import of '{name}' is not allowed")
    elif walk.model and (why := _model_import(name, walk.imports)):
        walk.flag("forbidden_import", node, why)


def _check_import(walk: _Walk, node: ast.Import | ast.ImportFrom) -> None:
    """An `import` or a `from ... import` statement."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            _check_imported(walk, node, alias.name)
        return
    if node.level:
        return                                 # `from . import helper`: the model's own files
    _check_imported(walk, node, node.module)
    for alias in node.names:
        if alias.name == "*":
            if walk.model:
                walk.flag("forbidden_import", node,
                          "wildcard import hides what is reached: a model names its imports")
            continue
        if not _forbidden_module(node.module):
            full = f"{node.module}.{alias.name}"
            if _forbidden_module(full) or _forbidden_name(full) or (walk.model and _file_access(full)):
                _check_imported(walk, node, full)
            elif walk.model and (why := _reaches(alias.name, node.module, walk.imports)):
                walk.flag("forbidden_call", node, why)


def _check_call(walk: _Walk, node: ast.Call) -> None:
    """A call: dynamic code, pickles, the builtins a model has no use for, a computed attribute."""
    func = node.func
    last = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    # A method named eval that is given nothing evaluates nothing: torch's `model.eval()`,
    # which the reviewer's checklist asks for (TS008). With an argument it is refused.
    bare_method = (last == "eval" and isinstance(func, ast.Attribute)
                   and not node.args and not node.keywords)
    # A plain `eval(...)` is also reported by the mention check, on purpose: this test reads the
    # callee as written, the mention check reads it through the aliases, where an `eval = len`
    # anywhere in the file would hide it. The set of findings keeps one of the two.
    if last in ("eval", "exec", "__import__") and not bare_method:
        walk.flag("forbidden_call", node, f"call to '{_dotted(func) or last}' is not allowed")
    for keyword in node.keywords:
        if keyword.arg == "allow_pickle" and not (
                isinstance(keyword.value, ast.Constant) and keyword.value.value is False):
            walk.flag("forbidden_call", node, "allow_pickle loads arbitrary objects: it is not allowed")
    if not (walk.model and isinstance(func, ast.Name)):
        return
    if func.id in MODEL_FORBIDDEN_BUILTINS:
        walk.flag("forbidden_call", node, f"a model has no use for '{func.id}()': the harness hands "
                                          f"it its arrays")
    if func.id in _ATTRIBUTE_FUNCTIONS:
        attribute = node.args[1] if len(node.args) > 1 else None
        if not (isinstance(attribute, ast.Constant) and isinstance(attribute.value, str)):
            walk.flag("forbidden_call", node, f"{func.id}() with a computed name hides what it "
                                              f"reaches: a model names its attributes")
        elif why := _reaches(attribute.value, _resolve(node.args[0], walk.names), walk.imports):
            walk.flag("forbidden_call", node, why)


def _check_definition(walk: _Walk, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
    """A function whose name is that of a deterministic tool of the project."""
    if node.name.lower() not in REIMPLEMENTED_TOOLS:
        return
    for_model = (f"'{node.name}' re-implements a deterministic tool: a model computes no metric; "
                 f"the harness scores the predictions")
    for_other = (f"'{node.name}' re-implements a deterministic tool; call auditpapers.metrics / "
                 f"auditpapers.hashing")
    walk.flag("reimplemented_tool", node, for_model if walk.model else for_other)


def _check_mention(walk: _Walk, node: ast.Attribute | ast.Name) -> None:
    """A name or an attribute read: what it resolves to through the aliases, and what it reaches."""
    if not isinstance(node.ctx, ast.Load):
        return
    if walk.model and isinstance(node, ast.Attribute) and (
            why := _reaches(node.attr, _resolve(node.value, walk.names), walk.imports)):
        walk.flag("forbidden_call", node, why)
    if walk.model and isinstance(node, ast.Name) and node.id in MODEL_FORBIDDEN_NAMES:
        walk.flag("forbidden_call", node, f"'{node.id}' reaches into the process: a model has no "
                                          f"use for it")
    if id(node) in walk.inner:
        return                                 # read once, as the whole chain
    name = _resolve(node, walk.names)
    if hit := _forbidden_name(name):
        if hit == "os.environ":
            why = "reading os.environ is not allowed"
        else:
            why = f"{'call to' if id(node) in walk.called else 'use of'} '{hit}' is not allowed"
        walk.flag("forbidden_call", node, why)
    elif walk.model and (hit := _file_access(name)):
        walk.flag("forbidden_call", node, f"a model reads and writes no file: the harness hands it "
                                          f"its arrays ('{hit}')")
    elif name and any("." in prefix and prefix in FORBIDDEN_IMPORTS for prefix in _prefixes(name)):
        # A dotted entry of the forbidden imports reached as an attribute of an allowed one
        # (`torch.hub.load`, `np.ctypeslib.load_library`): no import statement names it. A use
        # of a module whose own import is forbidden was flagged at that import.
        walk.flag("forbidden_call", node, f"'{name}' is of a module that is not allowed")


def check_code(code: str, *, imports: frozenset[str] | None = MODEL_IMPORTS) -> list[StaticFinding]:
    """The findings of the static checks on one file, sorted by line.

    ``imports`` is what a model file may import (the default: this is a model file). With None,
    only the lists are applied. The file is parsed once and walked once; each node goes to the
    check of its kind.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [StaticFinding("syntax", error.lineno or 0, f"code does not parse: {error.msg}")]
    except (RecursionError, MemoryError, ValueError) as error:
        # An expression nested too deep for the parser, or a null byte: not a file that can be checked.
        return [StaticFinding("syntax", 0, f"code cannot be parsed: {type(error).__name__}")]
    inner = frozenset(id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute))
    called = frozenset(id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call))
    walk = _Walk(names=_names(tree), imports=imports, inner=inner, called=called, found=set())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            _check_import(walk, node)
        elif isinstance(node, ast.Call):
            _check_call(walk, node)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            _check_definition(walk, node)
        elif isinstance(node, ast.Attribute | ast.Name):
            _check_mention(walk, node)
    return sorted(walk.found, key=lambda f: (f.line, f.kind, f.message))
