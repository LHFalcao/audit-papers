"""The published documents say what the code and the records say: counts, what ran, what is read.

Each test reads a sentence the README, SECURITY.md, AGENTS.md or .env.example states as current and
checks it against the code or a tracked record (review of 2026-12-14, docs-truth P4 to P10). A
sentence dated in the past is history and is not tested here.
"""

import ast
import re
import unittest

import yaml
from _util import ROOT

from auditpapers.tools import Registry, experiment, proposals

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def _number(word: str) -> int:
    return int(word) if word.isdigit() else WORDS[word.lower()]


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _bullet(text: str, opening: str) -> str:
    """One top-level bullet of a list, from its bold opening to the next bullet or heading."""
    start = text.index(f"- **{opening}")
    end = re.search(r"\n(?:- \*\*|#)", text[start + 1:])
    return text[start:start + 1 + end.start()] if end else text[start:]


def _flat(text: str) -> str:
    return " ".join(text.split())


class CurrentState(unittest.TestCase):
    def test_the_opening_box_does_not_deny_the_runs_with_real_models(self):
        """docs-truth-P4: the README reports real-model cycles and measures; the box said none ran."""
        box = _flat(" ".join(line.lstrip("> ") for line in _read("README.md").splitlines()
                             if line.startswith(">")))
        self.assertIn("Current state", box)
        self.assertNotIn("not against real models", box)
        self.assertIn("real models", box)
        self.assertIn("#verified-and-not-verified", box)


class Counts(unittest.TestCase):
    def test_the_tools_of_agent_sessions_are_counted_as_registered(self):
        """docs-truth-P8: read-and-compute tools and tools that change state, as the registry has them."""
        changing = set(proposals.register(Registry()).tools)
        reading = set(experiment.register().tools) - changing
        bullet = _flat(_bullet(_read("README.md"), "Tools for agent sessions"))
        stated = re.search(r"(\w+) read-and-compute tools", bullet)
        self.assertEqual(_number(stated.group(1)), len(reading), bullet[:120])
        stated = re.search(r"(\w+) tools change state", bullet)
        self.assertEqual(_number(stated.group(1)), len(changing))

    def test_the_development_split_is_counted_as_labelled(self):
        """docs-truth-P8: the scripts and planted bugs of the development split, from labels.yaml."""
        cases = yaml.safe_load(_read("benchmarks/reviewer_v0/labels.yaml"))["cases"]
        bugs = sum(len(case.get("bugs") or []) for case in cases)
        stated = re.search(r"now (\d+) scripts and (\d+) planted bugs", _flat(_read("README.md")))
        self.assertIsNotNone(stated, "the README does not state the current size of the development split")
        self.assertEqual((int(stated.group(1)), int(stated.group(2))), (len(cases), bugs))

    def test_the_literature_entry_counts_the_registry_clients(self):
        """docs-truth-P5: one client per module of registries/, and the flow that ran is not denied."""
        clients = [path for path in (ROOT / "src/auditpapers/registries").glob("*.py")
                   if path.stem not in ("__init__", "base")]
        bullet = _flat(_bullet(_read("README.md"), "Literature review"))
        stated = re.search(r"(\w+) registry clients", bullet)
        self.assertEqual(_number(stated.group(1)), len(clients))
        self.assertNotIn("Nothing downloads", bullet)
        self.assertNotIn("no review has been run", bullet)

    def test_the_layout_names_every_benchmark_and_example(self):
        """docs-truth-P8: the layout lists each folder of benchmarks/ and protocols/examples/."""
        text = _read("README.md")
        layout = text[text.index("## Layout"):text.index("## Credits")]
        for folder in [*(ROOT / "benchmarks").iterdir(), *(ROOT / "protocols/examples").iterdir()]:
            if folder.is_dir():
                self.assertIn(folder.name, layout, f"the layout does not name {folder.name}")


class Adapters(unittest.TestCase):
    def test_security_says_what_ran_through_the_cli_adapters(self):
        """docs-truth-P6: the CLI adapters carried the real cycles, measures and the literature flow."""
        limits = _flat(_read("SECURITY.md").split("## Known limits", 1)[1].split("##", 1)[0])
        self.assertNotIn("each answered one real question", limits)
        for date in ("2026-12-06", "2026-12-07"):
            self.assertIn(date, limits)
        self.assertIn("gateway adapter", limits)


class Skill(unittest.TestCase):
    def test_agents_md_does_not_say_a_client_loads_the_skill(self):
        """docs-truth-P7: nothing loads skills/; AGENTS.md said the skill serves both clients."""
        agents = _flat(_read("AGENTS.md"))
        self.assertNotIn("serves both clients", agents)
        self.assertIn("roles/programmer.yaml", agents)

    def test_the_skill_describes_the_make_model_contract(self):
        """docs-truth-P7: the agent writes a model; the harness prepares windows and writes the table."""
        skill = _read("skills/auditpapers-experiment/SKILL.md")
        self.assertIn("make_model(lookback, horizon, channels, seed)", skill)
        for replaced in ("windows.prepare", "predictions_frame", "leakage.run_all", "write_table"):
            self.assertNotIn(replaced, skill)


# Variables the code reads that are not the owner's to set: the job's own (set by the project's wrappers
# for the job), the operating system's, and the `docker` program's own, passed on to it as they are.
NOT_THE_OWNERS = re.compile(r"AP_[A-Z_]+|CUBLAS_WORKSPACE_CONFIG|DOCKER_[A-Z_]+|PATH|PATHEXT|SYSTEMROOT|TEMP|TMP"
                            r"|HOME|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA")


def _string(node, constants: dict):
    """The string a node stands for: a literal, a sum of literals, or the name of a string constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _string(node.left, constants), _string(node.right, constants)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.Attribute):                  # openalex.KEY_ENV, self.api_key_env
        return constants.get(node.attr)
    return None


def _strings(node, constants: dict) -> list[str]:
    """The strings a tuple or list stands for, a literal one or a constant."""
    if isinstance(node, ast.Name) and isinstance(constants.get(node.id), tuple):
        return list(constants[node.id])
    if isinstance(node, (ast.Tuple, ast.List)):
        return [value for value in (_string(item, constants) for item in node.elts) if value is not None]
    return []


def _environ(node) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "environ"
            and isinstance(node.value, ast.Name) and node.value.id == "os")


def _argument(node):
    """The node naming the variable, when the node reads one from os.environ."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        function = node.func
        if (function.attr == "get" and _environ(function.value)) or (
                function.attr == "getenv" and isinstance(function.value, ast.Name) and function.value.id == "os"):
            return node.args[0] if node.args else None
    if isinstance(node, ast.Subscript) and _environ(node.value):
        return node.slice
    if isinstance(node, ast.Compare) and any(_environ(other) for other in node.comparators):
        return node.left
    return None


def variables_read(sources: dict[str, str]) -> dict[str, set[str]]:
    """Every variable the given modules read from the environment, with the modules that read it.

    Read means os.environ.get(...), os.getenv(...), os.environ[...] or `... in os.environ`, with a
    literal name, a string constant of a module or a class (`KEY_ENV`, `api_key_env`), or the loop
    name of a comprehension over a tuple of names (`for name in _PASSED_ON`). A name that is computed
    at run time is not seen.
    """
    trees = {path: ast.parse(text) for path, text in sources.items()}
    constants: dict = {}
    bodies = [tree.body for tree in trees.values()]
    bodies += [node.body for tree in trees.values() for node in tree.body if isinstance(node, ast.ClassDef)]
    for _ in range(2):                         # twice, so that a tuple may name a constant of another module
        for body in bodies:
            for node in body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if len(targets) == 1 and isinstance(targets[0], ast.Name):
                        value = _string(node.value, constants)
                        if value is None and isinstance(node.value, ast.Tuple):
                            value = tuple(_strings(node.value, constants)) or None
                        if value is not None:
                            constants[targets[0].id] = value
    found: dict[str, set[str]] = {}
    for path, tree in trees.items():
        seen = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            loops = {generator.target.id: _strings(generator.iter, constants) for generator in node.generators
                     if isinstance(generator.target, ast.Name)}
            for inner in ast.walk(node):
                argument = _argument(inner)
                if isinstance(argument, ast.Name) and argument.id in loops:
                    seen.add(id(inner))
                    for name in loops[argument.id]:
                        found.setdefault(name, set()).add(path)
        for node in ast.walk(tree):
            argument = _argument(node)
            if argument is None or id(node) in seen:
                continue
            name = _string(argument, constants)
            if name is not None:
                found.setdefault(name, set()).add(path)
    return found


class Variables(unittest.TestCase):
    def setUp(self):
        self.read = variables_read({str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
                                    for path in sorted((ROOT / "src" / "auditpapers").rglob("*.py"))})

    def test_every_variable_the_code_reads_is_documented(self):
        """docs-truth-P10, opportunity O6: every variable the code reads is in .env.example, README or SECURITY.

        The names are found in the code (docs-check-2: a fixed list of four names missed every
        variable added later), so a variable read by new code fails here until it is documented.
        """
        documents = _read(".env.example") + _read("README.md") + _read("SECURITY.md")
        for name in ("AUDITPAPERS_HUMAN", "AUDITPAPERS_HOLDOUT_DIR", "AUDITPAPERS_HOME", "OPENALEX_API_KEY",
                     "LITELLM_API_KEY", "KAGGLE_CONFIG_DIR", "KAGGLE_API_" + "TOKEN", "CLAUDE_CODE_OAUTH_" + "TOKEN"):
            self.assertIn(name, self.read, f"the scan no longer sees {name}: the scan or the code changed")
        missing = sorted(f"{name} (read by {', '.join(sorted(modules))})" for name, modules in self.read.items()
                         if not NOT_THE_OWNERS.fullmatch(name) and name not in documents)
        self.assertEqual(missing, [])

    def test_the_scan_sees_a_variable_new_code_reads(self):
        """The scan finds a name however the code spells the read; the old fixed list could not."""
        planted = {"a.py": 'import os\nKEY_ENV = "NEW_" + "KEY"\nx = os.environ.get(KEY_ENV)\n',
                   "b.py": 'import os\nNAMES = ("ONE_NAME", "TWO_NAME")\n'
                           'y = {n: os.environ[n] for n in NAMES if n in os.environ}\nz = os.getenv("THIRD")\n',
                   "c.py": 'import os\nclass P:\n    url_env: str = "FOURTH"\n'
                           '    def f(self):\n        return os.environ.get(self.url_env)\n'}
        self.assertEqual(sorted(variables_read(planted)), ["FOURTH", "NEW_KEY", "ONE_NAME", "THIRD", "TWO_NAME"])

    def test_the_human_actor_is_documented_as_a_role(self):
        """AGENTS.md rule 10: the human actor is a role such as human:owner, never a person's name."""
        example = _read(".env.example")
        self.assertRegex(example, r"#\s*AUDITPAPERS_HUMAN=human:owner")


if __name__ == "__main__":
    unittest.main()
