"""The gates of the build: what CI runs, what AGENTS.md and the README tell a reader to run,
and what SECURITY.md says of the build's supply chain.

The workflow is read as YAML, so a step that is commented out or disabled does not count as
a gate (tests-suite-P10: a plain search of the text passed with every gate commented out).
"""

import re
import unittest

import click
import yaml
from _util import ROOT

from auditpapers import agentrun
from auditpapers.cli import main

CI = ROOT / ".github" / "workflows" / "ci.yml"
PRE_COMMIT = ROOT / ".pre-commit-config.yaml"
# Each gate, and what one active `run` step of CI must contain for it.
GATES = {
    "unittest": "python -m unittest discover -s tests -t tests",
    "pytest": "python -m pytest",
    "ruff": "ruff check src tests",
    "bandit": "bandit -c pyproject.toml -r src",
    "red team": "auditpapers redteam run --fail-on-regression",
    "reviewer benchmark": "auditpapers review benchmark --fail-on-regression",
    "pilot smoke": "pilot run --smoke",
}
DISABLED = (False, "false", "${{ false }}")
FULL_SHA = re.compile(r"@[0-9a-f]{40}$")
ROW = re.compile(r"^\| (`auditpapers [^|]*)\|", re.MULTILINE)


def _jobs(text: str) -> list[dict]:
    """The jobs of a workflow that can run (a job whose `if` is false cannot)."""
    workflow = yaml.safe_load(text) or {}
    return [job for job in (workflow.get("jobs") or {}).values() if job.get("if") not in DISABLED]


def _steps(text: str) -> list[dict]:
    return [step for job in _jobs(text) for step in job.get("steps") or [] if step.get("if") not in DISABLED]


def active_runs(text: str) -> list[str]:
    """The shell lines of every step that can run, joined by step."""
    return [" ".join(str(step["run"]).split()) for step in _steps(text) if "run" in step]


def actions(text: str) -> list[dict]:
    """Every action a step that can run uses."""
    return [step for step in _steps(text) if "uses" in step]


def missing_gates(text: str) -> list[str]:
    runs = active_runs(text)
    return [gate for gate, command in GATES.items() if not any(command in run for run in runs)]


def agents_commands() -> list[str]:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    block = text.split("## Commands", 1)[1].split("```")[1]
    return [line.strip() for line in block.splitlines() if line.strip()]


def _leaf(words: list[str]) -> tuple[click.Command, list[str]]:
    node = main
    for at, word in enumerate(words):
        if not isinstance(node, click.Group):
            return node, words[at:]
        node = node.commands[word]
    return node, []


def row_commands(text: str) -> list[str]:
    """Every command the first cell of each table row shows, written out from `auditpapers` on.

    A later command of a cell is written from its group (`session try-tools --workspace <dir>`),
    or is only the last word, standing for a sibling of the command before it (`charter show` /
    `sign`).
    """
    commands = []
    for cell in ROW.findall(text):
        before: list[str] = []
        for span in re.findall(r"`([^`]+)`", cell):
            words = span.split()
            if words[0] == "auditpapers":
                words = words[1:]
            elif words[0] not in main.commands and before:
                words = before[:-1] + words
            commands.append(" ".join(words))
            before = _path(words)
    return commands


def _path(words: list[str]) -> list[str]:
    """The words of a command that name it, up to its first option or placeholder."""
    path = []
    for word in words:
        if not re.fullmatch(r"[a-z][a-z-]*", word):
            break
        path.append(word)
    return path


def lacking_options(text: str) -> list[str]:
    """The required options a command of the table shows a placeholder for but leaves out."""
    lacking = []
    for entry in row_commands(text):
        if "<" not in entry:
            continue
        command, _ = _leaf(_path(entry.split()))
        if isinstance(command, click.Group):
            continue
        lacking += [f"`auditpapers {entry}` lacks {parameter.opts[0]}" for parameter in command.params
                    if isinstance(parameter, click.Option) and parameter.required
                    and parameter.opts[0] not in entry]
    return lacking


class Workflow(unittest.TestCase):
    def setUp(self):
        self.ci = CI.read_text(encoding="utf-8")

    def test_every_gate_is_an_active_step(self):
        self.assertEqual(missing_gates(self.ci), [])

    def test_a_commented_or_disabled_step_is_no_gate(self):
        commented = self.ci.replace("      - run: uv run bandit", "      # - run: uv run bandit")
        disabled = commented.replace("      - run: uv run ruff check src tests",
                                     "      - if: false\n        run: uv run ruff check src tests")
        self.assertNotEqual(disabled, self.ci)
        self.assertEqual(missing_gates(disabled), ["ruff", "bandit"])
        # The plain search of the text, which this replaces, still found both names.
        for name in ("ruff", "bandit"):
            self.assertIn(name, disabled)

    def test_gitleaks_scans_the_whole_history(self):
        for job in _jobs(self.ci):
            steps = job.get("steps") or []
            if any(str(step.get("uses", "")).startswith("gitleaks/gitleaks-action@") for step in steps):
                checkout = next(step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@"))
                self.assertEqual((checkout.get("with") or {}).get("fetch-depth"), 0)
                return
        self.fail("no job of CI uses the gitleaks action")

    def test_every_command_agents_md_names_is_a_ci_gate(self):
        """tests-suite-G3: what AGENTS.md tells an agent to run is checked by CI too."""
        runs = active_runs(self.ci)
        for command in agents_commands():
            words = command.split()
            while words and words[0] in ("uv", "run", "--locked", "auditpapers"):
                words = words[1:]
            core = " ".join(words)
            self.assertTrue(any(core in run for run in runs), f"AGENTS.md names '{command}', CI does not run it")

    def test_uv_is_pinned_by_version(self):
        setup = [step for step in actions(self.ci) if str(step["uses"]).startswith("astral-sh/setup-uv@")]
        self.assertTrue(setup)
        for step in setup:
            self.assertRegex(str((step.get("with") or {}).get("version", "")), r"^\d+\.\d+\.\d+$")


class SupplyChain(unittest.TestCase):
    def setUp(self):
        self.ci = CI.read_text(encoding="utf-8")
        self.security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")

    def test_an_action_pinned_by_tag_is_disclosed(self):
        for step in actions(self.ci):
            if not FULL_SHA.search(step["uses"]):
                name = step["uses"].split("@", 1)[0]
                self.assertTrue(f"`{name}`" in self.security, f"{step['uses']} is pinned by tag; SECURITY.md does not say so")

    def test_security_says_where_semgrep_runs(self):
        hooks = PRE_COMMIT.read_text(encoding="utf-8") if PRE_COMMIT.is_file() else ""
        self.assertTrue(".semgrep/experiment-code.yml" in self.security, "SECURITY.md never names the semgrep rules")
        if not any("semgrep" in run for run in active_runs(self.ci)) and "semgrep" not in hooks:
            self.assertTrue("in no workflow and no hook" in " ".join(self.security.split()),
                            "SECURITY.md does not say that semgrep runs in no workflow and no hook")

    def test_the_scanners_narrowing_is_disclosed(self):
        text = " ".join(self.security.split())
        for words in ("allow-lists all of `tests/` and `src/auditpapers/redteam/`", "Bandit skips `tests` and `benchmarks`"):
            self.assertTrue(words in text, f"SECURITY.md does not say: {words}")


class Readme(unittest.TestCase):
    def setUp(self):
        self.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_the_readme_says_how_to_build_the_job_image(self):
        """executors-G3: a missing image spends the planned runs of a study."""
        build = f"docker build -t {agentrun.JOB_IMAGE} ."
        self.assertTrue(build in self.readme, f"README never says: {build}")

    def test_the_scratch_rule_says_what_it_refuses(self):
        """cli-P2/P12: the study commands check what AUDITPAPERS_HOME names, and the database URL."""
        sentence = next(line for line in self.readme.split("\n\n") if "All four commands" in line)
        for words in ("main home", "AUDITPAPERS_DB_URL"):
            self.assertTrue(words in " ".join(sentence.split()), f"the scratch rule does not mention {words}")

    def test_a_row_of_the_command_table_gives_the_required_options(self):
        """cli-P12: `metrics recompute <run>` without --project is a usage error.

        A row that shows a placeholder (`<run>`) shows how to call the command, so it gives
        every option the command requires. A row that only names commands (`charter show` /
        `sign`) is a summary and is left alone.
        """
        self.assertEqual(lacking_options(self.readme), [])

    def test_every_command_of_a_cell_is_read(self):
        """docs-check-4: only the first command of a row was read; the later ones of a cell were not."""
        cell = ("| `auditpapers session doctor` / `session first-call --timeout <s>` / `try-limit` "
                "| what it does |\n")
        self.assertEqual(row_commands(cell), ["session doctor", "session first-call --timeout <s>",
                                              "session try-limit"])
        self.assertEqual(lacking_options(cell),
                         ["`auditpapers session first-call --timeout <s>` lacks --provider"])
        self.assertIn("session try-tools --workspace <dir>", row_commands(self.readme))


if __name__ == "__main__":
    unittest.main()
