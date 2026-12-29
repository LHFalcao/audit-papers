"""Second pass on the documents of the docs group: sentences a reviewer found looser than the code."""

import re
import unittest

from _util import ROOT

from auditpapers import agentrun, extraction
from auditpapers.executors import local_docker
from auditpapers.review import benchmark
from auditpapers.session import container
from auditpapers.stats import dm


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _bullet(text: str, opening: str) -> str:
    """One top-level bullet of a list, from its bold opening to the next bullet or heading."""
    start = text.index(f"- **{opening}")
    end = re.search(r"\n(?:- \*\*|#)", text[start + 1:])
    return text[start:start + 1 + end.start()] if end else text[start:]


class Statistics(unittest.TestCase):
    """docs-check-1: stats/dm.py gives no threshold, and the test over-rejects at every horizon measured."""

    FIGURES = (("5.4%", "0.054 at (h-1)/n = 0.008 (H = 24)"),
               ("6.6%", "0.066 at 0.034 (H = 96)"),
               ("11.6%", "0.116 at 0.132 (H = 336)"),
               ("21.3%", "0.213 at 0.333 (H = 720)"))

    def setUp(self):
        self.bullet = _flat(_bullet(_read("README.md"), "Statistics."))

    def test_no_threshold_the_code_does_not_give(self):
        self.assertNotIn("above about 0.01", self.bullet)

    def test_the_rates_are_the_ones_stats_dm_records(self):
        doc = _flat(dm.__doc__)
        for written, recorded in self.FIGURES:
            with self.subTest(written=written):
                self.assertIn(recorded, doc, "stats/dm.py changed its figures: update this test and the README")
                self.assertIn(written, self.bullet)
        self.assertIn("every horizon measured", self.bullet)


class Skill(unittest.TestCase):
    """docs-check-5: the static checks read imports and calls; they cannot tell the target paper's code."""

    def test_the_static_checks_are_not_said_to_catch_the_paper_s_code(self):
        skill = _flat(_read("skills/auditpapers-experiment/SKILL.md"))
        self.assertNotIn("The static checks of gate 2 refuse a file that does", skill)
        sentence = skill[skill.index("The static checks of gate 2"):].split(";")[0]
        self.assertNotIn("target paper", sentence)
        self.assertIn("import", sentence)


class Holdout(unittest.TestCase):
    """docs-check-6: the reserved split's default folder is inside the project folder, git-ignored."""

    def test_the_default_folder_is_named_and_not_called_outside(self):
        default = benchmark.holdout_dir.__code__.co_consts
        self.assertIn("reviewer_holdout", default, "review/benchmark.py changed its default: update this test")
        self.assertIn("/private/", _read(".gitignore").split())
        lines = _read(".env.example").splitlines()
        at = next(n for n, line in enumerate(lines) if "AUDITPAPERS_HOLDOUT_DIR" in line)
        security = _flat(_read("SECURITY.md"))
        start = security.index("`AUDITPAPERS_HOLDOUT_DIR`")
        for name, said in ((".env.example", lines[at - 1]), ("SECURITY.md", security[start:start + 250])):
            with self.subTest(document=name):
                self.assertNotIn("outside the repository", said)
                self.assertIn("private/reviewer_holdout", said)


class SmokeRun(unittest.TestCase):
    """The README's smoke run section says where the smoke run records what it makes."""

    def test_the_smoke_run_says_it_records_in_the_home_it_is_run_on(self):
        """Final review R-0235: the smoke run was shown with no word that it writes its runs and claims into the protocol's project of the home it runs on."""
        readme = _read("README.md")
        start = readme.index("### The whole cycle in seconds")
        section = _flat(readme[start:readme.index("\n### ", start + 1)])
        self.assertIn("`pilot-synthetic`", section)
        self.assertIn("`AUDITPAPERS_HOME`", section)
        self.assertIn("`var`", section)
        self.assertIn("scratch folder", section)


class BeforeYouStart(unittest.TestCase):
    """The README says, before any command, which images the code runs and how each is made."""

    def test_every_image_the_code_runs_is_given_with_the_command_that_makes_it(self):
        """Final review R-0141: three of the four images were made nowhere before the commands that need them, and the escape tests were said to be skipped where they fail."""
        readme = _read("README.md")
        start = readme.index("## Before you start")
        section = readme[start:readme.index("\n## ", start + 1)]
        made = {local_docker.DEFAULT_IMAGE: f"docker pull {local_docker.DEFAULT_IMAGE}",
                agentrun.JOB_IMAGE: f"docker build -t {agentrun.JOB_IMAGE} .",
                extraction.IMAGE: f"docker build -t {extraction.IMAGE} docker/extract",
                container.IMAGE: f"docker build -t {container.IMAGE} docker/session"}
        for image, command in made.items():
            with self.subTest(image=image):
                self.assertIn(f"| `{image}` | `{command}` |", section)
        tests = _flat(readme[readme.index("## Tests"):readme.index("## Layout")])
        self.assertIn(f"`docker pull {local_docker.DEFAULT_IMAGE}`", tests)


class Layout(unittest.TestCase):
    """The README's Layout, where AGENTS.md sends a reader to find things, names every module."""

    def test_the_layout_names_every_module_and_package_of_the_source(self):
        """Final review R-0249: the Layout named 34 of 77 modules and none of the core (store, db, cli, approvals)."""
        readme = _read("README.md")
        layout = readme[readme.index("## Layout"):readme.index("## Credits")]
        named = set(re.findall(r"[\w.]+\.py|\w+/", layout))
        source = ROOT / "src" / "auditpapers"
        expected = {path.name for path in source.glob("*.py") if path.name != "__init__.py"}
        expected |= {f"{path.name}/" for path in source.iterdir() if (path / "__init__.py").is_file()}
        self.assertEqual(sorted(expected - named), [])


if __name__ == "__main__":
    unittest.main()
