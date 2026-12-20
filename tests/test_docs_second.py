"""Second pass on the documents of the docs group: sentences a reviewer found looser than the code."""

import re
import unittest

from _util import ROOT

from auditpapers.review import benchmark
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
               ("11.6%", "0.116 at 0.132 (H = 336)"))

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


if __name__ == "__main__":
    unittest.main()
