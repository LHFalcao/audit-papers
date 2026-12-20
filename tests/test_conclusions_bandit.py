"""The security gate of CI, run as a test: bandit on the source, with the project's settings.

CI runs `bandit -c pyproject.toml -r src -q` after the tests. A finding there keeps the build
red and skips the gates after it: one false positive in `conclude.py` did that for every push
(security-P14). Run here, the same finding shows in the suite before a push. A false positive
is marked where it is, `# nosec <id>` with its reason, as the rest of the source does. The test
is skipped where bandit is not installed (it is in the `dev` extra).

It sits with the tests of the conclusions because the finding that kept CI red was in
`conclude.py`. The test of the modules of the conclusions always runs. The test of the whole
source, as CI reads it, runs only when asked for (``AUDITPAPERS_BANDIT_ALL=1``): files outside
the conclusions still have findings to mark, and red by default it would fail the suite, which
CI runs first, and so skip every gate after it. CI's own bandit step stays the gate of the
whole source.
"""
import importlib.util
import json
import os
import subprocess
import sys
import unittest

from _util import ROOT

SETTINGS = ["-c", "pyproject.toml", "-q", "-f", "json"]


def findings(*paths: str) -> list[str]:
    """What bandit finds in ``paths`` (relative to the repository), one line per finding."""
    done = subprocess.run([sys.executable, "-m", "bandit", *SETTINGS, "-r", *paths], cwd=ROOT,
                          capture_output=True, text=True, timeout=600, check=False)
    try:
        report = json.loads(done.stdout)
    except ValueError as error:
        raise AssertionError(f"bandit did not report (exit {done.returncode}): {done.stderr[-2000:]}") from error
    errors = [f"{error['filename']}: {error['reason']}" for error in report["errors"]]
    return errors + [f"{found['filename']}:{found['line_number']} {found['test_id']} {found['issue_text']}"
                     for found in report["results"]]


@unittest.skipIf(importlib.util.find_spec("bandit") is None, "bandit is not installed (the dev extra)")
class TheGateOfCI(unittest.TestCase):
    def test_the_modules_of_the_conclusions_have_no_finding(self):
        said = findings(*(f"src/auditpapers/{name}.py"
                          for name in ("conclusions", "conclude", "rubric", "erroranalysis", "results_table")))
        self.assertEqual(said, [], "bandit finds:\n" + "\n".join(said))

    @unittest.skipUnless(os.environ.get("AUDITPAPERS_BANDIT_ALL") == "1",
                         "the whole source only when asked for: AUDITPAPERS_BANDIT_ALL=1")
    def test_the_source_has_no_finding_as_ci_reads_it(self):
        said = findings("src")
        self.assertEqual(said, [], "bandit, run as CI runs it, finds (a false positive is marked "
                                   "'# nosec <id>' with its reason):\n" + "\n".join(said))


if __name__ == "__main__":
    unittest.main()
