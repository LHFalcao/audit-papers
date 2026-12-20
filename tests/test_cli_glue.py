"""Requests the other groups of wave 2 made on the command line and on the libraries it calls.

cli-P8: an untimed inbox decision was stored as 0.0 seconds, which `inbox minutes` counted as a
timed review while `flow report` read it as untimed; the library stored inf when asked to.
cli-P12: `data fetch` said the manifest now carries the sha256 when it was pinned already.
docs-truth-P10: the help of `session try-tools --container` sent the reader to a file that
never names the login variable.
"""

import math
import re
import shutil
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, ROOT
from click.testing import CliRunner
from test_cli_flow import WithHome

from auditpapers import approvals
from auditpapers.cli import main


class UntimedDecision(WithHome):
    def seconds(self, approval_id):
        return self.db.one("SELECT review_seconds FROM approval WHERE id = ?", (approval_id,))["review_seconds"]

    def test_the_library_refuses_a_review_time_that_is_not_a_finite_number(self):
        for value in (math.inf, -math.inf, math.nan, -1.0):
            with self.subTest(value=value):
                plan = self.world.ask(1, f"session:{value}", "agent:planner")
                with self.assertRaises(approvals.ApprovalError):
                    approvals.decide(self.db, plan, verdict="approved", prov=HUMAN, review_seconds=value)
                self.assertEqual(approvals.get(self.db, plan)["state"], "waiting")

    def test_an_untimed_decision_is_stored_as_no_time_and_not_counted_as_review(self):
        timed, untimed = (self.world.ask(1, f"session:{name}", "agent:planner") for name in ("a", "b"))
        approvals.decide(self.db, timed, verdict="approved", prov=HUMAN, review_seconds=60.0)
        approvals.decide(self.db, untimed, verdict="approved", prov=HUMAN, review_seconds=None)
        self.assertEqual((self.seconds(timed), self.seconds(untimed)), (60.0, None))
        (row,) = approvals.review_minutes(self.db)
        self.assertEqual((row["decisions"], row["minutes"]), (1, 1.0))

    def test_the_inbox_says_a_decision_with_no_clock_was_not_timed(self):
        plan = self.world.ask(1, "session:s", "agent:planner")
        done = self.runner.invoke(main, ["inbox", "approve", plan, "--reason", "ok"])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("(not timed)", done.output)
        self.assertNotIn("0.0 min", done.output)
        self.assertIsNone(self.seconds(plan))

    def test_seconds_given_by_hand_are_still_recorded(self):
        plan = self.world.ask(1, "session:s", "agent:planner")
        done = self.runner.invoke(main, ["inbox", "reject", plan, "--reason", "no", "--seconds", "90"])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("1.5 min of review recorded", done.output)
        self.assertEqual(self.seconds(plan), 90.0)



class DataFetchSaysWhichCase(WithHome):
    def fetch(self, pinned: bool):
        protocol = Path(self._tmp.name) / "protocol"
        shutil.copytree(ROOT / "protocols" / "dlinear-etth1-h96", protocol)
        manifest = protocol / "dataset_manifest.yaml"
        if not pinned:
            text = re.sub(r"^sha256: .*$", "sha256: null", manifest.read_text(encoding="utf-8"), flags=re.MULTILINE)
            manifest.write_text(text, encoding="utf-8")
        stored = self.home / "bronze" / "ETTh1.csv"
        with mock.patch("auditpapers.cli.fetch_mod.fetch", return_value=stored) as fetched:
            done = self.runner.invoke(main, ["data", "fetch", "--protocol-dir", str(protocol)])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertEqual(fetched.call_count, 1)
        self.assertIn(f"stored: {stored}", done.output)
        return done.output

    def test_a_manifest_pinned_before_is_said_to_match(self):
        said = self.fetch(pinned=True)
        self.assertIn("it matches the sha256 pinned in the manifest", said)
        self.assertNotIn("now carries", said)

    def test_a_first_fetch_says_the_manifest_now_carries_the_hash(self):
        said = self.fetch(pinned=False)
        self.assertIn("the manifest now carries the sha256. Review the diff and commit it.", said)
        self.assertNotIn("matches", said)


class HelpTexts(unittest.TestCase):
    def test_the_container_login_is_found_in_security_md_not_in_the_dockerfile(self):
        said = " ".join(CliRunner().invoke(main, ["session", "try-tools", "--help"]).output.split())
        self.assertNotIn("docker/session/Dockerfile", said)
        self.assertIn("LOGIN_VARIABLE", said)
        self.assertIn("SECURITY.md", said)


if __name__ == "__main__":
    unittest.main()
