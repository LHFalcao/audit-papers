"""`study submit` says what holds for the request it found: sent now, waiting, or already decided.

walkthrough-P8: on a request the owner had already approved, the command said 'sent to gate 4'
and 'nothing was approved ... then decide', and `inbox approve` would then have failed.
"""

import os
import unittest
from unittest import mock

import test_study_submit
from _util import HUMAN
from click.testing import CliRunner
from test_conclude import CELLS, CORRECTOR

from auditpapers import approvals, conclude, invalidation
from auditpapers.cli import main
from auditpapers.db import connect


class Home(test_study_submit.World):
    """A made grid of a small study in a scratch home, and the study commands on it."""

    def setUp(self):
        super().setUp()
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        self.made()

    def call(self, command):
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            done = CliRunner().invoke(main, ["study", command, str(self.directory)])
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output


class SaysTheState(Home):
    def test_sent_now_and_then_waiting(self):
        self.call("conclude")
        first = self.call("submit")
        self.assertIn("4 claim(s) sent to gate 4", first)
        self.assertIn("nothing was approved", first)
        again = self.call("submit")
        self.assertNotIn("sent to gate 4", again)
        self.assertIn("4 claim(s) in the request already at gate 4", again)
        self.assertIn("sent before", again)
        self.assertIn("nothing was approved", again)

    def test_an_approved_request_says_who_decided_and_asks_nothing(self):
        self.call("conclude")
        self.call("submit")
        approval = self.approvals()[0]["id"]
        approvals.decide(self.db, approval, verdict="approved", prov=HUMAN, review_seconds=5, rationale="ok")
        row = approvals.get(self.db, approval)
        out = self.call("submit")
        self.assertNotIn("sent to gate 4", out)
        self.assertNotIn("nothing was approved", out)
        self.assertNotIn("inbox approve", out)
        self.assertIn(f"request {approval}  approved  sent before", out)
        self.assertIn(f"already approved by {HUMAN.actor} at {row['decided_at']}: nothing to decide", out)

    def test_a_rejected_request_says_so(self):
        self.call("conclude")
        self.call("submit")
        approval = self.approvals()[0]["id"]
        approvals.decide(self.db, approval, verdict="rejected", prov=HUMAN, review_seconds=5, rationale="no")
        out = self.call("submit")
        self.assertIn(f"already rejected by {HUMAN.actor}", out)
        self.assertNotIn("inbox approve", out)



class SaysWhatWentStale(Home):
    """W43 (seams-3): after a correction cancels the waiting request, a submit made before
    `study conclude` sends the untouched cells only, and says which claims it left out."""

    def test_the_stale_claims_are_listed_and_not_sent(self):
        self.call("conclude")
        first = self.call("submit")
        self.assertNotIn("went stale", first)
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        invalidation.correct_metric(self.db, project, self.metric_ids("DLinear", CELLS[0])[0], 0.40,
                                    "a correction made by the tests", CORRECTOR)
        out = self.call("submit")
        self.assertIn("2 claim(s) sent to gate 4", out)
        self.assertIn("2 claim(s) of this study went stale after it was concluded and are NOT sent:", out)
        for kind in conclude.KINDS:
            self.assertIn(f"  {kind}  {CELLS[0]}  DLinear  stale  ", out)
        self.assertIn("run `auditpapers study conclude` to write them again", out)
        self.call("conclude")
        whole = self.call("submit")
        self.assertIn("4 claim(s) sent to gate 4", whole)
        self.assertNotIn("went stale", whole)


if __name__ == "__main__":
    unittest.main()
