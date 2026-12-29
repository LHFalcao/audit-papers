"""`study submit`: the conclusions of a concluded study go to gate 4 as the judge left them.

Nothing is judged again on the way: the request carries the claims, their assessments and the
counter-arguments recorded when the study was concluded, within their cells. A human decides.
"""
import os
from unittest import mock

import _study
from _util import HUMAN
from click.testing import CliRunner
from test_conclude import CELLS, CORRECTOR
from test_conclude import World as Concluding
from test_hypotheses import _code, study_body

from auditpapers import approvals, conclude, conclusions, gridrun, invalidation
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.hashing import sha256_json


class World(Concluding):
    def submitted(self):
        return conclude.submit(self.db, self.home, self.directory)

    def approvals(self):
        return [dict(row) for row in self.db.query("SELECT * FROM approval ORDER BY created_at, id")]


class Sent(World):
    def test_one_request_at_gate_4_for_the_grid_of_the_study(self):
        concluded = self.made().concluded()
        found = self.submitted()
        rows = self.approvals()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        experiment = self.db.one("SELECT e.id, p.sha256 FROM experiment e JOIN protocol p ON p.id = e.protocol_id "
                                 "WHERE e.name = 'grid'")
        self.assertEqual((row["gate"], row["action"], row["subject_type"], row["subject_id"], row["state"]),
                         (4, "approve_conclusions", "experiment", experiment["id"], "waiting"))
        self.assertEqual(row["protocol_sha256"], experiment["sha256"])
        self.assertEqual(row["requested_by"], "tool:advocate")
        self.assertEqual((found["approval_id"], found["new"], found["state"]), (row["id"], True, "waiting"))
        self.assertEqual(found["claims"], concluded["claims"])

    def test_the_request_carries_the_assessments_and_arguments_recorded_at_the_conclusion(self):
        concluded = self.made().concluded()
        found = self.submitted()
        bundle = approvals.get(self.db, found["approval_id"])["bundle"]
        claims = sorted(concluded["claims"], key=lambda claim: claim["claim_id"])
        self.assertEqual(bundle["code"], sha256_json([[c["claim_id"], c["text"]] for c in claims]))
        self.assertEqual(bundle["config"], sha256_json(
            [[c["claim_id"], c["assessment"], c["counterarguments"]] for c in claims]))

    def test_nothing_is_judged_again(self):
        self.made().concluded()
        before = (self.claims(), self.count("observation"))
        with mock.patch.object(conclusions, "challenge") as judge:
            self.submitted()
        judge.assert_not_called()
        self.assertEqual((self.claims(), self.count("observation")), before)

    def test_sending_twice_gives_the_same_request(self):
        self.made().concluded()
        first = self.submitted()
        second = self.submitted()
        self.assertEqual(len(self.approvals()), 1)
        self.assertEqual((second["approval_id"], second["new"]), (first["approval_id"], False))

    def test_a_human_decides_and_a_later_call_says_what_was_decided(self):
        self.made().concluded()
        found = self.submitted()
        self.assertEqual(self.count("decision"), 0)
        approvals.decide(self.db, found["approval_id"], verdict="rejected", prov=HUMAN, review_seconds=1,
                         rationale="placeholder content")
        again = self.submitted()
        self.assertEqual((again["approval_id"], again["new"], again["state"]),
                         (found["approval_id"], False, "rejected"))
        self.assertEqual(len(self.approvals()), 1)


class AfterACorrection(World):
    """A correction after the conclusion cancels the request that waits; sending again says what is left out."""

    def corrected(self, cell):
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        _, stale = invalidation.correct_metric(self.db, project, self.metric_ids("DLinear", cell)[0], 0.40,
                                               "a correction made by the tests", CORRECTOR)
        return {row_id for kind, row_id in stale if kind == "claim"}

    def test_a_study_sent_as_it_was_concluded_leaves_nothing_out(self):
        self.made().concluded()
        self.assertEqual(self.submitted()["stale"], [])

    def test_the_claims_that_went_stale_and_were_not_written_again_are_named_as_not_sent(self):
        self.made().concluded()
        first = self.submitted()
        stale = self.corrected(CELLS[0])
        self.assertEqual(len(stale), 2)                              # the two claims of the cell
        self.assertEqual(approvals.get(self.db, first["approval_id"])["state"], "cancelled")
        again = self.submitted()                                     # before `study conclude` wrote them again
        self.assertNotEqual(again["approval_id"], first["approval_id"])
        self.assertEqual({claim["cell"] for claim in again["claims"]}, {CELLS[1]})
        self.assertEqual([(left["cell"], left["kind"], left["model"]) for left in again["stale"]],
                         [(CELLS[0], kind, "DLinear") for kind in conclude.KINDS])
        self.assertEqual({left["claim_id"] for left in again["stale"]}, stale)
        self.assertEqual(self.submitted()["stale"], again["stale"])  # said again with the same request
        self.concluded()                                             # writes and judges them again
        whole = self.submitted()
        self.assertEqual((len(whole["claims"]), whole["stale"]), (4, []))
        self.assertEqual(approvals.get(self.db, again["approval_id"])["state"], "cancelled")

    def test_a_study_whose_every_claim_went_stale_is_refused_with_the_act_that_mends_it(self):
        """Final review R-0066: the refusal said the studied model completed no run when its claims had gone stale."""
        self.made().concluded()
        stale = self.corrected(CELLS[0]) | self.corrected(CELLS[1])
        with self.assertRaises(conclude.ConcludeError) as caught:
            self.submitted()
        said = str(caught.exception)
        self.assertNotIn("completed no run", said)
        self.assertIn("4 claim(s) went stale", said)
        for claim_id in stale:
            self.assertIn(claim_id, said)
        self.assertIn("run `auditpapers study conclude` again", said)
        self.assertEqual(self.approvals(), [])


class Refused(World):
    def refused(self):
        with self.assertRaises(conclude.ConcludeError) as caught:
            self.submitted()
        self.assertEqual(self.approvals(), [])
        return str(caught.exception)

    def test_a_study_that_was_not_concluded(self):
        self.made()
        self.assertIn("was not concluded", self.refused())
        self.assertEqual(self.count("claim"), 0)

    def test_a_grid_that_is_not_finished(self):
        self.body = study_body()
        _study.write(self.directory, self.body)
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            gridrun.run(self.db, self.home, self.directory, repo_root=self.root, limit=3)
        self.assertIn("was not concluded", self.refused())

    def test_a_claim_the_judge_has_not_assessed(self):
        self.made()
        with mock.patch.object(conclusions, "challenge", return_value=[]):
            self.concluded()
        self.assertIn("not assessed", self.refused())

    def test_a_protocol_changed_after_the_conclusion(self):
        self.made().concluded()
        self.body["question"] = self.body["question"] + " Changed after the runs."
        _study.write(self.directory, self.body)
        self.assertIn("was not concluded", self.refused())


class TheCommand(World):
    def call(self, command, *, home=True):
        env = {"AUDITPAPERS_HOME": str(self.home)} if home else {}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            if home:
                return CliRunner().invoke(main, ["study", command, str(self.directory)])
            os.environ.pop("AUDITPAPERS_HOME", None)
            # A guard that regressed would fall back to ./var: run in an empty folder of this test.
            here, cwd = os.getcwd(), self.root / "cwd"
            cwd.mkdir(exist_ok=True)
            os.chdir(cwd)
            try:
                out = CliRunner().invoke(main, ["study", command, str(self.directory)])
            finally:
                os.chdir(here)
            self.assertFalse((cwd / "var").exists())
            return out

    def test_it_runs_only_in_a_scratch_home(self):
        _study.write(self.directory, study_body())
        out = self.call("submit", home=False)
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("set AUDITPAPERS_HOME to a scratch home", out.output)

    def test_it_sends_and_says_how_to_decide(self):
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        self.made()
        early = self.call("submit")
        self.assertNotEqual(early.exit_code, 0)
        self.assertIn("was not concluded", early.output)
        self.assertEqual(self.call("conclude").exit_code, 0)
        out = self.call("submit")
        self.assertEqual(out.exit_code, 0, out.output)
        approval = self.approvals()[0]["id"]
        self.assertIn("4 claim(s) sent to gate 4", out.output)
        self.assertIn(f"request {approval}  waiting  sent now", out.output)
        self.assertIn(f"auditpapers inbox show {approval}", out.output)
        self.assertIn("nothing was approved", out.output)
        again = self.call("submit")
        self.assertIn(f"request {approval}  waiting  sent before", again.output)
        self.assertNotIn("went stale", out.output + again.output)

    def test_it_says_which_claims_went_stale_and_are_not_sent(self):
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        self.made()
        self.assertEqual(self.call("conclude").exit_code, 0)
        self.assertEqual(self.call("submit").exit_code, 0)
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        invalidation.correct_metric(self.db, project, self.metric_ids("DLinear", CELLS[0])[0], 0.40,
                                    "a correction made by the tests", CORRECTOR)
        out = self.call("submit")
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("2 claim(s) sent to gate 4", out.output)
        self.assertIn("2 claim(s) of this study went stale after it was concluded and are NOT sent:", out.output)
        for kind in conclude.KINDS:
            self.assertIn(f"  {kind}  {CELLS[0]}  DLinear  stale  ", out.output)
        self.assertIn("run `auditpapers study conclude` to write them again", out.output)
        self.assertEqual(self.call("conclude").exit_code, 0)
        whole = self.call("submit")
        self.assertIn("4 claim(s) sent to gate 4", whole.output)
        self.assertNotIn("went stale", whole.output)
