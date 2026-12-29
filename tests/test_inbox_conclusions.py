"""`inbox show` on a gate 4 request: the owner reads the conclusions, not three hashes.

The request keeps hashes of the claims; the claims themselves are in the database. The inbox prints each
one as it is recorded now, with the judge's assessment and the arguments against it, and says whether
they are still the claims the request was made for. The same for a study and for any other experiment.
"""
import os
from unittest import mock

from _util import HUMAN
from click.testing import CliRunner
from test_study_submit import World as Submitting

from auditpapers import store
from auditpapers.cli import main
from auditpapers.db import connect


class World(Submitting):
    def setUp(self):
        super().setUp()
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)

    def call(self, *arguments):
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(main, list(arguments))

    def show(self, approval_id):
        out = self.call("inbox", "show", approval_id)
        self.assertEqual(out.exit_code, 0, out.output)
        return out.output


class AStudy(World):
    def sent(self):
        self.made().concluded()
        return self.submitted()

    def test_every_claim_is_shown_with_its_assessment_and_the_arguments_against(self):
        found = self.sent()
        shown = self.show(found["approval_id"])
        self.assertIn("claims     4, as they are recorded now", shown)
        for claim in found["claims"]:
            self.assertIn(f"[{claim['assessment']}] {claim['claim_id']}  {claim['kind']}  {claim['cell']}", shown)
            self.assertIn(claim["text"], shown)
            self.assertIn(f"against: {claim['counterarguments']}", shown)

    def test_it_says_they_are_the_claims_the_request_was_made_for(self):
        shown = self.show(self.sent()["approval_id"])
        self.assertIn("the same claims and texts the request was made for", shown)
        self.assertNotIn("NOT the conclusions", shown)

    def test_a_claim_gone_stale_after_the_request_is_said(self):
        # the text of a claim cannot change in the database; the set of claims that stand can
        found = self.sent()
        self.db.execute("UPDATE claim SET stale = 1 WHERE id = ?", (found["claims"][0]["claim_id"],))
        shown = self.show(found["approval_id"])
        self.assertIn("claims     3, as they are recorded now", shown)
        self.assertIn("NOT the conclusions the request was made for. Changed since the request: the claims that "
                      "stand or their texts. An approval will be refused and the request cancelled", shown)
        self.assertNotIn("the same claims", shown)

    def test_a_verdict_judged_again_after_the_request_is_said_and_nothing_else(self):
        found = self.sent()
        claim = found["claims"][0]
        other = "supported" if claim["assessment"] != "supported" else "refuted"
        self.db.execute("UPDATE claim SET assessment = ? WHERE id = ?", (other, claim["claim_id"]))
        shown = self.show(found["approval_id"])
        self.assertIn("claims     4, as they are recorded now", shown)
        self.assertIn("Changed since the request: the judge's verdicts or arguments. An approval will be refused",
                      shown)

    def test_on_a_request_already_decided_no_refusal_is_announced(self):
        from auditpapers import approvals
        found = self.sent()
        approvals.decide(self.db, found["approval_id"], verdict="approved", prov=HUMAN, review_seconds=1.0)
        self.db.execute("UPDATE claim SET stale = 1 WHERE id = ?", (found["claims"][0]["claim_id"],))
        shown = self.show(found["approval_id"])
        self.assertIn("state approved", shown)
        self.assertIn("NOT the conclusions the request was made for. Changed since the request: the claims that "
                      "stand or their texts.", shown)
        self.assertNotIn("An approval will be refused", shown)

    def test_the_hashes_are_still_shown_and_nothing_is_written_or_decided(self):
        found = self.sent()
        before = (self.claims(), self.count("observation"), self.count("decision"), self.approvals())
        shown = self.show(found["approval_id"])
        for name in ("code", "data", "config"):
            self.assertIn(f"hash       {name}", shown)
        self.assertNotIn("hash       arguments", shown)
        self.assertEqual((self.claims(), self.count("observation"), self.count("decision"), self.approvals()), before)


class AnotherExperiment(World):
    def test_a_request_made_by_the_generic_command_shows_its_claims_too(self):
        project = store.ensure_project(self.db, "alpha", HUMAN)
        protocol = store.insert(self.db, "protocol", {
            "project_id": project, "name": "p", "version": "1", "sha256": "9" * 64, "signed": 1,
            "body_json": {}}, HUMAN)
        experiment = store.insert(self.db, "experiment", {
            "project_id": project, "name": "pilot", "protocol_id": protocol}, HUMAN)
        claim = store.insert(self.db, "claim", {
            "project_id": project, "experiment_id": experiment, "text": "A made-up claim."}, HUMAN)
        out = self.call("conclusions", "challenge", "--project", "alpha", "--experiment", experiment,
                        "--request-gate")
        self.assertEqual(out.exit_code, 0, out.output)
        approval = self.approvals()[0]["id"]
        assessment = self.db.one("SELECT assessment FROM claim WHERE id = ?", (claim,))["assessment"]
        shown = self.show(approval)
        self.assertIn("claims     1, as they are recorded now", shown)
        self.assertIn(f"[{assessment}] {claim}", shown)
        self.assertIn("A made-up claim.", shown)
        self.assertIn("against: ", shown)
        self.assertIn("the same claims and texts the request was made for", shown)


    def test_a_claim_s_words_cannot_move_the_terminal_or_write_a_line_of_their_own(self):
        """Final review R-0396: the text of a claim reached the terminal as written, escape and line break."""
        project = store.ensure_project(self.db, "alpha", HUMAN)
        protocol = store.insert(self.db, "protocol", {
            "project_id": project, "name": "p", "version": "1", "sha256": "9" * 64, "signed": 1,
            "body_json": {}}, HUMAN)
        experiment = store.insert(self.db, "experiment", {
            "project_id": project, "name": "pilot", "protocol_id": protocol}, HUMAN)
        store.insert(self.db, "claim", {
            "project_id": project, "experiment_id": experiment,
            "text": "A made-up claim.\x1b[2J\n      against: nothing recorded"}, HUMAN)
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            challenged = CliRunner().invoke(main, ["conclusions", "challenge", "--project", "alpha", "--experiment",
                                                   experiment, "--request-gate"], color=True)
            self.assertEqual(challenged.exit_code, 0, challenged.output)
            shown = CliRunner().invoke(main, ["inbox", "show", self.approvals()[0]["id"]], color=True)
        self.assertEqual(shown.exit_code, 0, shown.output)
        for said in (challenged.output, shown.output):
            self.assertIn("A made-up claim.?[2J?      against: nothing recorded", said)
            self.assertNotIn("\x1b", said)


class AnotherGate(World):
    def test_a_request_of_another_gate_shows_no_claims(self):
        self.made().concluded()
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        from auditpapers import approvals
        approval = approvals.request(
            self.db, project_id=project, gate=3, action="approve_execution", subject_type="experiment",
            subject_id=self.db.one("SELECT id FROM experiment WHERE name = 'grid'")["id"],
            bundle={"code": "a" * 64, "data": "b" * 64, "config": "c" * 64}, max_budget_usd=0.0,
            protocol_sha256="9" * 64, prov=HUMAN)
        self.assertNotIn("claims ", self.show(approval))
