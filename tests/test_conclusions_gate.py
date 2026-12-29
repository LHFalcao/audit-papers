"""What a gate 4 request keeps of its conclusions is computed in one place and one form.

conclusions-P4, core-R3 and core-R4: the request hashes the judge's arguments as the text the judge
recorded, whatever shape the caller holds them in, so the same conclusions are one request and the
hash can be made again at the decision; `shown` says the conclusions changed whenever a part of the
request is no longer what the database holds; the hash of the metrics has one function. agents-P11:
only the judge's own rows are its arguments. study-run-P2 (case C): the role of a model of a study is
the one the study gives it now.
"""
import unittest

from _runs import a_run
from _util import PROTOCOL_SHA, tool, world
from test_conclusions_study import GOOD, STUDY, A, World, cell

from auditpapers import approvals, conclusions, store
from auditpapers.hashing import sha256_json
from auditpapers.provenance import Provenance


class Requested(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.run = a_run(self.db, self.alpha)
        self.experiment = self.db.one("SELECT experiment_id FROM run WHERE id = ?", (self.run,))["experiment_id"]
        self.predictions = store.insert(self.db, "artifact", {
            "project_id": self.alpha, "run_id": self.run, "kind": "predictions", "uri": "p", "sha256": "a" * 64,
            "bytes": 1, "format": "csv"}, tool())
        self.metric = self.metric_of(0.5)
        self.claim = store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": self.experiment,
                                                     "text": "The model reaches an MSE of 0.5."}, tool())
        self.evidence(self.metric)
        self.listed = conclusions.challenge(self.db, self.alpha, self.experiment, "run_test")

    def metric_of(self, value, name="mse"):
        return store.insert(self.db, "metric", {
            "project_id": self.alpha, "run_id": self.run, "predictions_artifact_id": self.predictions,
            "name": name, "value": value, "scale": "original", "n_obs": 10, "formula_ref": "f",
            "formula_sha256": "f" * 64}, tool())

    def evidence(self, metric):
        store.insert(self.db, "claim_evidence", {"project_id": self.alpha, "claim_id": self.claim,
                                                 "metric_id": metric, "relation": "supports"}, tool())

    def as_text(self):
        return [{**c, "counterarguments": conclusions.arguments_of(self.db, self.alpha, c["claim_id"])}
                for c in self.listed]

    def ask(self, shape, source=None):
        return conclusions.request_gate(self.db, self.alpha, self.experiment, shape, PROTOCOL_SHA, "run_test",
                                        source=source)

    def shown(self, approval_id):
        return conclusions.shown(self.db, approvals.get(self.db, approval_id))

    def rejudge(self, assessment, arguments, actor=conclusions.ACTOR):
        """The two writes conclusions.challenge makes when the judge reads a claim again."""
        judge = Provenance(actor, f"experiment:{self.experiment}", run_ref="run_test2")
        with self.db.tx():
            self.db.execute("UPDATE claim SET assessment = ? WHERE id = ?", (assessment, self.claim))
            store.insert(self.db, "observation", {
                "project_id": self.alpha, "observed_at": judge.at,
                "text": f"counter-arguments for {self.claim} ({assessment}): {arguments}"}, judge)

    def test_the_same_conclusions_in_the_two_shapes_are_one_request(self):
        self.assertTrue(isinstance(self.listed[0]["counterarguments"], list))       # the judge's list, with levels
        first = self.ask(self.listed)
        self.assertEqual(self.ask(self.as_text()), first)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], 1)
        bundle = approvals.get(self.db, first)["bundle"]
        self.assertEqual(bundle["config"], conclusions.judged_hash(self.db, self.alpha, self.listed))
        self.assertEqual(bundle["config"], sha256_json([[c["claim_id"], c["assessment"], c["counterarguments"]]
                                                        for c in self.as_text()]))
        self.assertEqual(bundle["arguments"], conclusions.ARGUMENTS_AS_TEXT)

    def test_a_claim_the_judge_has_not_read_is_refused(self):
        """Final review R-0068: a claim read from the table before any judging reached gate 4 as if judged."""
        unread = [{"claim_id": self.claim, "text": "The model reaches an MSE of 0.5.",
                   "assessment": conclusions.UNJUDGED, "counterarguments": ""}]
        with self.assertRaisesRegex(ValueError, f"not assessed by the judge.*{self.claim}"):
            self.ask(unread)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], 0)

    def test_the_hash_of_the_metrics_has_one_function(self):
        approval_id = self.ask(self.listed)
        self.assertEqual(approvals.get(self.db, approval_id)["bundle"]["data"],
                         conclusions.evidence_hash(self.db, self.alpha, self.experiment))
        self.assertEqual(conclusions.evidence_hash(self.db, self.alpha, self.experiment),
                         sha256_json([[self.metric, 0.5]]))

    def test_conclusions_that_stand_are_shown_as_the_same(self):
        found = self.shown(self.ask(self.listed))
        self.assertEqual((found["same"], found["changed"]), (True, []))

    def test_metrics_that_changed_are_shown_as_a_change(self):
        # Before, `same` compared the claims and their texts only: the inbox said 'the same claims' for a
        # request `approvals.decide` refuses.
        approval_id = self.ask(self.listed)
        self.evidence(self.metric_of(0.9, name="mae"))
        found = self.shown(approval_id)
        self.assertEqual((found["same"], found["changed"]), (False, ["the metrics behind them"]))
        with self.assertRaisesRegex(approvals.StaleApproval, "metrics"):
            approvals.decide(self.db, approval_id, verdict="approved", prov=Provenance("human:owner", "inbox"),
                             review_seconds=30.0, rationale="read")

    def changed_alone(self, shape, source):
        approval_id = self.ask(shape, source)
        self.rejudge("refuted", "a reference run found later beats it")
        found = self.shown(approval_id)
        self.assertEqual((found["same"], found["changed"]), (False, ["the judge's verdicts or arguments"]))

    def test_a_verdict_that_changed_alone_is_shown_as_a_change_for_conclusions_sent_as_text(self):
        self.changed_alone(self.as_text(), f"protocol:{PROTOCOL_SHA}")

    def test_and_for_conclusions_sent_as_the_judge_s_list(self):
        # Before, the list was hashed with its levels, which the database does not keep: a verdict that
        # changed alone could not be seen for a request of the pilot's or the agents' flow.
        self.changed_alone(self.listed, None)

    def test_a_claim_added_is_shown_as_a_change(self):
        approval_id = self.ask(self.listed)
        store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": self.experiment,
                                        "text": "A claim written after the request."}, tool())
        found = self.shown(approval_id)
        self.assertFalse(found["same"])
        self.assertIn("the claims that stand or their texts", found["changed"])

    def test_a_request_made_before_with_the_list_hashed_is_not_said_to_have_changed(self):
        # A request of an earlier release hashed the list with its levels, which the database does not keep:
        # its verdicts cannot be compared, and it is not called changed for that.
        old = {"code": sha256_json([[self.claim, "The model reaches an MSE of 0.5."]]),
               "data": conclusions.evidence_hash(self.db, self.alpha, self.experiment),
               "config": sha256_json([[c["claim_id"], c["assessment"], c["counterarguments"]] for c in self.listed])}
        found = conclusions.shown(self.db, {"project_id": self.alpha, "subject_id": self.experiment, "bundle": old,
                                            "source": f"experiment:{self.experiment}"})
        self.assertEqual((found["same"], found["changed"]), (True, []))

    def test_only_the_judge_s_own_rows_are_its_arguments(self):
        before = conclusions.arguments_of(self.db, self.alpha, self.claim)
        approval_id = self.ask(self.listed)
        store.insert(self.db, "observation", {
            "project_id": self.alpha, "observed_at": "2026-12-19T00:00:00Z",
            "text": f"counter-arguments for {self.claim} (supported): nothing against it"},
            Provenance("agent:planner", f"experiment:{self.experiment}", run_ref="run_other"))
        self.assertEqual(conclusions.arguments_of(self.db, self.alpha, self.claim), before)
        self.assertTrue(self.shown(approval_id)["same"])
        self.assertEqual(self.shown(approval_id)["claims"][0]["counterarguments"], before)


class TheRoleTheStudyGivesNow(unittest.TestCase):
    """A model row is written once (the table is append-only): after an amendment that changes the role of
    a model, its row keeps the old one. Here the rows are written under `STUDY` and the judge is told the
    roles of a later version."""

    def test_an_ablation_whose_row_still_says_baseline_is_heard(self):
        world = World(cell(A, strong=GOOD))                       # the row of Strong says 'baseline'
        later = {"roles": {**STUDY["roles"], "Strong": "ablation"},
                 "ablation_of": {**STUDY["ablation_of"], "Strong": "Studied"}}
        claim = world.claim(A)
        self.assertEqual(world.verdict(claim), ("supported", ""))
        assessment, arguments = world.verdict(claim, study=later)
        self.assertEqual(assessment, "refuted")
        self.assertIn("the ablation Strong reaches 0.3781 against 0.3781", arguments)

    def test_a_reference_whose_row_still_says_ablation_is_the_naive_one(self):
        world = World(cell(A, ablated=(0.30,) * 3, naive=None))   # the row of Ablated says 'ablation'
        later = {"roles": {**STUDY["roles"], "Ablated": "reference"}, "ablation_of": {}}
        assessment, arguments = world.verdict(world.claim(A), study=later)
        self.assertEqual(assessment, "refuted")
        self.assertIn("does not beat the naive baseline", arguments)
        self.assertNotIn("no naive baseline was run", arguments)

    def test_without_a_study_the_role_of_the_row_is_read_as_before(self):
        world = World(cell(A, ablated=(0.30,) * 3, naive=None))
        assessment, arguments = world.verdict(world.claim(A), study=None)
        self.assertEqual(assessment, "refuted")                   # by the ablation, which the row names
        self.assertIn("no naive baseline was run", arguments)
        self.assertNotIn("does not beat the naive baseline", arguments)


if __name__ == "__main__":
    unittest.main()
