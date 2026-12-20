"""conclusions-P4: a gate 4 request is decided on the conclusions it was made for (ADR-005).

A request on an experiment's conclusions keeps the hash of its claims and texts, the hash of the
metrics behind them and the hash of the judge's verdicts and arguments. When a claim of the
experiment goes stale, the requests that wait on its conclusions are cancelled; and an approval
is refused when what the request hashed is no longer what the database holds, with a reason that
names the part that changed and no other (`conclusions.shown` is the one reader of the three
hashes). A rejection stays possible whatever changed. The verdicts and arguments are hashed as
the text the judge recorded, whatever shape the caller holds them in (the judge's list, or that
text as `study submit` sends it): the same conclusions in the two shapes are one request, and a
verdict that changed alone is caught at the decision for both. Asking again for conclusions whose
request was cancelled gives a request that can still be decided, never the cancelled one.
"""
import unittest

from _runs import a_run
from _util import HUMAN, PROTOCOL_SHA, tool, world

from auditpapers import approvals, conclusions, invalidation, store
from auditpapers.provenance import Provenance


class Gate4(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.run = a_run(self.db, self.alpha)
        self.experiment = self.db.one("SELECT experiment_id FROM run WHERE id = ?", (self.run,))["experiment_id"]
        self.predictions = store.insert(self.db, "artifact", {
            "project_id": self.alpha, "run_id": self.run, "kind": "predictions", "uri": "p", "sha256": "a" * 64,
            "bytes": 1, "format": "csv"}, tool())
        self.metric = self.metric_of(0.5)
        self.claim = self.claim_on(self.metric, "The model reaches an MSE of 0.5.")

    def metric_of(self, value, name="mse"):
        return store.insert(self.db, "metric", {
            "project_id": self.alpha, "run_id": self.run, "predictions_artifact_id": self.predictions,
            "name": name, "value": value, "scale": "original", "n_obs": 10, "formula_ref": "f",
            "formula_sha256": "f" * 64}, tool())

    def claim_on(self, metric, text, experiment=None):
        claim = store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": experiment or self.experiment,
                                                "text": text}, tool())
        if metric:
            self.evidence(claim, metric)
        return claim

    def evidence(self, claim, metric):
        store.insert(self.db, "claim_evidence", {"project_id": self.alpha, "claim_id": claim, "metric_id": metric,
                                                 "relation": "supports"}, tool())

    def request(self, experiment=None):
        experiment = experiment or self.experiment
        challenges = conclusions.challenge(self.db, self.alpha, experiment, "run_test")
        return conclusions.request_gate(self.db, self.alpha, experiment, challenges, PROTOCOL_SHA, "run_test")

    def decide(self, approval_id, verdict="approved"):
        return approvals.decide(self.db, approval_id, verdict=verdict, prov=HUMAN, review_seconds=30.0,
                                rationale="read")

    def state(self, approval_id):
        return self.db.one("SELECT state, state_reason FROM approval WHERE id = ?", (approval_id,))

    def decisions(self, approval_id):
        return self.db.one("SELECT COUNT(*) AS n FROM decision WHERE approval_id = ?", (approval_id,))["n"]

    def test_conclusions_that_did_not_change_are_approved(self):
        approval_id = self.request()
        self.assertTrue(self.decide(approval_id))
        self.assertEqual(self.state(approval_id)["state"], "approved")

    def test_a_correction_cancels_the_requests_waiting_on_the_experiment_and_no_other(self):
        protocol = self.db.one("SELECT protocol_id FROM experiment WHERE id = ?", (self.experiment,))["protocol_id"]
        other = store.insert(self.db, "experiment", {"project_id": self.alpha, "name": "other",
                                                     "protocol_id": protocol}, tool())
        self.claim_on(None, "Nothing was run for this one.", experiment=other)
        mine, theirs = self.request(), self.request(other)
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.75, "recomputed", tool())
        found = self.state(mine)
        self.assertEqual(found["state"], "cancelled")
        self.assertIn("stale", found["state_reason"])
        self.assertEqual(self.state(theirs)["state"], "waiting")
        with self.assertRaises(approvals.ApprovalError):
            self.decide(mine)
        self.assertEqual(self.decisions(mine), 0)

    def test_the_older_of_two_requests_cannot_be_approved(self):
        first = self.request()
        newer, _ = invalidation.correct_metric(self.db, self.alpha, self.metric, 0.75, "recomputed", tool())
        self.claim_on(newer, "The model reaches an MSE of 0.75.")
        second = self.request()
        self.assertNotEqual(first, second)
        with self.assertRaises(approvals.ApprovalError):
            self.decide(first)
        self.decide(second)
        self.assertEqual((self.state(first)["state"], self.state(second)["state"]), ("cancelled", "approved"))
        self.assertEqual((self.decisions(first), self.decisions(second)), (0, 1))

    def test_an_approval_is_refused_when_the_standing_claims_changed(self):
        # A path that changes the claims without going through the invalidation (here, a raw statement).
        approval_id = self.request()
        self.db.execute("UPDATE claim SET stale = 1, stale_reason = 'x' WHERE id = ?", (self.claim,))
        self.assertEqual(self.state(approval_id)["state"], "waiting")
        with self.assertRaisesRegex(approvals.StaleApproval, "claims"):
            self.decide(approval_id)
        self.assertEqual(self.state(approval_id)["state"], "cancelled")
        self.assertEqual(self.decisions(approval_id), 0)

    def test_an_approval_is_refused_when_a_claim_was_added(self):
        approval_id = self.request()
        self.claim_on(self.metric, "A claim written after the request.")
        with self.assertRaises(approvals.StaleApproval):
            self.decide(approval_id)
        self.assertEqual(self.decisions(approval_id), 0)

    def refused_for(self, approval_id):
        """The parts the refusal of an approval names, as raised and as recorded on the cancelled request."""
        with self.assertRaises(approvals.StaleApproval) as refused:
            self.decide(approval_id)
        found = self.state(approval_id)
        self.assertEqual(found["state"], "cancelled")
        self.assertEqual(found["state_reason"], str(refused.exception))
        self.assertEqual(self.decisions(approval_id), 0)
        return [part for part in ("the claims that stand or their texts", "the judge's verdicts or arguments",
                                  "the metrics behind them") if part in found["state_reason"]]

    def test_an_approval_is_refused_when_the_metrics_behind_the_claims_changed(self):
        approval_id = self.request()
        self.evidence(self.claim, self.metric_of(0.9, name="mae"))
        with self.assertRaisesRegex(approvals.StaleApproval, "metrics"):
            self.decide(approval_id)
        self.assertEqual(self.state(approval_id)["state"], "cancelled")

    def test_the_reason_recorded_names_the_part_that_changed_and_no_other(self):
        # The claims, their texts and the verdicts are as they were: only the metrics behind them changed.
        approval_id = self.request()
        self.evidence(self.claim, self.metric_of(0.9, name="mae"))
        self.assertEqual(self.refused_for(approval_id), ["the metrics behind them"])

    def test_a_claim_added_alone_is_not_said_to_be_a_change_of_the_judge(self):
        # The hash of the verdicts is taken over the list of claims, so it differs whenever the list does:
        # across another list of claims it cannot say that the judge changed anything, and is not named.
        approval_id = self.request()
        self.claim_on(None, "A claim written after the request.")
        shown = conclusions.shown(self.db, approvals.get(self.db, approval_id))
        self.assertEqual((shown["same"], shown["changed"]), (False, ["the claims that stand or their texts"]))
        self.assertEqual(self.refused_for(approval_id), ["the claims that stand or their texts"])

    def test_a_claim_added_with_a_metric_of_its_own_names_the_claims_and_the_metrics(self):
        approval_id = self.request()
        self.claim_on(self.metric_of(0.9, name="mae"), "A claim written after the request.")
        self.assertEqual(self.refused_for(approval_id),
                         ["the claims that stand or their texts", "the metrics behind them"])

    def test_a_verdict_that_changed_alone_is_refused_for_conclusions_sent_as_the_judge_s_list(self):
        # The request of the pilot, of the agents' flow and of the command line: the judge's list.
        approval_id = self.request()
        self.assertEqual(approvals.get(self.db, approval_id)["source"], f"experiment:{self.experiment}")
        self.rejudge("refuted", "a reference run found later beats it")
        self.assertEqual(self.refused_for(approval_id), ["the judge's verdicts or arguments"])

    def test_what_the_inbox_shows_as_changed_is_what_the_refusal_says(self):
        approval_id = self.request()
        self.evidence(self.claim, self.metric_of(0.9, name="mae"))
        self.rejudge("refuted", "a reference run found later beats it")
        shown = conclusions.shown(self.db, approvals.get(self.db, approval_id))["changed"]
        self.assertEqual(shown, ["the judge's verdicts or arguments", "the metrics behind them"])
        self.assertEqual(self.refused_for(approval_id), shown)

    def test_a_newer_request_on_the_same_conclusions_replaces_the_one_waiting(self):
        # The judge ran again and only its verdict changed: same claims, same texts, same metrics.
        # The hash of the arguments cannot be computed again at the decision, so the newer request
        # is what tells the older one apart.
        protocol = self.db.one("SELECT protocol_id FROM experiment WHERE id = ?", (self.experiment,))["protocol_id"]
        other = store.insert(self.db, "experiment", {"project_id": self.alpha, "name": "other",
                                                     "protocol_id": protocol}, tool())
        self.claim_on(None, "Nothing was run for this one.", experiment=other)
        theirs = self.request(other)
        challenges = conclusions.challenge(self.db, self.alpha, self.experiment, "run_test")
        first = conclusions.request_gate(self.db, self.alpha, self.experiment, challenges, PROTOCOL_SHA, "run_test")
        self.assertEqual(conclusions.request_gate(self.db, self.alpha, self.experiment, challenges, PROTOCOL_SHA,
                                                  "run_test"), first)
        self.assertEqual(self.state(first)["state"], "waiting")
        # The request hashes what the judge recorded (conclusions.judged_hash), not the list a caller holds:
        # the judge's second reading is written as the judge writes it.
        self.rejudge("refuted", "found later")
        rejudged = [{**c, "assessment": "refuted", "counterarguments": [{"level": "refutes", "text": "found later"}]}
                    for c in challenges]
        second = conclusions.request_gate(self.db, self.alpha, self.experiment, rejudged, PROTOCOL_SHA, "run_test")
        self.assertNotEqual(first, second)
        found = self.state(first)
        self.assertEqual(found["state"], "cancelled")
        self.assertIn(second, found["state_reason"])
        with self.assertRaises(approvals.ApprovalError):
            self.decide(first)
        self.decide(second)
        self.assertEqual((self.decisions(first), self.decisions(second)), (0, 1))
        self.assertEqual(self.state(theirs)["state"], "waiting")

    def as_text(self, challenges):
        """The conclusions in the shape `study submit` sends them: the arguments as the judge recorded them."""
        return [{**c, "counterarguments": conclusions.arguments_of(self.db, self.alpha, c["claim_id"])}
                for c in challenges]

    def submitted(self):
        challenges = conclusions.challenge(self.db, self.alpha, self.experiment, "run_test")
        return conclusions.request_gate(self.db, self.alpha, self.experiment, self.as_text(challenges), PROTOCOL_SHA,
                                        "run_test", source=f"protocol:{PROTOCOL_SHA}")

    def rejudge(self, assessment, arguments):
        """The two writes conclusions.challenge makes when the judge reads a claim again."""
        judge = Provenance(conclusions.ACTOR, f"experiment:{self.experiment}", run_ref="run_test2")
        with self.db.tx():
            self.db.execute("UPDATE claim SET assessment = ? WHERE id = ?", (assessment, self.claim))
            store.insert(self.db, "observation", {
                "project_id": self.alpha, "observed_at": judge.at,
                "text": f"counter-arguments for {self.claim} ({assessment}): {arguments}"}, judge)

    def test_a_verdict_that_changed_alone_is_refused_for_conclusions_sent_as_text(self):
        approval_id = self.submitted()
        self.rejudge("refuted", "a reference run found later beats it")
        self.assertEqual(conclusions.shown(self.db, approvals.get(self.db, approval_id))["changed"],
                         ["the judge's verdicts or arguments"])
        with self.assertRaisesRegex(approvals.StaleApproval, "verdicts"):
            self.decide(approval_id)
        self.assertEqual(self.state(approval_id)["state"], "cancelled")
        self.assertEqual(self.decisions(approval_id), 0)

    def test_conclusions_sent_as_text_and_judged_again_the_same_way_are_approved(self):
        approval_id = self.submitted()
        conclusions.challenge(self.db, self.alpha, self.experiment, "run_test2")
        self.decide(approval_id)
        self.assertEqual(self.state(approval_id)["state"], "approved")

    def test_asking_again_after_a_replacement_gives_a_request_that_can_be_decided(self):
        listed = conclusions.challenge(self.db, self.alpha, self.experiment, "run_test")
        ask = lambda shape, source: conclusions.request_gate(
            self.db, self.alpha, self.experiment, shape, PROTOCOL_SHA, "run_test", source=source)
        first = ask(listed, f"experiment:{self.experiment}")
        # The same conclusions in the other shape are the same request (core-R4): one hash for both shapes.
        self.assertEqual(ask(self.as_text(listed), f"protocol:{PROTOCOL_SHA}"), first)
        self.assertEqual(self.state(first)["state"], "waiting")
        # The judge reads again and changes its arguments: that request replaces the first; reading again
        # as before gives the first conclusions back, and asking for them makes a third request.
        before = conclusions.arguments_of(self.db, self.alpha, self.claim)
        was = self.db.one("SELECT assessment FROM claim WHERE id = ?", (self.claim,))["assessment"]
        self.rejudge(was, "an argument found later")
        second = ask(self.as_text(listed), f"protocol:{PROTOCOL_SHA}")
        self.assertNotEqual(second, first)
        self.assertEqual(self.state(first)["state"], "cancelled")
        self.rejudge(was, before)
        third = ask(listed, f"experiment:{self.experiment}")
        self.assertNotEqual(third, first)
        self.assertEqual(self.state(third)["state"], "waiting")
        self.assertEqual(self.state(second)["state"], "cancelled")
        self.assertEqual(ask(listed, f"experiment:{self.experiment}"), third)
        self.assertEqual(approvals.latest_conclusions(self.db, self.alpha, self.experiment)["id"], third)
        self.decide(third)
        self.assertEqual(self.state(third)["state"], "approved")
        self.assertEqual(ask(listed, f"experiment:{self.experiment}"), third)

    def test_a_rejection_is_recorded_whatever_changed(self):
        approval_id = self.request()
        self.claim_on(self.metric, "A claim written after the request.")
        self.decide(approval_id, "rejected")
        self.assertEqual(self.state(approval_id)["state"], "rejected")
        self.assertEqual(self.decisions(approval_id), 1)


if __name__ == "__main__":
    unittest.main()
