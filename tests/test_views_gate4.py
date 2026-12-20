"""core-R1: what a cancelled gate 4 request leaves, read the same way by everything that reads it.

`flow.position` is the one reader. The orchestration calls the worker it names, and a measured
cell counts as done only what it calls done. So a request on the conclusions that was cancelled
(a correction, a refused decision, a newer request) sends the conclude worker out again, and a
cell whose conclusions nobody approved is not counted as one that reached its end.
"""

import dataclasses
import unittest
from pathlib import Path

from _flow_world import FlowWorld
from _runs import a_run
from _util import HUMAN, PROTOCOL_SHA, memory_db, temp_home, tool

from auditpapers import approvals, conclusions, flow, invalidation, measure, store
from auditpapers.orchestration import WorkerFailed, advance
from auditpapers.provenance import Provenance


class Cell(unittest.TestCase):
    """The scripted flow, with a conclude worker that sends real conclusions to gate 4."""

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.scratch = Path(self._tmp.name) / "scratch-gate4"
        self.scratch.mkdir()
        self.world = FlowWorld(home=self.scratch, db=memory_db())
        self.addCleanup(self.world.close)
        self.db = self.world.db
        self.project = self.world.project = store.ensure_project(self.db, "cell", HUMAN)
        self.metrics, self.claims = [], []
        self.after_request = []          # what happens right after each request, in order

    def evidence(self):
        """Two metrics of one run and a claim on each: what the conclusions are about."""
        run = a_run(self.db, self.project)
        self.experiment = self.db.one("SELECT experiment_id FROM run WHERE id = ?", (run,))["experiment_id"]
        predictions = store.insert(self.db, "artifact", {
            "project_id": self.project, "run_id": run, "kind": "predictions", "uri": "p", "sha256": "a" * 64,
            "bytes": 1, "format": "csv"}, tool())
        for name in ("mse", "mae"):
            metric = store.insert(self.db, "metric", {
                "project_id": self.project, "run_id": run, "predictions_artifact_id": predictions, "name": name,
                "value": 0.5, "scale": "original", "n_obs": 10, "formula_ref": "f", "formula_sha256": "f" * 64},
                tool())
            self.metrics.append(metric)
            self.claim_on(metric, f"The model reaches 0.5 in {name}.")

    def claim_on(self, metric, text):
        claim = store.insert(self.db, "claim", {"project_id": self.project, "experiment_id": self.experiment,
                                                "text": text}, tool())
        store.insert(self.db, "claim_evidence", {"project_id": self.project, "claim_id": claim,
                                                 "metric_id": metric, "relation": "supports"}, tool())
        self.claims.append(claim)

    def correct(self, metric):
        invalidation.correct_metric(self.db, self.project, metric, 0.75, "recomputed", tool())

    def conclude(self, position):
        """As agentrun.conclude: claims once, then the standing ones challenged and sent to gate 4."""
        self.world.calls.append("conclude")
        if not self.metrics:
            self.evidence()
        try:
            challenges = conclusions.challenge(self.db, self.project, self.experiment, "run_test")
            conclusions.request_gate(self.db, self.project, self.experiment, challenges, PROTOCOL_SHA, "run_test",
                                     source=f"execution:{position.ids['execution']}")
        except ValueError as error:
            raise WorkerFailed(f"no conclusion was proposed: {error}") from error
        if self.after_request:
            self.after_request.pop(0)()

    def workers(self):
        return dataclasses.replace(self.world.workers(), conclude=self.conclude)

    def run_cell(self):
        return measure.cell_run(self.db, self.scratch, self.project, self.workers())

    def gate4(self):
        return [row["state"] for row in self.db.query(
            "SELECT state FROM approval WHERE project_id = ? AND gate = 4 ORDER BY created_at, id", (self.project,))]

    def test_a_cell_whose_conclusions_were_corrected_is_concluded_again_before_it_is_done(self):
        self.after_request = [lambda: self.correct(self.metrics[0])]
        found = self.run_cell()
        self.assertEqual(self.gate4(), ["cancelled", "approved"])
        self.assertEqual((found["ended"], found["reached_done"]), ("done", True))
        self.assertEqual(found["gates_approved_by_script"], [1, 2, 3, 4])
        self.assertEqual([step["worker"] for step in found["workers_called"]][-2:], ["conclude", "conclude"])

    def test_a_cell_whose_conclusions_cannot_be_proposed_again_did_not_reach_its_end(self):
        self.after_request = [lambda: [self.correct(metric) for metric in self.metrics]]    # no claim stands
        found = self.run_cell()
        self.assertEqual(self.gate4(), ["cancelled"])
        self.assertFalse(found["reached_done"])
        # The flow says it is the owner's: the conclude worker is not sent out to fail.
        self.assertTrue(found["ended"].startswith("blocked: "), found["ended"])
        self.assertIn("stale", found["ended"])
        self.assertEqual([step["worker"] for step in found["workers_called"]].count("conclude"), 1)
        self.assertEqual(found["gates_approved_by_script"], [1, 2, 3])
        self.assertEqual((found["position"]["phase"], found["position"]["next"]), ("conclusions", "human:owner"))
        self.assertIsNotNone(found["position"]["blocked"])

    def test_a_cell_whose_conclusions_changed_before_the_script_decided_is_concluded_again(self):
        # The script's own approval is refused as stale and the request cancelled (`approvals.decide`):
        # that is a step of the flow like the others, not the end of the measure in a traceback.
        self.after_request = [lambda: self.claim_on(self.metrics[0], "A claim written after the request.")]
        found = self.run_cell()
        self.assertEqual(self.gate4(), ["cancelled", "approved"])
        self.assertEqual((found["ended"], found["reached_done"]), ("done", True))
        self.assertEqual(found["gates_approved_by_script"], [1, 2, 3, 4])     # the refused approval is not counted
        self.assertEqual([step["worker"] for step in found["workers_called"]][-2:], ["conclude", "conclude"])
        refused = self.db.one("SELECT id, state_reason FROM approval WHERE project_id = ? AND gate = 4 "
                              "AND state = 'cancelled'", (self.project,))
        self.assertIn("the conclusions changed after the request", refused["state_reason"])
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM decision WHERE approval_id = ?",
                                     (refused["id"],))["n"], 0)

    def concluded_again_after(self, cancel):
        """Walk to the waiting gate 4 request, cancel it, and take the next step of the flow."""
        workers = self.workers()
        for _ in range(20):
            if advance(self.db, self.project, self.scratch, workers).did is None:
                if self.gate4():
                    break
                self.world.owner_approves()
        self.assertEqual(self.gate4(), ["waiting"])
        cancel()
        self.assertNotIn("waiting", self.gate4())
        step = advance(self.db, self.project, self.scratch, workers)
        self.assertEqual((step.before.phase, step.before.next, step.did), ("conclusions", "code", "conclude"))
        self.assertEqual((step.after.phase, step.after.next, step.note), ("conclusions", "human:owner", None))
        self.assertEqual(self.gate4()[-1], "waiting")
        self.world.owner_approves()
        self.assertEqual(flow.position(self.db, self.project, self.scratch).phase, "done")
        self.assertEqual(self.gate4()[-1], "approved")

    def test_the_conclude_worker_is_called_again_after_a_correction(self):
        self.concluded_again_after(lambda: self.correct(self.metrics[0]))

    def test_the_conclude_worker_is_called_again_after_a_refused_decision(self):
        self.concluded_again_after(self.refused_decision)

    def test_the_conclude_worker_is_called_again_after_a_newer_request_that_was_cancelled_too(self):
        self.concluded_again_after(self.newer_request_then_a_correction)

    def refused_decision(self):
        waiting = self.db.one("SELECT id FROM approval WHERE project_id = ? AND gate = 4", (self.project,))["id"]
        self.claim_on(self.metrics[0], "A claim written after the request.")
        with self.assertRaises(approvals.StaleApproval):
            self.world.decide(waiting)

    def newer_request_then_a_correction(self):
        # The judge reads the claims again and finds against them: written as the judge writes it, since
        # a request hashes what the judge recorded (`conclusions.judged_hash`), not the list a caller holds.
        first = self.db.one("SELECT id FROM approval WHERE project_id = ? AND gate = 4", (self.project,))["id"]
        challenges = [{**c, "assessment": "refuted", "counterarguments": [{"level": "refutes", "text": "found later"}]}
                      for c in conclusions.challenge(self.db, self.project, self.experiment, "run_test")]
        judge = Provenance(conclusions.ACTOR, f"experiment:{self.experiment}", run_ref="run_test2")
        with self.db.tx():
            for found in challenges:
                self.db.execute("UPDATE claim SET assessment = 'refuted' WHERE id = ?", (found["claim_id"],))
                store.insert(self.db, "observation", {
                    "project_id": self.project, "observed_at": judge.at,
                    "text": f"counter-arguments for {found['claim_id']} (refuted): found later"}, judge)
        newer = conclusions.request_gate(self.db, self.project, self.experiment, challenges, PROTOCOL_SHA, "run_test")
        self.assertNotEqual(newer, first)
        self.assertEqual(self.gate4(), ["cancelled", "waiting"])
        found = flow.position(self.db, self.project, self.scratch)       # the command line's request waits
        self.assertEqual((found.phase, found.next, found.ids["conclusions"]), ("conclusions", "human:owner", newer))
        self.correct(self.metrics[1])

if __name__ == "__main__":
    unittest.main()
