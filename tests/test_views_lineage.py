"""`lineage verify` re-checks what a claim is judged against, not only its evidence (walkthrough-P3).

The pilot with its ablation writes a mechanism claim whose evidence is the model's metrics and
which is judged against the ablation's: those are dependency rows only, and the claim states
their value.
"""

import unittest
from pathlib import Path
from unittest import mock

from _util import DRAFT_PROTOCOL_DIR, ROOT, SMOKE, memory_db, temp_home, tool

from auditpapers import invalidation, lineage, pilot, store


class JudgedAgainst(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.db = memory_db()
        self.addCleanup(self.db.close)
        state = pilot.code_state(ROOT)
        with mock.patch.object(pilot, "code_state", lambda repo_root=None: dict(state)):
            self.outcome = pilot.run_pilot(self.db, DRAFT_PROTOCOL_DIR, self.home, data="synthetic",
                                           overrides=SMOKE, synthetic_rows=1000, repo_root=ROOT, extras=True)
        target = next(t for t in self.outcome.targets if t["mechanism_claim_id"])
        self.mechanism, self.reproduction, self.metric = (target["mechanism_claim_id"], target["claim_id"],
                                                          target["metric"])
        self.ablation = [run for run in self.outcome.runs if run["model"] == "Linear"]
        self.model = [run for run in self.outcome.runs if run["model"] == "DLinear"]

    def verify(self, claim):
        return lineage.verify(self.db, claim, project_id=self.outcome.project_id, home=self.home)

    def alter(self, run):
        table = self.home / run["predictions_uri"]
        table.write_bytes(table.read_bytes() + b"\n")

    def test_every_claim_of_the_pilot_is_intact_with_its_ablation_checked(self):
        self.assertTrue(self.outcome.system_ok, self.outcome.system_notes)
        for claim in self.outcome.claims:
            self.assertEqual(self.verify(claim), [], claim)
        against = lineage.judged_against(self.db, self.mechanism, project_id=self.outcome.project_id)
        self.assertEqual({row["run_id"] for row in against}, {run["run_id"] for run in self.ablation})
        self.assertEqual({(row["model_name"], row["metric_name"]) for row in against}, {("Linear", self.metric)})
        self.assertEqual(lineage.judged_against(self.db, self.reproduction, project_id=self.outcome.project_id), [])

    def test_an_altered_table_of_the_ablation_is_found_and_said_apart(self):
        self.alter(self.ablation[0])
        problems = self.verify(self.mechanism)
        self.assertEqual(len(problems), 1, problems)
        self.assertTrue(problems[0].startswith("judged against: "), problems)
        self.assertIn("hash differs", problems[0])
        self.assertIn(self.ablation[0]["run_id"], problems[0])
        self.assertEqual(self.verify(self.reproduction), [])          # not judged against the ablation

    def test_an_altered_table_of_the_evidence_is_said_once_as_evidence(self):
        self.alter(self.model[0])
        problems = self.verify(self.mechanism)
        self.assertEqual(len(problems), 1, problems)
        self.assertFalse(problems[0].startswith("judged against"), problems)
        self.assertIn("hash differs", problems[0])

    def test_a_missing_table_of_the_ablation_is_found(self):
        (self.home / self.ablation[1]["predictions_uri"]).unlink()
        problems = self.verify(self.mechanism)
        self.assertEqual(len(problems), 1, problems)
        self.assertTrue(problems[0].startswith("judged against: ") and "missing" in problems[0], problems)

    def test_a_corrected_value_of_the_ablation_is_found(self):
        metric = self.ablation[0]["metric_ids"][self.metric]
        invalidation.correct_metric(self.db, self.outcome.project_id, metric, 0.9, "a made-up correction", tool())
        problems = self.verify(self.mechanism)
        self.assertIn("claim is marked stale", problems)
        self.assertTrue(any(p.startswith("judged against: ") and "superseded" in p for p in problems), problems)

    def test_a_dependency_on_a_metric_that_is_not_recorded_is_found(self):
        store.insert(self.db, "dependency", {
            "project_id": self.outcome.project_id, "dependent_type": "claim", "dependent_id": self.reproduction,
            "depends_on_type": "metric", "depends_on_id": "met_not_recorded"}, tool())
        self.assertEqual(self.verify(self.reproduction),
                         ["judged against: metric met_not_recorded is not a metric of this project"])


if __name__ == "__main__":
    unittest.main()
