"""A test of a hypothesis that involves a model written by an agent is exploratory (ADR-058).

Whatever else holds (a signed study, every planned run completed), what code written by an agent
produces is not confirmatory evidence, and the row says so. The other tests of the study are what
they were.
"""
import copy
from unittest import mock

import _study
from test_hypotheses import H2, World, _code, study_body

from auditpapers import agentjob, agentrun, gridrun, protocol
from auditpapers.hashing import sha256_bytes

FILE = "models/written.py"
H3 = {**copy.deepcopy(H2), "id": "H3",
      "statement": "PLACEHOLDER. The studied model differs from the model written by an agent."}
H3["test"]["comparison"] = ["DLinear", "Written"]


class Agent(World):
    def made(self, signed=True, hypotheses=(H3,)):
        self.body = study_body()
        self.body["stopping_rule"]["on_failed_run"] = "report_as_failed"
        self.body["models"].append({
            "name": "Written", "role": "baseline", "tuning": {"budget_runs": 0},
            "origin": {"kind": "agent", "file": FILE,
                       "sha256": sha256_bytes(agentjob.EXAMPLE_MODEL.encode("utf-8"))}})
        self.body["hypotheses"] += [copy.deepcopy(item) for item in hypotheses]
        _study.write(self.directory, self.body)
        path = self.directory / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(agentjob.EXAMPLE_MODEL.encode("utf-8"))
        if signed:
            protocol.sign(self.directory, "human:owner", "study_protocol")
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            found = gridrun.run(self.db, self.home, self.directory, repo_root=self.root, runner=agentrun.in_process)
        self.assertEqual(found["failed"], 0)
        return self

    def by_hypothesis(self):
        return {(row["design"]["hypothesis"], row["design"]["cell"]): row for row in self.rows()}


class Exploratory(Agent):
    def test_a_test_that_involves_the_agent_model_is_exploratory_and_says_why(self):
        self.made().examine()
        rows = self.by_hypothesis()
        for cell in ("synth-24-12", "synth-24-6"):
            row = rows[("H3", cell)]
            self.assertEqual(row["kind"], "exploratory")
            self.assertIn("Written was written by an agent", row["deviation"])
            self.assertIn("not confirmatory evidence", row["deviation"])
            self.assertIsNotNone(row["result"]["p_value"])

    def test_the_test_is_made_and_corrected_like_the_others(self):
        found = self.made().examine()
        self.assertEqual(len(found["tests"]), 6)
        self.assertEqual({test["family"] for test in found["tests"]}, {6})
        mine = [test for test in found["tests"] if test["hypothesis"] == "H3"]
        self.assertEqual([test["kind"] for test in mine], ["exploratory", "exploratory"])

    def test_the_tests_between_models_of_the_tree_stay_confirmatory(self):
        self.made().examine()
        rows = self.by_hypothesis()
        for hypothesis in ("H1", "H2"):
            for cell in ("synth-24-12", "synth-24-6"):
                self.assertEqual((rows[(hypothesis, cell)]["kind"], rows[(hypothesis, cell)]["deviation"]),
                                 ("confirmatory", None), (hypothesis, cell))

    def test_the_reason_is_added_to_the_others_not_put_in_their_place(self):
        self.made(signed=False).examine()
        row = self.by_hypothesis()[("H3", "synth-24-6")]
        self.assertIn("the study protocol is not signed", row["deviation"])
        self.assertIn("Written was written by an agent", row["deviation"])

    def test_a_study_whose_agent_model_is_in_no_hypothesis_has_every_test_confirmatory(self):
        self.made(hypotheses=()).examine()
        self.assertEqual({row["kind"] for row in self.rows()}, {"confirmatory"})
