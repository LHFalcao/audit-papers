"""The study planner: a model proposes the design around the owner's hypotheses (ADR-059).

The providers here are stand-ins that answer what the test scripts. What is tested is the code
around the model: what it is shown, what it may answer, that it is asked once more when its
proposal does not fit, and that nothing is signed, approved or written in its name.
"""
import copy
import json
import unittest

from _util import world
from test_agents import SUBSCRIPTION
from test_studydraft import parts

from auditpapers import roles
from auditpapers.agents import study_planner
from auditpapers.providers.base import FakeProvider, InvalidOutput, RunContext

ROLE = "agent:study-planner"


def answers(*proposals) -> FakeProvider:
    return FakeProvider(capabilities=SUBSCRIPTION, script=[json.dumps(proposal) for proposal in proposals])


def invented(proposal: dict) -> dict:
    changed = copy.deepcopy(proposal)
    changed["models"].append({"name": "Invented", "role": "baseline", "tuning": {"budget_runs": 0}})
    return changed


class World(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.addCleanup(self.db.close)
        self.request, self.proposal = parts()

    def ctx(self, role=ROLE):
        return RunContext(db=self.db, run_id="run_test", project_id=self.alpha, agent=role)

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]


class TheRole(World):
    def test_its_contract_answers_in_a_study_proposal_and_is_checked_by_code_then_the_owner(self):
        contract = roles.load("study-planner")
        self.assertEqual((contract.role, contract.kind, contract.output), (ROLE, "structured", "study_proposal"))
        self.assertIn("results or metrics of earlier runs", contract.do_not_load)

    def test_it_runs_as_itself_only(self):
        with self.assertRaises(PermissionError):
            study_planner.propose(self.ctx("agent:planner"), [answers(self.proposal)], self.request)


class ItProposes(World):
    def test_a_proposal_that_fits_gives_a_draft_in_one_call(self):
        provider = answers(self.proposal)
        found = study_planner.propose(self.ctx(), [provider], self.request)
        self.assertEqual((found["problems"], found["rounds"], len(provider.calls)), ([], 1, 1))
        self.assertEqual(found["draft"]["status"], "draft")
        self.assertEqual(found["draft"]["question"], self.request["question"])
        self.assertEqual(found["reasons"], self.proposal["reasons"])
        self.assertNotIn("reasons", found["draft"])

    def test_the_model_is_shown_the_request_and_what_the_code_can_run(self):
        provider = answers(self.proposal)
        study_planner.propose(self.ctx(), [provider], self.request)
        prompt = provider.calls[0]
        for hypothesis in self.request["hypotheses"]:
            self.assertIn(hypothesis["statement"], prompt)
        self.assertIn(self.request["question"].strip(), prompt)
        self.assertIn("diebold_mariano", prompt)
        self.assertIn("forecast_origin", prompt)
        self.assertNotIn("paired_bootstrap", prompt)

    def test_an_answer_with_a_hypothesis_in_it_is_not_a_proposal(self):
        worded = {**self.proposal, "hypotheses": [{"id": "H1", "statement": "A statement of the model's."}]}
        with self.assertRaises(InvalidOutput):
            study_planner.propose(self.ctx(), [answers(worded, worded)], self.request)

    def test_a_request_outside_its_contract_is_refused_before_any_call(self):
        del self.request["question"]
        provider = answers(self.proposal)
        with self.assertRaises(study_planner.StudyPlannerError) as raised:
            study_planner.propose(self.ctx(), [provider], self.request)
        self.assertIn("question", str(raised.exception))
        self.assertEqual(provider.calls, [])


    def test_a_request_no_proposal_can_make_pass_is_refused_before_any_call(self):
        # study-run-P7: the draft copies the request's metric_scale as written, and the checks
        # of the design refuse any other than the one this code computes. Asked anyway, the
        # model would spend both rounds on a problem it has no field to fix.
        self.request["metric_scale"] = "original"
        provider = answers(self.proposal, self.proposal)
        with self.assertRaises(study_planner.StudyPlannerError) as raised:
            study_planner.propose(self.ctx(), [provider], self.request)
        self.assertIn("metric_scale", str(raised.exception))
        self.assertEqual(provider.calls, [])
        self.assertEqual(self.count("task"), 0)

    def test_the_model_is_told_the_metrics_the_scale_and_the_settings_this_code_has(self):
        # study-run-P6: the checks of the design refuse a metric this code does not compute,
        # and the grid a setting a model does not take. Told so, a proposal need not find out
        # by being refused.
        from auditpapers import design, gridrun, metrics

        told = json.loads(study_planner.can_run())
        self.assertEqual(told["metrics"], sorted(metrics.METRICS))
        self.assertEqual(told["metric_scale"], design.SCALE)
        self.assertEqual(told["settings_a_model_run_here_takes"],
                         {name: list(takes) for name, takes in gridrun.TAKES.items()})
        provider = answers(self.proposal)
        study_planner.propose(self.ctx(), [provider], self.request)
        for word in ("smape", "moving_average_kernel", design.SCALE):
            self.assertIn(word, provider.calls[0])


class AskedOnceMore(World):
    def test_a_proposal_that_does_not_fit_is_sent_back_with_what_was_wrong(self):
        provider = answers(invented(self.proposal), self.proposal)
        found = study_planner.propose(self.ctx(), [provider], self.request)
        self.assertEqual((found["problems"], found["rounds"], len(provider.calls)), ([], 2, 2))
        self.assertNotIn("'Invented' is not a model the request allows", provider.calls[0])
        self.assertIn("'Invented' is not a model the request allows", provider.calls[1])
        self.assertNotIn("Invented", [model["name"] for model in found["draft"]["models"]])
        self.assertEqual(found["first_problems"], ["models: 'Invented' is not a model the request allows"])

    def test_what_the_checks_of_the_design_find_is_sent_back_too(self):
        short = copy.deepcopy(self.proposal)
        short["stopping_rule"]["max_runs"] = 3
        provider = answers(short, self.proposal)
        study_planner.propose(self.ctx(), [provider], self.request)
        self.assertIn("the design plans 10 runs and stops at 3", provider.calls[1])

    def test_a_second_proposal_that_does_not_fit_is_reported_and_not_asked_again(self):
        provider = answers(invented(self.proposal), invented(self.proposal), self.proposal)
        found = study_planner.propose(self.ctx(), [provider], self.request)
        self.assertEqual((found["rounds"], len(provider.calls)), (2, 2))
        self.assertEqual(found["problems"], ["models: 'Invented' is not a model the request allows"])
        self.assertFalse(found["ready"])

    def test_a_draft_is_ready_only_with_no_problem(self):
        self.assertTrue(study_planner.propose(self.ctx(), [answers(self.proposal)], self.request)["ready"])


class NothingInItsName(World):
    def test_no_approval_no_protocol_no_artifact_and_no_decision_is_written(self):
        before = {table: self.count(table) for table in ("approval", "protocol", "artifact", "decision", "claim")}
        study_planner.propose(self.ctx(), [answers(invented(self.proposal), self.proposal)], self.request)
        self.assertEqual({table: self.count(table) for table in before}, before)

    def test_each_call_is_recorded_with_the_version_of_the_contract(self):
        study_planner.propose(self.ctx(), [answers(invented(self.proposal), self.proposal)], self.request)
        rows = self.db.query("SELECT role, prompt_sha256, attempt_no, status FROM task ORDER BY attempt_no")
        self.assertEqual([(row["role"], row["attempt_no"], row["status"]) for row in rows],
                         [(ROLE, 1, "ok"), (ROLE, 2, "ok")])
        self.assertEqual({row["prompt_sha256"] for row in rows}, {roles.load("study-planner").sha256})
