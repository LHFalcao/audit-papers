"""The draft of a study from the owner's request and a planner's proposal (ADR-059).

No model here: a request and a proposal are written by hand and put together by code. The owner's
parts are copied as written, the proposal has no field for a hypothesis, and what is put together
is checked by the study contract and the checks of the design.
"""
import copy
import unittest

import _study
import yaml
from _util import ROOT

from auditpapers import design, studydraft
from auditpapers.contracts import errors_for

REASONS = {key: f"Because this is what the {key} of a small study needs." for key in studydraft.REASONS}


def split(body: dict) -> tuple[dict, dict]:
    """A study protocol taken apart into the request it could have come from and the proposal."""
    request = {key: copy.deepcopy(body[key]) for key in ("id", "version", "question", "metric_scale") }
    request |= {key: copy.deepcopy(body[key]) for key in ("paper", "normalization", "evaluation_mode", "notes",
                                                          "deviations_from_paper") if key in body}
    request["task_kind"] = body["task"]["kind"]
    request["datasets"] = copy.deepcopy(body["datasets"])
    request["hypotheses"], tests = [], []
    for hypothesis in body["hypotheses"]:
        test = hypothesis["test"]
        mine = {key: copy.deepcopy(hypothesis[key]) for key in ("id", "statement", "source", "prediction",
                                                               "refuted_if")}
        mine |= {"comparison": list(test["comparison"]), "metric": test["metric"]}
        mine |= {key: copy.deepcopy(value) for key, value in (("direction", test.get("direction")),
                                                              ("cells", hypothesis.get("cells"))) if value}
        request["hypotheses"].append(mine)
        tests.append({"hypothesis": hypothesis["id"], "statistic": test["statistic"], "alpha": test["alpha"],
                      "unit_of_analysis": test["unit_of_analysis"]})
    request["models"], models = [], []
    for model in body["models"]:
        request["models"].append({key: copy.deepcopy(value) for key, value in model.items()
                                  if key not in ("role", "tuning", "executor")}
                                 | {"executors": [model.get("executor", "local")]})
        models.append({"name": model["name"], "role": model["role"], "tuning": copy.deepcopy(model["tuning"])}
                      | ({"executor": model["executor"]} if "executor" in model else {}))
    proposal = {"datasets": [entry["name"] for entry in body["datasets"]],
                "task": {key: copy.deepcopy(value) for key, value in body["task"].items() if key != "kind"},
                "models": models, "seeds": list(body["seeds"]), "metrics": list(body["metrics"]), "tests": tests,
                "analysis": copy.deepcopy(body["analysis"]), "stopping_rule": copy.deepcopy(body["stopping_rule"]),
                "reasons": dict(REASONS)}
    return request, proposal


def parts():
    return split(_study.body())


def said(request, proposal) -> str:
    return " ".join(studydraft.assemble(request, proposal)[1])


class TheContracts(unittest.TestCase):
    def test_a_request_and_a_proposal_meet_their_contracts(self):
        request, proposal = parts()
        self.assertEqual(errors_for("study_request", request), [])
        self.assertEqual(errors_for("study_proposal", proposal), [])

    def test_a_hypothesis_of_a_request_is_a_persons(self):
        request, _ = parts()
        request["hypotheses"][0]["source"] = "agent:planner"
        self.assertTrue(errors_for("study_request", request))

    def test_a_proposal_has_no_field_for_a_hypothesis_or_a_question(self):
        for key, value in (("hypotheses", []), ("question", "Another question, of the model's."),
                           ("id", "another-study")):
            _, proposal = parts()
            proposal[key] = value
            self.assertTrue(errors_for("study_proposal", proposal), key)
        _, proposal = parts()
        proposal["tests"][0]["statement"] = "A statement of the model's."
        self.assertTrue(errors_for("study_proposal", proposal))
        _, proposal = parts()
        proposal["tests"][0]["comparison"] = ["Linear", "DLinear"]
        self.assertTrue(errors_for("study_proposal", proposal))

    def test_every_choice_of_a_proposal_has_its_reason(self):
        for key in studydraft.REASONS:
            _, proposal = parts()
            del proposal["reasons"][key]
            self.assertTrue(errors_for("study_proposal", proposal), key)

    def test_hyperparameters_are_never_selected_on_the_test_range(self):
        _, proposal = parts()
        proposal["models"][0]["tuning"] = {"budget_runs": 2, "space": {"learning_rate": [0.1, 0.01]},
                                           "selection": "test"}
        self.assertTrue(errors_for("study_proposal", proposal))


class PutTogether(unittest.TestCase):
    def test_a_protocol_taken_apart_and_put_together_is_the_same_protocol_as_a_draft(self):
        for body in (_study.body(), _study.body(tuned=True)):
            draft, problems = studydraft.assemble(*split(body))
            self.assertEqual(problems, [])
            self.assertEqual(draft, {**body, "status": "draft"})

    def test_the_draft_meets_the_study_contract_and_the_checks_of_the_design(self):
        draft, problems = studydraft.assemble(*parts())
        self.assertEqual(problems, [])
        self.assertEqual(errors_for("study_protocol", draft), [])
        self.assertEqual(design.problems(draft), [])

    def test_the_owners_parts_are_the_ones_of_the_request_whatever_the_proposal_holds(self):
        request, proposal = parts()
        draft, _ = studydraft.assemble(request, proposal)
        self.assertEqual(draft["question"], request["question"])
        for mine, drafted in zip(request["hypotheses"], draft["hypotheses"], strict=True):
            for key in ("id", "statement", "source", "prediction", "refuted_if"):
                self.assertEqual(drafted[key], mine[key])
            self.assertEqual((drafted["test"]["comparison"], drafted["test"]["metric"]),
                             (mine["comparison"], mine["metric"]))

    def test_a_draft_is_a_draft(self):
        self.assertEqual(studydraft.assemble(*parts())[0]["status"], "draft")

    def test_a_model_or_a_dataset_the_proposal_leaves_out_is_not_in_the_draft(self):
        request, proposal = parts()
        request["models"].append({"name": "Spare", "origin": {"kind": "own"}, "executors": ["local"]})
        request["datasets"].append({"name": "spare", "manifest": "spare_manifest.yaml"})
        draft, problems = studydraft.assemble(request, proposal)
        self.assertEqual(problems, [])
        self.assertNotIn("Spare", [model["name"] for model in draft["models"]])
        self.assertEqual([entry["name"] for entry in draft["datasets"]], ["synth"])


class Refused(unittest.TestCase):
    def test_a_request_on_a_scale_this_code_does_not_compute_is_refused_before_any_model_is_asked(self):
        # The draft copies metric_scale from the request: no proposal could make it pass.
        request, _ = parts()
        request["metric_scale"] = "original"
        self.assertEqual(errors_for("study_request", request), [])
        self.assertIn("metric_scale: 'original' is not computed by this code", " ".join(
            studydraft.request_problems(request)))
        request["metric_scale"] = "standardized"
        self.assertEqual(studydraft.request_problems(request), [])

    def test_a_model_or_a_dataset_the_request_does_not_allow(self):
        request, proposal = parts()
        proposal["models"].append({"name": "Invented", "role": "baseline", "tuning": {"budget_runs": 0}})
        self.assertIn("models: 'Invented' is not a model the request allows", said(request, proposal))
        request, proposal = parts()
        proposal["datasets"].append("elsewhere")
        self.assertIn("datasets: 'elsewhere' is not a dataset the request allows", said(request, proposal))

    def test_an_executor_the_request_does_not_allow_for_the_model(self):
        request, proposal = parts()
        proposal["models"][0]["executor"] = "kaggle"
        self.assertIn("models.DLinear: the request allows the executor(s) local, not kaggle", said(request, proposal))

    def test_each_hypothesis_has_its_test_once_and_no_test_is_of_another(self):
        request, proposal = parts()
        proposal["tests"] = []
        self.assertIn("tests: the hypothesis H1 has no test", said(request, proposal))
        request, proposal = parts()
        proposal["tests"].append(dict(proposal["tests"][0]))
        self.assertIn("tests: the hypothesis H1 has 2 tests", said(request, proposal))
        request, proposal = parts()
        proposal["tests"].append({**proposal["tests"][0], "hypothesis": "H9"})
        self.assertIn("tests: H9 is not a hypothesis of the request", said(request, proposal))

    def test_a_test_this_code_cannot_run(self):
        request, proposal = parts()
        proposal["tests"][0]["statistic"] = "paired_bootstrap"
        self.assertIn("H1 asks for paired_bootstrap: this code has diebold_mariano", said(request, proposal))

    def test_what_the_checks_of_the_design_find_is_said(self):
        request, proposal = parts()
        proposal["stopping_rule"]["max_runs"] = 3
        problems = studydraft.assemble(request, proposal)[1]
        self.assertIn("stopping_rule: the design plans 10 runs and stops at 3", problems)

    def test_a_proposal_that_leaves_out_a_cell_the_owners_hypothesis_names(self):
        # H1 of the request names horizons 12 and 6: the draft may not test it on 6 alone.
        request, proposal = parts()
        proposal["task"]["horizons"] = [6]
        self.assertIn("hypotheses.H1: names the horizon 12, which the grid does not have", said(request, proposal))
        request, proposal = parts()
        proposal["task"]["exclude"] = [{"horizon": 12, "reason": "A reason of the planner's own."}]
        self.assertIn("hypotheses.H1: names the horizon 12, and task.exclude[0] removes every cell of the grid "
                      "with it", said(request, proposal))

    def test_a_metric_or_a_configuration_name_this_code_cannot_use(self):
        request, proposal = parts()
        proposal["metrics"] = ["mse", "mase"]
        self.assertIn("metrics: 'mase' is not a metric this code computes", said(request, proposal))
        request, proposal = parts()
        proposal["models"][0]["tuning"] = {"budget_runs": 2, "per": "study", "selection": "validation",
                                           "space": {"weight_decay": [0.0, 0.1]}}
        proposal["models"][1]["tuning"]["reason"] = "Kept at the configuration written for it."
        self.assertIn("models.DLinear: tuning.space names weight_decay, which its configuration does not have",
                      said(request, proposal))

    def test_a_model_twice_in_the_proposal(self):
        request, proposal = parts()
        proposal["models"].append(dict(proposal["models"][0]))
        self.assertIn("models: 'DLinear' is in the proposal twice", said(request, proposal))

    def test_a_request_or_a_proposal_outside_its_contract_is_said_and_nothing_is_put_together(self):
        request, proposal = parts()
        del request["question"]
        draft, problems = studydraft.assemble(request, proposal)
        self.assertIsNone(draft)
        self.assertTrue(any(problem.startswith("request:") for problem in problems), problems)
        request, proposal = parts()
        proposal["hypotheses"] = []
        draft, problems = studydraft.assemble(request, proposal)
        self.assertIsNone(draft)
        self.assertTrue(any(problem.startswith("proposal:") for problem in problems), problems)


class TheExample(unittest.TestCase):
    def test_the_example_request_meets_its_contract_and_asks_for_what_the_example_study_holds(self):
        folder = ROOT / "protocols" / "examples" / "study"
        request = yaml.safe_load((folder / "request.yaml").read_text(encoding="utf-8"))
        self.assertEqual(errors_for("study_request", request), [])
        body = yaml.safe_load((folder / "protocol.yaml").read_text(encoding="utf-8"))
        self.assertEqual(request, split(body)[0])
        draft, problems = studydraft.assemble(request, split(body)[1])
        self.assertEqual((problems, draft), ([], {**body, "status": "draft"}))
