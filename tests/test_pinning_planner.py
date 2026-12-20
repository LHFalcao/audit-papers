"""Pinning tests (review of 2026-12-14, mut-today-P8): what the study planner does that no test pinned."""
import json
import unittest

from test_study_planner import World, answers, invented

from auditpapers.agents import study_planner
from auditpapers.contracts import schema


class TheSecondRound(World):
    def test_it_is_shown_the_proposal_that_did_not_fit(self):  # SP08
        provider = answers(invented(self.proposal), self.proposal)
        study_planner.propose(self.ctx(), [provider], self.request)
        self.assertNotIn('"name": "Invented"', provider.calls[0])
        self.assertIn('"name": "Invented"', provider.calls[1])

    def test_it_is_told_every_problem_not_only_the_first(self):  # SP09
        wrong = invented(self.proposal)
        wrong["datasets"].append("elsewhere")
        provider = answers(wrong, self.proposal)
        found = study_planner.propose(self.ctx(), [provider], self.request)
        self.assertEqual(len(found["first_problems"]), 2)
        for problem in found["first_problems"]:
            self.assertIn(problem, provider.calls[1])


class WhatItIsShown(World):
    def test_every_choice_the_code_can_run_is_shown(self):  # SP18, SP19, SP20
        protocol = schema("study_protocol")["properties"]
        shown = json.loads(study_planner.can_run())
        self.assertEqual(shown["metrics_a_hypothesis_can_be_tested_on"], ["mae", "mse"])
        self.assertEqual(shown["corrections"],
                         protocol["analysis"]["properties"]["multiple_comparisons"]["properties"]["correction"]["enum"])
        self.assertEqual(shown["model_roles"], protocol["models"]["items"]["properties"]["role"]["enum"])
        provider = answers(self.proposal)
        study_planner.propose(self.ctx(), [provider], self.request)
        self.assertIn(study_planner.can_run(), provider.calls[0])

    def test_it_says_which_provider_answered(self):  # SP13
        found = study_planner.propose(self.ctx(), [answers(self.proposal)], self.request)
        self.assertEqual(found["provider"], "fake")


if __name__ == "__main__":
    unittest.main()
