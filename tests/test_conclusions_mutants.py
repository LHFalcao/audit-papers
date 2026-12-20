"""Tests written by the mutation lens of the review of 2026-12-14 (mut-today-P1, mut-today-P7).

Each one kills a mutant of `conclusions.py` or `erroranalysis.py` that no other test killed; the
mutant is named beside the test (CO: conclusions, EA: error analyses, MB: the breakdown in
`metrics`). They pin what the judge of gate 4 tells and records (the arguments of its last
judgement, and only those; a horizon the evidence does not agree on), and what the error
analyses do with one seed, a metric with no loss per row, and what they refuse.
"""
import unittest
from unittest import mock

import _study
import numpy as np
import pandas as pd
from test_conclusions_selfcontained import GOOD_TEXT, Judged
from test_conclusions_study import A, B, cell
from test_error_breakdown import table
from test_erroranalysis import World
from test_hypotheses import study_body

from auditpapers import conclusions, erroranalysis, memory, metrics
from auditpapers.provenance import Provenance


def one_failed(run):
    return (run.model, run.cell.id, run.seed) == ("DLinear", "synth-24-6", 2)


class TheLastWord(unittest.TestCase):
    def test_the_arguments_told_are_the_ones_the_judge_recorded_last(self):  # CO19
        world = Judged(cell(A), tests=[])
        claim = world.written(GOOD_TEXT + " See Table 2.")
        _, first = world.judged(claim)
        # The test of the hypothesis is recorded after the first judgement: the second one hears less.
        world._add("analysis", experiment_id=world.experiment, kind="confirmatory", test="hypothesis_test",
                   design_json={"study": "s", "hypothesis": "H", "cell": A, "models": ["Studied", "Ablated"],
                                "metric": "mse"},
                   result_json={"reject_h0": True, "result": {"mean_difference": -0.1}},
                   protocol_sha256="9" * 64, deviation=None)
        _, last = world.judged(claim)
        self.assertNotEqual(first, last)
        self.assertEqual(conclusions.arguments_of(world.db, world.project, claim),
                         " | ".join(argument["text"] for argument in last))

    def test_another_observation_that_names_the_claim_is_not_its_arguments(self):  # CO20
        world = Judged(cell(A))
        claim = world.written(GOOD_TEXT + " See Table 2.")
        _, arguments = world.judged(claim)
        later = Provenance("human:owner", "tests")    # written after the judgement
        memory.observe(world.db, world.project, f"the owner read {claim}: to be discussed", later)
        self.assertEqual(conclusions.arguments_of(world.db, world.project, claim),
                         " | ".join(argument["text"] for argument in arguments))


class WhatTheEvidenceAgreesOn(unittest.TestCase):
    def test_a_horizon_the_evidence_does_not_agree_on_is_not_asked_for(self):  # CO11
        world = Judged(cell(A) + cell(B))
        claim = world._add("claim", experiment_id=world.experiment, kind="mechanism", cell_id=A,
                           text="Studied: the part removed in Ablated explains the MSE of 0.3781 on Series.")
        for key in (("Studied", A, "final"), ("Studied", B, "final")):
            for metric in world.metrics[key]:
                world._add("claim_evidence", claim_id=claim, metric_id=metric, relation="supports")
        _, arguments = world.judged(claim)
        self.assertEqual([argument["text"] for argument in arguments if "(C003)" in argument["text"]], [])


class TheValuesOfTheErrorAnalyses(World):
    def test_a_metric_with_no_loss_per_row_is_left_out(self):  # EA01
        body = study_body()
        body["metrics"] = ["mse", "mae", "rmse"]
        found = self.made(body).analysed()
        self.assertEqual(found["written"], 36)
        self.assertNotIn("rmse", {row["design"]["metric"] for row in self.errors()})

    def test_with_one_seed_left_the_values_are_that_seed_s(self):  # EA07
        self.made(failed=one_failed).analysed()
        frame = self.frames("DLinear", "synth-24-6")[1]
        for by in metrics.BREAKDOWNS:
            row = next(r for r in self.errors() if (r["design"]["cell"], r["design"]["model"], r["design"]["metric"],
                                                    r["design"]["by"]) == ("synth-24-6", "DLinear", "mse", by))
            np.testing.assert_allclose(row["result"]["values"],
                                       metrics.error_breakdown(frame, by, "squared_error").to_numpy(), rtol=0, atol=0)

    def test_what_it_says_back_names_the_first_and_the_last_part(self):  # EA10
        found = self.made().analysed()
        for told in found["analyses"]:
            row = next(r for r in self.errors() if r["id"] == told["analysis_id"])
            parts, values = row["result"]["parts"], row["result"]["values"]
            self.assertEqual(told["first"], {"part": parts[0], "value": values[0]})
            self.assertEqual(told["last"], {"part": parts[-1], "value": values[-1]})

    def test_only_the_period_says_all_its_values(self):  # EA20
        found = self.made().analysed()
        for told in found["analyses"]:
            row = next(r for r in self.errors() if r["id"] == told["analysis_id"])
            self.assertEqual(told["values"], row["result"]["values"] if told["by"] == "period" else None)

    def test_the_file_says_how_many_seeds_failed(self):  # EA11
        self.made(failed=one_failed).analysed()
        text = (self.home / "studies" / self.body["id"] / "errors-mse.md").read_text(encoding="utf-8")
        self.assertIn("| DLinear | 1 (1 failed) |", text)
        self.assertIn("| Linear | 2 |", text)


class WhatTheErrorAnalysesRefuse(World):
    def refused(self, said):
        with self.assertRaises(erroranalysis.ErrorAnalysisError) as caught:
            self.analysed()
        self.assertIn(said, str(caught.exception))
        self.assertEqual(self.errors(), [])

    def test_a_prediction_table_changed_on_disk_says_nothing_is_analysed(self):  # EA04
        self.made()
        row = self.db.one("SELECT a.uri FROM artifact a WHERE a.kind = 'predictions' ORDER BY a.created_at LIMIT 1")
        (self.home / row["uri"]).write_bytes(b"changed")
        self.refused("is not the file that was recorded: nothing is analysed from it")

    def test_seeds_whose_parts_differ_are_not_averaged(self):  # EA05
        self.made()
        real, calls = metrics.error_breakdown, []

        def shifted(frame, by, loss):
            calls.append(by)
            found = real(frame, by, loss)
            return found if len(calls) % 2 else found.rename(index=lambda part: f"other {part}")

        with mock.patch.object(metrics, "error_breakdown", shifted):
            self.refused("the seeds do not have the same steps; their errors cannot be averaged")

    def test_a_breakdown_that_cannot_be_made_names_the_model_the_cell_and_the_breakdown(self):  # EA08
        self.made()
        with mock.patch.object(metrics, "error_breakdown", side_effect=ValueError("2 forecast origin(s)")):
            self.refused("DLinear in synth-24-12, by step: 2 forecast origin(s)")

    def test_a_protocol_changed_after_its_runs(self):  # EA14
        self.made()
        self.body["notes"] = "Changed after the grid ran."
        _study.write(self.directory, self.body)
        self.refused("no run of this version of the study protocol is recorded")

    def test_a_design_with_problems(self):  # EA19
        self.made()
        self.body["stopping_rule"]["max_runs"] = 3
        _study.write(self.directory, self.body)
        self.refused("the design has problems")


class TheBreakdown(unittest.TestCase):
    def test_a_breakdown_by_a_column_that_is_not_one_of_the_three_is_refused_by_name(self):  # MB01
        for by in ("t0", "y_true"):
            with self.assertRaises(ValueError) as caught:
                metrics.error_breakdown(table(), by)
            self.assertEqual(str(caught.exception), f"unknown breakdown: {by}")
        self.assertIsInstance(metrics.error_breakdown(table(), "step"), pd.Series)


if __name__ == "__main__":
    unittest.main()
