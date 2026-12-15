"""The error analyses of a study: where the error of each model lies in each cell.

For every cell and model with a completed final run, the error by forecast step, by channel and by
period of the forecast origin, averaged over the seeds, is recorded as an exploratory analysis: a
description with no hypothesis. Nothing is judged from it and no claim is made from it.
"""
import json
from unittest import mock

import _study
import numpy as np
from test_conclude import World as Concluding
from test_hypotheses import _code, study_body

from auditpapers import design, erroranalysis, gridrun, hypotheses, metrics
from auditpapers.tables import read_table

CELLS, MODELS = ("synth-24-12", "synth-24-6"), ("DLinear", "Linear", "Repeat")


class World(Concluding):
    def analysed(self, **more):
        return erroranalysis.run(self.db, self.home, self.directory, **more)

    def errors(self):
        return [{"id": row["id"], "kind": row["kind"], "deviation": row["deviation"],
                 "experiment": row["experiment_id"], "design": json.loads(row["design_json"]),
                 "result": json.loads(row["result_json"]), "sha": row["protocol_sha256"]}
                for row in self.db.query("SELECT * FROM analysis WHERE test = ? ORDER BY created_at, id",
                                         (erroranalysis.TEST,))]

    def frames(self, model, cell):
        found = {}
        for run in design.runs(self.body):
            if (run.model, run.cell.id) == (model, cell):
                row = self.db.one("SELECT a.uri FROM run r JOIN artifact a ON a.run_id = r.id WHERE r.plan_key = ? "
                                  "AND r.status = 'completed' AND a.kind = 'predictions'", (run.key,))
                if row:
                    found[run.seed] = read_table(self.home / row["uri"])
        return found


class Recorded(World):
    def test_one_row_for_each_cell_model_metric_and_breakdown(self):
        found = self.made().analysed()
        rows = self.errors()
        self.assertEqual(found["written"], 36)
        self.assertEqual(len(rows), 36)
        self.assertEqual({(r["design"]["cell"], r["design"]["model"], r["design"]["metric"], r["design"]["by"])
                          for r in rows},
                         {(cell, model, metric, by) for cell in CELLS for model in MODELS
                          for metric in ("mse", "mae") for by in metrics.BREAKDOWNS})

    def test_every_row_is_exploratory_and_says_why(self):
        self.made().analysed()
        experiment = self.db.one("SELECT e.id, p.sha256 FROM experiment e JOIN protocol p ON p.id = e.protocol_id "
                                 "WHERE e.name = 'grid'")
        for row in self.errors():
            self.assertEqual(row["kind"], "exploratory")
            self.assertIn("no hypothesis", row["deviation"])
            self.assertEqual((row["experiment"], row["sha"]), (experiment["id"], experiment["sha256"]))

    def test_the_values_are_the_breakdown_of_each_seed_averaged_over_the_seeds(self):
        self.made().analysed()
        frames = self.frames("DLinear", "synth-24-6")
        self.assertEqual(sorted(frames), [1, 2])
        for by in metrics.BREAKDOWNS:
            row = next(r for r in self.errors() if (r["design"]["cell"], r["design"]["model"],
                                                    r["design"]["metric"], r["design"]["by"])
                       == ("synth-24-6", "DLinear", "mae", by))
            each = [metrics.error_breakdown(frame, by, "absolute_error") for frame in frames.values()]
            self.assertEqual(row["result"]["parts"], [str(part) for part in each[0].index])
            np.testing.assert_allclose(row["result"]["values"], (each[0].to_numpy() + each[1].to_numpy()) / 2,
                                       rtol=0, atol=1e-15)
            self.assertEqual(row["design"]["seeds"], [1, 2])
            self.assertEqual(len(row["design"]["runs"]), 2)
            self.assertEqual(row["design"]["loss"], "absolute_error")

    def test_the_parts_of_the_step_breakdown_are_the_steps_of_the_horizon(self):
        self.made().analysed()
        row = next(r for r in self.errors() if (r["design"]["cell"], r["design"]["by"]) == ("synth-24-6", "step"))
        self.assertEqual(len(row["result"]["parts"]), 6)
        self.assertEqual(next(r for r in self.errors() if r["design"]["by"] == "period")["result"]["parts"],
                         ["1", "2", "3"])

    def test_what_it_says_back_names_the_lowest_and_the_highest_part(self):
        found = self.made().analysed()
        self.assertEqual(len(found["analyses"]), 36)
        for told in found["analyses"]:
            row = next(r for r in self.errors() if r["id"] == told["analysis_id"])
            values = row["result"]["values"]
            self.assertEqual(told["highest"], {"part": row["result"]["parts"][int(np.argmax(values))],
                                               "value": max(values)})
            self.assertEqual(told["lowest"], {"part": row["result"]["parts"][int(np.argmin(values))],
                                              "value": min(values)})


class Twice(World):
    def test_a_second_call_writes_nothing_and_says_the_same(self):
        first = self.made().analysed()
        before = self.count("analysis")
        second = self.analysed()
        self.assertEqual((second["written"], self.count("analysis")), (0, before))
        self.assertEqual(second["analyses"], first["analyses"])


class TheFile(World):
    def test_one_file_for_each_metric_with_every_cell_and_model(self):
        found = self.made().analysed()
        self.assertEqual(sorted(found["files"]), ["mae", "mse"])
        for metric, path in found["files"].items():
            text = (self.home / "studies" / self.body["id"] / f"errors-{metric}.md").read_text(encoding="utf-8")
            self.assertEqual(str(self.home / "studies" / self.body["id"] / f"errors-{metric}.md"), path)
            for word in (*CELLS, *MODELS, "exploratory", "protocol sha256"):
                self.assertIn(word, text)

    def test_the_file_is_written_again_by_a_second_call(self):
        found = self.made().analysed()
        path = self.home / "studies" / self.body["id"] / "errors-mse.md"
        first = path.read_text(encoding="utf-8")
        path.unlink()
        self.analysed()
        self.assertEqual(path.read_text(encoding="utf-8"), first)
        self.assertEqual(sorted(found["files"]), ["mae", "mse"])


class WhatIsMissing(World):
    def test_a_failed_seed_is_left_out_and_named(self):
        self.made(failed=lambda run: (run.model, run.cell.id, run.seed) == ("DLinear", "synth-24-6", 2)).analysed()
        row = next(r for r in self.errors() if (r["design"]["cell"], r["design"]["model"]) == ("synth-24-6", "DLinear"))
        self.assertEqual((row["design"]["seeds"], row["design"]["failed_seeds"]), ([1], [2]))

    def test_a_model_with_no_completed_run_in_a_cell_gets_no_row_and_is_named(self):
        found = self.made(failed=lambda run: (run.model, run.cell.id) == ("DLinear", "synth-24-6")).analysed()
        self.assertEqual(found["written"], 30)
        self.assertEqual(found["missing"], [{"cell": "synth-24-6", "model": "DLinear"}])


class Refused(World):
    def test_a_grid_that_is_not_finished(self):
        self.body = study_body()
        _study.write(self.directory, self.body)
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            gridrun.run(self.db, self.home, self.directory, repo_root=self.root, limit=3)
        with self.assertRaises(erroranalysis.ErrorAnalysisError) as caught:
            self.analysed()
        self.assertIn("the grid is not finished", str(caught.exception))
        self.assertEqual(self.errors(), [])

    def test_a_prediction_table_that_is_not_the_file_recorded(self):
        self.made()
        row = self.db.one("SELECT a.uri FROM artifact a WHERE a.kind = 'predictions' ORDER BY a.created_at LIMIT 1")
        (self.home / row["uri"]).write_bytes(b"changed")
        with self.assertRaises(erroranalysis.ErrorAnalysisError) as caught:
            self.analysed()
        self.assertIn("not the file that was recorded", str(caught.exception))
        self.assertEqual(self.errors(), [])


class InTheConclusion(World):
    def test_concluding_a_study_writes_the_error_analyses_once(self):
        found = self.made().concluded()
        self.assertEqual((found["errors"]["written"], len(found["errors"]["analyses"])), (36, 36))
        self.assertEqual(sorted(found["errors"]["files"]), ["mae", "mse"])
        again = self.concluded()
        self.assertEqual(again["errors"]["written"], 0)
        self.assertEqual(len(self.errors()), 36)

    def test_the_tests_of_hypotheses_and_the_claims_are_what_they_were_without_them(self):
        found = self.made().concluded()
        self.assertEqual(len(found["tests"]), 4)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM analysis WHERE test = ?", (hypotheses.TEST,))["n"], 4)
        self.assertEqual(len(found["claims"]), 4)
        for claim in found["claims"]:
            self.assertNotIn("error_analysis", claim["counterarguments"])
