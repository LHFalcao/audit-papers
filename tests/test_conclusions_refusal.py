"""A call of `study conclude` that is refused leaves nothing behind, and a grid whose final runs were
reported with no tuning point is concluded (review of the study group: P10-conclude-writes-then-refuses).

Before, the hypothesis tests were recorded and both results tables written, and only then the error
analyses refused a grid with runs left `unchosen`, which `grid.REPORTED` says is finished. Now such a
grid is not refused; and whatever refuses a call after its tests were recorded undoes them: the rows of
a call are one transaction, and the files are written after the last check that can refuse.
"""
from unittest import mock

import _study
from _util import HUMAN, ROOT
from test_conclude import World
from test_hypotheses import _code, study_body

from auditpapers import (
    audit,
    conclude,
    design,
    erroranalysis,
    grid,
    gridrun,
    protocol,
    results_table,
    store,
)

TABLES = ("analysis", "claim", "claim_evidence", "dependency", "observation", "audit_log", "approval")


def tuned_and_one_model_never_trains():
    """The small study with a tuning budget for its two trained models, and a training that breaks at
    every tuning point of the second: no point is chosen for it, and its final runs are never made."""
    body = study_body()
    for item in body["models"][:2]:
        item["tuning"] = {"budget_runs": 2, "per": "study", "selection": "validation",
                          "space": {"learning_rate": [0.01, 0.001] if item["name"] == "DLinear" else [0.02, 0.002]}}
    real = gridrun.DLinear.fit

    def fit(model, prepared, **said):
        if said["learning_rate"] in (0.02, 0.002):
            raise ValueError("the training broke")
        return real(model, prepared, **said)

    return body, mock.patch.object(gridrun.DLinear, "fit", fit)


class Refusal(World):
    def counts(self):
        return {table: self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]  # nosec B608: the test's own names
                for table in TABLES}

    def files(self):
        folder = self.home / "studies"
        return sorted(path.name for path in folder.rglob("*") if path.is_file()) if folder.exists() else []

    def refused(self, patch, said):
        before = self.counts()
        with patch, self.assertRaisesRegex(conclude.ConcludeError, said):
            self.concluded()
        self.assertEqual(self.counts(), before)             # not one row, the tests of the hypotheses included
        self.assertEqual(self.files(), [])
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_call_the_error_analyses_refuse_writes_no_row_and_no_file(self):
        self.made()
        self.refused(mock.patch.object(erroranalysis, "run", side_effect=erroranalysis.ErrorAnalysisError(
            "the prediction table of a run is not the file that was recorded")), "not the file that was recorded")

    def test_a_call_a_results_table_refuses_writes_no_row_and_no_file(self):
        self.made()
        self.refused(mock.patch.object(results_table, "build", side_effect=results_table.TableError(
            "'mse' has rows on different scales: standardized, original")), "no results table for mse")

    def test_the_call_after_a_refused_one_concludes_as_a_first_call(self):
        self.made()
        self.refused(mock.patch.object(erroranalysis, "run", side_effect=erroranalysis.ErrorAnalysisError("no")),
                     "no")
        found = self.concluded()
        self.assertEqual((found["tests_written"], found["claims_written"]), (4, 4))
        self.assertEqual(self.files(), ["errors-mae.md", "errors-mse.md", "results-mae.md", "results-mse.md"])
        again = self.concluded()
        self.assertEqual((again["tests_written"], again["claims_written"], again["errors"]["written"]), (0, 0, 0))


class Unchosen(World):
    """study-run-P10 with its other half: the error analyses read `grid.REPORTED` as the tests do."""

    def setUp(self):
        super().setUp()
        body, breaking = tuned_and_one_model_never_trains()
        with breaking:
            self.made(body)
        self.state = grid.state(self.db, self.body)

    def test_the_grid_has_final_runs_left_with_no_point_and_is_finished(self):
        final = [row for row in self.state.runs if row.kind == "final"]
        self.assertEqual(sorted({row.status for row in final}), ["completed", "unchosen"])
        self.assertEqual(sum(row.status == "unchosen" for row in final), 4)
        self.assertTrue(all(row.status in grid.REPORTED for row in final))

    def test_it_is_concluded_and_the_model_never_trained_is_said_missing(self):
        found = self.concluded()
        self.assertEqual(len(found["tests"]), 4)
        self.assertEqual({entry["model"] for entry in found["errors"]["missing"]}, {"Linear"})
        self.assertEqual(len(found["errors"]["missing"]), 2)
        self.assertGreater(found["errors"]["written"], 0)
        self.assertNotIn("Linear", {entry["model"] for entry in found["errors"]["analyses"]})
        self.assertEqual(found["claims_written"], 4)
        # Every test that names the model never trained says why it is not confirmatory.
        named = [test for test in found["tests"] if "Linear" in test["models"]]
        self.assertTrue(named)
        for test in named:
            self.assertEqual(test["kind"], "exploratory")
            self.assertIn("no tuning run of Linear completed", test["deviation"])
        again = self.concluded()
        self.assertEqual((again["tests_written"], again["claims_written"], again["errors"]["written"]), (0, 0, 0))

    def test_the_error_analyses_alone_take_such_a_grid_too(self):
        self.concluded()
        found = erroranalysis.run(self.db, self.home, self.directory)
        self.assertEqual((found["written"], len(found["missing"])), (0, 2))


class UnchosenUnderTwoVersions(World):
    """A grid with final runs never made is a finished grid for the first refusal of `study conclude` too
    (`conclude.other_versions` reads `grid.REPORTED`): final runs made under another version of the
    protocol are refused there, before a test is written."""

    def test_final_runs_of_an_earlier_version_are_refused_in_a_grid_with_unchosen_runs(self):
        self.body, breaking = tuned_and_one_model_never_trains()
        self.body["stopping_rule"]["on_failed_run"] = "report_as_failed"
        store.ensure_project(self.db, self.body["id"], HUMAN)
        tuning = sum(row.kind != "final" for row in grid.state(self.db, self.body).runs)
        for statement, limit in ((None, tuning + 3), ("PLACEHOLDER. The same hypothesis, worded again.", None)):
            if statement:
                self.body["hypotheses"][0]["statement"] = statement
            _study.write(self.directory, self.body)
            protocol.sign(self.directory, "human:owner", "study_protocol")
            with breaking, mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
                gridrun.run(self.db, self.home, self.directory, repo_root=ROOT, limit=limit)
        final = [row for row in grid.state(self.db, self.body).runs if row.kind == "final"]
        self.assertEqual(sorted({row.status for row in final}), ["completed", "unchosen"])
        before = {table: self.count(table) for table in TABLES}
        with self.assertRaises(conclude.ConcludeError) as caught:
            self.concluded()
        self.assertIn("another version of its protocol", str(caught.exception))
        self.assertIn(f"of the {len(final)} final runs", str(caught.exception))
        self.assertEqual({table: self.count(table) for table in TABLES}, before)
        self.assertFalse((self.home / "studies").exists())


class WhereTheRunsCameFrom(World):
    """study-run-G3, ADR-057: a report says which runs came from where."""

    def test_every_cell_and_model_says_how_many_runs_each_executor_made(self):
        found = self.made().concluded()
        self.assertEqual(len(found["sources"]), 2 * len(self.body["models"]))
        by = {(entry["cell"], entry["model"]): entry["runs"] for entry in found["sources"]}
        self.assertEqual(by[("synth-24-12", "DLinear")], {"local-cpu": 2})
        self.assertEqual(by[("synth-24-12", "Repeat")], {"local-cpu": 1})
        for metric in self.body["metrics"]:
            text = (self.home / "studies" / self.body["id"] / f"results-{metric}.md").read_text(encoding="utf-8")
            self.assertIn("## Where the runs came from (ADR-057)", text)
            self.assertIn("| synth-24-12 | DLinear | local-cpu: 2 |", text)
            self.assertIn(f"table sha256: {found['tables'][metric]['sha256']}", text)

    def test_a_run_made_elsewhere_is_named_with_its_device(self):
        self.made()
        run = self.db.one("SELECT r.id FROM run r JOIN model m ON m.id = r.model_id WHERE m.name = 'DLinear' "
                          "AND r.status = 'completed' AND r.plan_key LIKE 'run-%' ORDER BY r.created_at, r.id LIMIT 1")
        with mock.patch.object(conclude.hypotheses, "source", side_effect=lambda db, project_id, run_id: (
                "manual (Tesla T4, torch 2.14.1)" if run_id == run["id"] else "local-cpu")):
            found = self.concluded()
        mixed = [entry for entry in found["sources"] if len(entry["runs"]) > 1]
        self.assertEqual(len(mixed), 1)
        self.assertEqual(mixed[0]["runs"], {"manual (Tesla T4, torch 2.14.1)": 1, "local-cpu": 1})
        text = (self.home / "studies" / self.body["id"] / "results-mse.md").read_text(encoding="utf-8")
        self.assertIn("manual (Tesla T4, torch 2.14.1): 1; local-cpu: 1 |", text)


class OneSourceOfTheLeakFindings(World):
    """conclusions-P6 met by the study group's tests: the leak checks of a study are made in one place
    (`hypotheses.leaks`), once per call, and the conclusions read what the tests read."""

    def test_the_checks_of_a_call_are_made_once_for_each_cell_and_each_completed_final_run(self):
        from auditpapers import hypotheses, leakage

        self.made()
        final = [row for row in grid.state(self.db, self.body).runs if row.kind == "final"]
        with mock.patch.object(leakage, "check_predictions", wraps=leakage.check_predictions) as tables, \
                mock.patch.object(leakage, "run_all", wraps=leakage.run_all) as pipelines:
            found = self.concluded()
        self.assertEqual(tables.call_count, sum(row.status == "completed" for row in final))
        self.assertEqual(pipelines.call_count, 2)                       # the two cells of the small study
        self.assertEqual(found["leaks"], [])
        self.assertEqual(hypotheses.run(self.db, self.home, self.directory)["leaks"], found["leaks"])

    def test_a_finding_in_the_pipeline_of_one_cell_marks_the_tests_of_that_cell_only(self):
        from auditpapers import hypotheses, leakage

        self.made()
        first, other = [cell.id for cell in design.cells(self.body)]
        real = gridrun.pipeline_findings

        def planted(data, cell):
            found = real(data, cell)
            return [*found, leakage.LeakFinding("scaling", "a planted finding", {})] if cell.id == first else found

        with mock.patch.object(gridrun, "pipeline_findings", side_effect=planted):
            found = hypotheses.run(self.db, self.home, self.directory)
        self.assertEqual([(leak["cell"], leak["run_id"], leak["message"]) for leak in found["leaks"]],
                         [(first, None, "a planted finding")])
        by_cell = {cell: [test for test in found["tests"] if test["cell"] == cell] for cell in (first, other)}
        self.assertTrue(by_cell[first] and by_cell[other])
        for test in by_cell[first]:
            self.assertEqual(test["kind"], "exploratory")
            self.assertIn("the leak check of the pipeline found: a planted finding", test["deviation"])
        for test in by_cell[other]:                       # the pipeline of the other cell found nothing
            self.assertEqual(test["kind"], "confirmatory")
            self.assertNotIn("a planted finding", test["deviation"] or "")

    def test_a_finding_reaches_the_tests_and_the_judge_from_the_same_list(self):
        from auditpapers import hypotheses, leakage

        self.made()
        run = self.db.one("SELECT r.id FROM run r JOIN model m ON m.id = r.model_id WHERE m.name = 'DLinear' "
                          "AND r.status = 'completed' AND r.plan_key LIKE 'run-%' ORDER BY r.created_at, r.id LIMIT 1")
        real = leakage.check_predictions

        def planted(frame, *more):
            found = real(frame, *more)
            if frame["run_id"].iloc[0] == run["id"]:
                found = [*found, leakage.LeakFinding("predictions", "a planted finding", {})]
            return found

        with mock.patch.object(leakage, "check_predictions", side_effect=planted):
            found = self.concluded()
            alone = hypotheses.run(self.db, self.home, self.directory)
        self.assertEqual([(leak["run_id"], leak["model"], leak["message"]) for leak in found["leaks"]],
                         [(run["id"], "DLinear", "a planted finding")])
        self.assertEqual(alone["leaks"], found["leaks"])
        cell = found["leaks"][0]["cell"]
        tests = [test for test in found["tests"] if test["cell"] == cell and "DLinear" in test["models"]]
        self.assertTrue(tests)
        for test in tests:
            self.assertEqual(test["kind"], "exploratory")
            self.assertIn(f"the leak check of run {run['id']} found: a planted finding", test["deviation"])
        claims = [claim for claim in found["claims"] if claim["cell"] == cell]
        self.assertTrue(claims)
        for claim in claims:
            self.assertEqual(claim["assessment"], "refuted")
            self.assertIn("a planted finding", claim["counterarguments"])
