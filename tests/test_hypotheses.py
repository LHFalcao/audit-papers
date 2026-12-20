"""The tests of a study's hypotheses: one per hypothesis and cell, corrected over the whole study.

A small study is run once on a generated dataset; each test reads its runs from a copy of the
database. The loss of a forecast origin is the mean over the seeds of the model; the family of
the correction is every test of the study; what the code does not have is refused.
"""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _study
from _runs import a_run
from _util import HUMAN, ROOT, memory_db

from auditpapers import design, gridrun, hypotheses, leakage, metrics, pilot, protocol, store
from auditpapers.stats import multiple
from auditpapers.stats.dm import diebold_mariano
from auditpapers.tables import read_table

H2 = {"id": "H2", "statement": "PLACEHOLDER. The studied model differs from the reference.",
      "source": "human:owner", "prediction": "A different mean squared error.",
      "refuted_if": "The test does not reject equal accuracy.",
      "test": {"comparison": ["DLinear", "Repeat"], "metric": "mse", "statistic": "diebold_mariano",
               "alpha": 0.05, "unit_of_analysis": "forecast_origin"}}


def study_body():
    body = _study.body()
    body["hypotheses"].append(copy.deepcopy(H2))
    return body


class World(unittest.TestCase):
    """A study in a temporary home; ``failed`` plan keys get a failed run before the grid is run."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home, self.directory = self.root / "home", self.root / "study"
        self.db = memory_db()

    def made(self, body=None, failed=lambda run: False, signed=True):
        self.body = body or study_body()
        self.body["stopping_rule"]["on_failed_run"] = "report_as_failed"
        _study.write(self.directory, self.body)
        if signed:
            protocol.sign(self.directory, "human:owner", "study_protocol")
        project = store.ensure_project(self.db, self.body["id"], HUMAN)
        for run in design.runs(self.body):
            if failed(run):
                a_run(self.db, project, status="failed", plan_key=run.key)
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            gridrun.run(self.db, self.home, self.directory, repo_root=ROOT)
        return self

    def examine(self, **more):
        return hypotheses.run(self.db, self.home, self.directory, **more)

    def rows(self):
        return [{"id": row["id"], "kind": row["kind"], "deviation": row["deviation"],
                 "experiment": row["experiment_id"], "design": json.loads(row["design_json"]),
                 "result": json.loads(row["result_json"]), "sha": row["protocol_sha256"]}
                for row in self.db.query("SELECT * FROM analysis WHERE test = ? ORDER BY created_at, id",
                                         (hypotheses.TEST,))]

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]

    def losses(self, model, cell, loss="squared_error"):
        """The loss per forecast origin of each completed final run of a model in a cell, by seed."""
        found = {}
        for run in design.runs(self.body):
            if (run.model, run.cell.id) == (model, cell):
                row = self.db.one("SELECT a.uri FROM run r JOIN artifact a ON a.run_id = r.id WHERE r.plan_key = ? "
                                  "AND r.status = 'completed' AND a.kind = 'predictions'", (run.key,))
                if row:
                    found[run.seed] = metrics.origin_losses(read_table(self.home / row["uri"]), loss)
        return found


_CODE = None


def _code():
    global _CODE
    if _CODE is None:
        _CODE = pilot.code_state(ROOT)
    return _CODE


class EveryTest(World):
    def test_one_row_for_each_hypothesis_in_each_of_its_cells(self):
        found = self.made().examine()
        rows = self.rows()
        self.assertEqual([(r["design"]["hypothesis"], r["design"]["cell"]) for r in rows],
                         [("H1", "synth-24-12"), ("H1", "synth-24-6"), ("H2", "synth-24-12"), ("H2", "synth-24-6")])
        self.assertEqual(found["written"], 4)
        self.assertEqual([t["analysis_id"] for t in found["tests"]], [r["id"] for r in rows])
        experiment = self.db.one("SELECT id FROM experiment WHERE name = 'grid'")["id"]
        for row in rows:
            self.assertEqual((row["kind"], row["deviation"], row["experiment"]), ("confirmatory", None, experiment))
            self.assertEqual(row["design"]["study"], "small-study")
            self.assertEqual(row["design"]["unit_of_analysis"], "forecast_origin")
            self.assertEqual(row["result"]["test"], "diebold_mariano")
            self.assertEqual(len(row["sha"]), 64)

    def test_a_row_says_which_runs_of_which_seeds_it_read(self):
        self.made().examine()
        first = self.rows()[0]["design"]
        self.assertEqual(first["models"], ["DLinear", "Linear"])
        self.assertEqual(first["seeds"], {"DLinear": [1, 2], "Linear": [1, 2]})
        for model in ("DLinear", "Linear"):
            keys = [run.key for run in design.runs(self.body) if (run.model, run.cell.id) == (model, "synth-24-12")]
            ids = [self.db.one("SELECT id FROM run WHERE plan_key = ?", (key,))["id"] for key in keys]
            self.assertEqual(first["runs"][model], ids)
        reference = self.rows()[2]["design"]
        self.assertEqual(reference["seeds"]["Repeat"], [None])

    def test_the_loss_of_an_origin_is_the_mean_over_the_seeds_of_each_model(self):
        self.made().examine()
        for row in self.rows():
            a, b = row["design"]["models"]
            cell = row["design"]["cell"]
            mean = {}
            for model in (a, b):
                series = list(self.losses(model, cell).values())
                mean[model] = sum(s.to_numpy() for s in series) / len(series)
            horizon = int(cell.rsplit("-", 1)[1])
            said = diebold_mariano(mean[a], mean[b], h=horizon,
                                   alternative="less" if row["design"]["hypothesis"] == "H1" else "two-sided")
            self.assertEqual(row["result"]["result"]["p_value"], said.p_value)
            self.assertEqual(row["result"]["p_value"], said.p_value)
            self.assertEqual(row["design"]["n_units"], len(mean[a]))
            self.assertEqual(row["result"]["result"]["h"], horizon)

    def test_the_direction_written_in_the_hypothesis_is_the_alternative_tested(self):
        body = study_body()
        body["hypotheses"][1]["test"]["direction"] = "second_better"
        self.made(body).examine()
        said = {r["design"]["hypothesis"]: (r["design"]["direction"], r["result"]["result"]["alternative"])
                for r in self.rows()}
        self.assertEqual(said, {"H1": ("first_better", "less"), "H2": ("second_better", "greater")})

    def test_a_hypothesis_with_no_direction_is_tested_two_sided(self):
        self.made().examine()
        self.assertEqual({(r["design"]["direction"], r["result"]["result"]["alternative"])
                          for r in self.rows() if r["design"]["hypothesis"] == "H2"}, {("two_sided", "two-sided")})

    def test_the_absolute_error_is_the_loss_of_a_hypothesis_on_mae(self):
        body = study_body()
        body["metrics"] = sorted({*body["metrics"], "mae"})
        body["hypotheses"][1]["test"]["metric"] = "mae"
        self.made(body).examine()
        row = next(r for r in self.rows() if (r["design"]["hypothesis"], r["design"]["cell"]) == ("H2", "synth-24-6"))
        a = list(self.losses("DLinear", "synth-24-6", "absolute_error").values())
        b = list(self.losses("Repeat", "synth-24-6", "absolute_error").values())
        said = diebold_mariano(sum(s.to_numpy() for s in a) / len(a), b[0].to_numpy(), h=6)
        self.assertEqual(row["result"]["p_value"], said.p_value)
        self.assertEqual(row["design"]["loss"], "absolute_error")

    def test_the_tests_of_a_study_that_is_not_signed_are_exploratory(self):
        self.made(signed=False).examine()
        self.assertEqual({(r["kind"], r["deviation"]) for r in self.rows()},
                         {("exploratory", "the study protocol is not signed")})

    def test_no_claim_is_written(self):
        self.made().examine()
        self.assertEqual(self.count("claim"), 0)


class TheCorrection(World):
    def test_the_family_is_every_test_of_the_study(self):
        self.made().examine()
        rows = self.rows()
        adjusted = multiple.adjust([r["result"]["p_value"] for r in rows], "holm")
        for row, value in zip(rows, adjusted, strict=True):
            self.assertEqual(row["result"]["adjusted_p_value"], value)
            self.assertEqual(row["result"]["correction"], "holm")
            self.assertEqual(row["result"]["family"], 4)
            self.assertEqual(row["result"]["reject_h0"], value < 0.05)
            self.assertEqual(row["result"]["alpha"], 0.05)

    def test_the_correction_is_the_one_the_study_asks_for(self):
        for correction in ("bonferroni", "none"):
            with self.subTest(correction):
                self.setUp()
                body = study_body()
                body["analysis"]["multiple_comparisons"] = {
                    "correction": correction, "reason": "Written for the test of the correction."}
                self.made(body).examine()
                rows = self.rows()
                self.assertEqual([r["result"]["adjusted_p_value"] for r in rows],
                                 multiple.adjust([r["result"]["p_value"] for r in rows], correction))
                self.assertEqual({r["result"]["correction"] for r in rows}, {correction})

    def test_each_hypothesis_is_judged_at_its_own_level(self):
        body = study_body()
        body["hypotheses"][1]["test"]["alpha"] = 0.999
        self.made(body).examine()
        for row in self.rows():
            alpha = 0.999 if row["design"]["hypothesis"] == "H2" else 0.05
            self.assertEqual(row["result"]["alpha"], alpha)
            self.assertEqual(row["result"]["reject_h0"], row["result"]["adjusted_p_value"] < alpha)


class Twice(World):
    def test_a_second_call_writes_nothing_and_says_the_same(self):
        first = self.made().examine()
        before = (self.count("analysis"), self.count("audit_log"))
        second = self.examine()
        self.assertEqual((self.count("analysis"), self.count("audit_log")), before)
        self.assertEqual(second["written"], 0)
        self.assertEqual(second["tests"], first["tests"])


class WhatIsMissing(World):
    def test_a_seed_that_failed_is_left_out_and_the_test_is_exploratory(self):
        self.made(failed=lambda run: (run.model, run.seed, run.cell.id) == ("DLinear", 1, "synth-24-12")).examine()
        rows = {(r["design"]["hypothesis"], r["design"]["cell"]): r for r in self.rows()}
        for hypothesis in ("H1", "H2"):
            row = rows[(hypothesis, "synth-24-12")]
            self.assertEqual(row["kind"], "exploratory")
            self.assertIn("DLinear", row["deviation"])
            self.assertIn("seed 1", row["deviation"])
            self.assertEqual(row["design"]["seeds"]["DLinear"], [2])
            self.assertIsNotNone(row["result"]["p_value"])
            self.assertEqual(rows[(hypothesis, "synth-24-6")]["kind"], "confirmatory")

    def test_a_model_with_no_completed_run_in_a_cell_is_not_tested_there(self):
        self.made(failed=lambda run: (run.model, run.cell.id) == ("Linear", "synth-24-6")).examine()
        rows = self.rows()
        missing = next(r for r in rows if (r["design"]["hypothesis"], r["design"]["cell"]) == ("H1", "synth-24-6"))
        self.assertEqual(missing["kind"], "exploratory")
        self.assertIn("no completed run of Linear", missing["deviation"])
        self.assertIsNone(missing["result"]["p_value"])
        self.assertEqual(missing["result"]["reject_h0"], False)
        self.assertEqual(missing["result"]["adjusted_p_value"], 1.0)
        # It still counts in the family: the others are corrected for four tests, not three.
        self.assertEqual({r["result"]["family"] for r in rows}, {4})
        self.assertEqual([r["result"]["adjusted_p_value"] for r in rows],
                         multiple.adjust([1.0 if r["result"]["p_value"] is None else r["result"]["p_value"]
                                          for r in rows], "holm"))


class NoTuningPoint(World):
    def test_a_model_whose_tuning_runs_all_failed_is_reported_and_its_tests_say_why(self):
        body = study_body()
        for item in body["models"][:2]:
            item["tuning"] = {"budget_runs": 2, "per": "study", "selection": "validation",
                              "space": {"learning_rate": [0.01, 0.001] if item["name"] == "DLinear" else [0.02, 0.002]}}
        real = gridrun.DLinear.fit

        def fit(model, prepared, **said):
            if said["learning_rate"] in (0.02, 0.002):         # every tuning point of Linear diverges
                raise ValueError("the training broke")
            return real(model, prepared, **said)

        with mock.patch.object(gridrun.DLinear, "fit", fit):
            self.made(body)
        found = self.examine()
        self.assertEqual(found["written"], 4)
        rows = {(r["design"]["hypothesis"], r["design"]["cell"]): r for r in self.rows()}
        for cell in ("synth-24-12", "synth-24-6"):
            linear = rows[("H1", cell)]
            self.assertEqual(linear["kind"], "exploratory")
            self.assertIn("no tuning run of Linear completed", linear["deviation"])
            self.assertNotIn("seed", linear["deviation"])
            self.assertIsNone(linear["result"]["p_value"])
            self.assertEqual((rows[("H2", cell)]["kind"], rows[("H2", cell)]["deviation"]), ("confirmatory", None))


class ALeak(World):
    """P-09: a test whose pipeline or runs show leakage is exploratory, with what the check found."""

    def test_a_split_whose_validation_range_overlaps_the_training_range(self):
        data = _study.manifest()
        data["split"] = {"scheme": "written for the test", "train": [0, 600], "val": [550, 800], "test": [800, 1000]}
        self.body = study_body()
        self.body["stopping_rule"]["on_failed_run"] = "report_as_failed"
        _study.write(self.directory, self.body, data)
        protocol.sign(self.directory, "human:owner", "study_protocol")
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            ran = gridrun.run(self.db, self.home, self.directory, repo_root=ROOT)
        self.assertEqual(ran["completed"], 10)
        self.assertTrue(any("val targets overlap or precede train targets" in item for item in ran["leak_findings"]))
        self.examine()
        for row in self.rows():
            self.assertEqual(row["kind"], "exploratory")
            self.assertIn("the leak check of the pipeline found: val targets overlap or precede train targets",
                          row["deviation"])

    def test_what_the_leak_check_of_a_run_read_finds(self):
        self.made()
        flagged = self.db.one("SELECT r.id FROM run r JOIN model m ON m.id = r.model_id WHERE m.name = 'Repeat' "
                              "ORDER BY r.created_at LIMIT 1")["id"]
        real = leakage.check_predictions

        def check(frame, *args, **more):
            found = real(frame, *args, **more)
            if set(frame["run_id"]) == {flagged}:
                found.append(leakage.LeakFinding("predictions", "saved targets fall outside the protocol's test range",
                                                 {}))
            return found

        with mock.patch.object(leakage, "check_predictions", check):
            self.examine()
        rows = {(r["design"]["hypothesis"], r["design"]["cell"]): r for r in self.rows()}
        cell = next(r["design"]["cell"] for r in rows.values() if flagged in r["design"]["runs"].get("Repeat", []))
        self.assertEqual(rows[("H2", cell)]["kind"], "exploratory")
        self.assertIn(f"the leak check of run {flagged} found: saved targets fall outside",
                      rows[("H2", cell)]["deviation"])
        self.assertEqual(rows[("H1", cell)]["kind"], "confirmatory")       # H1 does not read the Repeat run

    def test_the_series_must_be_there_to_be_checked(self):
        self.made()
        (self.directory / "dataset_manifest.yaml").unlink()
        with self.assertRaisesRegex(hypotheses.HypothesisError, "synth: its manifest cannot be read"):
            self.examine()
        self.assertEqual(self.rows(), [])


class AnotherVersion(World):
    def test_a_test_that_reads_runs_made_under_an_earlier_version_is_exploratory(self):
        # Version 1 is signed and run; the owner sees the numbers, turns H1 round, adds a seed and signs again.
        self.made()
        first = protocol.load(self.directory, "study_protocol").sha256
        body = study_body()
        body["hypotheses"][0]["test"]["direction"] = "second_better"
        body["seeds"] = [1, 2, 3]
        self.made(body)
        self.examine()
        rows = self.rows()
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["kind"], "exploratory")
            self.assertIn("made under another version of the protocol", row["deviation"])
            self.assertIn(first[:12], row["deviation"])
            self.assertEqual(len(row["design"]["seeds"]["DLinear"]), 3)

    def test_the_deviation_says_only_what_the_code_knows_of_the_other_version(self):
        # Version 2 only adds a seed: every hypothesis reads as in version 1, so the test was registered
        # before those runs. The code does not compare the versions; it must not say otherwise.
        self.made()
        body = study_body()
        body["seeds"] = [1, 2, 3]
        self.made(body)
        self.examine()
        for row in self.rows():
            self.assertEqual(row["kind"], "exploratory")
            self.assertNotIn("was not registered before them", row["deviation"])
            self.assertIn("whether this test was registered before them is not checked here", row["deviation"])

    def test_a_reworded_hypothesis_on_runs_of_its_own_version_is_still_confirmatory(self):
        body = study_body()
        body["hypotheses"][1]["statement"] = "PLACEHOLDER. Reworded before any run was made."
        self.made(body).examine()
        self.assertEqual({(r["kind"], r["deviation"]) for r in self.rows()}, {("confirmatory", None)})


class Refused(World):
    def refused(self, body=None, *, made=True, **more):
        if made:
            self.made(body)
        with self.assertRaises(hypotheses.HypothesisError) as caught:
            self.examine(**more)
        self.assertEqual(self.rows(), [])
        return str(caught.exception)

    def test_a_statistic_the_code_does_not_have(self):
        for statistic in ("wilcoxon_signed_rank", "paired_bootstrap"):
            with self.subTest(statistic):
                self.setUp()
                self.body = study_body()
                self.body["hypotheses"][1]["test"]["statistic"] = statistic
                _study.write(self.directory, self.body)
                message = self.refused(made=False)
                self.assertIn("H2", message)
                self.assertIn(statistic, message)

    def test_a_unit_of_analysis_the_code_does_not_have(self):
        for unit in ("cell", "seed"):
            with self.subTest(unit):
                self.setUp()
                self.body = study_body()
                self.body["seeds"] = [1, 2, 3, 4, 5]     # the design asks for five before a test across seeds
                self.body["hypotheses"][0]["test"]["unit_of_analysis"] = unit
                _study.write(self.directory, self.body)
                message = self.refused(made=False)
                self.assertIn("H1", message)
                self.assertIn(unit, message)

    def test_a_grid_that_is_not_finished(self):
        self.body = study_body()
        _study.write(self.directory, self.body)
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            gridrun.run(self.db, self.home, self.directory, repo_root=ROOT, limit=3)
        message = self.refused(made=False)
        self.assertIn("7 of 10", message)

    def test_a_study_with_nothing_run(self):
        self.body = study_body()
        _study.write(self.directory, self.body)
        self.assertIn("10 of 10", self.refused(made=False))

    def test_a_prediction_table_that_is_not_the_one_recorded(self):
        self.made()
        row = self.db.one("SELECT a.uri FROM artifact a JOIN run r ON r.id = a.run_id JOIN model m ON m.id = r.model_id "
                          "WHERE a.kind = 'predictions' AND m.name = 'Linear' ORDER BY a.created_at LIMIT 1")
        other = self.db.one("SELECT a.uri FROM artifact a JOIN run r ON r.id = a.run_id JOIN model m ON m.id = r.model_id "
                            "WHERE a.kind = 'predictions' AND m.name = 'Repeat' ORDER BY a.created_at LIMIT 1")
        shutil.copyfile(self.home / other["uri"], self.home / row["uri"])
        self.assertIn("not the file that was recorded", self.refused(made=False))


if __name__ == "__main__":
    unittest.main()
