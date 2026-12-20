"""`study conclude`: from a finished grid to tested hypotheses, results tables and judged claims.

A small study is run on a generated dataset. Concluding it tests its hypotheses, writes one
results table per metric, writes the two claims of each cell for the studied model and has them
judged within their cell. It stops there: nothing is sent for approval.
"""
import json
import os
import statistics
from unittest import mock

import _study
from _util import HUMAN, ROOT
from click.testing import CliRunner
from test_hypotheses import World as _World
from test_hypotheses import _code, study_body

from auditpapers import (
    conclude,
    conclusions,
    design,
    gridrun,
    invalidation,
    leakage,
    protocol,
    results_table,
    store,
)
from auditpapers.cli import main
from auditpapers.data import fetch
from auditpapers.db import connect
from auditpapers.provenance import Provenance

CELLS = ("synth-24-12", "synth-24-6")
WRITTEN = ("analysis", "claim", "claim_evidence", "dependency", "observation", "audit_log", "approval")
CORRECTOR = Provenance("tool:metrics", "tests", run_ref="rec_test")


def target(cell_id, model, metric="mse", published=1.0):
    dataset, lookback, horizon = cell_id.rsplit("-", 2)
    return {"cell": {"dataset": dataset, "lookback": int(lookback), "horizon": int(horizon)}, "model": model,
            "metric": metric, "published": published, "source": "human:owner",
            "tolerance": {"kind": "absolute", "value": 100}}


class World(_World):
    def concluded(self, **more):
        return conclude.run(self.db, self.home, self.directory, **more)

    def metric_ids(self, model, cell, metric="mse"):
        keys = [run.key for run in design.runs(self.body) if (run.model, run.cell.id) == (model, cell)]
        marks = ",".join("?" * len(keys))
        return [row["id"] for row in self.db.query(
            f"SELECT m.id FROM metric m JOIN run r ON r.id = m.run_id WHERE r.plan_key IN ({marks}) "
            "AND r.status = 'completed' AND m.name = ? AND m.status = 'current' ORDER BY r.seed", (*keys, metric))]

    def claims(self):
        return {(row["cell_id"], row["kind"]): dict(row) for row in self.db.query(
            "SELECT id, kind, cell_id, text, assessment, stale FROM claim ORDER BY created_at, id")}

    def values(self, model, cell):
        marks = ",".join("?" * len(self.metric_ids(model, cell)))
        return [row["value"] for row in self.db.query(
            f"SELECT m.value FROM metric m JOIN run r ON r.id = m.run_id WHERE m.id IN ({marks}) ORDER BY r.seed",
            tuple(self.metric_ids(model, cell)))]

    def depends(self, claim_id):
        return {row["depends_on_id"] for row in self.db.query(
            "SELECT depends_on_id FROM dependency WHERE dependent_type = 'claim' AND dependent_id = ?", (claim_id,))}

    def made_on(self, data, body=None):
        """``made`` on a dataset manifest of the test's own."""
        self.body = body or study_body()
        self.body["stopping_rule"]["on_failed_run"] = "report_as_failed"
        _study.write(self.directory, self.body, data)
        protocol.sign(self.directory, "human:owner", "study_protocol")
        store.ensure_project(self.db, self.body["id"], HUMAN)
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            gridrun.run(self.db, self.home, self.directory, repo_root=ROOT)
        return self


class Concluded(World):
    def test_the_hypotheses_are_tested(self):
        found = self.made().concluded()
        self.assertEqual([(t["hypothesis"], t["cell"]) for t in found["tests"]],
                         [("H1", CELLS[0]), ("H1", CELLS[1]), ("H2", CELLS[0]), ("H2", CELLS[1])])
        self.assertEqual(found["tests_written"], 4)

    def test_one_results_table_for_each_metric_with_every_planned_model(self):
        found = self.made().concluded()
        self.assertEqual(list(found["tables"]), self.body["metrics"])
        for metric, table in found["tables"].items():
            path = self.home / "studies" / "small-study" / f"results-{metric}.md"
            self.assertEqual(table["path"], str(path))
            text = path.read_text(encoding="utf-8")
            self.assertIn("| cell | DLinear | Linear | Repeat |", text)
            for cell in CELLS:
                self.assertIn(f"| {cell} |", text)
            self.assertIn(table["sha256"], text)
            self.assertEqual(table["aggregate"], self.body["analysis"]["aggregate"])

    def test_the_two_claims_of_each_cell_for_the_studied_model(self):
        found = self.made().concluded()
        claims = self.claims()
        self.assertEqual(sorted(claims), sorted((cell, kind) for cell in CELLS for kind in ("mechanism", "reproduction")))
        self.assertEqual(found["claims_written"], 4)
        self.assertEqual({(c["cell"], c["kind"], c["model"]) for c in found["claims"]},
                         {(cell, kind, "DLinear") for cell, kind in claims})
        for (cell, kind), claim in claims.items():
            evidence = [row["metric_id"] for row in self.db.query(
                "SELECT metric_id FROM claim_evidence WHERE claim_id = ?", (claim["id"],))]
            self.assertEqual(sorted(evidence), sorted(self.metric_ids("DLinear", cell)))
            # A claim depends on every metric row its assessment is read from: the mechanism also on the
            # ablation and on the reference it is set against; the reproduction, with no target of the
            # reference here, on nothing else.
            against = set(self.metric_ids("Linear", cell)) | set(self.metric_ids("Repeat", cell))
            self.assertEqual(self.depends(claim["id"]), set(evidence) | (against if kind == "mechanism" else set()))

    def test_a_claim_says_the_number_of_the_table_and_what_it_is_set_against(self):
        self.made().concluded()
        claims = self.claims()
        for cell in CELLS:
            rows = [{"cell": cell, "model": model, "metric": "mse", "seed": seed, "value": value, "metric_id": str(seed),
                     "scale": "standardized"} for model in ("DLinear", "Linear")
                    for seed, value in enumerate(self.values(model, cell))]
            table = results_table.build(rows, "mse")
            full, ablated = table.entry(cell, "DLinear").value, table.entry(cell, "Linear").value
            lookback, horizon = cell.split("-")[1:]
            for kind in ("reproduction", "mechanism"):
                text = claims[(cell, kind)]["text"]
                self.assertIn(f"{full:.4f}", text)
                self.assertIn("DLinear", text)
                self.assertIn(f"horizon {horizon}, lookback {lookback}", text)
                self.assertIn("2 run(s)", text)
            self.assertIn("No published value is registered for this cell", claims[(cell, "reproduction")]["text"])
            self.assertIn("the decomposition", claims[(cell, "mechanism")]["text"])
            self.assertIn(f"Without it (Linear): {ablated:.4f}", claims[(cell, "mechanism")]["text"])

    def test_a_claim_says_which_standard_deviation_it_gives(self):
        # numerics-P4: the spread a claim gives is the table's, the sample standard deviation (ADR-057).
        self.made().concluded()
        for (cell, kind), claim in self.claims().items():
            spread = statistics.stdev(self.values("DLinear", cell))
            self.assertIn(f"sample std {spread:.4f}", claim["text"], (cell, kind))

    def test_every_claim_is_judged_and_the_judge_is_told_the_roles_of_the_study(self):
        self.made()
        with mock.patch.object(conclusions, "challenge", wraps=conclusions.challenge) as judge:
            found = self.concluded()
        self.assertEqual(judge.call_count, 1)
        self.assertEqual(judge.call_args.kwargs["study"], {
            "roles": {"DLinear": "studied", "Linear": "ablation", "Repeat": "reference"},
            "ablation_of": {"Linear": "DLinear"}, "aggregate": "mean_over_seeds", "leaks": {}})
        for claim in self.claims().values():
            self.assertIn(claim["assessment"], ("supported", "weak", "refuted"))
        for claim in found["claims"]:
            self.assertEqual(claim["assessment"], self.claims()[(claim["cell"], claim["kind"])]["assessment"])
            # The series of the tests is generated: the judge says so of every claim, in its own words.
            self.assertEqual(claim["assessment"], "refuted")
            self.assertIn("the data is synthetic", claim["counterarguments"])

    def test_nothing_is_sent_for_approval(self):
        self.made().concluded()
        self.assertEqual(self.count("approval"), 0)


class Twice(World):
    def test_a_second_call_writes_nothing_and_says_the_same(self):
        first = self.made().concluded()
        before = {table: self.count(table) for table in WRITTEN}
        tables = {metric: (self.home / "studies" / "small-study" / f"results-{metric}.md").read_bytes()
                  for metric in self.body["metrics"]}
        second = self.concluded()
        self.assertEqual({table: self.count(table) for table in WRITTEN}, before)
        self.assertEqual((second["tests_written"], second["claims_written"]), (0, 0))
        self.assertEqual(second["tests"], first["tests"])
        self.assertEqual(second["claims"], first["claims"])
        self.assertEqual(second["tables"], first["tables"])
        self.assertEqual(second["ablations"], {**first["ablations"], "written": 0})
        for metric, text in tables.items():
            self.assertEqual((self.home / "studies" / "small-study" / f"results-{metric}.md").read_bytes(), text)


class Interrupted(World):
    def test_claims_left_unjudged_by_a_call_that_stopped_are_judged_by_the_next(self):
        self.made()
        with mock.patch.object(conclusions, "challenge", return_value=[]):
            first = self.concluded()
        self.assertEqual({claim["assessment"] for claim in first["claims"]}, {"proposed"})
        second = self.concluded()
        self.assertEqual(second["claims_written"], 0)
        self.assertNotIn("proposed", {claim["assessment"] for claim in second["claims"]})
        self.assertEqual(self.count("claim"), 4)


class WhatIsMissing(World):
    def test_a_cell_where_the_studied_model_never_completed_gets_no_claim_and_is_named(self):
        found = self.made(failed=lambda run: (run.model, run.cell.id) == ("DLinear", CELLS[1])).concluded()
        self.assertEqual({cell for cell, _ in self.claims()}, {CELLS[0]})
        self.assertEqual(found["unclaimed"], [{"cell": CELLS[1], "model": "DLinear"}])
        text = (self.home / "studies" / "small-study" / "results-mse.md").read_text(encoding="utf-8")
        self.assertIn("n/a", text)

    def test_a_claim_on_fewer_runs_than_planned_says_so(self):
        self.made(failed=lambda run: (run.model, run.seed, run.cell.id) == ("DLinear", 1, CELLS[0])).concluded()
        claims = self.claims()
        for kind in ("reproduction", "mechanism"):
            self.assertIn("1 run(s) of 2 planned", claims[(CELLS[0], kind)]["text"])
            self.assertNotIn("planned", claims[(CELLS[1], kind)]["text"])

    def test_without_an_ablation_completed_in_the_cell_the_mechanism_claim_says_so(self):
        found = self.made(failed=lambda run: (run.model, run.cell.id) == ("Linear", CELLS[0])).concluded()
        claims = self.claims()
        self.assertIn("No ablation of DLinear completed in this cell", claims[(CELLS[0], "mechanism")]["text"])
        self.assertIn("Without it (Linear)", claims[(CELLS[1], "mechanism")]["text"])
        self.assertEqual(self.depends(claims[(CELLS[0], "mechanism")]["id"]),
                         set(self.metric_ids("DLinear", CELLS[0])) | set(self.metric_ids("Repeat", CELLS[0])))
        self.assertEqual(found["claims_written"], 4)


class Refused(World):
    def test_a_grid_that_is_not_finished(self):
        self.body = study_body()
        _study.write(self.directory, self.body)
        with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
            gridrun.run(self.db, self.home, self.directory, repo_root=self.root, limit=3)
        with self.assertRaises(conclude.ConcludeError) as caught:
            self.concluded()
        self.assertIn("7 of 10", str(caught.exception))
        self.assertEqual((self.count("claim"), self.count("analysis")), (0, 0))
        self.assertFalse((self.home / "studies").exists())

    def test_a_statistic_the_code_does_not_have(self):
        body = study_body()
        body["hypotheses"][1]["test"]["statistic"] = "paired_bootstrap"
        self.made(body)
        with self.assertRaises(conclude.ConcludeError) as caught:
            self.concluded()
        self.assertIn("paired_bootstrap", str(caught.exception))
        self.assertEqual(self.count("claim"), 0)

    def test_a_grid_made_under_two_versions_of_its_protocol(self):
        # Three runs are made, the protocol is worded again and signed, and the grid is finished under it.
        self.body = study_body()
        self.body["stopping_rule"]["on_failed_run"] = "report_as_failed"
        store.ensure_project(self.db, self.body["id"], HUMAN)
        for statement, limit in ((None, 3), ("PLACEHOLDER. The same hypothesis, worded again.", None)):
            if statement:
                self.body["hypotheses"][0]["statement"] = statement
            _study.write(self.directory, self.body)
            protocol.sign(self.directory, "human:owner", "study_protocol")
            with mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_code())):
                gridrun.run(self.db, self.home, self.directory, repo_root=ROOT, limit=limit)
        early = [run.key for run in design.runs(self.body)][:3]
        with self.assertRaises(conclude.ConcludeError) as caught:
            self.concluded()
        said = str(caught.exception)
        self.assertIn("3 of the 10 final runs", said)
        self.assertIn("another version of its protocol", said)
        for key in early:
            self.assertIn(key, said)
        self.assertEqual((self.count("claim"), self.count("analysis")), (0, 0))
        self.assertFalse((self.home / "studies").exists())


class TheAggregate(World):
    def test_the_claim_and_the_judge_read_the_same_number_of_the_seeds(self):
        body = study_body()
        body["analysis"]["aggregate"] = "median_over_seeds"
        body["seeds"] = [1, 2, 3]            # with two seeds the median is the mean
        self.made(body)
        # The seeds set apart: the ablation (0.50) is 4% above the median of the model (0.48) and below
        # its mean (0.5317). The data is generated, so the judge does not compare a tolerance here
        # (tests/test_conclusions_study.py does); it does set the model against its ablation.
        project = self.db.one("SELECT id FROM project WHERE name = ?", (body["id"],))["id"]
        for model, values in (("DLinear", (0.720, 0.395, 0.480)), ("Linear", (0.50,) * 3)):
            for metric_id, value in zip(self.metric_ids(model, CELLS[0]), values, strict=True):
                invalidation.correct_metric(self.db, project, metric_id, value, "set by the tests", CORRECTOR)
        with mock.patch.object(conclusions, "challenge", wraps=conclusions.challenge) as judge:
            found = self.concluded()
        claim = next(claim for claim in found["claims"] if (claim["cell"], claim["kind"]) == (CELLS[0], "mechanism"))
        self.assertIn("explains the MSE of 0.4800 (median of 3 run(s)", claim["text"])
        self.assertIn("Without it (Linear): 0.5000", claim["text"])
        self.assertNotIn("the removed component does not explain the result", claim["counterarguments"])
        self.assertEqual(judge.call_args.kwargs["study"]["aggregate"], "median_over_seeds")


class TheAblation(World):
    """conclusions-G7: the comparison of the studied model with its ablation is an analysis row, not only a
    sentence of a claim and of the judge's observation."""

    def rows(self):
        return [{**dict(row), "design": json.loads(row["design_json"]), "result": json.loads(row["result_json"])}
                for row in self.db.query("SELECT * FROM analysis WHERE test = ? ORDER BY created_at, id",
                                         (conclude.ABLATION_TEST,))]

    def number(self, model, cell, metric):
        ids = self.metric_ids(model, cell, metric)
        values = [self.db.one("SELECT value FROM metric WHERE id = ?", (metric_id,))["value"] for metric_id in ids]
        return results_table.center(values, self.body["analysis"]["aggregate"]), ids

    def test_each_cell_and_metric_has_a_row_with_the_numbers_of_the_table(self):
        found = self.made().concluded()
        rows = self.rows()
        self.assertEqual(sorted((row["design"]["cell"], row["design"]["metric"]) for row in rows),
                         sorted((cell, metric) for cell in CELLS for metric in self.body["metrics"]))
        for row in rows:
            said, result = row["design"], row["result"]
            self.assertEqual((row["kind"], row["protocol_sha256"]),
                             ("exploratory", protocol.load(self.directory, "study_protocol").sha256))
            self.assertIn("not a confirmatory analysis", row["deviation"])
            self.assertEqual((said["model"], said["ablation"], said["removes"]), ("DLinear", "Linear", "the decomposition"))
            full, full_ids = self.number("DLinear", said["cell"], said["metric"])
            ablated, ablated_ids = self.number("Linear", said["cell"], said["metric"])
            self.assertEqual((result["model"]["value"], result["model"]["metric_ids"]), (full, full_ids))
            self.assertEqual((result["ablation"]["value"], result["ablation"]["metric_ids"]), (ablated, ablated_ids))
            self.assertEqual(result["difference"], ablated - full)
            self.assertEqual(result["explains"], ablated > full * 1.01)
        self.assertEqual(found["ablations"]["written"], len(rows))
        self.assertEqual([told["analysis_id"] for told in found["ablations"]["analyses"]], [row["id"] for row in rows])

    def test_the_mechanism_claim_and_its_judge_say_what_the_row_says(self):
        found = self.made().concluded()
        for cell in CELLS:
            row = next(row for row in self.rows() if (row["design"]["cell"], row["design"]["metric"]) == (cell, "mse"))
            claim = next(claim for claim in found["claims"] if (claim["cell"], claim["kind"]) == (cell, "mechanism"))
            self.assertIn(f"Without it (Linear): {row['result']['ablation']['value']:.4f}", claim["text"])
            self.assertEqual("the removed component does not explain the result" in claim["counterarguments"],
                             not row["result"]["explains"])

    def test_a_cell_where_the_ablation_did_not_complete_has_no_row(self):
        self.made(failed=lambda run: (run.model, run.cell.id) == ("Linear", CELLS[0])).concluded()
        self.assertEqual({row["design"]["cell"] for row in self.rows()}, {CELLS[1]})

    def test_after_a_correction_the_comparison_is_recorded_again_from_the_current_rows(self):
        self.made().concluded()
        before = self.rows()
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        invalidation.correct_metric(self.db, project, self.metric_ids("Linear", CELLS[0])[0], 0.40,
                                    "a correction made by the tests", CORRECTOR)
        again = self.concluded()
        added = self.rows()[len(before):]
        self.assertEqual([(row["design"]["cell"], row["design"]["metric"]) for row in added], [(CELLS[0], "mse")])
        self.assertEqual(added[0]["result"]["ablation"]["metric_ids"], self.metric_ids("Linear", CELLS[0]))
        told = {(item["cell"], item["metric"]): item["analysis_id"] for item in again["ablations"]["analyses"]}
        self.assertEqual(told[(CELLS[0], "mse")], added[0]["id"])
        self.assertEqual(again["ablations"]["written"], 1)

    def test_the_row_written_after_a_correction_names_the_row_it_replaces(self):
        self.made().concluded()
        before = self.rows()
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        invalidation.correct_metric(self.db, project, self.metric_ids("Linear", CELLS[0])[0], 0.40,
                                    "a correction made by the tests", CORRECTOR)
        self.concluded()
        added = self.rows()[len(before):]
        replaced = next(row for row in before if row["design"] == added[0]["design"])
        self.assertEqual(added[0]["result"]["replaces"], replaced["id"])
        self.assertIn("replaces", added[0]["deviation"])
        # A first row replaces nothing; the deviation says a later row of the same design would replace it.
        self.assertTrue(all(row["result"]["replaces"] is None for row in before))
        self.assertTrue(all("a later row of the same design replaces this one" in row["deviation"] for row in before))
        # Corrected twice, the newest row names the one before it.
        invalidation.correct_metric(self.db, project, self.metric_ids("Linear", CELLS[0])[0], 0.41,
                                    "a correction made by the tests", CORRECTOR)
        self.concluded()
        newest = self.rows()[-1]
        self.assertEqual((newest["design"], newest["result"]["replaces"]), (added[0]["design"], added[0]["id"]))


class AfterACorrection(World):
    """A corrected metric marks stale every claim whose assessment was read from it (invalidation.py)."""

    def corrected(self, model, cell, metric):
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        _, stale = invalidation.correct_metric(self.db, project, self.metric_ids(model, cell, metric)[0], 0.40,
                                               "a correction made by the tests", CORRECTOR)
        return {row_id for kind, row_id in stale if kind == "claim"}

    def test_the_claims_that_read_the_reference_go_stale_when_it_is_corrected(self):
        body = study_body()
        body["targets"] = [target(CELLS[0], "Repeat", "mae")]
        self.made(body).concluded()
        claims = self.claims()
        # The mechanism claim is set against the reference's MSE; the reproduction against its target, on MAE.
        self.assertEqual(self.corrected("Repeat", CELLS[0], "mse"), {claims[(CELLS[0], "mechanism")]["id"]})
        self.assertEqual(self.corrected("Repeat", CELLS[0], "mae"), {claims[(CELLS[0], "reproduction")]["id"]})
        self.assertEqual(self.corrected("Repeat", CELLS[1], "mae"), set())

    def test_after_the_reference_is_corrected_the_claim_is_written_and_judged_again(self):
        self.made().concluded()
        first = self.claims()[(CELLS[0], "mechanism")]
        self.corrected("Repeat", CELLS[0], "mse")
        again = self.concluded()
        self.assertEqual(again["claims_written"], 1)
        mechanism = next(claim for claim in again["claims"] if (claim["cell"], claim["kind"]) == (CELLS[0], "mechanism"))
        self.assertNotEqual(mechanism["claim_id"], first["id"])
        self.assertNotEqual(mechanism["assessment"], conclude.UNJUDGED)
        self.assertIn(self.metric_ids("Repeat", CELLS[0])[0], self.depends(mechanism["claim_id"]))


def planting(models):
    """The leak check of the predictions, with a finding of the tests' own on the runs of ``models``."""
    real = leakage.check_predictions

    def planted(frame, *args, **kwargs):
        found = real(frame, *args, **kwargs)
        model = frame["model"].iloc[0]
        return [*found, leakage.LeakFinding("predictions", f"PLANTED by the tests in {model}", {})] \
            if model in models else found
    return mock.patch.object(leakage, "check_predictions", planted)


class Leaks(World):
    """The leak checks are made again on the recorded files; what they find refutes the claims read from it."""

    def test_a_leak_in_the_split_of_the_data_is_said_against_every_claim_of_the_cell(self):
        data = _study.manifest()
        data["split"]["val"] = [500, 800]     # the validation rows overlap the training rows [0, 600]
        found = self.made_on(data).concluded()
        said = "val targets overlap or precede train targets"
        self.assertEqual(len(found["claims"]), 4)
        for claim in found["claims"]:
            self.assertEqual(claim["assessment"], "refuted")
            self.assertIn(f"the leak check found in the data of this cell: {said}", claim["counterarguments"])
        self.assertEqual(sorted({(leak["cell"], leak["model"], leak["message"]) for leak in found["leaks"]}),
                         sorted((cell, None, said) for cell in CELLS))

    def test_a_leak_in_the_predictions_of_the_ablation_is_said_against_the_mechanism_only(self):
        self.made()
        with planting({"Linear"}):
            found = self.concluded()
        for claim in found["claims"]:
            heard = "PLANTED by the tests in Linear" in claim["counterarguments"]
            self.assertEqual(heard, claim["kind"] == "mechanism", claim)
        self.assertEqual({(leak["cell"], leak["model"]) for leak in found["leaks"]}, {(cell, "Linear") for cell in CELLS})
        for claim in found["claims"]:
            for leak in found["leaks"]:
                if claim["kind"] == "mechanism" and leak["cell"] == claim["cell"]:
                    self.assertIn(f"the leak check found in run {leak['run_id']} of Linear", claim["counterarguments"])

    def test_a_leak_found_after_the_claims_were_judged_reaches_them_once(self):
        self.made().concluded()
        with planting({"DLinear"}):
            again = self.concluded()
            self.assertEqual(again["claims_written"], 0)
            for claim in again["claims"]:
                self.assertIn("PLANTED by the tests in DLinear", claim["counterarguments"])
            before = {table: self.count(table) for table in WRITTEN}
            third = self.concluded()
        self.assertEqual({table: self.count(table) for table in WRITTEN}, before)
        self.assertEqual(third["claims"], again["claims"])


class TheDataOfTheLeakChecks(World):
    """The leak checks are made again on the data as the grid read it: a real dataset from the bronze layer.
    Conclude has no reader of its own any more: the checks are made in one place (`hypotheses.leaks`), on what
    the grid's public reader gives (`gridrun.series`)."""

    def test_a_real_dataset_is_read_as_the_grid_read_it_and_its_absence_is_said(self):
        folder = _study.remote(self.root, self.home)
        found = protocol.load(folder, "study_protocol")
        entry = found.body["datasets"][0]
        kind, theirs = gridrun._load(self.home, folder, entry)
        ours = gridrun.series(self.home, found)[entry["name"]]
        self.assertEqual((kind, ours.manifest["kind"]), ("real", "real"))
        self.assertTrue((ours.values == theirs.values).all())
        self.assertEqual(ours.split, theirs.split)
        self.assertFalse(hasattr(conclude, "_series") or hasattr(conclude, "_leaks"))
        fetch.locate(self.home, ours.manifest).unlink()
        self.assertIn("not found in the bronze layer", gridrun.series(self.home, found)[entry["name"]])


class TheCommand(World):
    def call(self, *, home=True):
        env = {"AUDITPAPERS_HOME": str(self.home)} if home else {}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            if home:
                return CliRunner().invoke(main, ["study", "conclude", str(self.directory)])
            os.environ.pop("AUDITPAPERS_HOME", None)
            # A guard that regressed would fall back to ./var: run in an empty folder of this test.
            here, cwd = os.getcwd(), self.root / "cwd"
            cwd.mkdir(exist_ok=True)
            os.chdir(cwd)
            try:
                out = CliRunner().invoke(main, ["study", "conclude", str(self.directory)])
            finally:
                os.chdir(here)
            self.assertFalse((cwd / "var").exists())
            return out

    def test_it_runs_only_in_a_scratch_home(self):
        _study.write(self.directory, study_body())
        out = self.call(home=False)
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("set AUDITPAPERS_HOME to a scratch home", out.output)

    def test_it_concludes_and_says_what_it_did(self):
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        self.made()
        out = self.call()
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("4 test(s) of hypotheses, 4 written now", out.output)
        self.assertIn("H1  synth-24-12  DLinear against Linear", out.output)
        self.assertIn("results-mse.md", out.output)
        self.assertIn("36 error analysis row(s), 36 written now", out.output)
        self.assertIn("errors-mae.md", out.output)
        self.assertIn("4 claim(s), 4 written now", out.output)
        self.assertIn("reproduction  synth-24-6  DLinear  refuted", out.output)
        self.assertIn("against: the data is synthetic", out.output)
        self.assertIn("nothing was sent for approval", out.output)
        again = self.call()
        self.assertEqual(again.exit_code, 0, again.output)
        self.assertIn("4 test(s) of hypotheses, 0 written now", again.output)
        self.assertIn("36 error analysis row(s), 0 written now", again.output)
        self.assertIn("4 claim(s), 0 written now", again.output)

    def test_a_grid_that_is_not_finished_is_said(self):
        _study.write(self.directory, study_body())
        out = self.call()
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("the grid is not finished", out.output)
