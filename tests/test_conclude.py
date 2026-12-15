"""`study conclude`: from a finished grid to tested hypotheses, results tables and judged claims.

A small study is run on a generated dataset. Concluding it tests its hypotheses, writes one
results table per metric, writes the two claims of each cell for the studied model and has them
judged within their cell. It stops there: nothing is sent for approval.
"""
import os
from unittest import mock

import _study
from click.testing import CliRunner
from test_hypotheses import World as _World
from test_hypotheses import _code, study_body

from auditpapers import conclude, conclusions, design, gridrun, results_table
from auditpapers.cli import main
from auditpapers.db import connect

CELLS = ("synth-24-12", "synth-24-6")
WRITTEN = ("analysis", "claim", "claim_evidence", "dependency", "observation", "audit_log", "approval")


class World(_World):
    def concluded(self, **more):
        return conclude.run(self.db, self.home, self.directory, **more)

    def metric_ids(self, model, cell, metric="mse"):
        keys = [run.key for run in design.runs(self.body) if (run.model, run.cell.id) == (model, cell)]
        marks = ",".join("?" * len(keys))
        return [row["id"] for row in self.db.query(
            f"SELECT m.id FROM metric m JOIN run r ON r.id = m.run_id WHERE r.plan_key IN ({marks}) "
            "AND r.status = 'completed' AND m.name = ? ORDER BY r.seed", (*keys, metric))]

    def claims(self):
        return {(row["cell_id"], row["kind"]): dict(row) for row in self.db.query(
            "SELECT id, kind, cell_id, text, assessment, stale FROM claim ORDER BY created_at, id")}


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
            depends = {row["depends_on_id"] for row in self.db.query(
                "SELECT depends_on_id FROM dependency WHERE dependent_type = 'claim' AND dependent_id = ?",
                (claim["id"],))}
            ablation = set(self.metric_ids("Linear", cell))
            self.assertEqual(depends, set(evidence) | (ablation if kind == "mechanism" else set()))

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

    def values(self, model, cell):
        marks = ",".join("?" * len(self.metric_ids(model, cell)))
        return [row["value"] for row in self.db.query(
            f"SELECT m.value FROM metric m JOIN run r ON r.id = m.run_id WHERE m.id IN ({marks}) ORDER BY r.seed",
            tuple(self.metric_ids(model, cell)))]

    def test_every_claim_is_judged_and_the_judge_is_told_the_roles_of_the_study(self):
        self.made()
        with mock.patch.object(conclusions, "challenge", wraps=conclusions.challenge) as judge:
            found = self.concluded()
        self.assertEqual(judge.call_count, 1)
        self.assertEqual(judge.call_args.kwargs["study"], {
            "roles": {"DLinear": "studied", "Linear": "ablation", "Repeat": "reference"},
            "ablation_of": {"Linear": "DLinear"}})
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
        depends = self.db.query("SELECT depends_on_id FROM dependency WHERE dependent_id = ?",
                                (claims[(CELLS[0], "mechanism")]["id"],))
        self.assertEqual(sorted(row["depends_on_id"] for row in depends), sorted(self.metric_ids("DLinear", CELLS[0])))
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


class TheCommand(World):
    def call(self, *, home=True):
        env = {"AUDITPAPERS_HOME": str(self.home)} if home else {}
        with mock.patch.dict(os.environ, env):
            if not home:
                os.environ.pop("AUDITPAPERS_HOME", None)
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(main, ["study", "conclude", str(self.directory)])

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
