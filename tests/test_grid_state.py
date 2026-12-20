"""The state of a study's grid: what the plan lists against what the database has (ADR-054).

Read through the plan key of each run. Nothing is run and nothing is written: a study with
no project in the database has every run missing, and stays without a project.
"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _runs import a_run
from _util import HUMAN, ROOT, memory_db, tool
from click.testing import CliRunner

from auditpapers import design, grid, store
from auditpapers.cli import main
from auditpapers.db import connect

EXAMPLE = ROOT / "protocols" / "examples" / "study"


def study(max_runs=200) -> dict:
    """The example study with two tuning runs of PatchTST: 2 tuning and 64 final runs."""
    body = yaml.safe_load((EXAMPLE / "protocol.yaml").read_text(encoding="utf-8"))
    for item in body["models"]:
        if item["name"] == "PatchTST":
            item["tuning"] = {"budget_runs": 2, "per": "study", "selection": "validation",
                              "space": {"lr": [0.0001, 0.001]}}
        elif item["role"] != "reference":
            item["tuning"]["reason"] = "Kept at the configuration its authors published."
    body["stopping_rule"]["max_runs"] = max_runs
    return body


class State(unittest.TestCase):
    def setUp(self):
        self.db = memory_db()
        self.body = study()
        self.project = store.ensure_project(self.db, self.body["id"], HUMAN)
        self.tuning = [run.key for run in design.tuning(self.body)]
        self.final = [run.key for run in design.runs(self.body)]

    def status(self, key):
        return next(row for row in grid.state(self.db, self.body).runs if row.key == key)

    def test_every_planned_run_is_listed_once_tuning_first(self):
        found = grid.state(self.db, self.body)
        self.assertEqual([row.key for row in found.runs], self.tuning + self.final)
        self.assertEqual([row.kind for row in found.runs], ["tuning"] * 2 + ["final"] * 64)
        self.assertEqual({row.status for row in found.runs}, {"missing"})
        self.assertEqual(found.counts, {"tuning": {"missing": 2}, "final": {"missing": 64}})
        first = found.runs[0]
        self.assertEqual((first.model, first.cell, first.seed, first.executor, first.attempts, first.run_ids),
                         ("PatchTST", "ETTh1-336-96", 2021, "kaggle", 0, ()))

    def test_a_study_with_no_project_has_every_run_missing_and_gets_no_project(self):
        db = memory_db()
        found = grid.state(db, self.body)
        self.assertEqual({row.status for row in found.runs}, {"missing"})
        self.assertEqual((found.attempted, found.max_runs), (0, 200))
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM project")["n"], 0)
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM audit_log")["n"], 0)

    def test_a_completed_run_answers_its_key(self):
        run_id = a_run(self.db, self.project, plan_key=self.final[3])
        row = self.status(self.final[3])
        self.assertEqual((row.status, row.attempts, row.run_ids), ("completed", 1, (run_id,)))
        self.assertEqual(self.status(self.final[4]).status, "missing")
        self.assertEqual(self.status(self.tuning[0]).status, "missing")

    def test_a_tuning_run_answers_its_key_too(self):
        a_run(self.db, self.project, plan_key=self.tuning[1])
        found = grid.state(self.db, self.body)
        self.assertEqual(found.counts["tuning"], {"completed": 1, "missing": 1})

    def test_a_run_that_failed_once_is_to_be_tried_again_and_twice_is_failed(self):
        key = self.final[0]
        a_run(self.db, self.project, plan_key=key, status="failed")
        self.assertEqual((self.status(key).status, self.status(key).attempts), ("retry", 1))
        a_run(self.db, self.project, plan_key=key, status="failed")
        self.assertEqual((self.status(key).status, self.status(key).attempts), ("failed", 2))

    def test_a_second_attempt_that_completes_makes_the_run_completed(self):
        key = self.final[0]
        a_run(self.db, self.project, plan_key=key, status="failed")
        a_run(self.db, self.project, plan_key=key)
        self.assertEqual((self.status(key).status, self.status(key).attempts), ("completed", 2))

    def test_a_run_still_running_is_said_to_be_running(self):
        a_run(self.db, self.project, plan_key=self.final[0], status="failed")
        a_run(self.db, self.project, plan_key=self.final[0], status="running")
        self.assertEqual(self.status(self.final[0]).status, "running")

    def test_a_cancelled_run_is_not_an_attempt_that_failed(self):
        a_run(self.db, self.project, plan_key=self.final[0], status="cancelled")
        row = self.status(self.final[0])
        self.assertEqual((row.status, row.attempts), ("missing", 1))

    def choice(self, chosen, keys):
        """A tuning selection of PatchTST for the study, as the grid runner writes it, among ``keys``."""
        store.insert(self.db, "analysis", {
            "project_id": self.project, "experiment_id": None, "kind": "confirmatory", "test": grid.SELECTION,
            "design_json": {"study": self.body["id"], "model": "PatchTST", "unit": self.body["id"],
                            "rule": "lowest validation loss", "candidates": [], "failed": list(keys)},
            "result_json": {"chosen": chosen}, "protocol_sha256": "9" * 64, "deviation": None},
            tool(name="tool:gridrun"))

    def test_a_final_run_left_with_no_tuning_point_is_reported_as_unchosen(self):
        for key in self.tuning:
            a_run(self.db, self.project, plan_key=key, status="failed")
            a_run(self.db, self.project, plan_key=key, status="failed")
        self.choice(None, self.tuning)
        found = grid.state(self.db, self.body)
        patchtst = [row for row in found.runs if row.kind == "final" and row.model == "PatchTST"]
        self.assertEqual({row.status for row in patchtst}, {"unchosen"})
        self.assertEqual(found.counts["final"], {"unchosen": 20, "missing": 44})
        self.assertIn("unchosen", grid.REPORTED)
        self.assertEqual(grid.selections(self.db, self.body),
                         {("PatchTST", self.body["id"]): {"id": mock.ANY, "chosen": None}})

    def test_a_choice_made_among_other_tuning_runs_is_not_of_this_plan(self):
        self.choice(None, ["tune-of-an-earlier-space", "tune-of-another"])
        self.assertEqual(grid.selections(self.db, self.body), {})
        self.assertEqual(grid.state(self.db, self.body).counts["final"], {"missing": 64})

    def test_a_key_completed_twice_is_reported(self):
        a_run(self.db, self.project, plan_key=self.final[0])
        a_run(self.db, self.project, plan_key=self.final[0])
        found = grid.state(self.db, self.body)
        self.assertEqual(found.repeated, [self.final[0]])
        self.assertEqual(self.status(self.final[0]).status, "completed")

    def test_runs_without_a_key_and_runs_of_another_project_are_not_of_the_plan(self):
        a_run(self.db, self.project)
        other = store.ensure_project(self.db, "another-study", HUMAN)
        a_run(self.db, other, plan_key=self.final[0])
        found = grid.state(self.db, self.body)
        self.assertEqual({row.status for row in found.runs}, {"missing"})
        self.assertEqual((found.attempted, found.unplanned), (0, []))

    def test_a_key_the_plan_no_longer_has_is_reported_and_counted(self):
        a_run(self.db, self.project, plan_key="run-of-an-earlier-plan")
        a_run(self.db, self.project, plan_key=self.final[0])
        found = grid.state(self.db, self.body)
        self.assertEqual(found.unplanned, ["run-of-an-earlier-plan"])
        self.assertEqual(found.attempted, 2)

    def test_the_stopping_rule_counts_keys_attempted_not_attempts(self):
        # A retry is the same planned run: it does not use up another of `max_runs`.
        a_run(self.db, self.project, plan_key=self.final[0], status="failed")
        a_run(self.db, self.project, plan_key=self.final[0])
        a_run(self.db, self.project, plan_key=self.tuning[0])
        found = grid.state(self.db, self.body)
        self.assertEqual((found.attempted, found.max_runs, found.planned), (2, 200, 66))

    def test_nothing_is_written(self):
        a_run(self.db, self.project, plan_key=self.final[0])
        before = self.db.one("SELECT COUNT(*) AS n FROM audit_log")["n"]
        grid.state(self.db, self.body)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM audit_log")["n"], before)


class Command(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="auditpapers-test-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        self.directory = self.home / "study"
        self.directory.mkdir()
        self.body = study()
        (self.directory / "protocol.yaml").write_text(yaml.safe_dump(self.body, sort_keys=False), encoding="utf-8")

    def invoke(self, *options):
        # Never the main home: the command opens the database of AUDITPAPERS_HOME.
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(main, ["study", "status", str(self.directory), *options])

    def test_a_study_with_nothing_run(self):
        out = self.invoke()
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("tuning: 2 planned  missing 2", out.output)
        self.assertIn("final: 64 planned  missing 64", out.output)
        self.assertIn("0 of at most 200", out.output)
        self.assertNotIn("run-", out.output)

    def test_what_the_database_has_is_counted_and_each_run_can_be_listed(self):
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        project = store.ensure_project(db, self.body["id"], HUMAN)
        final = [run.key for run in design.runs(self.body)]
        a_run(db, project, plan_key=final[0])
        a_run(db, project, plan_key=final[1], status="failed")
        a_run(db, project, plan_key="run-of-an-earlier-plan")
        db.close()
        out = self.invoke()
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("final: 64 planned  completed 1  to retry 1  missing 62", out.output)
        self.assertIn("3 of at most 200", out.output)
        self.assertIn("1 run key(s) of this project are not in the plan", out.output)
        listed = self.invoke("--runs").output.splitlines()
        self.assertIn(f"{final[0]}  completed", " ".join(line for line in listed if line.startswith(final[0])))
        self.assertEqual(sum(1 for line in listed if line.startswith(("run-", "tune-"))), 66)

    def test_a_design_with_a_problem_has_no_state(self):
        self.body["stopping_rule"]["max_runs"] = 10
        (self.directory / "protocol.yaml").write_text(yaml.safe_dump(self.body, sort_keys=False), encoding="utf-8")
        out = self.invoke()
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("stops at 10", out.output)


if __name__ == "__main__":
    unittest.main()
