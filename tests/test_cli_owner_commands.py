"""The owner's everyday commands from the command line: a wrong id or value is refused in one line.

cli-P10, cli-P11, walkthrough-P4, P5 and P9, tests-suite-G1: these commands were never run by
a test. A mistyped id gave a success message, or a Python traceback, and the inbox review
timer was one file for every approval.
"""

import json
import shutil
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import DRAFT_PROTOCOL_DIR, tool
from test_cli_flow import WithHome

from auditpapers import approvals, conclusions, queue, store
from auditpapers import db as db_module
from auditpapers.cli import main


class Refusal(WithHome):
    def refused(self, words, said):
        done = self.runner.invoke(main, words)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIsInstance(done.exception, SystemExit, done.exception)     # no traceback
        self.assertIn(said, done.output)
        return done


class WrongIds(Refusal):
    def test_an_unknown_run_is_refused_by_metrics_recompute(self):
        self.refused(["metrics", "recompute", "run_typo", "--project", "alpha"], "run run_typo")

    def test_a_prediction_table_that_changed_is_an_alarm_that_names_the_run(self):
        run = self.world_run()
        table = self.home / "runs" / "predictions.csv"
        table.parent.mkdir(parents=True)
        table.write_text("y,yhat\n1,1\n", encoding="utf-8")
        artifact = store.insert(self.db, "artifact", {
            "project_id": self.project, "run_id": run, "kind": "predictions", "uri": "runs/predictions.csv",
            "sha256": "0" * 64, "format": "csv", "bytes": 12}, tool())
        store.insert(self.db, "metric", {
            "project_id": self.project, "run_id": run, "predictions_artifact_id": artifact, "name": "mse",
            "value": 0.0, "scale": "normalized", "n_obs": 1, "formula_ref": "metrics.mse",
            "formula_sha256": "a" * 64}, tool(name="tool:metrics"))
        done = self.refused(["metrics", "recompute", run, "--project", "alpha"], run)
        self.assertIn("no longer matches its recorded hash", done.output)

    def test_a_metric_whose_formula_is_gone_is_refused_in_one_line_by_metrics_recompute(self):
        """Final review R-0645: `metrics recompute` ended in a traceback (KeyError) for a metric row whose
        name has no formula in the code now."""
        from auditpapers.hashing import sha256_file
        run = self.world_run()
        table = self.home / "runs" / "predictions.csv"
        table.parent.mkdir(parents=True)
        table.write_text("y_true,y_pred\n1,1\n", encoding="utf-8")       # intact: only the formula is missing
        artifact = store.insert(self.db, "artifact", {
            "project_id": self.project, "run_id": run, "kind": "predictions", "uri": "runs/predictions.csv",
            "sha256": sha256_file(table), "format": "csv", "bytes": table.stat().st_size}, tool())
        store.insert(self.db, "metric", {
            "project_id": self.project, "run_id": run, "predictions_artifact_id": artifact, "name": "mape",
            "value": 0.0, "scale": "normalized", "n_obs": 1, "formula_ref": "metrics.mape",
            "formula_sha256": "a" * 64}, tool(name="tool:metrics"))
        done = self.refused(["metrics", "recompute", run, "--project", "alpha"], run)
        self.assertIn("metric mape", done.output)
        self.assertIn("has no formula in this code now: nothing was recomputed", done.output)

    def test_a_missing_formula_is_not_told_as_a_file_someone_changed(self):
        """Final review R-0050: a metric whose formula is gone was refused as an 'integrity alarm' that
        sent the owner to find out who changed a file, although no file had changed."""
        run = self.world_run()
        table = self.home / "runs" / "predictions.csv"
        table.parent.mkdir(parents=True)
        table.write_text("y_true,y_pred\n1,1\n", encoding="utf-8")
        artifact = store.insert(self.db, "artifact", {
            "project_id": self.project, "run_id": run, "kind": "predictions", "uri": "runs/predictions.csv",
            "sha256": "0" * 64, "format": "csv", "bytes": table.stat().st_size}, tool())
        store.insert(self.db, "metric", {
            "project_id": self.project, "run_id": run, "predictions_artifact_id": artifact, "name": "mape",
            "value": 0.0, "scale": "normalized", "n_obs": 1, "formula_ref": "metrics.mape",
            "formula_sha256": "a" * 64}, tool(name="tool:metrics"))
        done = self.refused(["metrics", "recompute", run, "--project", "alpha"], "has no formula in this code now")
        self.assertNotIn("integrity alarm", done.output)
        self.assertNotIn("who changed the file", done.output)

    def test_a_run_with_no_current_metric_is_said_to_have_had_nothing_recomputed(self):
        """Final review R-0050: `metrics recompute` of a run with no metric said the stored metrics
        match the saved predictions, although nothing had been compared."""
        run = self.world_run()
        done = self.runner.invoke(main, ["metrics", "recompute", run, "--project", "alpha"])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn(f"run {run} has no current metric: nothing was recomputed", done.output)
        self.assertNotIn("match", done.output)

    def world_run(self):
        from _runs import a_run
        return a_run(self.db, self.project)

    def test_an_unknown_claim_is_refused_by_lineage_show(self):
        self.refused(["lineage", "show", "clm_typo", "--project", "alpha"], "claim clm_typo")

    def test_an_unknown_claim_is_refused_by_lineage_verify(self):
        """Final review R-0049: `lineage verify` said a mistyped claim id had no evidence chain."""
        done = self.refused(["lineage", "verify", "clm_typo", "--project", "alpha"], "claim clm_typo not found")
        self.assertNotIn("no evidence chain", done.output)

    def test_an_unknown_claim_is_refused_by_literature_trace(self):
        """Final review R-0049: `literature trace` said a mistyped claim id cites no passage."""
        done = self.refused(["literature", "trace", "clm_typo", "--project", "alpha"], "claim clm_typo not found")
        self.assertNotIn("cites no passage", done.output)

    def test_an_unknown_experiment_is_refused_by_conclusions_challenge(self):
        for more in ([], ["--request-gate"]):
            with self.subTest(more=more):
                self.refused(["conclusions", "challenge", "--project", "alpha", "--experiment", "exp_typo", *more],
                             "experiment exp_typo")
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], 0)

    def test_an_unknown_approval_is_refused_by_inbox_show_and_no_timer_starts(self):
        self.refused(["inbox", "show", "apr_typo"], "approval apr_typo not found")
        self.assertFalse((self.home / "inbox_timer.json").exists())

    def test_an_unknown_lesson_is_refused_by_lessons_decide_and_revoke(self):
        self.refused(["lessons", "decide", "les_typo", "approved"], "lesson les_typo not found")
        self.refused(["lessons", "revoke", "les_typo", "--reason", "r"], "lesson les_typo not found")


class WrongValues(Refusal):
    def test_values_outside_their_range_are_usage_errors(self):
        for words in (["audit", "tail", "-n", "-1"], ["audit", "tail", "-n", "0"],
                      ["budget", "summary", "--month", "nonsense"], ["budget", "summary", "--month", "2026-13"],
                      ["lessons", "list", "--status", "nonsense"]):
            with self.subTest(words=words):
                done = self.runner.invoke(main, words)
                self.assertEqual(done.exit_code, 2, done.output)
                self.assertIn("Invalid value", done.output)

    def test_values_inside_their_range_still_work(self):
        for words in (["audit", "tail", "-n", "1"], ["budget", "summary", "--month", "2026-12"],
                      ["lessons", "list", "--status", "proposed"], ["audit", "verify"]):
            with self.subTest(words=words):
                done = self.runner.invoke(main, words)
                self.assertEqual(done.exit_code, 0, done.output)
        tail = self.runner.invoke(main, ["audit", "tail", "-n", "1"])
        self.assertEqual(len(tail.output.splitlines()), 1)

    def test_queueing_twice_says_the_priority_that_holds(self):
        plan = self.world.ask(1, "session:s", "agent:planner")
        self.world.decide(plan)
        first = self.runner.invoke(main, ["queue", "add", plan, "--priority", "2"])
        self.assertEqual(first.exit_code, 0, first.output)
        again = self.runner.invoke(main, ["queue", "add", plan, "--priority", "5"])
        self.assertEqual(again.exit_code, 0, again.output)
        item = first.output.strip()
        self.assertIn(f"already queued as {item} with priority 2", again.output)
        self.assertIn(f"auditpapers queue priority {item} 5", again.output)
        self.assertEqual([row["priority"] for row in queue.waiting(self.db)], [2])
        moved = self.runner.invoke(main, ["queue", "priority", item, "5"])
        self.assertEqual(moved.exit_code, 0, moved.output)
        self.assertIn(f"{item}  priority=5", self.runner.invoke(main, ["queue", "list"]).output)


class Tracebacks(Refusal):
    def test_a_budget_file_that_cannot_be_applied_is_refused_in_one_line(self):
        cases = {"missing.yaml": None, "empty.yaml": "", "scalar.yaml": "just words\n",
                 "broken.yaml": "global: [\n"}
        for name, text in cases.items():
            with self.subTest(name=name):
                path = self.home / name
                if text is not None:
                    path.write_text(text, encoding="utf-8")
                self.refused(["budget", "apply", str(path)], "Error:")
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM budget")["n"], 0)

    def test_a_protocol_folder_that_cannot_be_read_is_refused_in_one_line(self):
        empty = self.home / "empty"
        empty.mkdir()
        study = Path(__file__).resolve().parents[1] / "protocols" / "examples" / "study"
        for words in (["protocol", "show", "--dir", str(self.home / "missing")],
                      ["protocol", "show", "--dir", str(empty)],
                      ["protocol", "sign", "--dir", str(empty), "--yes"],
                      ["flow", "init", "--project", "p", "--protocol-dir", str(empty), "--data", "synthetic"]):
            with self.subTest(words=words[:2]):
                self.refused(words, "protocol.yaml")
        if study.is_dir():
            self.refused(["protocol", "show", "--dir", str(study)], "Error:")

    def test_a_dataset_manifest_with_a_syntax_error_is_refused_in_one_line_by_data_fetch(self):
        """Final review R-0013: a YAML syntax error in a manifest ended `data fetch` in a traceback, since
        yaml.YAMLError is not among the errors the command holds."""
        folder = self.home / "edited"
        shutil.copytree(DRAFT_PROTOCOL_DIR, folder)
        name = yaml.safe_load((folder / "protocol.yaml").read_text(encoding="utf-8"))["dataset"]
        (folder / name).write_text("name: [unclosed\nsha256: null\n", encoding="utf-8")
        self.refused(["data", "fetch", "--protocol-dir", str(folder)], f"{Path(name).name} is not YAML")

    def test_a_protocol_lock_that_is_not_the_object_this_code_writes_is_refused_in_one_line(self):
        """Final review R-0099: a protocol.lock.json that is not JSON, or JSON that is not an object, ended
        `protocol show` and `protocol sign` in a traceback."""
        folder = self.home / "damaged"
        shutil.copytree(DRAFT_PROTOCOL_DIR, folder)
        for text in ("{", "[]", "null"):
            (folder / "protocol.lock.json").write_text(text, encoding="utf-8")
            for words in (["protocol", "show", "--dir", str(folder)],
                          ["protocol", "sign", "--dir", str(folder), "--yes"]):
                with self.subTest(text=text, words=words[:2]):
                    self.refused(words, "protocol.lock.json is not a lock file")
            self.assertEqual((folder / "protocol.lock.json").read_text(encoding="utf-8"), text)

    def test_a_protocol_folder_that_cannot_be_read_is_refused_in_one_line_by_the_commands_that_run_it(self):
        """Final review R-0011: `pilot run` held PilotError only and the commands of the flow held no
        ValueError, so a mistyped folder or a damaged lock ended them in a traceback."""
        damaged = self.home / "damaged"
        shutil.copytree(DRAFT_PROTOCOL_DIR, damaged)
        (damaged / "protocol.lock.json").write_text("{", encoding="utf-8")
        self.refused(["pilot", "run", "--smoke", "--protocol-dir", str(self.home / "typo")], "cannot be read")
        for words in (["pilot", "run", "--smoke", "--protocol-dir", str(damaged)],
                      ["flow", "init", "--project", "p", "--protocol-dir", str(damaged), "--data", "synthetic"]):
            with self.subTest(words=words[:2]):
                self.refused(words, "protocol.lock.json is not a lock file")
        self.assertEqual(self.db.query("SELECT id FROM run"), [])

    def test_folders_that_hold_no_package_are_refused_by_apuana_validate(self):
        package, returned = self.home / "package", self.home / "returned"
        package.mkdir()
        returned.mkdir()
        self.refused(["apuana", "validate", str(package), str(returned)], "return rejected")

    def test_a_script_that_is_not_text_is_refused_by_review_check(self):
        script = self.home / "model.py"
        script.write_bytes(b"\xff\xfe\x00 not utf-8")
        self.refused(["review", "check", str(script)], "UTF-8")

    def test_a_postgres_url_without_its_driver_says_which_extra_to_install(self):
        missing = ModuleNotFoundError("No module named 'psycopg'", name="psycopg")
        with mock.patch.dict("os.environ", {"AUDITPAPERS_DB_URL": "postgresql://somewhere/db"}), \
                mock.patch("auditpapers.cli.connect", side_effect=missing):
            self.refused(["audit", "verify"], "auditpapers[postgres]")

    def test_a_database_url_of_another_kind_is_refused_in_one_line(self):
        """Final review R-0009: a URL that is neither SQLite nor PostgreSQL ended every command in a traceback."""
        with mock.patch.dict("os.environ", {"AUDITPAPERS_DB_URL": "mysql://somewhere/db"}):
            self.refused(["audit", "verify"], "the database cannot be opened: database URL must start with")

    def test_a_migration_edited_after_it_was_applied_is_refused_in_one_line(self):
        """Final review R-0009: an applied migration file whose text changed ended every command in a traceback."""
        sql = self.home / "sql-edited"
        shutil.copytree(db_module.SQL_DIR, sql)
        for item in [sql, *sql.rglob("*")]:
            item.chmod(item.stat().st_mode | 0o200)
        edited = sql / "core" / "001_core.sql"
        edited.write_text(edited.read_text(encoding="utf-8") + "\n-- a tidied comment\n", encoding="utf-8")
        with mock.patch.object(db_module, "SQL_DIR", sql):
            self.refused(["audit", "verify"], "core/001_core.sql changed after it was applied; add a new file instead")


class HumanActor(Refusal):
    def test_an_actor_that_is_not_a_human_role_is_refused_in_one_line_and_decides_nothing(self):
        """Final review R-0010: an AUDITPAPERS_HUMAN that is not human:<id> in lower case ended in a traceback."""
        waiting = self.world.ask(1, "session:s", "agent:planner")
        for actor in ("owner", "human:forged!", "agent:planner"):
            with self.subTest(actor=actor), mock.patch.dict("os.environ", {"AUDITPAPERS_HUMAN": actor}):
                done = self.refused(["inbox", "approve", waiting], f"AUDITPAPERS_HUMAN holds {actor!r}")
                self.assertIn("written human:<id> in lower case", done.output)
        self.assertEqual(approvals.get(self.db, waiting)["state"], "waiting")


class InboxTimer(WithHome):
    def timer(self):
        path = self.home / "inbox_timer.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def shown(self, approval_id):
        done = self.runner.invoke(main, ["inbox", "show", approval_id])
        self.assertEqual(done.exit_code, 0, done.output)
        return done

    def test_looking_at_another_request_keeps_the_clock_of_the_first(self):
        earlier = self.world.ask(1, "session:s", "agent:planner")
        self.world.decide(earlier)
        waiting = self.world.ask(2, "plan:p", "agent:programmer")
        self.shown(waiting)
        clock = self.timer()
        clock[waiting] -= 120
        (self.home / "inbox_timer.json").write_text(json.dumps(clock), encoding="utf-8")
        self.shown(earlier)                       # decided already: no clock of its own
        self.shown(waiting)                       # shown again: the clock is not reset
        self.assertEqual(set(self.timer()), {waiting})
        done = self.runner.invoke(main, ["inbox", "approve", waiting])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("approved (2.0 min of review recorded)", done.output)
        self.assertGreaterEqual(approvals.get(self.db, waiting)["review_seconds"], 120)
        self.assertEqual(self.timer(), {})

    def test_two_waiting_requests_keep_one_clock_each(self):
        first, second = (self.world.ask(1, "session:s", "agent:planner"),
                         self.world.ask(1, "session:t", "agent:planner"))
        self.shown(first)
        self.shown(second)
        clock = self.timer()
        clock[first] -= 60
        (self.home / "inbox_timer.json").write_text(json.dumps(clock), encoding="utf-8")
        done = self.runner.invoke(main, ["inbox", "reject", first, "--reason", "no"])
        self.assertIn("rejected (1.0 min of review recorded)", done.output)
        self.assertEqual(set(self.timer()), {second})

    def test_the_clock_is_written_before_anything_is_printed(self):
        waiting = self.world.ask(1, "session:s", "agent:planner")
        with mock.patch("auditpapers.cli.click.echo", side_effect=BrokenPipeError):
            self.runner.invoke(main, ["inbox", "show", waiting])
        self.assertEqual(set(self.timer()), {waiting})

    def test_a_refused_decision_keeps_the_clock(self):
        waiting = self.world.ask(1, "session:s", "agent:planner")
        self.shown(waiting)
        with mock.patch.dict("os.environ", {"AUDITPAPERS_HUMAN": "agent:planner"}):
            refused = self.runner.invoke(main, ["inbox", "approve", waiting])
        self.assertNotEqual(refused.exit_code, 0, refused.output)
        self.assertIn("AUDITPAPERS_HUMAN holds 'agent:planner'", refused.output)
        self.assertEqual(set(self.timer()), {waiting})

    def test_a_clock_file_of_the_old_shape_is_still_read(self):
        waiting = self.world.ask(1, "session:s", "agent:planner")
        (self.home / "inbox_timer.json").write_text(
            json.dumps({"approval_id": waiting, "started": time.time() - 60}), encoding="utf-8")
        done = self.runner.invoke(main, ["inbox", "approve", waiting])
        self.assertIn("approved (1.0 min of review recorded)", done.output)


class ChallengeKnownExperiment(WithHome):
    def test_a_known_experiment_still_goes_through(self):
        from _runs import a_run
        a_run(self.db, self.project)
        experiment = self.db.one("SELECT id FROM experiment WHERE project_id = ?", (self.project,))["id"]
        with mock.patch.object(conclusions, "challenge", return_value=[]) as called:
            done = self.runner.invoke(main, ["conclusions", "challenge", "--project", "alpha",
                                             "--experiment", experiment])
        self.assertEqual(done.exit_code, 0, done.output)
        called.assert_called_once()


class TryJob(WithHome):
    def test_the_in_process_trial_says_it_compared_the_harness_with_itself(self):
        done = self.runner.invoke(main, ["flow", "try-job", "--protocol-dir", str(DRAFT_PROTOCOL_DIR),
                                         "--job", "in-process"])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertNotIn("container", done.output)
        self.assertIn("in-process harness compared with itself", done.output)


if __name__ == "__main__":
    unittest.main()
