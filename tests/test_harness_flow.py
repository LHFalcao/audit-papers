"""What the agents' flow writes and reads, where it differed from the rest of the project.

executors-G6: the reason of a failure stays in the audit log as words. conclusions-P9: metric rows are
not labelled with a scale the numbers are not on. walkthrough-P1: the mean quoted from a reference
project is read as every reader of results reads it. agents-P5: the files a job runs, in one rule.
"""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _util import DRAFT_PROTOCOL_DIR as DRAFT
from _util import tool, world
from test_agentrun import WithExecution
from test_views_results import FINAL, Records

from auditpapers import agentrun, invalidation, localrun


class WhatTheFlowSaysOfAFailure(unittest.TestCase):
    """executors-G6, conclusions-P9, walkthrough-P1: three places where the agents' flow wrote something
    other than what the rest of the project writes or reads."""

    def setUp(self):
        self.world = WithExecution("setUp")
        self.world.setUp()
        self.addCleanup(self.world.doCleanups)

    def test_the_reason_of_a_failed_execution_stays_in_the_audit_log_as_words(self):
        world = self.world
        world.write_model("raise RuntimeError('" + "the model could not be made, " * 20 + "')\n")
        approval_id = world.approved()
        with self.assertRaises(agentrun.AgentRunError):
            world.execute(approval_id)
        kept = world.db.one("SELECT state_reason FROM approval WHERE id = ?", (approval_id,))["state_reason"]
        self.assertGreater(len(kept), 160)                       # the approval keeps the longer reason
        details = json.loads(world.db.one("SELECT details_json FROM audit_log WHERE action = 'agentrun:failed'")
                             ["details_json"])
        self.assertEqual(details["reason"], kept[:160])          # before: the hash of the 400 characters
        self.assertIn("the model could not be made", details["reason"])

    def test_a_run_that_fails_while_it_is_recorded_says_why_in_the_audit_log(self):
        world = self.world
        approval_id = world.approved()
        with mock.patch.object(agentrun.contracts, "prediction_errors", return_value=["a made-up error " * 20]), \
                self.assertRaises(agentrun.AgentRunError):
            world.execute(approval_id)
        details = json.loads(world.db.one("SELECT details_json FROM audit_log WHERE action = 'run:failed'")
                             ["details_json"])
        self.assertTrue(details["reason"].startswith("AgentRunError: predictions of run_"))
        self.assertLessEqual(len(details["reason"]), 160)

    def failed_with(self, message):
        """A model that fails with ``message``: the reason the approval keeps and the one of the audit log."""
        world = self.world
        world.write_model(f"raise RuntimeError({message!r})\n")
        approval_id = world.approved()
        with self.assertRaises(agentrun.AgentRunError):
            world.execute(approval_id)
        kept = world.db.one("SELECT state_reason FROM approval WHERE id = ?", (approval_id,))["state_reason"]
        logged = world.db.one("SELECT details_json FROM audit_log WHERE action = 'agentrun:failed' "
                              "ORDER BY seq DESC LIMIT 1")["details_json"]
        return kept, logged

    def test_a_secret_the_cut_of_the_reason_falls_in_is_not_left_in_the_audit_log(self):
        # security/redact.py: text is redacted before it is cut. Cut first, the beginning of a key was no
        # longer a key to the audit log, which kept it as words. Made-up values, placed across the cut.
        # Put together here, so that no line of this file has the shape of one.
        address = "postgresql://owner" + ":" + "MadeUpPassw0rd" + "OfTheTest" + "@" + "db.example/x"
        secrets = {"a key": ("sk-ant-" + "MADEUP0123456789" * 2, 12), "the password of an address": (address, 43)}
        for name, (secret, before_the_cut) in secrets.items():
            with self.subTest(shape=name):
                start = len("ModelFailed: RuntimeError at model.py:1: ") + len(" holds ")
                kept, logged = self.failed_with("a" * (localrun.REASON_CHARS - start - before_the_cut)
                                                + " holds " + secret)
                for left in ("MADEUP", "sk-ant", "MadeUpPassw0rd"):
                    self.assertNotIn(left, logged)
                    self.assertNotIn(left, kept)                 # nor in the reason the approval keeps
                reason = json.loads(logged)["reason"]
                self.assertIsInstance(reason, str)               # still words, not a hash
                self.assertTrue(reason.startswith("ModelFailed: RuntimeError at model.py:1: aaa"))
                self.assertIn(" holds", reason)
                self.assertLessEqual(len(reason), localrun.REASON_CHARS)

    def test_nor_is_a_secret_at_the_place_where_a_long_reason_is_shortened(self):
        # A reason longer than the approval keeps is its beginning and its end (`agentrun._shortened`):
        # that cut comes after the redaction too.
        key = "sk-ant-" + "MADEUP0123456789" * 2
        head = 380 // 3                                              # where the beginning ends
        before = head - len("RuntimeError at model.py:1: ") - len(" holds ") - 12
        kept, logged = self.failed_with("a" * before + " holds " + key + " " + "b" * 400)
        self.assertIn(" [...] ", kept)
        for left in ("MADEUP", "sk-ant"):
            self.assertNotIn(left, logged)
            self.assertNotIn(left, kept)
        self.assertIn(" holds ", json.loads(logged)["reason"])

    def test_the_end_of_what_a_job_printed_is_redacted_before_it_is_cut(self):
        key = "sk-ant-" + "MADEUP0123456789" * 2
        with tempfile.TemporaryDirectory(prefix="auditpapers-test-") as tmp:
            for kept_of_the_key in (10, 30):
                printed = "the job printed " * 40 + key[:-kept_of_the_key] + key[-kept_of_the_key:] + " " \
                    + "z" * (299 - kept_of_the_key)
                self.assertFalse(agentrun._ended(Path(tmp), 3, printed, None))
                message = agentrun.host_note(Path(tmp))["message"]
                self.assertTrue(message.startswith("exit code 3; standard error ended with: "))
                self.assertTrue(message.endswith("z" * 200))
                self.assertNotIn("MADEUP", message)
                self.assertNotIn("0123456789", message)

    def test_a_run_that_fails_while_it_is_recorded_leaves_no_part_of_a_secret_either(self):
        world = self.world
        approval_id = world.approved()
        said = "x" * 40 + " token sk-ant-" + "MADEUP0123456789" * 2
        with mock.patch.object(agentrun.contracts, "prediction_errors", return_value=[said]), \
                self.assertRaises(agentrun.AgentRunError) as caught:
            world.execute(approval_id)
        whole = f"AgentRunError: {caught.exception}"
        self.assertLess(whole.index("sk-ant-"), localrun.REASON_CHARS)             # the key starts before the cut
        self.assertGreater(whole.index("sk-ant-") + 39, localrun.REASON_CHARS)     # and ends after it
        for action in ("run:failed", "agentrun:failed"):
            logged = world.db.one("SELECT details_json FROM audit_log WHERE action = ?", (action,))["details_json"]
            self.assertNotIn("MADEUP", logged, action)
            self.assertNotIn("sk-ant", logged, action)
            self.assertIn("predictions of run_", json.loads(logged)["reason"], action)
        kept = world.db.one("SELECT state_reason FROM approval WHERE id = ?", (approval_id,))["state_reason"]
        self.assertIn("[REDACTED", kept)                             # the approval's reason holds the place whole
        self.assertNotIn("MADEUP", kept)

    def test_a_protocol_that_labels_its_metrics_with_another_scale_is_not_run(self):
        world = self.world
        approval_id = world.approved()
        world.inputs = dataclasses.replace(world.inputs, body={**world.inputs.body, "metric_scale": "original"})
        before = world.db.one("SELECT COUNT(*) AS n FROM audit_log")["n"]
        with self.assertRaisesRegex(agentrun.AgentRunError, "computed on the standardized series: labelled 'original'"):
            world.execute(approval_id)
        self.assertEqual(world.db.one("SELECT COUNT(*) AS n FROM audit_log")["n"], before)      # nothing written
        self.assertEqual(world.state(approval_id), "approved")
        self.assertEqual(world.db.query("SELECT id FROM run"), [])


class TheReferenceProject(unittest.TestCase):
    """walkthrough-P1: the mean a claim quotes from another project is read as every reader of results
    reads it. Before, a corrected value was averaged with the one that replaced it, tuning runs were
    results, and rows were counted as runs."""

    def setUp(self):
        self.db, self.alpha, _ = world()
        self.final, self.records = FINAL, Records(self.db, self.alpha)
        self.name = self.db.one("SELECT name FROM project WHERE id = ?", (self.alpha,))["name"]

    def test_a_corrected_value_and_a_tuning_run_are_not_averaged_and_runs_are_counted_once(self):
        ids = self.records.grid()
        withdrawn, _ = invalidation.correct_metric(self.db, self.alpha, ids["final"][0], 0.5, "a made-up value", tool())
        current, _ = invalidation.correct_metric(self.db, self.alpha, withdrawn, self.final[0][1], "recomputed",
                                                 tool())
        self.records.run("DLinear", 0, {"mse": 9.0}, status="failed")
        found = agentrun.reference_value(self.db, self.name, "DLinear", "mse")
        self.assertEqual(found["runs"], 3)
        self.assertAlmostEqual(found["mean"], sum(value for _, value in self.final) / 3, places=12)
        self.assertEqual(sorted(found["metric_ids"]), sorted([current, *ids["final"][1:]]))

    def test_a_run_on_synthetic_data_is_not_part_of_what_the_project_obtained(self):
        # "What another project obtained for a model on real data": a rehearsal on a made-up series in
        # the same project is not averaged with it.
        ids = self.records.grid()
        made_up = Records(self.db, self.alpha, kind="synthetic", experiment="rehearsal")
        _, synthetic = made_up.run("DLinear", 2024, {"mse": 9.0}, key="run-2024")
        found = agentrun.reference_value(self.db, self.name, "DLinear", "mse")
        self.assertEqual(found["runs"], 3)
        self.assertAlmostEqual(found["mean"], sum(value for _, value in self.final) / 3, places=12)
        self.assertNotIn(synthetic["mse"], found["metric_ids"])
        self.assertEqual(sorted(found["metric_ids"]), sorted(ids["final"]))

    def test_a_project_or_a_model_with_no_result_gives_nothing(self):
        self.records.grid()
        self.assertIsNone(agentrun.reference_value(self.db, "nobody", "DLinear", "mse"))
        self.assertIsNone(agentrun.reference_value(self.db, self.name, "Other", "mse"))
        self.assertIsNone(agentrun.reference_value(self.db, self.name, "DLinear", "mae"))


class TheEvidenceOfAClaim(WithExecution):
    """walkthrough-P1: a claim of the agents' flow is tied to the metric rows of record."""

    def test_a_claim_written_after_a_correction_names_the_current_metric_and_not_the_withdrawn_one(self):
        approval_id = self.approved()
        summary = self.execute(approval_id)
        run_id = summary["runs"][0]["run_id"]
        name = self.inputs.body["targets"][0]["metric"]
        withdrawn = self.db.one("SELECT id, value FROM metric WHERE run_id = ? AND name = ?", (run_id, name))
        current, _ = invalidation.correct_metric(self.db, self.project, withdrawn["id"], withdrawn["value"],
                                                 "recomputed from the saved predictions", tool())
        agentrun.conclude(self.db, self.home, self.project, approval_id, self.inputs)
        evidence = {row["metric_id"] for row in self.db.query(
            "SELECT metric_id FROM claim_evidence WHERE project_id = ?", (self.project,))}
        self.assertIn(current, evidence)
        self.assertNotIn(withdrawn["id"], evidence)
        states = {row["status"] for row in self.db.query(
            f"SELECT status FROM metric WHERE id IN ({','.join('?' * len(evidence))})", tuple(evidence))}
        self.assertEqual(states, {"current"})

    def test_a_claim_written_after_a_correction_quotes_the_value_of_the_metric_it_names(self):
        """Final review R-0301: the number of a claim was read from the execution's summary while its evidence
        was the metric row current now, so a corrected metric was named beside the value it replaced."""
        approval_id = self.approved()
        summary = self.execute(approval_id)
        name = self.inputs.body["targets"][0]["metric"]
        for run in summary["runs"]:
            withdrawn = self.db.one("SELECT id FROM metric WHERE run_id = ? AND name = ?", (run["run_id"], name))
            invalidation.correct_metric(self.db, self.project, withdrawn["id"], 0.5, "a made-up correction", tool())
        agentrun.conclude(self.db, self.home, self.project, approval_id, self.inputs)
        quoting = [row["text"] for row in self.db.query("SELECT text FROM claim WHERE project_id = ?", (self.project,))
                   if row["text"].startswith(agentrun.MODEL_NAME) and f" {name.upper()} " in row["text"]]
        self.assertTrue(quoting)
        for text in quoting:
            self.assertRegex(text, rf"{name.upper()} (= |of )0\.5000 \(mean of 2 run\(s\)")


class TheFilesAJobRuns(unittest.TestCase):
    """agents-P5: the rule on which files of a working copy a job runs is written once."""

    def test_the_regular_python_files_of_the_model_folder_and_nothing_else(self):
        with tempfile.TemporaryDirectory(prefix="auditpapers-test-") as tmp:
            workspace = Path(tmp)
            self.assertEqual(agentrun.job_files(workspace), [])
            folder = workspace / agentrun.MODEL_DIR
            (folder / "below").mkdir(parents=True)
            for name in ("model.py", "helper.py", "notes.txt", "below/deep.py"):
                (folder / name).write_text("x = 1\n", encoding="utf-8")
            (workspace / "outside.py").write_text("x = 2\n", encoding="utf-8")
            (folder / "linked.py").symlink_to(workspace / "outside.py")
            (folder / "folder.py").mkdir()
            self.assertEqual([path.name for path in agentrun.job_files(workspace)], ["helper.py", "model.py"])
            inputs = agentrun.load_inputs(DRAFT, workspace / "home", data="synthetic", synthetic_rows=800,
                                          overrides={"lookback": 24, "horizon": 12, "seeds": [1]})
            code, _, _ = agentrun._build_job(workspace / "job", workspace, inputs, 1)
            self.assertEqual(sorted(path.name for path in code.iterdir()), ["helper.py", "model.py", "run_job.py"])


if __name__ == "__main__":
    unittest.main()
