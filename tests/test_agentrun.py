"""An agent-written model run and recorded, in-process on synthetic data."""

import json
import unittest
from pathlib import Path

from _util import DRAFT_PROTOCOL_DIR, HUMAN, memory_db, temp_home
from test_agentjob import REPEAT

from auditpapers import agentrun, approvals, audit, metrics
from auditpapers.hashing import sha256_file, sha256_tree
from auditpapers.provenance import Provenance
from auditpapers.tables import read_table

OVERRIDES = {"lookback": 24, "horizon": 12, "seeds": [1, 2]}


class WithExecution(unittest.TestCase):
    def setUp(self):
        self.db = memory_db()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.home, self.workspace = base / "home", base / "copy"
        self.home.mkdir()
        (self.workspace / agentrun.MODEL_DIR).mkdir(parents=True)
        self.inputs = agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.home, data="synthetic",
                                           synthetic_rows=800, overrides=OVERRIDES)
        self.project = agentrun.setup_project(self.db, "cell-agents", self.inputs)["project_id"]
        self.write_model(REPEAT)

    def write_model(self, text):
        (self.workspace / agentrun.MODEL_DIR / "model.py").write_text(text, encoding="utf-8")

    def approved(self):
        """An execution request for the working copy as it is now, approved by the owner."""
        bundle = {"code": sha256_tree(self.workspace, patterns=("**/*.py",)),
                  "data": self.inputs.dataset_sha256, "config": self.inputs.protocol_sha256}
        approval_id = approvals.request(
            self.db, project_id=self.project, gate=3, action="execute", subject_type="branch",
            subject_id="exp/cell", bundle=bundle, max_budget_usd=0.0,
            protocol_sha256=self.inputs.protocol_sha256,
            prov=Provenance("tool:flow", "code:apr_code", run_ref="run_test"))
        approvals.decide(self.db, approval_id, verdict="approved", prov=HUMAN, review_seconds=5,
                         rationale="ok")
        return approval_id

    def execute(self, approval_id, runner=agentrun.in_process):
        return agentrun.execute(self.db, self.home, self.project, approval_id, self.workspace,
                                self.inputs, runner)

    def state(self, approval_id):
        return approvals.get(self.db, approval_id)["state"]


class Recording(WithExecution):
    def test_an_approved_execution_leaves_runs_predictions_and_metrics_for_every_seed(self):
        approval_id = self.approved()
        summary = self.execute(approval_id)
        self.assertEqual(self.state(approval_id), "completed")
        runs = self.db.query(
            "SELECT r.* FROM run r JOIN model m ON m.id = r.model_id WHERE r.project_id = ? "
            "AND m.name = ? ORDER BY r.seed", (self.project, agentrun.MODEL_NAME))
        self.assertEqual([(row["seed"], row["status"]) for row in runs],
                         [(1, "completed"), (2, "completed")])
        for row, recorded in zip(runs, summary["runs"]):
            config = json.loads(row["config_json"])
            self.assertTrue(config["assisted"] and config["exploratory"])
            self.assertEqual(row["code_tree_sha256"], summary["code_sha256"])
            names = {m["name"] for m in self.db.query(
                "SELECT name FROM metric WHERE run_id = ?", (row["id"],))}
            self.assertEqual(names, set(self.inputs.body["metrics"]))
            self.assertEqual(recorded["run_id"], row["id"])
        self.assertTrue(summary["leak"]["passed"], summary["leak"])
        self.assertIn("predictions", summary["leak"]["checks_run"])
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_the_baseline_is_run_by_code_and_the_comparison_is_recorded_as_exploratory(self):
        summary = self.execute(self.approved())
        row = self.db.one(
            "SELECT r.*, m.role FROM run r JOIN model m ON m.id = r.model_id WHERE r.id = ?",
            (summary["baseline"]["run_id"],))
        config = json.loads(row["config_json"])
        self.assertEqual((row["role"], row["executor"], row["status"], config["assisted"]),
                         ("baseline", "host", "completed", False))
        # The example model IS the baseline: the two must agree to the last digit.
        self.assertEqual(summary["baseline"]["metrics"], summary["runs"][0]["metrics"])
        (analysis,) = self.db.query("SELECT * FROM analysis WHERE project_id = ?",
                                    (self.project,))
        self.assertEqual(analysis["kind"], "exploratory")
        self.assertIn("written by an agent", analysis["deviation"])
        self.assertEqual(summary["analysis"]["kind"], "exploratory")
        self.assertNotIn("design", summary["analysis"])

    def test_conclusions_cover_the_model_and_the_baseline_and_are_challenged(self):
        approval_id = self.approved()
        self.execute(approval_id)
        gate = agentrun.conclude(self.db, self.home, self.project, approval_id, self.inputs)
        self.assertEqual(approvals.get(self.db, gate)["gate"], 4)
        claims = self.db.query("SELECT text, assessment, kind, cell_id FROM claim WHERE project_id = ?",
                               (self.project,))
        targets = self.inputs.body["targets"]
        of_the_model = [t["cell_id"] for t in targets if t["model"] == "DLinear"]
        # ADR-038: a reproduction claim per target, and a mechanism claim for the agent's model.
        reproduction = [c for c in claims if c["kind"] == "reproduction"]
        mechanism = [c for c in claims if c["kind"] == "mechanism"]
        self.assertEqual(len(reproduction) + len(mechanism), len(claims))
        self.assertEqual(sorted(c["cell_id"] for c in reproduction), sorted(t["cell_id"] for t in targets))
        self.assertEqual(sorted(c["cell_id"] for c in mechanism), sorted(of_the_model))
        for claim in mechanism:
            self.assertTrue(claim["text"].startswith(agentrun.MODEL_NAME))
            self.assertIn("No ablation was run", claim["text"])
        agent = [c for c in reproduction if c["text"].startswith(agentrun.MODEL_NAME)]
        naive = [c for c in reproduction if c["text"].startswith(agentrun.BASELINE_NAME)]
        self.assertEqual(len(agent), len(of_the_model))
        self.assertEqual(len(agent) + len(naive), len(reproduction))
        for claim in claims:
            self.assertIn("not comparable", claim["text"])
            self.assertEqual(claim["assessment"], "refuted")        # synthetic data
        again = agentrun.conclude(self.db, self.home, self.project, approval_id, self.inputs)
        self.assertEqual(again, gate)                                # nothing written twice
        self.assertEqual(len(self.db.query("SELECT id FROM claim")), len(claims))

    def test_a_metric_of_a_run_traces_back_to_its_saved_predictions(self):
        summary = self.execute(self.approved())
        run_id = summary["runs"][0]["run_id"]
        metric = self.db.one("SELECT * FROM metric WHERE run_id = ? AND name = 'mse'", (run_id,))
        artifact = self.db.one("SELECT * FROM artifact WHERE id = ?",
                               (metric["predictions_artifact_id"],))
        path = self.home / artifact["uri"]
        self.assertEqual(sha256_file(path), artifact["sha256"])
        again = metrics.from_predictions(read_table(path), names=("mse",))["mse"]["value"]
        self.assertEqual(metric["value"], again)
        self.assertEqual(metric["value"], summary["runs"][0]["metrics"]["mse"])

    def test_the_summary_is_stored_and_names_the_execution_it_belongs_to(self):
        approval_id = self.approved()
        summary = self.execute(approval_id)
        artifact = self.db.one("SELECT * FROM artifact WHERE id = ?", (summary["artifact_id"],))
        stored = json.loads((self.home / artifact["uri"]).read_text(encoding="utf-8"))
        self.assertEqual((artifact["kind"], artifact["source"], stored["execution_approval"]),
                         ("report", f"execution:{approval_id}", approval_id))
        self.assertEqual(len(stored["deviations"]), 2)          # synthetic, and overrides

    def test_the_job_is_given_the_model_files_and_nothing_else_of_the_working_copy(self):
        (self.workspace / "private").mkdir()
        (self.workspace / "private" / "notes.py").write_text("X = 1\n", encoding="utf-8")
        (self.workspace / agentrun.MODEL_DIR / "helper.py").write_text("Y = 1\n",
                                                                       encoding="utf-8")
        seen = {}

        def runner(code_dir, data_dir, out_dir):
            seen["code"] = sorted(path.name for path in code_dir.iterdir())
            seen["data"] = sorted(path.name for path in data_dir.iterdir())
            return agentrun.in_process(code_dir, data_dir, out_dir)

        self.execute(self.approved(), runner)
        self.assertEqual(seen, {"code": ["helper.py", "model.py", "run_job.py"],
                                "data": ["job.json", "values.npy"]})


class Refusing(WithExecution):
    def test_code_changed_after_the_approval_is_not_run_and_the_approval_is_cancelled(self):
        approval_id = self.approved()
        self.write_model(REPEAT + "\nEXTRA = 1\n")
        called = []
        with self.assertRaises(approvals.StaleApproval):
            self.execute(approval_id, lambda *folders: called.append(1) or True)
        self.assertEqual((called, self.state(approval_id)), ([], "cancelled"))
        self.assertEqual(self.db.query("SELECT id FROM run"), [])

    def test_an_execution_nobody_approved_is_not_run(self):
        approval_id = self.approved()
        waiting = approvals.request(
            self.db, project_id=self.project, gate=3, action="execute", subject_type="branch",
            subject_id="exp/other", bundle=approvals.get(self.db, approval_id)["bundle"],
            max_budget_usd=0.0, protocol_sha256=self.inputs.protocol_sha256,
            prov=Provenance("tool:flow", "code:apr_other", run_ref="run_test"))
        with self.assertRaises(approvals.ApprovalError):
            self.execute(waiting)
        self.assertEqual(self.state(waiting), "waiting")
        self.execute(approval_id)
        with self.assertRaises(approvals.ApprovalError):          # an approval runs once
            self.execute(approval_id)

    def test_a_model_that_fails_ends_the_execution_as_failed_with_the_reason(self):
        self.write_model(REPEAT.replace("self.horizon, axis=1)", "self.horizon + 1, axis=1)"))
        approval_id = self.approved()
        with self.assertRaises(agentrun.AgentRunError) as caught:
            self.execute(approval_id)
        self.assertIn("shape", str(caught.exception))
        self.assertIsInstance(caught.exception, agentrun.ModelFailed)   # the model's own fault
        approval = approvals.get(self.db, approval_id)
        self.assertEqual(approval["state"], "failed")
        self.assertIn("shape", approval["state_reason"])
        self.assertTrue(approval["state_reason"].startswith("ModelFailed:"))
        self.assertEqual(self.db.query("SELECT id FROM run"), [])

    def test_an_interrupted_execution_is_closed_as_failed_and_not_left_running(self):
        def interrupted(code_dir, data_dir, out_dir):
            raise KeyboardInterrupt

        approval_id = self.approved()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(approval_id, interrupted)
        approval = approvals.get(self.db, approval_id)
        self.assertEqual(approval["state"], "failed")
        self.assertIn("interrupted", approval["state_reason"])

    def test_the_owner_can_ask_again_for_an_execution_that_did_not_complete(self):
        first = self.approved()
        with self.assertRaises(agentrun.AgentRunError) as caught:
            self.execute(first, lambda code, data, out: False)
        self.assertNotIsInstance(caught.exception, agentrun.ModelFailed)  # the job never ran
        again = agentrun.retry_execution(self.db, self.project, by=HUMAN, reason="try again")
        self.assertNotEqual(again, first)
        new = approvals.get(self.db, again)
        old = approvals.get(self.db, first)
        self.assertEqual((new["state"], new["requested_by"], new["source"], new["bundle"]),
                         ("waiting", "tool:flow", old["source"], old["bundle"]))
        approvals.decide(self.db, again, verdict="approved", prov=HUMAN, review_seconds=5,
                         rationale="ok")
        self.execute(again)
        self.assertEqual(self.state(again), "completed")
        with self.assertRaises(agentrun.AgentRunError):          # nothing left to retry
            agentrun.retry_execution(self.db, self.project, by=HUMAN, reason="again")

    def test_an_execution_marked_as_running_is_closed_only_on_the_owner_s_word(self):
        approval_id = self.approved()
        approvals.transition(self.db, approval_id, "executing",
                             Provenance("tool:agentrun", "x", run_ref="r"))
        with self.assertRaises(agentrun.AgentRunError):
            agentrun.retry_execution(self.db, self.project, by=HUMAN, reason="it died")
        self.assertEqual(self.state(approval_id), "executing")
        again = agentrun.retry_execution(self.db, self.project, by=HUMAN, reason="it died",
                                         not_running=True)
        old = approvals.get(self.db, approval_id)
        self.assertEqual((old["state"], self.state(again)), ("failed", "waiting"))
        self.assertIn("closed by the owner", old["state_reason"])

    def test_predictions_the_job_did_not_check_are_checked_again_outside(self):
        import numpy as np

        def forged(code_dir, data_dir, out_dir):
            agentrun.in_process(code_dir, data_dir, out_dir)
            path = out_dir / "pred-seed2.npy"
            np.save(path, np.load(path)[:-1], allow_pickle=False)
            return True

        approval_id = self.approved()
        with self.assertRaises(agentrun.AgentRunError):
            self.execute(approval_id, forged)
        rows = self.db.query("SELECT status FROM run ORDER BY seed")
        statuses = [row["status"] for row in rows]
        self.assertEqual((statuses, self.state(approval_id)), (["completed", "failed"], "failed"))
        self.assertEqual(self.db.query("SELECT id FROM analysis"), [])

    def test_real_data_needs_a_signed_protocol_and_refuses_overrides(self):
        with self.assertRaises(agentrun.AgentRunError):
            agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.home, data="real")
        with self.assertRaises(agentrun.AgentRunError):
            agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.home, data="real",
                                 overrides={"horizon": 12})
        with self.assertRaises(agentrun.AgentRunError):
            agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.home, data="synthetic",
                                 overrides={"max_epochs": 1})


class Trial(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.scratch = Path(self._tmp.name)
        self.inputs = agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.scratch, data="synthetic",
                                           synthetic_rows=800, overrides=OVERRIDES)

    def test_a_runner_that_gives_the_harness_s_predictions_passes_the_trial(self):
        found = agentrun.job_trial(self.inputs, agentrun.in_process, self.scratch)
        self.assertEqual((found["ran"], found["same"], found["error"], found["seeds"]),
                         (True, True, None, [1, 2]))
        self.assertEqual(found["largest_difference"], 0.0)

    def test_a_runner_that_fails_or_gives_other_numbers_does_not(self):
        found = agentrun.job_trial(self.inputs, lambda code, data, out: False, self.scratch)
        self.assertEqual((found["ran"], found["same"]), (False, False))
        self.assertIn("without saying why", found["error"])

        def shifted(code, data, out):
            import numpy as np

            agentrun.in_process(code, data, out)
            path = out / "pred-seed1.npy"
            np.save(path, np.load(path) + 0.5, allow_pickle=False)
            return True

        found = agentrun.job_trial(self.inputs, shifted, self.scratch)
        self.assertEqual((found["ran"], found["same"]), (True, False))
        self.assertAlmostEqual(found["largest_difference"], 0.5)

    def test_the_example_model_passes_the_static_checks_an_agent_s_code_must_pass(self):
        from auditpapers import agentjob
        from auditpapers.security.static_checks import check_code

        self.assertEqual(check_code(agentjob.EXAMPLE_MODEL), [])


class Container(unittest.TestCase):
    def test_the_job_is_started_with_no_network_as_nobody_and_with_python_as_entry_point(self):
        from auditpapers.executors.base import JobSpec
        from auditpapers.executors.local_docker import build_command

        spec = JobSpec(run_id="job_1", code_dir="/jobs/code", entrypoint="run_job.py",
                       code_sha256="c" * 64, data_dir="/jobs/data")
        words = build_command(spec, "/jobs/out", "job_1", image=agentrun.JOB_IMAGE,
                              python_entrypoint=True)
        self.assertEqual(words[words.index("--network") + 1], "none")
        self.assertIn("--read-only", words)
        self.assertEqual(words[words.index("--cap-drop") + 1], "ALL")
        self.assertEqual(words[words.index("--user") + 1], "65534:65534")
        self.assertEqual(words[-4:], ["--entrypoint", "python", agentrun.JOB_IMAGE,
                                      "/work/code/run_job.py"])
        mounts = [words[i + 1] for i, word in enumerate(words) if word == "--volume"]
        self.assertTrue(mounts[0].endswith(":/work/code:ro"))
        self.assertTrue(mounts[1].endswith(":/work/out:rw"))
        self.assertTrue(mounts[2].endswith(":/work/data:ro"))
        plain = build_command(spec, "/jobs/out", "job_1")
        self.assertNotIn("--entrypoint", plain)

    def test_the_time_limit_is_inside_the_container_and_not_only_with_who_started_it(self):
        from unittest import mock

        from auditpapers.executors.base import JobSpec
        from auditpapers.executors.local_docker import build_command

        spec = JobSpec(run_id="job_1", code_dir="/jobs/code", entrypoint="run_job.py",
                       code_sha256="c" * 64, data_dir="/jobs/data")
        words = build_command(spec, "/jobs/out", "job_1", image=agentrun.JOB_IMAGE,
                              python_entrypoint=True, deadline_s=900)
        self.assertEqual(words[-7:], ["--entrypoint", "timeout", agentrun.JOB_IMAGE,
                                      "--kill-after=10", "900", "python",
                                      "/work/code/run_job.py"])
        seen = {}

        def started(argv, **options):
            seen.setdefault("argv", argv)
            seen.setdefault("timeout", options.get("timeout"))
            return mock.Mock(returncode=124, stderr="")

        with temp_home() as folder:
            out = Path(folder) / "out"
            out.mkdir()
            with mock.patch("auditpapers.agentrun.subprocess.run", side_effect=started):
                done = agentrun.docker_runner(timeout_s=900)(Path(folder), Path(folder), out)
            said = json.loads((out / "error.json").read_text(encoding="utf-8"))
        self.assertFalse(done)
        self.assertIn("timeout", seen["argv"])
        self.assertEqual(seen["timeout"], 960)                       # a minute after the job's own
        self.assertIn("stopped inside the container after the 900 s limit", said["message"])
        self.assertEqual(said["where"], "container")                  # not the model's fault

    def test_a_docker_that_is_not_there_fails_the_job_and_says_why(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out"
            out.mkdir()
            with mock.patch("auditpapers.agentrun.subprocess.run",
                            side_effect=OSError("no docker")):
                done = agentrun.docker_runner()(Path(folder), Path(folder), out)
            self.assertFalse(done)
            said = json.loads((out / "error.json").read_text(encoding="utf-8"))
            self.assertIn("docker could not be started", said["message"])


if __name__ == "__main__":
    unittest.main()
