"""An agent-written model run and recorded, in-process on synthetic data."""

import json
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from _util import DRAFT_PROTOCOL_DIR, HUMAN, memory_db, temp_home
from test_agentjob import REPEAT

from auditpapers import agentjob, agentrun, approvals, audit, metrics
from auditpapers.hashing import sha256_file, sha256_tree
from auditpapers.provenance import Provenance
from auditpapers.tables import read_table

OVERRIDES = {"lookback": 24, "horizon": 12, "seeds": [1, 2]}


def answering(answer):
    """A stand-in for a job whose harness checks nothing: it answers each window with
    ``answer(seed, window, horizon)``, says its last word on the stream and says it ended
    well."""

    def runner(code_dir, data_dir, out_dir, talk):
        job = json.loads((data_dir / agentjob.JOB_FILE).read_text(encoding="utf-8"))
        shape = (job["lookback"], np.load(data_dir / agentjob.VALUES_FILE).shape[1])
        job_reads, host_writes = os.pipe()
        host_reads, job_writes = os.pipe()

        def job_side():
            count = 0
            with os.fdopen(job_reads, "rb") as reader, os.fdopen(job_writes, "wb") as writer:
                while True:
                    tag, window = agentjob.read_frame(reader, (agentjob.WINDOW, agentjob.END), shape)
                    if tag == agentjob.END:
                        break
                    agentjob.write_frame(writer, agentjob.PREDICTION,
                                         answer(job["seed"], window, job["horizon"]))
                    count += 1
                agentjob.write_words(writer, agentjob.INFO, {
                    "windows": {"test": count}, "seed": job["seed"], "training": None})

        thread = threading.Thread(target=job_side)
        thread.start()
        with os.fdopen(host_writes, "wb") as to_job, os.fdopen(host_reads, "rb") as from_job:
            talk(to_job, from_job)
        thread.join()
        return True

    return runner


def repeat_last(seed, window, horizon):
    return np.repeat(window[-1:], horizon, axis=0)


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
        # Sweep S-140: the model row is found again by its name for every later execution of the project, so it
        # holds no hash of one execution's code; each run row says which code it ran.
        self.assertNotIn(summary["code_sha256"], self.db.one(
            "SELECT config_json FROM model WHERE name = ?", (agentrun.MODEL_NAME,))["config_json"])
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
        self.assertIn("the model's code is not examined", summary["leak"]["scope"])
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

    def concluded_as_real(self, published, reference=None):
        """The claims of an execution concluded as if its series were real, each target given the
        ``published`` value of its cell: 0.5 with a tolerance of 1000 is met by any number, 100.0
        with a tolerance of 0.001 by none on this series. ``reference`` is what the reference
        project is said to have obtained. The numbers obtained are masked: these texts are about
        the words around them."""
        import copy
        import dataclasses
        import re
        approval_id = self.approved()
        self.execute(approval_id)
        body = copy.deepcopy(self.inputs.body)
        for target in body["targets"]:
            target["published"] = published[target["cell_id"]]
            target["tolerance"] = {"kind": "absolute", "value": 1000 if target["published"] == 0.5 else 0.001}
        inputs = dataclasses.replace(self.inputs, body=body, data_kind="real")
        with mock.patch.object(agentrun, "reference_value", return_value=reference) as asked:
            agentrun.conclude(self.db, self.home, self.project, approval_id, inputs,
                              reference_project="pilot" if reference else None)
        if reference:
            # Asked of the reference project for every target whose ending quotes it.
            self.assertEqual(sorted(call.args[1:] for call in asked.call_args_list),
                             sorted(("pilot", t["model"], t["metric"]) for t in body["targets"]))
        rows = self.db.query("SELECT cell_id, kind, text FROM claim WHERE project_id = ?", (self.project,))
        return {(row["cell_id"], row["kind"]): re.sub(r"\b\d+\.\d{4}\b", "N", row["text"]) for row in rows}

    AGENT = "AgentModel (a model written by an agent for the DLinear specification; assisted, exploratory)"
    NAIVE = "Repeat (the naive baseline, run by the project's code)"
    WHERE = "on synthetic-800, horizon 12, lookback 24."

    def test_the_claims_on_real_data_say_whether_each_result_is_within_its_tolerance(self):
        """Final review R-0297: the texts of the claims on real data were run by no test, so a change
        of their words would have gone unseen; these pin them as they are."""
        texts = self.concluded_as_real({
            "T2-ETTh1-96-DLinear-MSE": 0.5, "T2-ETTh1-96-DLinear-MAE": 100.0,
            "T2-ETTh1-96-Repeat-MSE": 0.5, "T2-ETTh1-96-Repeat-MAE": 0.5},
            reference={"mean": 0.25, "runs": 3, "metric_ids": []})
        within = "Published: 0.5. Tolerance: ±1000 (-999.5 to 1000.5). Result within the tolerance."
        outside = "Published: 100.0. Tolerance: ±0.001 (99.999 to 100.001). Result outside the tolerance."
        self.assertEqual(texts, {
            ("T2-ETTh1-96-DLinear-MSE", "reproduction"):
                f"{self.AGENT}: MSE = N (mean of 2 run(s), std N) {self.WHERE} {within} "
                f"The pilot's in-tree DLinear obtained N (mean of 3 run(s)).",
            ("T2-ETTh1-96-DLinear-MSE", "mechanism"):
                f"{self.AGENT}: the component that names the DLinear specification explains the MSE of "
                f"N (mean of 2 run(s)) {self.WHERE} No ablation was run.",
            ("T2-ETTh1-96-DLinear-MAE", "reproduction"):
                f"{self.AGENT}: MAE = N (mean of 2 run(s), std N) {self.WHERE} {outside} "
                f"The pilot's in-tree DLinear obtained N (mean of 3 run(s)).",
            ("T2-ETTh1-96-DLinear-MAE", "mechanism"):
                f"{self.AGENT}: the component that names the DLinear specification explains the MAE of "
                f"N (mean of 2 run(s)) {self.WHERE} No ablation was run.",
            ("T2-ETTh1-96-Repeat-MSE", "reproduction"):
                f"{self.NAIVE}: MSE = N (mean of 1 run(s), std N) {self.WHERE} {within} "
                f"The pilot's in-tree Repeat obtained N (mean of 3 run(s)).",
            ("T2-ETTh1-96-Repeat-MAE", "reproduction"):
                f"{self.NAIVE}: MAE = N (mean of 1 run(s), std N) {self.WHERE} {within} "
                f"The pilot's in-tree Repeat obtained N (mean of 3 run(s)).",
        })

    def test_the_claims_of_the_model_on_real_data_cannot_be_read_when_the_baseline_missed(self):
        """Final review R-0297: the texts of a baseline that missed its tolerance were run by no test;
        these pin them as they are."""
        texts = self.concluded_as_real({
            "T2-ETTh1-96-DLinear-MSE": 0.5, "T2-ETTh1-96-DLinear-MAE": 0.5,
            "T2-ETTh1-96-Repeat-MSE": 100.0, "T2-ETTh1-96-Repeat-MAE": 0.5})
        missed = "Repeat missed its registered tolerance; this target cannot be interpreted."
        within = "Published: 0.5. Tolerance: ±1000 (-999.5 to 1000.5). Result within the tolerance."
        outside = "Published: 100.0. Tolerance: ±0.001 (99.999 to 100.001). Result outside the tolerance."
        self.assertEqual(texts, {
            ("T2-ETTh1-96-DLinear-MSE", "reproduction"):
                f"{self.AGENT}: MSE = N (mean of 2 run(s), std N) {self.WHERE} {missed}",
            ("T2-ETTh1-96-DLinear-MSE", "mechanism"):
                f"{self.AGENT}: the component that names the DLinear specification explains the MSE of "
                f"N (mean of 2 run(s)) {self.WHERE} No ablation was run. {missed}",
            ("T2-ETTh1-96-DLinear-MAE", "reproduction"):
                f"{self.AGENT}: MAE = N (mean of 2 run(s), std N) {self.WHERE} {missed}",
            ("T2-ETTh1-96-DLinear-MAE", "mechanism"):
                f"{self.AGENT}: the component that names the DLinear specification explains the MAE of "
                f"N (mean of 2 run(s)) {self.WHERE} No ablation was run. {missed}",
            ("T2-ETTh1-96-Repeat-MSE", "reproduction"):
                f"{self.NAIVE}: MSE = N (mean of 1 run(s), std N) {self.WHERE} {outside}",
            ("T2-ETTh1-96-Repeat-MAE", "reproduction"):
                f"{self.NAIVE}: MAE = N (mean of 1 run(s), std N) {self.WHERE} {within}",
        })

    def renamed(self, name, targets=True):
        """The same inputs under a protocol whose model has another name (an article of a new method)."""
        import copy
        import dataclasses
        body = copy.deepcopy(self.inputs.body)
        self.assertEqual(body["model"]["name"], "DLinear")
        body["model"]["name"] = name
        for target in body["targets"]:
            if target["model"] == "DLinear" and targets:
                target["model"] = name
        return dataclasses.replace(self.inputs, body=body)

    def test_the_model_of_the_conclusions_is_the_protocol_s_own_whatever_its_name(self):
        """Sweep S-001: the targets were matched against the name "DLinear", so a protocol of another model
        sent gate 4 the baseline's claims alone."""
        approval_id = self.approved()
        self.execute(approval_id)
        inputs = self.renamed("NewNet")
        agentrun.conclude(self.db, self.home, self.project, approval_id, inputs)
        claims = self.db.query("SELECT text, kind, cell_id FROM claim WHERE project_id = ?", (self.project,))
        of_the_model = sorted(t["cell_id"] for t in inputs.body["targets"] if t["model"] == "NewNet")
        self.assertTrue(of_the_model)
        self.assertEqual(sorted(c["cell_id"] for c in claims if c["kind"] == "mechanism"), of_the_model)
        self.assertEqual(sorted(c["cell_id"] for c in claims if c["kind"] == "reproduction"),
                         sorted(t["cell_id"] for t in inputs.body["targets"]))
        self.assertTrue(any("for the NewNet specification" in c["text"] for c in claims))

    def test_a_protocol_with_no_target_of_its_own_model_is_not_concluded(self):
        approval_id = self.approved()
        self.execute(approval_id)
        with self.assertRaisesRegex(agentrun.AgentRunError, "no target of the model NewNet"):
            agentrun.conclude(self.db, self.home, self.project, approval_id, self.renamed("NewNet", targets=False))
        self.assertEqual(self.db.query("SELECT id FROM claim WHERE project_id = ?", (self.project,)), [])

    def test_a_seed_that_fails_after_its_numbers_were_computed_leaves_no_metric_behind(self):
        """Final review R-0005: the agents' recorder wrote the metric rows before the manifest and the
        leak check, the defect S-012 had removed from localrun; a failed run kept them as current."""
        def breaks(*args, **kwargs):
            raise RuntimeError("the leak check broke")

        approval_id = self.approved()
        with mock.patch.object(agentrun.leakage, "check_predictions", breaks), \
                self.assertRaisesRegex(RuntimeError, "the leak check broke"):
            self.execute(approval_id)
        (run,) = self.db.query("SELECT id, status FROM run")
        self.assertEqual(run["status"], "failed")
        self.assertEqual(self.db.query("SELECT id FROM metric"), [])
        self.assertEqual(self.db.query("SELECT id FROM artifact WHERE run_id = ?", (run["id"],)), [])
        self.assertEqual(audit.verify(self.db), (True, None))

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
        seen = []

        def runner(code_dir, data_dir, out_dir, talk):
            seen.append({"code": sorted(path.name for path in code_dir.iterdir()),
                         "data": sorted(path.name for path in data_dir.iterdir())})
            return agentrun.in_process(code_dir, data_dir, out_dir, talk)

        self.execute(self.approved(), runner)
        self.assertEqual(seen, [{"code": ["helper.py", "model.py", "run_job.py"],
                                 "data": ["job.json", "values.npy"]}] * 2)

    def test_a_working_copy_edited_while_the_seeds_run_does_not_reach_a_later_seed(self):
        """Sweep S-053: each seed copied the model's files again, so an edit made while seed 1 ran was
        run by seed 2 under the approved hash."""
        model = self.workspace / agentrun.MODEL_DIR / agentjob.MODEL_FILE
        approved, ran = model.read_bytes(), []

        def runner(code_dir, data_dir, out_dir, talk):
            ran.append((code_dir / agentjob.MODEL_FILE).read_bytes())
            done = agentrun.in_process(code_dir, data_dir, out_dir, talk)
            model.write_bytes(approved + b"\n# edited while the first seed ran\n")
            return done

        approval_id = self.approved()
        self.execute(approval_id, runner)
        self.assertEqual(ran, [approved, approved])
        self.assertEqual(self.state(approval_id), "completed")

    def test_a_working_copy_that_changes_while_it_is_copied_is_not_run(self):
        model = self.workspace / agentrun.MODEL_DIR / agentjob.MODEL_FILE
        listed = agentrun.job_files

        def edited_meanwhile(workspace):
            found = listed(workspace)
            model.write_bytes(model.read_bytes() + b"\n# edited after the authorization\n")
            return found

        approval_id, asked = self.approved(), []
        with mock.patch.object(agentrun, "job_files", edited_meanwhile), \
                self.assertRaisesRegex(agentrun.AgentRunError, "changed after the execution was authorized"):
            self.execute(approval_id, lambda *given: asked.append(given))
        self.assertEqual((asked, self.state(approval_id)), ([], "failed"))

    def test_every_seed_is_a_job_of_its_own_that_holds_the_rows_before_the_test_only(self):
        approval_id = self.approved()
        self.execute(approval_id)
        jobs = self.home / "agent-jobs" / approval_id
        self.assertEqual(sorted(path.name for path in jobs.iterdir() if path.is_dir()),
                         ["approved-code", "seed-1", "seed-2"])
        for seed in (1, 2):
            data = jobs / f"seed-{seed}" / "data"
            values = np.load(data / agentjob.VALUES_FILE)
            np.testing.assert_array_equal(values, self.inputs.values[:self.inputs.split.val[1]])
            said = json.loads((data / agentjob.JOB_FILE).read_text(encoding="utf-8"))
            self.assertEqual((said["seed"], sorted(said["split"])), (seed, ["train", "val"]))


class Refusing(WithExecution):
    def test_a_protocol_folder_that_cannot_be_read_is_a_refusal_of_the_inputs(self):
        """Final review R-0011: a damaged lock (ValueError) or a manifest that cannot be opened (OSError)
        left `load_inputs` as it was raised, which the four commands that call it do not hold."""
        import shutil

        from auditpapers import protocol
        folder = Path(self._tmp.name) / "protocol"
        shutil.copytree(DRAFT_PROTOCOL_DIR, folder)
        protocol.sign(folder, "human:owner")
        manifest = folder / "dataset_manifest.yaml"
        manifest.unlink()
        manifest.mkdir()                                 # the path is there and is not a file
        with self.assertRaisesRegex(agentrun.AgentRunError, "the protocol folder .* cannot be read"):
            agentrun.load_inputs(folder, self.home, data="real")
        (folder / "protocol.lock.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(agentrun.AgentRunError, "cannot be read: protocol.lock.json is not a lock"):
            agentrun.load_inputs(folder, self.home, data="synthetic", synthetic_rows=800)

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
        def interrupted(code_dir, data_dir, out_dir, talk):
            raise KeyboardInterrupt

        approval_id = self.approved()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(approval_id, interrupted)
        approval = approvals.get(self.db, approval_id)
        self.assertEqual(approval["state"], "failed")
        self.assertIn("interrupted", approval["state_reason"])

    def test_a_job_that_fails_after_the_owner_closed_its_execution_raises_its_own_error(self):
        """Final review R-0289: the execution moved an approval the owner had already closed to 'failed',
        and the refused transition replaced the job's own error and left no agentrun:failed entry."""
        def closed_then_fails(code_dir, data_dir, out_dir, talk):
            agentrun.retry_execution(self.db, self.project, by=HUMAN, reason="it died", not_running=True)
            raise RuntimeError("the job broke")

        approval_id = self.approved()
        with self.assertRaisesRegex(RuntimeError, "the job broke"):
            self.execute(approval_id, closed_then_fails)
        approval = approvals.get(self.db, approval_id)
        self.assertEqual(approval["state"], "failed")
        self.assertIn("closed by the owner", approval["state_reason"])
        (logged,) = self.db.query("SELECT details_json FROM audit_log WHERE action = 'agentrun:failed'")
        self.assertEqual(json.loads(logged["details_json"])["reason"], "RuntimeError: the job broke")

    def test_an_error_with_no_message_is_named_alike_by_the_execution_and_its_run(self):
        """Final review R-0288: the execution worded its failure by a rule of its own, and called an error
        with no message (a MemoryError) an interruption while the run's entry named the error."""
        def breaks(*args, **kwargs):
            raise MemoryError()

        approval_id = self.approved()
        with mock.patch.object(agentrun.leakage, "check_predictions", breaks), self.assertRaises(MemoryError):
            self.execute(approval_id)
        said = {entry["action"]: json.loads(entry["details_json"])["reason"] for entry in self.db.query(
            "SELECT action, details_json FROM audit_log WHERE action IN ('run:failed', 'agentrun:failed')")}
        self.assertEqual(said, {"run:failed": "MemoryError", "agentrun:failed": "MemoryError"})
        self.assertEqual(approvals.get(self.db, approval_id)["state_reason"], "MemoryError")

    def test_the_owner_can_ask_again_for_an_execution_that_did_not_complete(self):
        first = self.approved()
        with self.assertRaises(agentrun.AgentRunError) as caught:
            self.execute(first, lambda code, data, out, talk: False)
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
        def forged(seed, window, horizon):
            found = repeat_last(seed, window, horizon)
            return found * np.nan if seed == 2 else found

        approval_id = self.approved()
        with self.assertRaises(agentrun.AgentRunError):
            self.execute(approval_id, answering(forged))
        rows = self.db.query("SELECT status FROM run ORDER BY seed")
        statuses = [row["status"] for row in rows]
        self.assertEqual((statuses, self.state(approval_id)), (["completed", "failed"], "failed"))
        self.assertEqual(self.db.query("SELECT id FROM analysis"), [])

    def test_a_job_that_says_it_ended_well_without_answering_every_window_records_nothing(self):
        approval_id = self.approved()
        with self.assertRaises(agentrun.AgentRunError) as caught:
            self.execute(approval_id, lambda code, data, out, talk: True)
        self.assertIn("did not answer every test window", str(caught.exception))
        self.assertEqual((self.state(approval_id), self.db.query("SELECT id FROM run")), ("failed", []))

    def test_real_data_needs_a_signed_protocol_and_refuses_overrides(self):
        with self.assertRaises(agentrun.AgentRunError):
            agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.home, data="real")
        with self.assertRaises(agentrun.AgentRunError):
            agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.home, data="real",
                                 overrides={"horizon": 12})
        with self.assertRaises(agentrun.AgentRunError):
            agentrun.load_inputs(DRAFT_PROTOCOL_DIR, self.home, data="synthetic",
                                 overrides={"max_epochs": 1})

    def test_real_data_needs_the_features_to_be_the_columns_of_the_file_in_their_order(self):
        """Final review R-0189: on real data the channels were named by the protocol and valued by the
        file's seven columns, never compared, so other names or another order mislabelled the predictions."""
        import shutil

        import yaml

        from auditpapers import protocol as protocol_mod
        changes = {"one column": lambda names: names[-1:],
                   "two columns swapped": lambda names: [names[1], names[0], *names[2:]]}
        for said, change in changes.items():
            with self.subTest(said), temp_home() as tmp:
                directory = Path(tmp) / "protocol"
                shutil.copytree(DRAFT_PROTOCOL_DIR, directory)
                body = yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8"))
                body["task"]["features"] = change(body["task"]["features"])
                (directory / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
                protocol_mod.sign(directory, "human:owner")
                with self.assertRaisesRegex(agentrun.AgentRunError,
                                            "features of the protocol are not the columns"):
                    agentrun.load_inputs(directory, tmp, data="real")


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
        found = agentrun.job_trial(self.inputs, lambda code, data, out, talk: False, self.scratch)
        self.assertEqual((found["ran"], found["same"]), (False, False))
        self.assertIn("without saying why", found["error"])

        def shifted(seed, window, horizon):
            return repeat_last(seed, window, horizon) + 0.5

        found = agentrun.job_trial(self.inputs, answering(shifted), self.scratch)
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

        def conversed(argv, talk, **options):
            seen.update(argv=argv, limit=options.get("limit_s"))
            return 124, "", None, False

        with temp_home() as folder:
            out = Path(folder) / "out"
            out.mkdir()
            with mock.patch("auditpapers.agentrun._converse", side_effect=conversed), \
                    mock.patch("auditpapers.agentrun.subprocess.run") as docker:
                done = agentrun.docker_runner(timeout_s=900)(Path(folder), Path(folder), out,
                                                             lambda to_job, from_job: None)
            said = json.loads((out / "error.json").read_text(encoding="utf-8"))
        self.assertFalse(done)
        self.assertIn("timeout", seen["argv"])
        self.assertEqual(seen["argv"][:3], ["docker", "run", "--interactive"])
        self.assertEqual(seen["limit"], 960)                         # a minute after the job's own
        self.assertIn("stopped inside the container after the 900 s limit", said["message"])
        self.assertEqual(said["where"], "container")                  # not the model's fault
        self.assertEqual(docker.call_args.args[0][:3], ["docker", "rm", "--force"])

    def test_the_stream_only_adds_an_open_standard_input_to_the_command(self):
        from auditpapers.executors.base import JobSpec
        from auditpapers.executors.local_docker import build_command

        spec = JobSpec(run_id="job_1", code_dir="/jobs/code", entrypoint="run_job.py",
                       code_sha256="c" * 64, data_dir="/jobs/data")
        options = {"image": agentrun.JOB_IMAGE, "python_entrypoint": True, "deadline_s": 900}
        plain = build_command(spec, "/jobs/out", "job_1", **options)
        talking = build_command(spec, "/jobs/out", "job_1", interactive=True, **options)
        self.assertEqual(talking, plain[:2] + ["--interactive"] + plain[2:])
        self.assertNotIn("--tty", talking)

    def test_a_docker_that_is_not_there_fails_the_job_and_says_why(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out"
            out.mkdir()
            with mock.patch("auditpapers.agentrun.subprocess.run",
                            side_effect=OSError("no docker")), \
                    mock.patch("auditpapers.agentrun.subprocess.Popen",
                               side_effect=OSError("no docker")):
                done = agentrun.docker_runner()(Path(folder), Path(folder), out,
                                                lambda to_job, from_job: None)
            self.assertFalse(done)
            said = json.loads((out / "error.json").read_text(encoding="utf-8"))
            self.assertIn("docker could not be started", said["message"])


class StandInDocker(WithExecution):
    """`docker_runner` end to end, with a stand-in for `docker run` that starts the same entry
    file as a local process on the folders the command mounts. The isolation is not tried; the
    folder in memory the command asks for at /work/out is a throwaway folder here."""

    def setUp(self):
        super().setUp()
        import tempfile
        from unittest import mock

        real, real_run = agentrun.subprocess.Popen, agentrun.subprocess.run
        self.started, self.removed, self.in_memory = [], [], []

        def docker_run(argv, **options):
            if argv[0] != "docker":                     # `subprocess.run` starts its own
                return real(argv, **options)
            self.started.append(argv)
            mounted = dict(reversed(argv[i + 1].rsplit(":", 2)[:2])
                           for i, word in enumerate(argv) if word == "--volume")
            if any(argv[i + 1].startswith("/work/out:") for i, word in enumerate(argv)
                   if word == "--tmpfs"):
                mounted["/work/out"] = tempfile.mkdtemp(dir=self.home.parent)
                self.in_memory.append(Path(mounted["/work/out"]))
            local = [sys.executable, str(Path(mounted["/work/code"]) / "run_job.py"),
                     mounted["/work/code"], mounted["/work/data"], mounted["/work/out"]]
            env = {"PYTHONPATH": str(Path(agentrun.__file__).resolve().parents[1]),
                   "PYTHONDONTWRITEBYTECODE": "1", "PATH": os.environ.get("PATH", "")}
            return real(local, **{**options, "env": env, "cwd": mounted["/work/out"]})

        def docker_other(argv, **options):
            if argv[0] != "docker":
                return real_run(argv, **options)
            self.removed.append(argv)
            return mock.Mock(returncode=0, stdout="", stderr="")

        for target, effect in (("Popen", docker_run), ("run", docker_other)):
            patcher = mock.patch(f"auditpapers.agentrun.subprocess.{target}", side_effect=effect)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_container_s_runner_records_what_the_harness_records_here(self):
        summary = self.execute(self.approved(), agentrun.docker_runner(timeout_s=120))
        rows = self.db.query("SELECT r.seed, r.status FROM run r JOIN model m ON m.id = r.model_id "
                             "WHERE m.name = ? ORDER BY r.seed", (agentrun.MODEL_NAME,))
        self.assertEqual([(row["seed"], row["status"]) for row in rows], [(1, "completed"), (2, "completed")])
        self.assertEqual(summary["baseline"]["metrics"], summary["runs"][0]["metrics"])
        self.assertEqual(len(self.started), 2)                      # one container per seed
        self.assertTrue(all(argv[:3] == ["docker", "run", "--interactive"] for argv in self.started))
        self.assertEqual([argv[:3] for argv in self.removed], [["docker", "rm", "--force"]] * 2)

    def test_a_model_that_fails_inside_says_why_through_the_container_s_runner(self):
        self.write_model(REPEAT.replace("self.horizon, axis=1)", "self.horizon + 1, axis=1)"))
        with self.assertRaises(agentrun.ModelFailed) as caught:
            self.execute(self.approved(), agentrun.docker_runner(timeout_s=120))
        self.assertIn("shape", str(caught.exception))

    def test_what_the_job_writes_stays_in_its_folder_in_memory(self):
        self.write_model(REPEAT.replace(
            '        return {"epochs": 0,',
            '        import os\n        open("left.txt", "w").write("x")\n'
            '        os.symlink("/nowhere", "error.json")\n        return {"epochs": 0,'))
        approval_id = self.approved()
        self.execute(approval_id, agentrun.docker_runner(timeout_s=120))
        for seed in (1, 2):
            out = self.home / "agent-jobs" / approval_id / f"seed-{seed}" / "out"
            self.assertEqual(list(out.iterdir()), [])
        self.assertEqual(len(self.in_memory), 2)
        self.assertTrue(all((folder / "left.txt").is_file() for folder in self.in_memory))

    def test_a_cheating_model_gets_no_test_row_through_the_container_s_runner(self):
        from test_harness_stream import FILE, FRAME, OVERLAP

        self.write_model(OVERLAP)
        summary = self.execute(self.approved(), agentrun.docker_runner(timeout_s=120))
        self.assertEqual([run["metrics"]["mse"] for run in summary["runs"]],
                         [summary["baseline"]["metrics"]["mse"]] * 2)
        for text in (FILE, FRAME):
            self.write_model(text)
            with self.assertRaises(agentrun.ModelFailed) as caught:
                self.execute(self.approved(), agentrun.docker_runner(timeout_s=120))
            self.assertIn("KeyError", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
