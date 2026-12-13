"""The real workers, with scripted providers and a stand-in for the programmer's session."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from _util import DRAFT_PROTOCOL_DIR, HUMAN, PROTOCOL_SHA, temp_home, world
from test_agentjob import REPEAT

from auditpapers import agentrun, approvals, audit, flow, store
from auditpapers.orchestration import advance
from auditpapers.orchestration.workers import Setup, build
from auditpapers.providers.base import Capabilities, FakeProvider

SUBSCRIPTION = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")
GOOD = "import numpy as np\n\n\ndef run(seed):\n    return np.zeros(3) + seed\n"
LEAKY = "import subprocess\n\nsubprocess.run(['curl', 'example.org'])\n"


def spec_json(**changes):
    return json.dumps({"title": "DLinear on ETTh1", "protocol_sha256": PROTOCOL_SHA,
                       "hypothesis": "h", "steps": ["train", "evaluate"],
                       "expected_outputs": ["predictions.parquet"], "estimated_cost_usd": 0.0,
                       **changes})


def review_json(findings=()):
    return json.dumps({"verdict": "fail" if findings else "pass", "findings": list(findings)})


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class WithWorkers(unittest.TestCase):
    def setUp(self):
        self.db, self.project, _ = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name).resolve()
        self.home, self.workspace, self.control = base / "home", base / "copy", base / "control"
        self.home.mkdir()
        (self.workspace / "analyses").mkdir(parents=True)
        (self.workspace / "analyses" / "old.py").write_text("x = 1\n", encoding="utf-8")
        for words in (["init", "-q"], ["add", "-A"],
                      ["-c", "user.name=tests", "-c", "user.email=tests", "commit", "-q",
                       "-m", "start"]):
            subprocess.run(["git", "-C", str(self.workspace), *words], check=True,
                           capture_output=True)
        store.insert(self.db, "protocol", {
            "project_id": self.project, "name": "p", "version": "1", "sha256": PROTOCOL_SHA,
            "signed": 1, "body_json": {"id": "p"}}, HUMAN)
        self.script = []                  # what the model answers, in order
        self.writes = [GOOD]              # what each programmer session writes, in order
        self.sessions = []                # the inputs each programmer session was given
        self.session_status = "ok"
        self.provider = FakeProvider(capabilities=SUBSCRIPTION, script=self.script)
        self.workers = build(Setup(
            db=self.db, home=self.home, project="alpha", project_id=self.project,
            workspace=self.workspace, control=self.control, request="reproduce the cell",
            branch="exp/cell", providers=[self.provider], run_ref="run_test",
            session=self.session))

    def session(self, db, contract, inputs, **options):
        """Stand-in for the programmer's session: writes the next scripted file."""
        self.sessions.append({"role": contract.role, "inputs": inputs, **options})
        if self.session_status == "ok":
            text = self.writes.pop(0) if self.writes else GOOD + f"\n# {len(self.sessions)}\n"
            (self.workspace / "analyses" / "experiment.py").write_text(text, encoding="utf-8")
        return SimpleNamespace(status=self.session_status,
                               session_id=f"ses_{len(self.sessions)}")

    def step(self):
        return advance(self.db, self.project, self.home, self.workers)

    def approve(self):
        waiting = self.db.one("SELECT id FROM approval WHERE state = 'waiting' "
                              "ORDER BY created_at DESC, id DESC LIMIT 1")
        approvals.decide(self.db, waiting["id"], verdict="approved", prov=HUMAN,
                         review_seconds=5, rationale="ok")
        return waiting["id"]

    def to_code(self):
        self.script.append(spec_json())
        self.assertTrue(self.step().moved)
        return self.approve()


class Planning(WithWorkers):
    def test_the_planner_s_answer_is_registered_through_the_tool_and_waits_at_gate_one(self):
        self.script.append(spec_json())
        step = self.step()
        self.assertEqual((step.did, step.moved, step.after.next), ("plan", True, flow.OWNER))
        approval = approvals.get(self.db, step.after.ids["plan"])
        self.assertEqual((approval["gate"], approval["requested_by"]), (1, "agent:planner"))
        self.assertIn("reproduce the cell", self.provider.calls[0])
        self.assertIn("CONTEXT protocol", self.provider.calls[0])       # in full, not a summary
        self.assertIn(PROTOCOL_SHA, self.provider.calls[0])
        tools = self.db.query("SELECT tool, role, decision FROM tool_call WHERE phase = 'decision'")
        self.assertEqual([(row["tool"], row["role"], row["decision"]) for row in tools],
                         [("plan_propose", "agent:planner", "allowed")])
        (task,) = self.db.query("SELECT role, status FROM task")
        self.assertEqual((task["role"], task["status"]), ("agent:planner", "ok"))
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_plan_the_tool_refuses_stalls_the_flow_with_the_reason(self):
        self.script.append(spec_json(protocol_sha256="0" * 64))
        step = self.step()
        self.assertFalse(step.moved)
        self.assertIn("plan_propose refused", step.note)
        self.assertEqual(self.db.query("SELECT id FROM approval"), [])

    def test_a_model_that_never_answers_in_the_contract_stalls_the_flow(self):
        self.script.extend(["not json", "still not json"])
        step = self.step()
        self.assertIn("did not produce a plan", step.note)

    def test_after_a_rejection_the_planner_is_given_the_owner_s_reason(self):
        self.script.append(spec_json())
        self.step()
        plan = self.db.one("SELECT id FROM approval")["id"]
        approvals.decide(self.db, plan, verdict="rejected", prov=HUMAN, review_seconds=5,
                         rationale="use the horizon of the protocol")
        self.script.append(spec_json(hypothesis="second"))
        self.assertTrue(self.step().moved)
        self.assertIn("use the horizon of the protocol", self.provider.calls[-1])


class ProgrammingAndReviewing(WithWorkers):
    def test_the_programmer_writes_the_tool_proposes_and_the_reviewer_passes(self):
        plan = self.to_code()
        step = self.step()
        self.assertEqual((step.did, step.moved, step.after.next),
                         ("program", True, flow.REVIEWER))
        given = self.sessions[0]
        self.assertEqual((given["role"], given["attempt_no"], given["cycle"]),
                         ("agent:programmer", 1, f"plan:{plan}"))
        self.assertEqual(set(given["inputs"]), {"branch", "specification"})
        self.script.append(review_json())
        step = self.step()
        self.assertEqual((step.did, step.moved, step.after.next), ("review", True, flow.OWNER))
        code_sha = approvals.get(self.db, step.after.ids["code"])["bundle"]["code"]
        review = flow.latest_review(self.db, self.project, self.home, code_sha)
        self.assertEqual((review["verdict"], review["report"]["files"]),
                         ("pass", ["analyses/experiment.py"]))
        prompt = self.provider.calls[-1]
        self.assertIn("np.zeros", prompt)
        self.assertNotIn("reproduce the cell", prompt)           # blind to the request

    def test_a_failed_review_goes_back_with_its_findings_and_is_reviewed_fresh(self):
        self.to_code()
        self.step()
        finding = {"rule": "L1", "severity": "critical", "line": 4,
                   "message": "scaler fitted on all rows",
                   "failure_scenario": "the scaler has seen the level of the test period"}
        self.script.append(review_json([finding]))
        self.assertEqual(self.step().after.next, flow.PROGRAMMER)
        self.assertTrue(self.step().moved)                        # the fix
        self.assertEqual(self.sessions[1]["attempt_no"], 2)
        self.assertIn("scaler fitted on all rows", self.sessions[1]["inputs"]["findings"])
        self.script.append(review_json())
        self.assertEqual(self.step().after.next, flow.OWNER)
        reviews = self.db.query("SELECT id FROM artifact WHERE kind = 'review'")
        self.assertEqual(len(reviews), 2)

    def test_code_the_static_checks_refuse_stalls_before_any_review(self):
        self.to_code()
        self.writes[:] = [LEAKY]
        step = self.step()
        self.assertIn("code_propose refused", step.note)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval WHERE gate = 2")["n"], 0)

    def test_a_session_that_did_not_finish_proposes_nothing(self):
        self.to_code()
        self.session_status = "timeout"
        step = self.step()
        self.assertIn("timeout", step.note)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval WHERE gate = 2")["n"], 0)

    def test_a_reviewer_that_does_not_answer_leaves_no_review(self):
        self.to_code()
        self.step()
        self.script.extend(["garbage", "garbage"])
        step = self.step()
        self.assertIn("reviewer did not answer", step.note)
        self.assertEqual(self.db.query("SELECT id FROM artifact WHERE kind = 'review'"), [])

    def test_code_changed_after_the_proposal_is_not_reviewed(self):
        self.to_code()
        self.step()
        (self.workspace / "analyses" / "experiment.py").write_text(GOOD + "\nX = 2\n",
                                                                   encoding="utf-8")
        step = self.step()
        self.assertIn("not the code that was proposed", step.note)

    def test_after_gate_two_code_asks_for_the_execution_and_then_stops(self):
        self.to_code()
        self.step()
        self.script.append(review_json())
        self.step()
        code = self.approve()
        step = self.step()
        self.assertEqual((step.did, step.after.phase, step.after.next),
                         ("request_execution", "execution", flow.OWNER))
        run = approvals.get(self.db, step.after.ids["execution"])
        self.assertEqual((run["gate"], run["requested_by"], run["source"]),
                         (3, "tool:flow", f"code:{code}"))
        self.assertEqual(run["bundle"], approvals.get(self.db, code)["bundle"])
        self.approve()
        step = self.step()
        self.assertIn("without the cell", step.note)


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class WholeCell(unittest.TestCase):
    """Every worker in turn, on synthetic data, with the job run in-process."""

    def setUp(self):
        self.db, _, _ = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name).resolve()
        self.home, self.workspace, self.control = base / "home", base / "copy", base / "control"
        self.home.mkdir()
        (self.workspace / "analyses").mkdir(parents=True)
        (self.workspace / "analyses" / "old.py").write_text("x = 1\n", encoding="utf-8")
        for words in (["init", "-q"], ["add", "-A"],
                      ["-c", "user.name=tests", "-c", "user.email=tests", "commit", "-q",
                       "-m", "start"]):
            subprocess.run(["git", "-C", str(self.workspace), *words], check=True,
                           capture_output=True)
        self.inputs = agentrun.load_inputs(
            DRAFT_PROTOCOL_DIR, self.home, data="synthetic", synthetic_rows=800,
            overrides={"lookback": 24, "horizon": 12, "seeds": [1, 2]})
        self.project = agentrun.setup_project(self.db, "cell-agents", self.inputs)["project_id"]
        self.script = []
        self.provider = FakeProvider(capabilities=SUBSCRIPTION, script=self.script)
        self.workers = build(Setup(
            db=self.db, home=self.home, project="cell-agents", project_id=self.project,
            workspace=self.workspace, control=self.control, request="reproduce the cell",
            branch="exp/cell", providers=[self.provider], run_ref="run_test",
            session=self.session, inputs=self.inputs, runner=agentrun.in_process,
            executor_name="in-process"))

    def session(self, db, contract, inputs, **options):
        folder = self.workspace / agentrun.MODEL_DIR
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.py").write_text(REPEAT, encoding="utf-8")
        return SimpleNamespace(status="ok", session_id="ses_1")

    def step(self):
        return advance(self.db, self.project, self.home, self.workers)

    def approve(self):
        waiting = self.db.one("SELECT id FROM approval WHERE state = 'waiting' "
                              "ORDER BY created_at DESC, id DESC LIMIT 1")
        approvals.decide(self.db, waiting["id"], verdict="approved", prov=HUMAN,
                         review_seconds=5, rationale="ok")

    def test_from_a_request_to_conclusions_waiting_at_gate_four(self):
        self.script.append(spec_json(protocol_sha256=self.inputs.protocol_sha256))
        self.assertEqual(self.step().after.next, flow.OWNER)             # gate 1
        self.approve()
        self.assertEqual(self.step().did, "program")
        self.script.append(review_json())
        review = self.step()
        self.assertEqual((review.did, review.after.next), ("review", flow.OWNER), review.note)
        self.approve()                                                   # gate 2
        self.assertEqual(self.step().did, "request_execution")
        self.approve()                                                   # gate 3
        ran = self.step()
        self.assertEqual((ran.did, ran.note, ran.after.phase), ("execute", None, "conclusions"))
        runs = self.db.query("SELECT status, executor FROM run WHERE project_id = ?",
                             (self.project,))
        self.assertEqual(sorted((row["status"], row["executor"]) for row in runs),
                         [("completed", "host")] + [("completed", "in-process")] * 2)
        concluded = self.step()
        self.assertEqual((concluded.did, concluded.note, concluded.after.next),
                         ("conclude", None, flow.OWNER))
        gate = approvals.get(self.db, concluded.after.ids["conclusions"])
        self.assertEqual((gate["gate"], gate["state"]), (4, "waiting"))
        claims = self.db.query("SELECT text, assessment FROM claim WHERE project_id = ?",
                               (self.project,))
        self.assertTrue(claims)
        self.assertTrue(any("written by an agent" in claim["text"] for claim in claims))
        self.assertTrue(any("naive baseline" in claim["text"] for claim in claims))
        for claim in claims:
            self.assertIn("not comparable", claim["text"])               # synthetic data
            self.assertNotEqual(claim["assessment"], "proposed")         # it was challenged
        self.approve()
        self.assertEqual(self.step().after.phase, "done")
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_model_that_fails_when_run_goes_back_to_the_programmer_with_what_the_job_said(self):
        broken = REPEAT.replace('return {"epochs": 0,', 'raise RuntimeError("gradient check '
                                'failed: 1.0e-06")\n        return {"epochs": 0,')
        written = []

        def session(db, contract, inputs, **options):
            written.append(inputs)
            folder = self.workspace / agentrun.MODEL_DIR
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "model.py").write_text(broken if len(written) == 1 else REPEAT,
                                             encoding="utf-8")
            return SimpleNamespace(status="ok", session_id=f"ses_{len(written)}")

        self.session = session
        self.workers = build(Setup(
            db=self.db, home=self.home, project="cell-agents", project_id=self.project,
            workspace=self.workspace, control=self.control, request="x", branch="exp/cell",
            providers=[self.provider], run_ref="run_test", session=session,
            inputs=self.inputs, runner=agentrun.in_process, executor_name="in-process"))
        self.script.append(spec_json(protocol_sha256=self.inputs.protocol_sha256))
        self.step()
        self.approve()                                                   # gate 1
        self.step()                                                      # program (broken)
        self.script.append(review_json())
        self.step()
        self.approve()                                                   # gate 2
        self.step()
        self.approve()                                                   # gate 3
        failed = self.step()
        self.assertEqual((failed.did, failed.note), ("execute", None))   # not a stall
        self.assertEqual((failed.after.phase, failed.after.next), ("code", flow.PROGRAMMER))
        fixed = self.step()
        self.assertEqual((fixed.did, fixed.after.next), ("program", flow.REVIEWER))
        self.assertIn("gradient check failed", written[1]["findings"])
        self.assertNotIn("findings", written[0])
        self.script.append(review_json())
        self.assertEqual(self.step().after.next, flow.OWNER)             # gate 2 again
        self.approve()
        self.step()
        self.approve()                                                   # gate 3 again
        ran = self.step()
        self.assertEqual((ran.did, ran.note, ran.after.phase), ("execute", None, "conclusions"))
        states = [row["state"] for row in self.db.query(
            "SELECT state FROM approval WHERE gate = 3 ORDER BY created_at, id")]
        self.assertEqual(states, ["failed", "completed"])

    def test_a_model_that_breaks_in_the_job_ends_the_execution_as_failed_for_the_owner(self):
        self.script.append(spec_json(protocol_sha256=self.inputs.protocol_sha256))
        self.step()
        self.approve()
        self.step()
        self.script.append(review_json())
        self.step()
        self.approve()
        self.step()
        self.approve()
        self.workers = build(Setup(
            db=self.db, home=self.home, project="cell-agents", project_id=self.project,
            workspace=self.workspace, control=self.control, request="x", branch="exp/cell",
            providers=[self.provider], run_ref="run_test", session=self.session,
            inputs=self.inputs, runner=lambda code, data, out: False))
        failed = self.step()
        self.assertIn("did not complete", failed.note)
        self.assertEqual((failed.after.phase, failed.after.next), ("execution", flow.OWNER))
        self.assertIsNotNone(failed.after.blocked)


if __name__ == "__main__":
    unittest.main()
