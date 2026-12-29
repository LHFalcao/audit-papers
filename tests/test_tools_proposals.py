"""The tools that change state: proposing a plan and proposing code, in a real working copy."""

import itertools
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, temp_home, world
from test_manuscript import OUTLINE

from auditpapers import answers, approvals, audit, manuscript, store
from auditpapers.tools import Session, proposals
from auditpapers.tools.experiment import register

PLANNER, PROGRAMMER, REVIEWER = "agent:planner", "agent:programmer", "agent:reviewer"
PROTOCOL_SHA = "9" * 64
_refs = itertools.count(1)
GOOD = "import numpy as np\n\n\ndef run(seed):\n    return np.zeros(3) + seed\n"
BAD = "import subprocess\n\nsubprocess.run(['curl', 'example.org'])\n"


def spec(**changes):
    return {"title": "DLinear on ETTh1", "protocol_sha256": PROTOCOL_SHA, "hypothesis": "h",
            "steps": ["train", "evaluate"], "expected_outputs": ["predictions.parquet"],
            "estimated_cost_usd": 0.0, **changes}


class WithProject(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name).resolve()
        self.home, self.workspace = base / "home", base / "copy"
        self.home.mkdir()
        store.insert(self.db, "protocol", {
            "project_id": self.alpha, "name": "p", "version": "1", "sha256": PROTOCOL_SHA,
            "signed": 1, "body_json": {"id": "p"}}, HUMAN)
        self.registry = register()

    def call(self, name, arguments, role, project=None, workspace=None):
        session = Session(db=self.db, home=self.home, project_id=project or self.alpha,
                          role=role, session_id="ses_prop", run_ref="run_test",
                          workspace=workspace)
        answer = self.registry.call(session, name, arguments, f"call_{next(_refs)}")
        self.assertTrue(answers.is_answer(answer), answer)
        return answer

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]  # nosec B608 - fixed names


class ProposingAPlan(WithProject):
    def test_a_valid_plan_is_stored_and_waits_at_gate_one(self):
        answer = self.call("plan_propose", {"spec": spec()}, PLANNER)
        self.assertEqual(answer["status"], "ok")
        (approval_id,), (artifact_id,) = answer["ids"]["approval"], answer["ids"]["artifact"]
        approval = approvals.get(self.db, approval_id)
        self.assertEqual((approval["gate"], approval["state"], approval["requested_by"]),
                         (1, "waiting", PLANNER))
        self.assertEqual((approval["subject_id"], approval["protocol_sha256"]),
                         (artifact_id, PROTOCOL_SHA))
        artifact = self.db.one("SELECT * FROM artifact WHERE id = ?", (artifact_id,))
        stored = json.loads((self.home / artifact["uri"]).read_text(encoding="utf-8"))
        self.assertEqual((artifact["kind"], stored), ("spec", spec()))
        self.assertIn("only the owner", " ".join(answer["next"]).lower())
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_proposing_the_same_plan_again_creates_nothing(self):
        first = self.call("plan_propose", {"spec": spec()}, PLANNER)
        before = (self.count("approval"), self.count("artifact"))
        again = self.call("plan_propose", {"spec": spec()}, PLANNER)
        self.assertEqual(again["ids"], first["ids"])
        self.assertEqual((self.count("approval"), self.count("artifact")), before)
        other = self.call("plan_propose", {"spec": spec(hypothesis="another")}, PLANNER)
        self.assertNotEqual(other["ids"]["approval"], first["ids"]["approval"])

    def test_a_specification_file_found_cut_is_written_again_and_not_recorded(self):
        """Sweep S-134: a write cut short left a file the next proposal hashed and recorded as the plan."""
        from auditpapers.hashing import sha256_json
        cut = self.home / "specs" / f"{sha256_json(spec())}.json"
        cut.parent.mkdir(parents=True)
        cut.write_text('{"hypothesis": "cut he', encoding="utf-8")
        answer = self.call("plan_propose", {"spec": spec()}, PLANNER)
        self.assertEqual(answer["status"], "ok")
        self.assertEqual(json.loads(cut.read_text(encoding="utf-8")), spec())
        self.assertEqual([path.name for path in cut.parent.iterdir()], [cut.name])     # no partial file left

    def test_a_plan_the_owner_already_decided_is_reported_not_asked_again(self):
        first = self.call("plan_propose", {"spec": spec()}, PLANNER)
        approvals.decide(self.db, first["ids"]["approval"][0], verdict="rejected", prov=HUMAN,
                         review_seconds=30, rationale="not now")
        again = self.call("plan_propose", {"spec": spec()}, PLANNER)
        self.assertEqual((again["status"], again["data"]["state"]), ("warning", "rejected"))
        self.assertEqual(self.count("approval"), 1)

    def later(self, sha, **body):
        """A protocol of another kind recorded in the same project after the experiment's (an article holds both)."""
        store.insert(self.db, "protocol", {"project_id": self.alpha, "name": "later", "version": "1", "sha256": sha,
                                           "signed": 1, "body_json": {"id": "later", **body}}, HUMAN)

    def test_a_review_or_a_study_recorded_later_is_not_the_protocol_a_plan_is_tied_to(self):
        self.later("7" * 64, inclusion_criteria=[{"id": "I1", "text": "Reports an error."}])
        self.later("6" * 64, hypotheses=[{"id": "H1"}])
        refused = self.call("plan_propose", {"spec": spec(protocol_sha256="7" * 64)}, PLANNER)
        self.assertEqual(refused["status"], "refused")
        self.assertEqual(self.count("approval"), 0)
        answer = self.call("plan_propose", {"spec": spec()}, PLANNER)
        self.assertEqual(answer["status"], "ok")
        (approval_id,) = answer["ids"]["approval"]
        self.assertEqual(approvals.get(self.db, approval_id)["protocol_sha256"], PROTOCOL_SHA)

    def test_a_newer_protocol_of_the_experiment_is_the_one_a_plan_is_tied_to(self):
        self.later("5" * 64)
        self.assertEqual(self.call("plan_propose", {"spec": spec()}, PLANNER)["status"], "refused")
        self.assertEqual(self.call("plan_propose", {"spec": spec(protocol_sha256="5" * 64)}, PLANNER)["status"], "ok")

    def test_a_project_that_holds_only_a_review_has_no_protocol_to_plan_against(self):
        store.insert(self.db, "protocol", {"project_id": self.beta, "name": "r", "version": "1", "sha256": "7" * 64,
                                           "signed": 1, "body_json": {"id": "r", "inclusion_criteria": []}}, HUMAN)
        refused = self.call("plan_propose", {"spec": spec(protocol_sha256="7" * 64)}, PLANNER, project=self.beta)
        self.assertEqual(refused["status"], "refused")
        self.assertIn("no registered protocol", json.dumps(refused))

    def test_a_plan_that_breaks_its_contract_or_its_protocol_writes_nothing(self):
        cases = [{"spec": {"title": "x"}}, {"spec": spec(protocol_sha256="0" * 64)},
                 {"spec": spec(result_mse=0.38)}, {"spec": "a plan in words"}, {}]
        for arguments in cases:
            answer = self.call("plan_propose", arguments, PLANNER)
            self.assertEqual(answer["status"], "refused", arguments)
        answer = self.call("plan_propose", {"spec": spec()}, PLANNER, project=self.beta)
        self.assertEqual(answer["status"], "refused")            # no protocol there
        self.assertFalse(answer["refusal"]["retry"]["possible"])
        self.assertEqual((self.count("approval"), self.count("artifact")), (0, 0))
        self.assertEqual(list(self.home.iterdir()), [])

    def test_only_the_planner_proposes_a_plan(self):
        for role in (PROGRAMMER, REVIEWER):
            self.assertEqual(self.call("plan_propose", {"spec": spec()}, role)["status"],
                             "refused")
        blocked = self.db.query("SELECT rule FROM tool_call WHERE decision = 'blocked'")
        self.assertEqual({row["rule"] for row in blocked}, {"tool-role:plan_propose"})
        self.assertEqual(self.count("approval"), 0)


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class ProposingCode(WithProject):
    def setUp(self):
        super().setUp()
        (self.workspace / "analyses").mkdir(parents=True)
        (self.workspace / "tests").mkdir()
        (self.workspace / "analyses" / "old.py").write_text("x = 1\n", encoding="utf-8")
        (self.workspace / "tests" / "test_old.py").write_text("y = 1\n", encoding="utf-8")
        for words in (["init", "-q"], ["add", "-A"],
                      ["-c", "user.name=tests", "-c", "user.email=tests", "commit", "-q",
                       "-m", "start"]):
            subprocess.run(["git", "-C", str(self.workspace), *words], check=True,
                           capture_output=True)
        plan = self.call("plan_propose", {"spec": spec()}, PLANNER)
        self.plan_id = plan["ids"]["approval"][0]

    def approve_plan(self):
        approvals.decide(self.db, self.plan_id, verdict="approved", prov=HUMAN,
                         review_seconds=30, rationale="ok")

    def write(self, name, text):
        path = self.workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def propose(self, **changes):
        arguments = {"branch": "exp/dlinear", "plan_approval_id": self.plan_id, **changes}
        return self.call("code_propose", arguments, PROGRAMMER, workspace=self.workspace)

    def test_clean_code_for_an_approved_plan_waits_at_gate_two(self):
        self.approve_plan()
        self.write("analyses/experiment.py", GOOD)
        answer = self.propose()
        self.assertEqual(answer["status"], "ok", answer)
        approval = approvals.get(self.db, answer["ids"]["approval"][0])
        self.assertEqual((approval["gate"], approval["state"], approval["requested_by"]),
                         (2, "waiting", PROGRAMMER))
        self.assertEqual((approval["subject_type"], approval["subject_id"]),
                         ("branch", "exp/dlinear"))
        self.assertEqual(approval["bundle"]["code"], answer["data"]["code_sha256"])
        self.assertEqual(approval["source"], f"plan:{self.plan_id}")
        self.assertEqual(answer["data"]["files_checked"], ["analyses/experiment.py"])

    def test_proposing_unchanged_code_again_creates_nothing_and_changed_code_asks_anew(self):
        self.approve_plan()
        self.write("analyses/experiment.py", GOOD)
        first = self.propose()
        again = self.propose()
        self.assertEqual(again["ids"], first["ids"])
        self.assertEqual(self.count("approval"), 2)                 # the plan and the code
        self.write("analyses/experiment.py", GOOD + "\nSEED = 7\n")
        changed = self.propose()
        self.assertNotEqual(changed["ids"], first["ids"])
        self.assertEqual(self.count("approval"), 3)

    def test_code_is_not_proposed_before_the_owner_approved_the_plan(self):
        self.write("analyses/experiment.py", GOOD)
        answer = self.propose()
        self.assertEqual(answer["status"], "refused")
        self.assertFalse(answer["refusal"]["retry"]["possible"])
        approvals.decide(self.db, self.plan_id, verdict="rejected", prov=HUMAN,
                         review_seconds=30, rationale="no")
        self.assertEqual(self.propose()["status"], "refused")
        self.assertEqual(self.propose(plan_approval_id="apr_unknown")["status"], "refused")
        self.assertEqual(self.count("approval"), 1)

    def test_the_approved_outline_of_a_manuscript_is_not_a_plan(self):
        # Gate 1 has two subjects since the manuscript track: the agents' plan and the outline
        # of a manuscript. Code is proposed for a plan only, as the refusal says.
        paper = manuscript.create(self.db, self.alpha, "article", HUMAN)
        outline = manuscript.record_outline(self.db, self.alpha, paper, OUTLINE, HUMAN)["approval"]
        approvals.decide(self.db, outline, verdict="approved", prov=HUMAN, review_seconds=30,
                         rationale="ok")
        row = approvals.get(self.db, outline)
        self.assertEqual((row["gate"], row["state"]), (1, "approved"))
        self.write("analyses/experiment.py", GOOD)
        for plan_approved in (False, True):
            if plan_approved:
                self.approve_plan()
            answer = self.propose(plan_approval_id=outline)
            self.assertEqual(answer["status"], "refused", answer)
            self.assertIn("not a plan approval", answer["summary"])
            self.assertEqual(self.count("approval"), 2)             # the plan and the outline
        self.assertEqual(self.propose()["status"], "ok")            # the plan itself still opens gate 2
        waiting = self.db.query("SELECT source FROM approval WHERE gate = 2")
        self.assertEqual([row["source"] for row in waiting], [f"plan:{self.plan_id}"])

    def test_a_finding_of_the_static_checks_refuses_the_proposal_and_names_the_line(self):
        self.approve_plan()
        self.write("analyses/experiment.py", GOOD)
        self.write("analyses/helper.py", BAD)
        answer = self.propose()
        self.assertEqual(answer["status"], "refused")
        self.assertIn("analyses/helper.py:", answer["refusal"]["cause"])
        self.assertTrue(answer["refusal"]["retry"]["possible"])
        self.assertEqual(self.count("approval"), 1)

    def test_a_changed_file_that_is_not_utf8_is_refused_as_the_agent_s_to_fix(self):
        """Final review R-1038: one Latin-1 byte passed the static checks, then failed as a fault of the tool."""
        self.approve_plan()
        (self.workspace / "analyses" / "experiment.py").write_bytes(b"# caf\xe9\n" + GOOD.encode("utf-8"))
        answer = self.propose()
        self.assertEqual(answer["status"], "refused", answer)
        self.assertIn("analyses/experiment.py: not UTF-8 text", answer["refusal"]["cause"])
        self.assertTrue(answer["refusal"]["retry"]["possible"])
        self.assertEqual(self.count("approval"), 1)

    def test_nothing_written_or_a_file_of_the_project_itself_is_refused(self):
        self.approve_plan()
        self.assertEqual(self.propose()["status"], "refused")       # nothing changed
        self.write("tests/test_old.py", "y = 2\n")
        self.write("analyses/experiment.py", GOOD)
        answer = self.propose()
        self.assertEqual(answer["status"], "refused")
        self.assertIn("tests/test_old.py", answer["refusal"]["cause"])
        self.assertFalse(answer["refusal"]["retry"]["possible"])
        self.assertEqual(self.count("approval"), 1)

    def test_a_changed_file_under_semgrep_is_a_file_of_the_project_itself(self):
        """Final review R-1033: the copy of the policy's read-only areas had left out .semgrep/."""
        self.approve_plan()
        self.write(".semgrep/rules.py", "z = 1\n")
        self.write("analyses/experiment.py", GOOD)
        answer = self.propose()
        self.assertEqual(answer["status"], "refused", answer)
        self.assertEqual(answer["summary"], "Files of the project itself were changed.")
        self.assertIn(".semgrep/rules.py", answer["refusal"]["cause"])
        self.assertEqual(self.count("approval"), 1)

    def test_only_the_programmer_proposes_code_and_only_with_a_working_copy(self):
        self.approve_plan()
        self.write("analyses/experiment.py", GOOD)
        arguments = {"branch": "b", "plan_approval_id": self.plan_id}
        for role in (PLANNER, REVIEWER):
            answer = self.call("code_propose", arguments, role, workspace=self.workspace)
            self.assertEqual(answer["status"], "refused")
        self.assertEqual(self.call("code_propose", arguments, PROGRAMMER)["status"], "refused")
        for branch in ("", "-x", "a b", "a;rm"):
            self.assertEqual(self.propose(branch=branch)["status"], "refused", branch)
        self.assertEqual(self.count("approval"), 1)


class TheChangedFiles(unittest.TestCase):
    def test_a_rename_in_either_column_is_one_path_and_its_old_name_is_not_read_as_an_entry(self):
        """Final review R-1037: a rename in the work-tree column was read as two entries, the old name cut short."""
        said = b" R model/b.py\0model/a.py\0R  model/d.py\0model/c.py\0 M model/e.py\0?? model/f.py\0"
        with mock.patch.object(proposals.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, said, b"")):
            found = proposals._changed_files(Path("copy"))
        self.assertEqual(found, ["model/b.py", "model/d.py", "model/e.py", "model/f.py"])


if __name__ == "__main__":
    unittest.main()
