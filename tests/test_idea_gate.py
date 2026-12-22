"""A request on an idea sits at gate 1 beside the agents' plan and is none of their business.

The plan of the agents is the request whose action is ``approve_plan`` and nothing else, so a
request on an idea moves no flow, is no plan code can be proposed for, and reaches no prompt: a
session is told neither that it exists nor the reason the owner gave when he rejected it. A
release leaves the owner's decisions on ideas out.
"""
import itertools
import json

from _ideation import OWNER, Ideation
from _util import BUNDLE

from auditpapers import answers, approvals, flow, ideas, release
from auditpapers.provenance import Provenance
from auditpapers.tools import Session
from auditpapers.tools import experiment as experiment_tools

REASON = "the wavelet stem was tried by the group next door"
ROLES = ("agent:planner", "agent:programmer", "agent:reviewer")
_refs = itertools.count(1)


class AtGateOne(Ideation):
    def setUp(self):
        super().setUp()
        self.new_method()
        self.registry = experiment_tools.register()
        self.home.mkdir(parents=True, exist_ok=True)

    def asked(self, words, verdict=None):
        idea = self.idea(contribution=words)
        approval = ideas.select(self.db, idea, OWNER)
        if verdict:
            self.decide(approval, verdict, REASON if verdict == "rejected" else None)
        return idea, approval

    def every_kind(self):
        """One idea waiting, one approved, one rejected at the gate and one rejected with no request."""
        made = [self.asked("An idea about wavelet stems that waits"),
                self.asked("An idea about wavelet stems that was approved", "approved"),
                self.asked("An idea about wavelet stems that was rejected", "rejected")]
        plain = self.idea(contribution="An idea about wavelet stems rejected with no request")
        ideas.reject(self.db, plain, OWNER, reason=REASON)
        return [word for pair in made for word in pair] + [plain]

    def call(self, name, arguments=None, role="agent:planner"):
        session = Session(db=self.db, home=self.home, project_id=self.project_id, role=role, session_id="ses_idea",
                          run_ref="run_test", workspace=self.root)
        answer = self.registry.call(session, name, arguments or {}, f"call_{next(_refs)}")
        self.assertTrue(answers.is_answer(answer), answer)
        return answer

    def position(self):
        return flow.position(self.db, self.project_id, self.home).to_dict()


class TheAgentsFlow(AtGateOne):
    def test_a_request_on_an_idea_is_not_the_plan_whatever_became_of_it(self):
        before = self.position()
        for verdict in (None, "approved", "rejected"):
            self.asked(f"An idea about wavelet stems, {verdict}", verdict)
            with self.subTest(verdict=verdict):
                self.assertEqual(self.position(), before)
        self.assertEqual(flow.measures(self.db, self.project_id, self.home)["rounds_of_code"], 0)

    def test_the_plan_is_the_request_whose_action_is_approve_plan(self):
        before = self.position()

        def ask(action, subject):
            return approvals.request(self.db, project_id=self.project_id, gate=1, action=action, subject_type=subject,
                                     subject_id="s1", bundle=BUNDLE, max_budget_usd=0.0, protocol_sha256="9" * 64,
                                     prov=Provenance("agent:planner", "session:s1", run_ref="run_test"))

        ask("approve_something_new", "something_new")
        self.assertEqual(self.position(), before)
        plan = ask("approve_plan", "experiment")
        found = self.position()
        self.assertEqual((found["phase"], found["next"], found["ids"].get("plan")), ("plan", "human:owner", plan))
        self.asked("An idea about wavelet stems asked after the plan", "rejected")
        self.assertEqual(self.position(), found)                   # the newest request of the gate is not the plan

    def test_code_is_not_proposed_for_the_approval_of_an_idea(self):
        _, approval = self.asked("An idea about wavelet stems that was approved", "approved")
        answer = self.call("code_propose", {"branch": "exp/idea", "plan_approval_id": approval}, role="agent:programmer")
        self.assertEqual(answer["status"], "refused")
        self.assertIn("That is not a plan approval of this project", answer["summary"])
        self.assertEqual(self.count("approval", "gate = 2"), 0)


class WhatASessionIsTold(AtGateOne):
    def test_no_tool_says_that_a_request_on_an_idea_exists_nor_why_it_was_rejected(self):
        hidden = [*self.every_kind(), REASON, "wavelet"]
        for role in ROLES:
            for tool_name in ("approval_status", "project_status", "flow_status"):
                said = json.dumps(self.call(tool_name, role=role))
                for word in hidden:
                    with self.subTest(role=role, tool=tool_name, word=word):
                        self.assertNotIn(word, said)

    def test_the_counts_of_a_session_leave_the_requests_on_ideas_out(self):
        self.every_kind()
        status = self.call("project_status")
        self.assertIn("0 approval(s) waiting for the owner", status["summary"])
        self.assertEqual((status["data"]["approvals"], status["data"]["waiting"]), ({}, []))
        self.assertEqual(self.call("approval_status")["data"]["approvals"], [])
        self.assertEqual(self.call("approval_status", {"state": "rejected"})["data"]["approvals"], [])

    def test_the_other_requests_of_the_project_are_still_told(self):
        self.every_kind()
        plan = approvals.request(self.db, project_id=self.project_id, gate=1, action="approve_plan",
                                 subject_type="experiment", subject_id="s1", bundle=BUNDLE, max_budget_usd=0.0,
                                 protocol_sha256="9" * 64, prov=Provenance("agent:planner", "session:s1", run_ref="r"))
        self.assertEqual([row["id"] for row in self.call("approval_status")["data"]["approvals"]], [plan])
        self.assertEqual(self.call("project_status")["data"]["waiting"],
                         [{"id": plan, "gate": 1, "action": "approve_plan"}])


class WhatAReleaseCarries(AtGateOne):
    def test_the_decisions_and_the_requests_on_ideas_are_left_out_and_the_list_says_so(self):
        hidden = self.every_kind()
        kept = self.db.query("SELECT id FROM decision WHERE project_id = ? AND subject_type <> 'idea'", (self.project_id,))
        files, _ = release._collect(self.db, self.project_id, self.home)
        decisions = json.loads(files["decisions.json"])
        self.assertEqual(sorted(row["id"] for row in decisions["decisions"]), sorted(row["id"] for row in kept))
        self.assertTrue(kept)                                      # the charter's signature is still there
        self.assertEqual(decisions["approvals"], [])
        everything = b"".join(files.values()).decode("utf-8", "replace")
        for word in (*hidden, REASON, "wavelet"):
            self.assertNotIn(word, everything)
        self.assertIn("the ideas of the article, the requests of gate 1 on them and the owner's decisions and reasons "
                      "on them: a signed study names by its id the idea it tests", release.NOT_IN_IT)
