"""A project and scripted workers for the flow tests: each worker writes what a real one would."""

import itertools
from pathlib import Path

from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, temp_home, world

from auditpapers import approvals, flow
from auditpapers.orchestration import WorkerFailed, Workers
from auditpapers.provenance import Provenance

_n = itertools.count(1)


class FlowWorld:
    def __init__(self, db=None, project=None, home=None):
        self._tmp = temp_home()
        if db is None:
            self.db, self.project, self.other = world()
        else:
            self.db, self.project, self.other = db, project, None
        self.home = Path(home or self._tmp.name)
        self.calls = []                       # names of the workers called, in order
        self.verdicts = []                    # scripted review verdicts; default "pass"
        self.idle = set()                     # workers that return without doing anything
        self.failing = set()                  # workers that fail

    def close(self):
        self._tmp.cleanup()

    def ask(self, gate, source, actor):
        bundle = {**BUNDLE, "code": f"{next(_n):064d}"}
        return approvals.request(
            self.db, project_id=self.project, gate=gate, action=flow.PLAN_ACTION if gate == 1 else f"gate{gate}",
            subject_type="x", subject_id=f"s{next(_n)}", bundle=bundle, max_budget_usd=0.0,
            protocol_sha256=PROTOCOL_SHA, prov=Provenance(actor, source, run_ref="run_test"))

    def decide(self, approval_id, verdict="approved"):
        approvals.decide(self.db, approval_id, verdict=verdict, prov=HUMAN, review_seconds=5,
                         rationale="because")

    def owner_approves(self):
        """Decide whatever waits for the owner. Returns the approval id."""
        found = flow.position(self.db, self.project, self.home)
        waiting = self.db.one("SELECT id FROM approval WHERE project_id = ? AND state = "
                              "'waiting' ORDER BY created_at DESC, id DESC LIMIT 1",
                              (self.project,))
        assert found.next == flow.OWNER and waiting, found
        self.decide(waiting["id"])
        return waiting["id"]

    def _worker(self, name, act):
        def worker(position):
            self.calls.append(name)
            if name in self.failing:
                raise WorkerFailed("the model did not answer")
            if name not in self.idle:
                act(position)
        return worker

    def _review(self, position):
        code = approvals.get(self.db, position.ids["code"])["bundle"]["code"]
        verdict = self.verdicts.pop(0) if self.verdicts else "pass"
        findings = [] if verdict == "pass" else [{"rule": "R1", "line": 1}]
        flow.record_review(self.db, self.project, self.home, code,
                           {"verdict": verdict, "findings": findings}, agent("agent:reviewer"))

    def _execute(self, position):
        approvals.transition(self.db, position.ids["execution"], "executing", HUMAN)
        approvals.transition(self.db, position.ids["execution"], "completed", HUMAN)

    def workers(self):
        return Workers(
            plan=self._worker("plan", lambda p: self.ask(1, "session:s", "agent:planner")),
            program=self._worker("program", lambda p: self.ask(
                2, f"plan:{p.ids['plan']}", "agent:programmer")),
            review=self._worker("review", self._review),
            request_execution=self._worker("request_execution", lambda p: self.ask(
                3, f"code:{p.ids['code']}", "tool:flow")),
            execute=self._worker("execute", self._execute),
            conclude=self._worker("conclude", lambda p: self.ask(
                4, f"execution:{p.ids['execution']}", "tool:flow")))
