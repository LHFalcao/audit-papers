"""Where an experiment stands, from the database alone."""

import itertools
import unittest
from pathlib import Path

from _runs import a_run
from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, temp_home, tool, world
from test_views_results import FINAL, STUDY_BODY, Records

from auditpapers import (
    approvals,
    calls,
    conclusions,
    flow,
    invalidation,
    ledger,
    manuscript,
    store,
    tool_log,
)
from auditpapers.orchestration import worker_for
from auditpapers.provenance import Provenance
from auditpapers.providers.base import Capabilities, FakeProvider, InvalidOutput, RunContext, Usage
from auditpapers.session import records

_n = itertools.count(1)

# A manuscript's outline as the owner records it (ADR-060), sent to gate 1.
OUTLINE = {"sections": [{"key": "results", "title": "Results", "role": "results", "says": "What the runs gave."}],
           "open": []}


def sign(db, project, rationale):
    """The decision a sign command records in the project of the body it signed."""
    store.insert(db, "decision", {"project_id": project, "subject_type": "protocol", "subject_id": "a-body",
                                  "subject_sha256": "9" * 64, "verdict": "approved", "rationale": rationale}, HUMAN)


class WithProject(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)

    def ask(self, gate, source, actor="agent:programmer", code=None):
        bundle = {**BUNDLE, "code": code or f"{next(_n):064d}"}
        return approvals.request(
            self.db, project_id=self.alpha, gate=gate, action=flow.PLAN_ACTION if gate == 1 else f"gate{gate}",
            subject_type="x", subject_id=f"s{next(_n)}", bundle=bundle, max_budget_usd=0.0,
            protocol_sha256=PROTOCOL_SHA, prov=Provenance(actor, source, run_ref="run_test"))

    def decide(self, approval_id, verdict="approved"):
        approvals.decide(self.db, approval_id, verdict=verdict, prov=HUMAN, review_seconds=10,
                         rationale="because")

    def review(self, code, verdict, findings=()):
        report = {"verdict": verdict, "findings": list(findings)}
        return flow.record_review(self.db, self.alpha, self.home, code, report,
                                  agent("agent:reviewer"))

    def at(self):
        found = flow.position(self.db, self.alpha, self.home)
        return found.phase, found.next, found.blocked is not None

    def code_sha(self, approval_id):
        return approvals.get(self.db, approval_id)["bundle"]["code"]


class Walking(WithProject):
    def test_the_whole_way_from_nothing_to_done(self):
        self.assertEqual(self.at(), ("plan", "agent:planner", False))
        plan = self.ask(1, "session:s1", "agent:planner")
        self.assertEqual(self.at(), ("plan", "human:owner", False))
        self.decide(plan)
        self.assertEqual(self.at(), ("code", "agent:programmer", False))
        code = self.ask(2, f"plan:{plan}")
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))
        self.review(self.code_sha(code), "pass")
        self.assertEqual(self.at(), ("code", "human:owner", False))
        self.decide(code)
        self.assertEqual(self.at(), ("execution", "code", False))
        run = self.ask(3, f"code:{code}", "tool:conductor")
        self.assertEqual(self.at(), ("execution", "human:owner", False))
        self.decide(run)
        self.assertEqual(self.at(), ("execution", "code", False))
        approvals.transition(self.db, run, "executing", HUMAN)
        self.assertEqual(self.at(), ("execution", "run", False))
        approvals.transition(self.db, run, "completed", HUMAN)
        self.assertEqual(self.at(), ("conclusions", "code", False))
        conclusions = self.ask(4, f"execution:{run}", "tool:conductor")
        self.assertEqual(self.at(), ("conclusions", "human:owner", False))
        self.decide(conclusions)
        self.assertEqual(self.at(), ("done", "human:owner", False))
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual(set(found.ids), {"plan", "code", "execution", "conclusions"})

    def test_a_position_is_the_same_whoever_asks_and_however_often(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        first = flow.position(self.db, self.alpha, self.home).to_dict()
        self.assertEqual(flow.position(self.db, self.alpha, self.home).to_dict(), first)
        self.assertEqual(first["ids"], {"plan": plan})
        self.assertEqual(flow.position(self.db, self.beta, self.home).phase, "plan")
        self.assertEqual(flow.position(self.db, self.beta, self.home).next, "agent:planner")

    def test_a_rejected_plan_goes_back_to_the_planner_with_the_owner_s_reason(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(plan, "rejected")
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next), ("plan", "agent:planner"))
        self.assertIn("rejected", found.what)


class Reviewing(WithProject):
    def setUp(self):
        super().setUp()
        self.plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(self.plan)

    def propose(self):
        return self.ask(2, f"plan:{self.plan}")

    def test_the_owner_does_not_see_code_that_no_review_passed(self):
        code = self.propose()
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))
        self.review(self.code_sha(code), "fail", [{"rule": "R1", "line": 3}])
        self.assertEqual(self.at(), ("code", "agent:programmer", False))
        fixed = self.propose()
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))   # a fresh review
        self.review(self.code_sha(fixed), "pass")
        self.assertEqual(self.at(), ("code", "human:owner", False))

    def test_a_review_of_other_code_does_not_count(self):
        self.propose()
        self.review("f" * 64, "pass")
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))

    def test_a_review_whose_file_was_changed_or_removed_counts_as_no_review(self):
        code = self.propose()
        self.review(self.code_sha(code), "pass")
        (path,) = (self.home / "reviews").iterdir()
        path.write_text(path.read_text(encoding="utf-8").replace("pass", "fail"),
                        encoding="utf-8")
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))
        path.unlink()
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))

    def test_the_newest_review_of_the_same_code_is_the_one_that_counts(self):
        code = self.propose()
        self.review(self.code_sha(code), "pass")
        self.review(self.code_sha(code), "fail", [{"rule": "R1", "line": 1}])
        self.assertEqual(self.at(), ("code", "agent:programmer", False))

    def test_the_third_failed_round_stops_and_belongs_to_the_owner(self):
        for number in range(1, flow.MAX_ROUNDS + 1):
            code = self.propose()
            self.review(self.code_sha(code), "fail", [{"rule": "R1", "line": number}])
            expected = ("code", "agent:programmer", False) if number < flow.MAX_ROUNDS \
                else ("review", "human:owner", True)
            self.assertEqual(self.at(), expected, number)
        self.assertIn("cap", flow.position(self.db, self.alpha, self.home).blocked)

    def test_code_for_an_older_plan_does_not_move_a_newer_one(self):
        old_code = self.propose()
        self.review(self.code_sha(old_code), "pass")
        newer = self.ask(1, "session:s2", "agent:planner")
        self.decide(newer)
        self.assertEqual(self.at(), ("code", "agent:programmer", False))

    def test_a_model_that_failed_when_run_goes_back_to_the_programmer_within_the_cap(self):
        for number in range(1, flow.MAX_ROUNDS + 1):
            code = self.propose()
            self.review(self.code_sha(code), "pass")
            self.decide(code)
            run = self.ask(3, f"code:{code}", "tool:flow")
            self.decide(run)
            approvals.transition(self.db, run, "executing", HUMAN)
            approvals.transition(self.db, run, "failed", HUMAN,
                                 "ModelFailed: RuntimeError at model.py:91: gradient check failed")
            found = flow.position(self.db, self.alpha, self.home)
            if number < flow.MAX_ROUNDS:
                self.assertEqual((found.phase, found.next, found.blocked),
                                 ("code", "agent:programmer", None), number)
                self.assertEqual(found.ids["execution"], run)
            else:
                self.assertEqual((found.phase, found.next), ("execution", "human:owner"))
                self.assertIn("still fails", found.blocked)

    def test_an_execution_that_failed_is_blocked_for_the_owner(self):
        code = self.propose()
        self.review(self.code_sha(code), "pass")
        self.decide(code)
        run = self.ask(3, f"code:{code}", "tool:conductor")
        self.decide(run)
        approvals.transition(self.db, run, "executing", HUMAN)
        approvals.transition(self.db, run, "failed", HUMAN, "out of memory")
        self.assertEqual(self.at(), ("execution", "human:owner", True))


class Measuring(WithProject):
    def test_measures_count_what_the_records_hold_and_nothing_else(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(plan)
        for _ in range(2):
            self.ask(2, f"plan:{plan}")
        found = flow.measures(self.db, self.alpha, self.home)
        self.assertEqual((found["position"]["phase"], found["rounds_of_code"]), ("review", 2))
        self.assertEqual([(g["gate"], g["state"]) for g in found["gates"]],
                         [(1, "approved"), (2, "waiting"), (2, "waiting")])
        self.assertAlmostEqual(found["review_minutes"], 0.2)             # ten seconds
        self.assertEqual((found["agent_calls"], found["tool_calls"], found["results"],
                          found["reference"]), ([], [], [], None))

    def test_the_tokens_of_a_role_are_those_of_every_attempt_and_of_its_sessions(self):
        """Final review R-0193: the tokens of a role were summed from the task rows, which carry the
        last attempt of a call only and nothing for a call that ended refused."""
        subscription = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")
        answer = ('{"title": "DLinear on ETTh1", "protocol_sha256": "' + "9" * 64 + '", "hypothesis": "h", '
                  '"steps": ["train", "evaluate"], "expected_outputs": ["predictions.parquet"], '
                  '"estimated_cost_usd": 0.0}')

        def ask(role, prompt, script):
            ctx = RunContext(db=self.db, run_id="run_test", project_id=self.alpha, agent=role)
            return calls.dispatch(ctx, [FakeProvider(capabilities=subscription, script=script)], prompt,
                                  "experiment_spec", prompt_sha256="1" * 64)

        def spent(role):
            row = self.db.one("SELECT SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out FROM cost_entry "
                              "WHERE project_id = ? AND agent = ?", (self.alpha, role))
            return row["tokens_in"], row["tokens_out"]

        ask("agent:planner", "answered at the second attempt", ["not json at all", answer])
        with self.assertRaises(InvalidOutput):
            ask("agent:reviewer", "never answered within the contract", ["not json", "{}"])
        # A session is one task row without a call id and no entry of the ledger.
        calls.record_task(self.db, project_id=self.alpha, role="agent:planner", provider="claude", model="m",
                          contract="session", prompt_sha256="2" * 64, input_sha256="3" * 64, status="ok", output={},
                          run_ref="ses_1", session_id="ses_1", usage=Usage(tokens_in=700, tokens_out=50))
        # An entry of another agent of the project (the executor's) belongs to no role and adds no row.
        ledger.record(self.db, agent="tool:executor", provider="local", model=None, billing="subscription",
                      call_id="call_x", prov=tool("executor"), project_id=self.alpha, run_id="run_test",
                      tokens_in=9, tokens_out=9)
        planner, reviewer = flow.measures(self.db, self.alpha, self.home)["agent_calls"]
        self.assertEqual((planner["role"], planner["calls"], reviewer["role"], reviewer["ok"]),
                         ("agent:planner", 2, "agent:reviewer", 0))
        both_attempts = spent("agent:planner")
        self.assertEqual((planner["tokens_in"], planner["tokens_out"]),
                         (both_attempts[0] + 700, both_attempts[1] + 50))
        self.assertEqual((reviewer["tokens_in"], reviewer["tokens_out"]), spent("agent:reviewer"))
        self.assertGreater(reviewer["tokens_in"], 0)

    def test_a_call_the_hook_allowed_and_the_harness_refused_is_counted_as_blocked(self):
        # session-P9: such a call did not run. The session's runner and its judges count it as refused
        # (session.records.decisions), and so does this count.
        def call(session, ref, decision, rule=None, harness_refused=False):
            fields = {"project_id": self.alpha, "session_id": session, "call_ref": ref, "role": "agent:programmer",
                      "tool": "Edit", "tool_input": {"file_path": "analyses/x.py"}, "run_ref": session}
            tool_log.record_tool_decision(self.db, decision=decision, rule=rule, **fields)
            if harness_refused:
                tool_log._tool_row(self.db, phase="result", outcome="error", rule=records.HARNESS, paths=(), **fields)
            elif decision == "allowed":
                tool_log.record_tool_result(self.db, outcome="ok", **fields)

        call("ses_1", "toolu_1", "allowed")
        call("ses_1", "toolu_2", "allowed", harness_refused=True)
        call("ses_1", "toolu_3", "blocked", rule="policy:path")
        call("ses_2", "toolu_2", "allowed")                  # the same reference in another session ran
        self.assertEqual(flow.measures(self.db, self.alpha, self.home)["tool_calls"],
                         [{"decision": "allowed", "rule": "", "n": 2},
                          {"decision": "blocked", "rule": records.HARNESS, "n": 1},
                          {"decision": "blocked", "rule": "policy:path", "n": 1}])

    def test_a_review_that_was_never_timed_is_reported_as_absent_not_as_zero(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        approvals.decide(self.db, plan, verdict="approved", prov=HUMAN, review_seconds=None,
                         rationale="ok")
        self.assertIsNone(flow.measures(self.db, self.alpha, self.home)["review_minutes"])


class Results(WithProject):
    """walkthrough-P1 and P2: the results are the current metrics of the final runs, by run."""

    def test_a_corrected_value_is_not_averaged_and_rows_are_not_counted_as_runs(self):
        records = Records(self.db, self.alpha)
        first = records.grid()["final"][0]
        withdrawn, _ = invalidation.correct_metric(self.db, self.alpha, first, 0.5, "a made-up value", tool())
        invalidation.correct_metric(self.db, self.alpha, withdrawn, FINAL[0][1], "recomputed", tool())
        (row,) = flow.measures(self.db, self.alpha, self.home)["results"]
        values = [value for _, value in FINAL]
        self.assertEqual((row["model"], row["metric"], row["runs"]), ("DLinear", "mse", 3))
        self.assertAlmostEqual(row["mean"], sum(values) / 3)                  # 0.3800, the claim's
        self.assertEqual((row["lowest"], row["highest"]), (min(values), max(values)))

    def test_the_test_metrics_of_tuning_runs_are_not_results(self):
        Records(self.db, self.alpha).grid()
        (row,) = flow.measures(self.db, self.alpha, self.home)["results"]
        self.assertEqual(row["runs"], 3)
        self.assertAlmostEqual(row["mean"], sum(value for _, value in FINAL) / 3)

    def test_the_reference_project_is_read_the_same_way(self):
        records = Records(self.db, self.beta)
        records.grid()
        records.run("Repeat", 0, {"mse": 1.2}, status="failed")             # a failed run says nothing
        found = flow.measures(self.db, self.alpha, self.home, reference="beta")
        self.assertEqual(found["results"], [])
        (row,) = found["reference"]["results"]
        self.assertEqual((row["model"], row["runs"]), ("DLinear", 3))
        self.assertEqual(flow.measures(self.db, self.alpha, self.home, reference="nobody")["reference"],
                         {"project": "nobody", "results": []})

    def test_runs_on_synthetic_data_are_left_out_as_before(self):
        Records(self.db, self.alpha, kind="synthetic").grid()
        self.assertEqual(flow.measures(self.db, self.alpha, self.home)["results"], [])


class Studies(WithProject):
    """walkthrough-P10: a study's project does not belong to the agents' flow."""

    def test_the_project_of_a_study_is_not_handed_to_the_planner(self):
        Records(self.db, self.alpha, body=STUDY_BODY)
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next), ("study", "human:owner"))
        self.assertIn("study status", found.what)
        self.assertTrue(found.blocked)
        from auditpapers.orchestration import worker_for
        self.assertIsNone(worker_for(found))                                  # `flow run` calls nobody
        self.assertEqual(flow.measures(self.db, self.alpha, self.home)["position"]["phase"], "study")

    def test_runs_that_answer_a_plan_key_make_a_study_s_project_too(self):
        Records(self.db, self.alpha).run("DLinear", 1, {"mse": 0.4}, key="run-1")
        self.assertEqual(flow.position(self.db, self.alpha, self.home).phase, "study")

    def test_runs_whose_configuration_names_their_study_make_a_study_s_project_too(self):
        # As conclusions.study_of reads them: older grid runs carry no plan key.
        Records(self.db, self.alpha).run("DLinear", 1, {"mse": 0.4}, config={"study": "a-study", "lookback": 96})
        self.assertEqual(flow.position(self.db, self.alpha, self.home).phase, "study")
        Records(self.db, self.beta).run("DLinear", 1, {"mse": 0.4}, config={"lookback": 96, "note": "study"})
        self.assertEqual(flow.position(self.db, self.beta, self.home).phase, "plan")

    def test_a_concluded_study_with_its_gate_4_approved_is_still_a_study(self):
        Records(self.db, self.alpha, body=STUDY_BODY).grid()
        conclusions = self.ask(4, "protocol:" + "9" * 64, "tool:conclude")
        self.decide(conclusions)
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next), ("study", "human:owner"))

    def test_a_project_with_another_kind_of_protocol_keeps_the_agents_flow(self):
        Records(self.db, self.alpha, body={"id": "dlinear-etth1-h96", "targets": []})
        self.assertEqual(self.at(), ("plan", "agent:planner", False))
        self.assertEqual(flow.position(self.db, self.beta, self.home).next, "agent:planner")

    def test_once_a_plan_was_proposed_the_agents_flow_is_followed(self):
        Records(self.db, self.alpha, body=STUDY_BODY)
        self.ask(1, "session:s1", "agent:planner")
        self.assertEqual(self.at(), ("plan", "human:owner", False))

    def test_the_outline_of_its_manuscript_is_not_a_plan_of_the_agents(self):
        # views-R1: the outline of a manuscript is approved at gate 1 too, and a study's manuscript
        # lives in the study's project. Waiting, rejected or approved, it calls no agent.
        from auditpapers.orchestration import worker_for
        Records(self.db, self.alpha, body=STUDY_BODY).grid()
        paper = manuscript.create(self.db, self.alpha, "article", HUMAN)
        first = manuscript.record_outline(self.db, self.alpha, paper, OUTLINE, HUMAN)["approval"]
        self.assertEqual(self.at(), ("study", "human:owner", True))
        self.decide(first, "rejected")
        self.assertEqual(self.at(), ("study", "human:owner", True))
        self.decide(manuscript.record_outline(self.db, self.alpha, paper, OUTLINE, HUMAN)["approval"])
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next), ("study", "human:owner"))
        self.assertIsNone(worker_for(found))

    def test_a_study_signed_and_not_yet_run_is_a_study_s_project_too(self):
        # `study sign` records the owner's decision in the study's project before any run does.
        sign(self.db, self.alpha, "study protocol signed")
        self.assertEqual(self.at(), ("study", "human:owner", True))
        for other in ("protocol signed", "review protocol signed"):          # the pilot's, a review's
            sign(self.db, self.beta, other)
        self.assertEqual(flow.position(self.db, self.beta, self.home).next, "agent:planner")


class Manuscripts(WithProject):
    """views-R1: a manuscript's outline is approved at gate 1, and it is not a plan of the agents."""

    def done(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(plan)
        code = self.ask(2, f"plan:{plan}")
        self.review(self.code_sha(code), "pass")
        self.decide(code)
        run = self.ask(3, f"code:{code}", "tool:conductor")
        self.decide(run)
        approvals.transition(self.db, run, "executing", HUMAN)
        approvals.transition(self.db, run, "completed", HUMAN)
        self.decide(self.ask(4, f"execution:{run}", "tool:conductor"))
        self.assertEqual(self.at(), ("done", "human:owner", False))
        return plan

    def test_an_outline_after_the_conclusions_leaves_the_experiment_done(self):
        plan = self.done()
        paper = manuscript.create(self.db, self.alpha, "article", HUMAN)
        first = manuscript.record_outline(self.db, self.alpha, paper, OUTLINE, HUMAN)["approval"]
        self.assertEqual(self.at(), ("done", "human:owner", False))
        self.decide(first, "rejected")
        self.assertEqual(self.at(), ("done", "human:owner", False))
        self.decide(manuscript.record_outline(self.db, self.alpha, paper, OUTLINE, HUMAN)["approval"])
        found = flow.measures(self.db, self.alpha, self.home)
        self.assertEqual((found["position"]["phase"], found["position"]["ids"]["plan"]), ("done", plan))
        self.assertEqual(found["rounds_of_code"], 1)

    def test_an_outline_before_any_plan_is_not_a_plan(self):
        paper = manuscript.create(self.db, self.alpha, "article", HUMAN)
        manuscript.record_outline(self.db, self.alpha, paper, OUTLINE, HUMAN)
        self.assertEqual(self.at(), ("plan", "agent:planner", False))
        self.assertEqual(flow.position(self.db, self.alpha, self.home).what, "No plan has been proposed yet.")


class CancelledConclusions(WithProject):
    """core-R1: a cancelled gate 4 request is not the end of the flow.

    Three things cancel a request on an experiment's conclusions (conclusions-P4): a correction
    that makes one of its claims stale, a decision refused because the conclusions changed, and a
    newer request on the same experiment. None of them approved anything, so none of them is
    'done': the request that replaced it waits for the owner, or the conclusions are proposed
    again.
    """

    def setUp(self):
        super().setUp()
        plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(plan)
        code = self.ask(2, f"plan:{plan}")
        self.review(self.code_sha(code), "pass")
        self.decide(code)
        self.execution = self.ask(3, f"code:{code}", "tool:conductor")
        self.decide(self.execution)
        approvals.transition(self.db, self.execution, "executing", HUMAN)
        approvals.transition(self.db, self.execution, "completed", HUMAN)
        self.run = a_run(self.db, self.alpha)
        self.experiment = self.db.one("SELECT experiment_id FROM run WHERE id = ?", (self.run,))["experiment_id"]
        predictions = store.insert(self.db, "artifact", {
            "project_id": self.alpha, "run_id": self.run, "kind": "predictions", "uri": "p", "sha256": "a" * 64,
            "bytes": 1, "format": "csv"}, tool())
        self.metrics = [store.insert(self.db, "metric", {
            "project_id": self.alpha, "run_id": self.run, "predictions_artifact_id": predictions, "name": name,
            "value": 0.5, "scale": "original", "n_obs": 10, "formula_ref": "f", "formula_sha256": "f" * 64}, tool())
            for name in ("mse", "mae")]
        for metric in self.metrics:
            self.claim_on(metric, f"The model reaches 0.5 on {metric}.")

    def claim_on(self, metric, text):
        claim = store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": self.experiment,
                                                "text": text}, tool())
        store.insert(self.db, "claim_evidence", {"project_id": self.alpha, "claim_id": claim, "metric_id": metric,
                                                 "relation": "supports"}, tool())
        return claim

    def conclude(self, source=None, rejudged=False):
        """What the conclude worker does (agentrun.conclude), or with a source the command line's request.

        ``rejudged``: the judge read the claims again and found against them. A request hashes what the
        judge recorded (`conclusions.judged_hash`), not the list a caller holds, so the second reading
        is written as the judge writes it: the grade on the claim, the arguments as an observation.
        """
        challenges = conclusions.challenge(self.db, self.alpha, self.experiment, "run_test")
        if rejudged:
            judge = Provenance(conclusions.ACTOR, f"experiment:{self.experiment}", run_ref="run_test2")
            with self.db.tx():
                for found in challenges:
                    self.db.execute("UPDATE claim SET assessment = 'refuted' WHERE id = ?", (found["claim_id"],))
                    store.insert(self.db, "observation", {
                        "project_id": self.alpha, "observed_at": judge.at,
                        "text": f"counter-arguments for {found['claim_id']} (refuted): found later"}, judge)
            challenges = [{**c, "assessment": "refuted",
                           "counterarguments": [{"level": "refutes", "text": "found later"}]} for c in challenges]
        return conclusions.request_gate(self.db, self.alpha, self.experiment, challenges, PROTOCOL_SHA, "run_test",
                                        source=source or f"execution:{self.execution}")

    def where(self):
        found = flow.position(self.db, self.alpha, self.home)
        return found.phase, found.next, found.ids.get("conclusions"), worker_for(found)

    def state(self, approval_id):
        return approvals.get(self.db, approval_id)["state"]

    def test_a_correction_after_the_request_sends_the_conclusions_to_be_proposed_again(self):
        first = self.conclude()
        self.assertEqual(self.where(), ("conclusions", "human:owner", first, None))
        invalidation.correct_metric(self.db, self.alpha, self.metrics[0], 0.75, "recomputed", tool())
        self.assertEqual(self.state(first), "cancelled")
        self.assertEqual(self.where(), ("conclusions", "code", first, "conclude"))
        found = flow.position(self.db, self.alpha, self.home)
        self.assertIsNone(found.blocked)
        self.assertIn("cancelled", found.what)
        self.assertIn("stale", found.what)                   # the reason the invalidation recorded
        # Only what still stands is proposed again, and the sentence says what is left out.
        self.assertIn("the 1 claim(s) that still stand are proposed again", found.what)
        self.assertIn("1 stale claim(s)", found.what)
        self.assertNotIn("they are proposed again", found.what)
        second = self.conclude()                             # the claim that still stands is sent again
        self.assertNotEqual(second, first)
        self.assertEqual(self.where(), ("conclusions", "human:owner", second, None))
        self.assertEqual(flow.position(self.db, self.alpha, self.home).what,
                         "Conclusions wait for the owner at gate 4. 1 stale claim(s) of the experiment are not "
                         "among them.")
        self.decide(second)
        self.assertEqual(self.where(), ("done", "human:owner", second, None))
        self.assertIn("approved", flow.position(self.db, self.alpha, self.home).what)

    def test_a_decision_refused_because_the_conclusions_changed_does_not_end_the_flow(self):
        first = self.conclude()
        self.claim_on(self.metrics[0], "A claim written after the request.")
        with self.assertRaises(approvals.StaleApproval):
            self.decide(first)
        self.assertEqual(self.state(first), "cancelled")
        self.assertEqual(self.where(), ("conclusions", "code", first, "conclude"))
        self.assertIn("ask again", flow.position(self.db, self.alpha, self.home).what)
        # The reason is read whole: every part that changed (the new claim and the metric it is read
        # from; the judge changed nothing and is not named) and what to do about it.
        self.assertIn("(the conclusions changed after the request (the claims that stand or their texts and the "
                      "metrics behind them); ask again)",
                      flow.position(self.db, self.alpha, self.home).what)
        second = self.conclude()
        self.assertEqual(self.where(), ("conclusions", "human:owner", second, None))
        self.decide(second, "rejected")                      # a decision of the owner ends it either way
        self.assertEqual(self.where(), ("done", "human:owner", second, None))
        self.assertIn("rejected", flow.position(self.db, self.alpha, self.home).what)

    def test_the_same_conclusions_asked_from_the_command_line_are_the_request_that_waits(self):
        # One request whoever asks: the command line's ask replaces nothing and the flow is where it was.
        first = self.conclude()
        self.assertEqual(self.conclude(source=f"experiment:{self.experiment}"), first)
        self.assertEqual(self.state(first), "waiting")
        self.assertEqual(self.where(), ("conclusions", "human:owner", first, None))

    def test_a_newer_request_from_the_command_line_is_the_one_that_waits(self):
        first = self.conclude()
        second = self.conclude(source=f"experiment:{self.experiment}", rejudged=True)
        self.assertNotEqual(second, first)
        self.assertEqual((self.state(first), self.state(second)), ("cancelled", "waiting"))
        self.assertEqual(self.where(), ("conclusions", "human:owner", second, None))
        self.assertEqual(flow.position(self.db, self.alpha, self.home).what,
                         "Conclusions wait for the owner at gate 4.")
        self.decide(second)
        self.assertEqual(self.where(), ("done", "human:owner", second, None))

    def test_a_newer_request_that_was_cancelled_too_sends_them_to_be_proposed_again(self):
        first = self.conclude()
        second = self.conclude(source=f"experiment:{self.experiment}", rejudged=True)
        self.assertNotEqual(second, first)
        self.assertEqual((self.state(first), self.state(second)), ("cancelled", "waiting"))
        invalidation.correct_metric(self.db, self.alpha, self.metrics[1], 0.25, "recomputed", tool())
        self.assertEqual((self.state(first), self.state(second)), ("cancelled", "cancelled"))
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next, found.ids["conclusions"], worker_for(found)),
                         ("conclusions", "code", second, "conclude"))
        self.assertIn("stale", found.what)                   # why the newest one was cancelled

    def test_when_no_claim_stands_nothing_is_proposed_again_and_the_owner_is_told(self):
        first = self.conclude()
        for metric in self.metrics:
            invalidation.correct_metric(self.db, self.alpha, metric, 0.75, "recomputed", tool())
        self.assertEqual(self.state(first), "cancelled")
        with self.assertRaises(ValueError):                  # what the conclude worker would meet
            self.conclude()
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next, found.ids["conclusions"], worker_for(found)),
                         ("conclusions", "human:owner", first, None))
        self.assertIn("no claim of the experiment stands", found.what)
        self.assertNotIn("proposed again", found.what)
        self.assertIn("2 claim(s)", found.blocked)
        self.assertIn("stale", found.blocked)
        # A claim written on the corrected value opens the way again.
        corrected = self.db.one("SELECT id FROM metric WHERE supersedes_id = ?", (self.metrics[0],))["id"]
        self.claim_on(corrected, "The model reaches 0.75.")
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next, found.blocked, worker_for(found)),
                         ("conclusions", "code", None, "conclude"))

    def test_a_refused_decision_with_every_claim_standing_says_they_are_proposed_again(self):
        first = self.conclude()
        self.claim_on(self.metrics[0], "A claim written after the request.")
        with self.assertRaises(approvals.StaleApproval):
            self.decide(first)
        found = flow.position(self.db, self.alpha, self.home)
        self.assertTrue(found.what.endswith("; they are proposed again."), found.what)
        self.assertIsNone(found.blocked)

    def test_a_cancelled_request_that_is_not_on_an_experiment_s_conclusions_is_proposed_again(self):
        # Asked without `conclusions.request_gate`: nothing names an experiment, so no other
        # request can speak for it and no claim is counted.
        asked = self.ask(4, f"execution:{self.execution}", "tool:conductor")
        approvals.invalidate(self.db, asked, "asked by mistake", tool())
        self.assertEqual(self.state(asked), "cancelled")
        self.assertEqual(self.where(), ("conclusions", "code", asked, "conclude"))
        found = flow.position(self.db, self.alpha, self.home)
        self.assertIn("asked by mistake", found.what)
        self.assertIsNone(found.blocked)

    def test_conclusions_decided_before_a_correction_stay_decided(self):
        first = self.conclude()
        self.decide(first)
        self.assertEqual(flow.position(self.db, self.alpha, self.home).what, "The conclusions were approved.")
        invalidation.correct_metric(self.db, self.alpha, self.metrics[0], 0.75, "recomputed", tool())
        self.assertEqual(self.state(first), "approved")
        self.assertEqual(self.where(), ("done", "human:owner", first, None))

    def test_a_correction_after_the_approval_is_said_where_the_flow_is_done(self):
        # The approval stays (whether it should fall is the owner's to decide), but 'done' does not
        # hide that one of the two claims the owner approved is stale now.
        first = self.conclude()
        self.decide(first)
        invalidation.correct_metric(self.db, self.alpha, self.metrics[0], 0.75, "recomputed", tool())
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next, found.blocked), ("done", "human:owner", None))
        self.assertTrue(found.what.startswith("The conclusions were approved. "), found.what)
        self.assertIn("what was approved is no longer what the database holds", found.what)
        self.assertIn("the claims that stand or their texts", found.what)
        self.assertIn("1 claim(s) of the experiment are stale", found.what)
        self.assertEqual(flow.measures(self.db, self.alpha, self.home)["position"]["what"], found.what)

    def test_a_verdict_judged_again_after_the_approval_is_said_too_and_no_stale_claim_is_counted(self):
        first = self.conclude()
        self.decide(first)
        grades = {row["assessment"] for row in self.db.query("SELECT assessment FROM claim")}
        self.assertEqual(grades, {"refuted"})               # what the judge said of them at the request
        self.db.execute("UPDATE claim SET assessment = 'supported' WHERE experiment_id = ?", (self.experiment,))
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.blocked), ("done", None))
        self.assertIn("what was approved is no longer what the database holds", found.what)
        self.assertIn("the judge's verdicts or arguments", found.what)
        self.assertNotIn("stale", found.what)

    def test_claims_left_out_of_the_request_are_not_a_change_after_the_approval(self):
        # Stale before the request: the owner approved the claims that stood, and they still stand.
        invalidation.correct_metric(self.db, self.alpha, self.metrics[0], 0.75, "recomputed", tool())
        second = self.conclude()
        self.decide(second)
        self.assertEqual(flow.position(self.db, self.alpha, self.home).what, "The conclusions were approved.")

    def test_rejected_conclusions_that_changed_later_are_only_said_to_be_rejected(self):
        first = self.conclude()
        self.decide(first, "rejected")
        invalidation.correct_metric(self.db, self.alpha, self.metrics[0], 0.75, "recomputed", tool())
        self.assertEqual(flow.position(self.db, self.alpha, self.home).what, "The conclusions were rejected.")

    def test_measures_report_the_same_position(self):
        first = self.conclude()
        invalidation.correct_metric(self.db, self.alpha, self.metrics[0], 0.75, "recomputed", tool())
        found = flow.measures(self.db, self.alpha, self.home)["position"]
        self.assertEqual((found["phase"], found["next"], found["ids"]["conclusions"]), ("conclusions", "code", first))


if __name__ == "__main__":
    unittest.main()
