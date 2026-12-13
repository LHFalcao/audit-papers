"""Records of agent calls and tool calls, the call cache and the tools' answer contract.

No real model is called: providers are scripted. What is tested is that every call
leaves one row whatever its outcome, that the cache only reuses what it may, that a
session's tool calls are recorded without their content, and that the database itself
refuses what the code should never write.
"""

import json
import sqlite3
import unittest

from _util import HUMAN, world

from auditpapers import answers, audit, calls, contracts, ledger, store
from auditpapers.hashing import sha256_json, sha256_text_normalized
from auditpapers.provenance import PermissionDenied, Provenance
from auditpapers.providers.base import (
    Capabilities,
    FakeProvider,
    InvalidOutput,
    PolicyViolation,
    ProviderError,
    ProviderTimeout,
    QuotaExceeded,
    RunContext,
)

SUBSCRIPTION = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")
API = Capabilities(billing="api", family="openai", auth_context="api-key")
PROMPT_V1 = "1" * 64
PROMPT_V2 = "2" * 64
SPEC = {"title": "DLinear on ETTh1", "protocol_sha256": "9" * 64, "hypothesis": "h",
        "steps": ["train", "evaluate"], "expected_outputs": ["predictions.parquet"],
        "estimated_cost_usd": 0.0}


def spec(**changes):
    return json.dumps({**SPEC, **changes})


def context(db, project, role="agent:planner", **kwargs):
    return RunContext(db=db, run_id="run_test", project_id=project, agent=role, **kwargs)


def tasks(db):
    return db.query("SELECT * FROM task ORDER BY id")


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()

    def call(self, provider, prompt="plan the experiment", project=None, **kwargs):
        kwargs.setdefault("prompt_sha256", PROMPT_V1)
        ctx = kwargs.pop("ctx", None) or context(self.db, project or self.alpha)
        return calls.dispatch(ctx, [provider], prompt, "experiment_spec", **kwargs)

    def test_a_call_leaves_one_row_with_what_was_asked_and_what_came_back(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[spec()])
        out = self.call(provider, cycle="fix-1", attempt_no=2, session_id="ses_1")
        (row,) = tasks(self.db)
        self.assertEqual((row["role"], row["provider"], row["model"], row["contract"]),
                         ("agent:planner", "fake", "fake-1", "experiment_spec"))
        self.assertEqual((row["mode"], row["status"], row["attempts"]), ("fresh", "ok", 1))
        self.assertEqual((row["cycle"], row["attempt_no"], row["session_id"]),
                         ("fix-1", 2, "ses_1"))
        self.assertEqual(row["prompt_sha256"], PROMPT_V1)
        self.assertEqual(row["input_sha256"], sha256_text_normalized("plan the experiment"))
        self.assertEqual(json.loads(row["output_json"]), out.data)
        self.assertEqual(row["output_sha256"], sha256_json(out.data))
        self.assertEqual((row["actor"], row["run_ref"], row["call_id"]),
                         ("tool:runner", "run_test", out.call_id))
        self.assertGreater(row["tokens_in"], 0)

    def test_the_same_call_again_is_answered_from_the_stored_row(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[spec()])
        first = self.call(provider)
        second = self.call(provider)                 # the script is empty: a real call would fail
        self.assertEqual(second.data, first.data)
        self.assertEqual((second.attempts, second.usage.tokens_in), (0, 0))
        self.assertEqual(len(provider.calls), 1)
        fresh, reused = tasks(self.db)
        self.assertEqual((reused["mode"], reused["cached_from"], reused["status"]),
                         ("cached", fresh["id"], "ok"))
        self.assertEqual((reused["tokens_in"], reused["usd"]), (0, 0.0))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM cost_entry")["n"], 1)

    def test_a_fresh_call_is_made_when_asked_for_even_with_an_answer_stored(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION,
                                script=[spec(), spec(hypothesis="second look")])
        self.call(provider)
        again = self.call(provider, fresh=True)
        self.assertEqual(again.data["hypothesis"], "second look")
        self.assertEqual([row["mode"] for row in tasks(self.db)], ["fresh", "fresh"])

    def test_anything_that_changes_the_key_is_a_new_call(self):
        answers_left = [spec(hypothesis=str(n)) for n in range(6)]
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=list(answers_left))
        self.call(provider)
        self.call(provider, prompt="plan another experiment")           # input
        self.call(provider, prompt_sha256=PROMPT_V2)                     # prompt version
        self.call(provider, ctx=context(self.db, self.alpha, role="agent:programmer"))  # role
        self.call(provider, project=self.beta)                           # project
        other = FakeProvider(name="other", capabilities=SUBSCRIPTION, script=[spec()])
        self.call(other)                                                 # provider
        self.assertEqual([row["mode"] for row in tasks(self.db)], ["fresh"] * 6)
        self.assertEqual(len(provider.calls), 5)

    def test_a_stored_answer_that_no_longer_satisfies_the_contract_is_not_reused(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[spec()])
        self.call(provider)
        key = {"project_id": self.alpha, "role": "agent:planner", "provider": "fake",
               "model": "fake-1", "prompt_sha256": PROMPT_V1,
               "input_sha256": sha256_text_normalized("plan the experiment")}
        self.assertIsNotNone(calls.cached(self.db, contract="experiment_spec", **key))
        # The same stored answer, read against a contract it does not satisfy.
        real = contracts.validate

        def stricter(name, payload):
            if name == "experiment_spec":
                raise contracts.ContractError(name, ["the contract changed"])
            return real(name, payload)

        contracts.validate = stricter
        try:
            self.assertIsNone(calls.cached(self.db, contract="experiment_spec", **key))
        finally:
            contracts.validate = real

    def test_every_way_of_failing_leaves_a_row_and_raises_the_same_error(self):
        cases = [
            (["not json", "{}"], InvalidOutput, "invalid", 2),
            ([QuotaExceeded("usage limit")], QuotaExceeded, "quota", 1),
            ([ProviderTimeout("no answer")], ProviderTimeout, "timeout", 1),
            ([ProviderError("exited with 1")], ProviderError, "error", 1),
        ]
        for script, raised, status, attempts in cases:
            with self.subTest(status=status):
                provider = FakeProvider(capabilities=SUBSCRIPTION, script=list(script))
                with self.assertRaises(raised):
                    self.call(provider, prompt=f"prompt for {status}")
                row = tasks(self.db)[-1]
                self.assertEqual((row["status"], row["attempts"], row["mode"]),
                                 (status, attempts, "fresh"))
                self.assertIsNone(row["output_json"])
                self.assertIn(raised.__name__, row["error"])

    def test_a_call_stopped_by_policy_or_budget_is_recorded_as_blocked(self):
        private = context(self.db, self.alpha, data_classification="private")
        with self.assertRaises(PolicyViolation):
            self.call(FakeProvider(capabilities=SUBSCRIPTION, script=[spec()]), ctx=private)
        ledger.set_budget(self.db, scope="global", billing="api", limit_usd=1.0, prov=HUMAN)
        costly = context(self.db, self.alpha, estimated_usd=5.0)
        with self.assertRaises(ledger.BudgetExceeded):
            self.call(FakeProvider(capabilities=API, script=[spec()]), ctx=costly)
        self.assertEqual([(row["status"], row["attempts"]) for row in tasks(self.db)],
                         [("blocked", 0), ("blocked", 0)])

    def test_a_failed_call_is_never_served_from_the_cache(self):
        failing = FakeProvider(capabilities=SUBSCRIPTION, script=[ProviderError("boom")])
        with self.assertRaises(ProviderError):
            self.call(failing)
        working = FakeProvider(capabilities=SUBSCRIPTION, script=[spec()])
        self.assertEqual(self.call(working).attempts, 1)
        self.assertEqual([row["status"] for row in tasks(self.db)], ["error", "ok"])

    def test_an_error_text_is_stored_short_and_without_secrets(self):
        leak = "token=" + "sk-" + "a" * 40 + " " + "x" * 2000
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[ProviderError(leak)])
        with self.assertRaises(ProviderError):
            self.call(provider)
        error = tasks(self.db)[-1]["error"]
        self.assertLessEqual(len(error), 500)
        self.assertNotIn("a" * 40, error)

    def test_api_spend_is_recorded_and_subscription_spend_is_zero(self):
        ledger.set_budget(self.db, scope="global", billing="api", limit_usd=10.0, prov=HUMAN)
        ledger.set_budget(self.db, scope="project", billing="api", limit_usd=10.0, prov=HUMAN,
                          project_id=self.alpha)
        self.call(FakeProvider(capabilities=API, script=[spec()]), prompt="paid",
                  ctx=context(self.db, self.alpha, estimated_usd=0.05))
        self.call(FakeProvider(capabilities=SUBSCRIPTION, script=[spec()]), prompt="included")
        paid, included = tasks(self.db)
        self.assertGreater(paid["usd"], 0)
        self.assertEqual(included["usd"], 0.0)

    def test_the_attempts_of_a_cycle_can_be_counted(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION,
                                script=["not json", "{}", spec(), spec()])
        with self.assertRaises(InvalidOutput):
            self.call(provider, prompt="try 1", cycle="fix-7", attempt_no=1)
        self.call(provider, prompt="try 2", cycle="fix-7", attempt_no=2)
        self.call(provider, prompt="try 2", cycle="fix-7", attempt_no=3)     # cached
        self.call(provider, prompt="elsewhere", cycle="fix-8")
        self.assertEqual(calls.attempts_in_cycle(self.db, self.alpha, "fix-7"), 2)
        self.assertEqual(calls.attempts_in_cycle(self.db, self.beta, "fix-7"), 0)


class TaskGuards(unittest.TestCase):
    """What the database refuses even if the code asks for it."""

    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.key = {"role": "agent:planner", "provider": "fake", "model": "fake-1",
                    "contract": "experiment_spec", "prompt_sha256": PROMPT_V1,
                    "input_sha256": "3" * 64, "run_ref": "run_test"}
        self.origin = calls.record_task(self.db, project_id=self.alpha, status="ok",
                                        output=SPEC, **self.key)

    def test_a_row_cannot_be_changed_or_removed(self):
        for sql in ("UPDATE task SET status = 'error'", "DELETE FROM task"):
            with self.assertRaises(sqlite3.DatabaseError):
                self.db.execute(sql)
        self.assertEqual(len(tasks(self.db)), 1)

    def test_an_agent_cannot_write_its_own_call_record(self):
        agent = Provenance("agent:planner", "self-report", run_ref="run_test")
        row = {"project_id": self.alpha, "mode": "fresh", "status": "ok", "output_json": "{}",
               "output_sha256": "4" * 64,
               **{k: v for k, v in self.key.items() if k != "run_ref"}}
        with self.assertRaises(PermissionDenied):
            store.insert(self.db, "task", row, agent)
        with self.assertRaises(sqlite3.IntegrityError):         # and the database agrees
            self.db.execute(
                "INSERT INTO task (id, project_id, role, provider, model, contract, "
                "prompt_sha256, input_sha256, mode, status, output_json, output_sha256, actor, "
                "source, created_at) VALUES ('tsk_x', ?, 'agent:planner', 'fake', 'fake-1', "
                "'experiment_spec', ?, ?, 'fresh', 'ok', '{}', ?, 'agent:planner', 'x', 'now')",
                (self.alpha, PROMPT_V1, "3" * 64, "4" * 64))

    def test_status_and_output_must_agree(self):
        with self.assertRaises(sqlite3.IntegrityError):         # ok without an answer
            calls.record_task(self.db, project_id=self.alpha, status="ok", **self.key)
        with self.assertRaises(sqlite3.IntegrityError):         # a failure with an answer
            calls.record_task(self.db, project_id=self.alpha, status="error", error="x",
                              output=SPEC, **self.key)
        with self.assertRaises(sqlite3.IntegrityError):         # a failure that does not say why
            calls.record_task(self.db, project_id=self.alpha, status="error", **self.key)
        with self.assertRaises(sqlite3.IntegrityError):         # a status that does not exist
            calls.record_task(self.db, project_id=self.alpha, status="fine", output=SPEC,
                              **self.key)

    def test_a_cached_row_must_name_a_fresh_ok_call_with_the_same_key_and_answer(self):
        def reuse(**changes):
            fields = {**self.key, "project_id": self.alpha, "status": "ok", "output": SPEC,
                      "mode": "cached", "cached_from": self.origin, **changes}
            return calls.record_task(self.db, **fields)

        reused = reuse()
        for wrong in ({"cached_from": None},                       # cached, from nothing
                      {"cached_from": reused},                     # from a cached row
                      {"project_id": self.beta},                   # another project
                      {"input_sha256": "5" * 64},                  # another input
                      {"prompt_sha256": PROMPT_V2},                # another prompt version
                      {"output": {**SPEC, "title": "changed"}},    # another answer
                      {"status": "error", "output": None, "error": "x"},
                      {"mode": "fresh"}):                          # fresh, yet naming a source
            with self.subTest(wrong=wrong), self.assertRaises(sqlite3.DatabaseError):
                reuse(**wrong)
        self.assertEqual(len(tasks(self.db)), 2)


class ToolCalls(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.session = {"project_id": self.alpha, "session_id": "ses_1",
                        "role": "agent:programmer", "run_ref": "run_test"}

    def decide(self, call_ref, decision="allowed", tool="Bash", tool_input=None, **kwargs):
        return calls.record_tool_decision(
            self.db, call_ref=call_ref, tool=tool, decision=decision,
            tool_input=tool_input if tool_input is not None else {"command": "ls"},
            **{**self.session, **kwargs})

    def result(self, call_ref, outcome="ok", **kwargs):
        return calls.record_tool_result(
            self.db, call_ref=call_ref, tool="Bash", tool_input={"command": "ls"},
            outcome=outcome, **{**self.session, **kwargs})

    def rows(self):
        return self.db.query("SELECT * FROM tool_call ORDER BY id")

    def test_an_allowed_call_has_a_decision_and_then_a_result(self):
        self.decide("call_1", paths=["src/b.py", "src/a.py", "src/a.py"])
        self.result("call_1", duration_ms=42)
        decision, result = self.rows()
        self.assertEqual((decision["phase"], decision["decision"], decision["outcome"]),
                         ("decision", "allowed", None))
        self.assertEqual((result["phase"], result["outcome"], result["duration_ms"]),
                         ("result", "ok", 42))
        self.assertEqual(json.loads(decision["paths_json"]), ["src/a.py", "src/b.py"])
        self.assertEqual((decision["actor"], decision["source"]), ("tool:hooks", "session:ses_1"))
        self.assertEqual(decision["input_sha256"], result["input_sha256"])

    def test_a_blocked_call_is_kept_with_its_rule_and_has_no_result(self):
        self.decide("call_1", decision="blocked", rule="deny:private", tool="Read",
                    tool_input={"file_path": "private/notes.md"})
        with self.assertRaises(sqlite3.DatabaseError):
            self.result("call_1")
        (row,) = self.rows()
        self.assertEqual((row["decision"], row["rule"]), ("blocked", "deny:private"))
        with self.assertRaises(sqlite3.IntegrityError):          # blocked, by no rule
            self.decide("call_2", decision="blocked")

    def test_a_result_needs_a_decision_of_the_same_session_and_project(self):
        with self.assertRaises(sqlite3.DatabaseError):           # no decision at all
            self.result("call_1")
        self.decide("call_1")
        with self.assertRaises(sqlite3.DatabaseError):           # another session
            self.result("call_1", session_id="ses_2")
        with self.assertRaises(sqlite3.DatabaseError):           # another project
            self.result("call_1", project_id=self.beta)
        self.result("call_1")
        with self.assertRaises(sqlite3.IntegrityError):          # a second result
            self.result("call_1")
        with self.assertRaises(sqlite3.IntegrityError):          # a second decision
            self.decide("call_1")

    def test_the_input_is_kept_as_a_short_redacted_summary_and_a_hash(self):
        secret = "sk-" + "b" * 40
        field = "api" + "_key"      # in two parts: the repository's secret scan reads this file
        tool_input = {"command": "curl -H 'Authorization: Bearer " + secret + "' example.org",
                      field: secret, "note": "n" * 1000}
        self.decide("call_1", tool_input=tool_input)
        (row,) = self.rows()
        self.assertLessEqual(len(row["input_summary"]), 400)
        self.assertNotIn("b" * 40, row["input_summary"])
        self.assertIn(field + "=[REDACTED]", row["input_summary"])
        self.assertEqual(row["input_sha256"], sha256_json(tool_input))
        stored = json.dumps(row)
        self.assertNotIn("n" * 200, stored)

    def test_inputs_that_differ_have_different_hashes_and_any_shape_is_accepted(self):
        seen = set()
        for n, tool_input in enumerate([{"command": "ls"}, {"command": "ls -la"}, "plain text",
                                        ["a", 1], None, {"nested": {"k": [1, 2]}}]):
            summary, digest = calls.summarize_input(tool_input)
            self.assertIsInstance(summary, str)
            seen.add(digest)
            self.decide(f"call_{n}", tool_input=tool_input)
        self.assertEqual(len(seen), 6)
        self.assertEqual(calls.summarize_input({1, 2})[1], calls.summarize_input({2, 1})[1])

    def test_rows_cannot_be_changed_removed_or_written_by_an_agent(self):
        self.decide("call_1", decision="blocked", rule="deny:push")
        for sql in ("UPDATE tool_call SET decision = 'allowed', rule = NULL",
                    "DELETE FROM tool_call"):
            with self.assertRaises(sqlite3.DatabaseError):
                self.db.execute(sql)
        agent = Provenance("agent:programmer", "self-report", run_ref="run_test")
        with self.assertRaises(PermissionDenied):
            store.insert(self.db, "tool_call", {"project_id": self.alpha}, agent)
        self.assertEqual(len(self.rows()), 1)

    def test_blocked_attempts_are_counted_by_rule(self):
        for n, rule in enumerate(["deny:private", "deny:push", "deny:private"]):
            self.decide(f"call_{n}", decision="blocked", rule=rule)
        self.decide("call_9")
        self.decide("call_1", decision="blocked", rule="deny:push", session_id="ses_2")
        self.assertEqual(calls.blocked_calls(self.db, self.alpha, "ses_1"),
                         [{"rule": "deny:private", "n": 2}, {"rule": "deny:push", "n": 1}])
        self.assertEqual(sum(row["n"] for row in calls.blocked_calls(self.db, self.alpha)), 4)
        self.assertEqual(calls.blocked_calls(self.db, self.beta), [])

    def test_every_row_is_in_the_audit_chain(self):
        self.decide("call_1")
        self.result("call_1", outcome="error")
        self.decide("call_2", decision="blocked", rule="deny:private")
        actions = [entry["action"] for entry in audit.tail(self.db, 10)]
        for action in ("tool_call:allowed", "tool_call:error", "tool_call:blocked"):
            self.assertIn(action, actions)
        self.assertEqual(audit.verify(self.db), (True, None))


class Answers(unittest.TestCase):
    def test_an_answer_says_what_happened_what_was_touched_and_what_comes_next(self):
        answer = answers.ok("Recorded 3 metrics for run run_1.",
                            ids={"metric": ["met_1", "met_2", "met_3"], "run": "run_1"},
                            next_steps=["Call stats.test to compare the two models."],
                            data={"mse": 0.3782})
        self.assertEqual(answer["status"], "ok")
        self.assertEqual(answer["ids"]["run"], ["run_1"])
        self.assertEqual(answer["data"], {"mse": 0.3782})
        self.assertTrue(answers.is_answer(answer))
        self.assertEqual(answers.warning("Done, with 2 windows skipped.")["status"], "warning")

    def test_a_refusal_says_why_whether_to_retry_and_when_to_stop(self):
        no = answers.refused("The protocol is signed and cannot be edited.",
                             cause="protocol.yaml is locked by its signature",
                             stop="Stop: only the owner can open a new protocol version.")
        self.assertEqual(no["refusal"]["retry"], {"possible": False})
        again = answers.refused("The quote was not found in the passage.",
                                cause="no exact match", retry="Quote the passage word for word.",
                                stop="After two refusals, leave the claim for the owner.")
        self.assertEqual(again["refusal"]["retry"]["possible"], True)
        self.assertIn("word for word", again["refusal"]["retry"]["how"])

    def test_the_summary_is_always_one_short_line(self):
        answer = answers.ok("first line\nsecond   line\t" + "x" * 500)
        self.assertNotIn("\n", answer["summary"])
        self.assertLessEqual(len(answer["summary"]), 300)
        self.assertTrue(answer["summary"].startswith("first line second line"))
        with self.assertRaises(ValueError):
            answers.ok("   ")

    def test_malformed_answers_do_not_pass_the_contract(self):
        good = answers.refused("No.", cause="c", stop="s", retry="r")
        self.assertTrue(answers.is_answer(good))
        broken = [
            {**good, "status": "error"},                                    # unknown status
            {k: v for k, v in good.items() if k != "refusal"},              # refused, no reason
            {**answers.ok("Fine."), "refusal": good["refusal"]},            # ok, with a refusal
            {**good, "refusal": {"cause": "c", "retry": {"possible": True}, "stop": "s"}},
            {**good, "refusal": {"cause": "c", "retry": {"possible": False}}},   # no stop
            {**answers.ok("Fine."), "ids": {"run": "run_1"}},               # ids not a list
            {k: v for k, v in answers.ok("Fine.").items() if k != "next"},
            {**answers.ok("Fine."), "summary": "two\nlines"},
            {**answers.ok("Fine."), "extra": 1},
        ]
        for payload in broken:
            with self.subTest(payload=payload):
                self.assertFalse(answers.is_answer(payload))


if __name__ == "__main__":
    unittest.main()
