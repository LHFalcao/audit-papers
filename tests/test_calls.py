"""Records of agent calls and tool calls, the call cache and the tools' answer contract.

No real model is called: providers are scripted. What is tested is that every call
leaves one row whatever its outcome, that the cache only reuses what it may, that a
session's tool calls are recorded without their content, and that the database itself
refuses what the code should never write.
"""

import json
import sqlite3
import time
import unittest
from unittest import mock

from _util import HUMAN, world

from auditpapers import answers, audit, calls, contracts, ledger, store, tool_log
from auditpapers.hashing import sha256_json, sha256_text_normalized
from auditpapers.ids import utcnow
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
    Usage,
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

    def test_the_attempts_of_a_failed_call_are_the_prompts_sent(self):
        """Final review R-0364: the attempts of a failed call were rebuilt from its status, so a
        prompt never sent counted one and a chain that sent twice counted one."""
        small = Capabilities(billing="subscription", family="anthropic",
                             auth_context="cli-login", max_prompt_chars=5)
        with self.assertRaises(ProviderError):
            self.call(FakeProvider(capabilities=small, script=[spec()]), prompt="far too long")
        self.assertEqual((tasks(self.db)[-1]["status"], tasks(self.db)[-1]["attempts"]),
                         ("error", 0))
        exhausted = FakeProvider(name="first", capabilities=SUBSCRIPTION,
                                 script=[QuotaExceeded("usage limit")])
        slow = FakeProvider(name="second", capabilities=SUBSCRIPTION,
                            script=[ProviderTimeout("no answer")])
        with self.assertRaises(ProviderTimeout):
            calls.dispatch(context(self.db, self.alpha), [exhausted, slow], "plan it",
                           "experiment_spec", prompt_sha256=PROMPT_V1)
        self.assertEqual((tasks(self.db)[-1]["status"], tasks(self.db)[-1]["attempts"]),
                         ("timeout", 2))

    def test_the_attempts_of_an_answered_call_count_every_prompt_sent(self):
        """Final review R-0364: an answered row counted the attempts on the provider that
        answered only, a failed row every prompt sent; the column now means the second."""
        exhausted = FakeProvider(name="first", capabilities=SUBSCRIPTION,
                                 script=[QuotaExceeded("usage limit")])
        working = FakeProvider(name="second", capabilities=SUBSCRIPTION, script=[spec()])
        out = calls.dispatch(context(self.db, self.alpha), [exhausted, working], "plan it",
                             "experiment_spec", prompt_sha256=PROMPT_V1)
        self.assertEqual(out.attempts, 1)                       # the router's own count
        (row,) = tasks(self.db)
        self.assertEqual((row["status"], row["provider"], row["attempts"]), ("ok", "second", 2))

    def test_each_cost_entry_is_stamped_when_its_answer_came_back(self):
        """Final review R-0800: every cost entry of a call carried the moment before the first
        send, so a second attempt was dated, and counted in the month, of the first."""
        answered_at, script = [], ["not json", spec()]

        class Slow:
            name, model, capabilities = "slow", "s-1", SUBSCRIPTION

            def generate(self, prompt, schema, *, timeout_s):
                time.sleep(0.01)
                answered_at.append(utcnow())
                return script.pop(0), Usage(10, 2)

        self.call(Slow())
        stamped = [row["created_at"] for row in
                   self.db.query("SELECT created_at FROM cost_entry ORDER BY created_at")]
        self.assertEqual(len(stamped), 2)
        for entry, answered in zip(stamped, answered_at, strict=True):
            self.assertGreaterEqual(entry, answered)

    def test_an_answer_only_python_reads_as_json_is_invalid_and_leaves_its_row(self):
        # Python's json reads NaN, Infinity and a number too large for a float (as infinity),
        # and the schema's `minimum` lets them through; the record cannot hash them. A string
        # escape for half of a surrogate pair cannot be written as UTF-8 either.
        too_large = spec().replace('"estimated_cost_usd": 0.0', '"estimated_cost_usd": 1e400')
        cases = [("Infinity", spec(estimated_cost_usd=float("inf"))),
                 ("NaN", spec(estimated_cost_usd=float("nan"))),
                 ("1e400", too_large),
                 ("\\ud800", spec(title="half \ud800 of a pair"))]
        for word, raw in cases:
            with self.subTest(word=word):
                self.assertIn(word, raw)
                provider = FakeProvider(capabilities=SUBSCRIPTION, script=[raw, raw])
                with self.assertRaises(InvalidOutput):
                    self.call(provider, prompt=f"prompt with {word}")
                row = tasks(self.db)[-1]
                self.assertEqual((row["status"], row["attempts"], row["output_json"]),
                                 ("invalid", 2, None))

    def test_an_answer_that_is_not_text_is_invalid_and_leaves_its_row(self):
        class Silent:
            """Answers None, as a gateway does when the model refuses."""

            name, model, capabilities = "silent", "s-1", SUBSCRIPTION

            def generate(self, prompt, schema, *, timeout_s):
                return None, Usage()

        with self.assertRaises(InvalidOutput):
            self.call(Silent())
        row = tasks(self.db)[-1]
        self.assertEqual((row["status"], row["attempts"], row["provider"]), ("invalid", 2, "silent"))

    def test_an_unexpected_error_leaves_an_error_row_and_is_raised_unchanged(self):
        surprise = KeyError("choices")
        with self.assertRaises(KeyError) as caught:
            self.call(FakeProvider(capabilities=SUBSCRIPTION, script=[surprise]))
        self.assertIs(caught.exception, surprise)
        row = tasks(self.db)[-1]
        self.assertEqual((row["status"], row["attempts"], row["output_json"]), ("error", 1, None))
        self.assertIn("KeyError", row["error"])

    def test_an_interrupted_call_leaves_an_error_row_and_the_interruption_is_raised(self):
        """Sweep S-058: Ctrl+C while a provider is awaited left no row for a call that was sent."""
        with mock.patch("auditpapers.calls.generate_structured", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.call(FakeProvider(capabilities=SUBSCRIPTION, script=[spec()]))
        row = tasks(self.db)[-1]
        self.assertEqual((row["status"], row["output_json"]), ("error", None))
        self.assertIn("KeyboardInterrupt", row["error"])

    def test_why_a_call_failed_is_raised_even_when_its_row_cannot_be_written(self):
        # The database failing too must not hide the error of the call, which the caller
        # acts on (a quota stops a batch, an invalid answer stalls a step).
        for surprise in (KeyError("choices"), ProviderTimeout("no answer in 120 s")):
            with self.subTest(error=type(surprise).__name__):
                locked = sqlite3.OperationalError("database is locked")
                with mock.patch.object(calls, "record_task", side_effect=locked) as record, \
                        self.assertRaises(type(surprise)) as caught:
                    self.call(FakeProvider(capabilities=SUBSCRIPTION, script=[surprise]))
                self.assertIs(caught.exception, surprise)
                self.assertEqual(record.call_count, 1)          # the row was tried

    def test_a_refusal_by_a_lock_is_raised_even_when_its_row_cannot_be_written(self):
        """Final review R-0363: a database error on the row of a refused call replaced the
        CallLimitReached, which the loops of a batch stop on."""
        refusal = calls.callguard.CallLimitReached("too many calls in this run",
                                                   lock=calls.callguard.RUN)
        locked = sqlite3.OperationalError("database is locked")
        with mock.patch.object(calls.callguard, "check", side_effect=refusal), \
                mock.patch.object(calls, "record_task", side_effect=locked) as record, \
                self.assertRaises(calls.callguard.CallLimitReached) as caught:
            self.call(FakeProvider(capabilities=SUBSCRIPTION, script=[spec()]))
        self.assertIs(caught.exception, refusal)
        self.assertEqual(record.call_count, 1)                  # the row was tried

    def test_an_answer_whose_record_cannot_be_written_leaves_an_error_row(self):
        real = calls.canonical_json

        def refuse(value):
            if isinstance(value, dict) and "title" in value:
                raise ValueError("this answer cannot be written")
            return real(value)

        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[spec()])
        with mock.patch.object(calls, "canonical_json", side_effect=refuse), \
                self.assertRaisesRegex(ValueError, "cannot be written"):
            self.call(provider)
        row = tasks(self.db)[-1]
        self.assertEqual((row["status"], row["output_json"]), ("error", None))
        self.assertIn("cannot be written", row["error"])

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

    def test_a_subscription_adapter_that_reports_dollars_leaves_none_on_the_row_or_in_the_answer(self):
        """Final review R-0193: 'no dollars on a subscription' was applied by the ledger entry and
        again by the task row, and the usage handed back to the caller still carried the dollars."""
        class Priced(FakeProvider):
            def generate(self, prompt, schema, *, timeout_s):
                raw, usage = super().generate(prompt, schema, timeout_s=timeout_s)
                return raw, Usage(usage.tokens_in, usage.tokens_out, usd=0.25)

        out = self.call(Priced(capabilities=SUBSCRIPTION, script=[spec()]))
        (row,) = tasks(self.db)
        (entry,) = self.db.query("SELECT * FROM cost_entry")
        self.assertEqual((out.usage.usd, row["usd"], entry["usd"]), (0.0, 0.0, 0.0))
        self.assertEqual((out.usage.tokens_in, row["tokens_in"]), (entry["tokens_in"], entry["tokens_in"]))
        self.assertGreater(entry["tokens_in"], 0)

    def test_each_call_of_a_cycle_is_recorded_with_its_cycle_and_a_cached_one_is_not_fresh(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION,
                                script=["not json", "{}", spec(), spec()])
        with self.assertRaises(InvalidOutput):
            self.call(provider, prompt="try 1", cycle="fix-7", attempt_no=1)
        self.call(provider, prompt="try 2", cycle="fix-7", attempt_no=2)
        self.call(provider, prompt="try 2", cycle="fix-7", attempt_no=3)     # cached
        self.call(provider, prompt="elsewhere", cycle="fix-8")
        fresh = [(row["project_id"], row["attempt_no"]) for row in tasks(self.db)
                 if row["cycle"] == "fix-7" and row["mode"] == "fresh"]
        self.assertEqual(fresh, [(self.alpha, 1), (self.alpha, 2)])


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
        return tool_log.record_tool_decision(
            self.db, call_ref=call_ref, tool=tool, decision=decision,
            tool_input=tool_input if tool_input is not None else {"command": "ls"},
            **{**self.session, **kwargs})

    def result(self, call_ref, outcome="ok", **kwargs):
        return tool_log.record_tool_result(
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

    def test_a_secret_across_the_cut_of_a_value_does_not_keep_its_start(self):
        # security-P7: a value cut first is too short for the redactor to know, and the
        # start of the key stays in an append-only table. It is redacted before it is cut.
        key = "sk-" + "Zq7" * 14                       # made up; longer than what the cut leaves
        for tool_input in ({"command": "x" * 70 + " " + key},
                           {"command": "x" * 70 + " " + key + " " + "y" * 6000},
                           "x" * 390 + " " + key):
            with self.subTest(tool_input=str(tool_input)[:20]):
                summary, _ = tool_log.summarize_input(tool_input)
                self.assertNotIn(key[:5], summary)
                self.assertNotIn("Zq7", summary)
        self.decide("call_1", tool_input={"command": "x" * 70 + " " + key})
        self.assertNotIn("Zq7", json.dumps(self.rows()))

    def test_a_shortened_value_still_says_that_it_was_cut(self):
        # The session judges read the three dots as "the record ends here, the call went on".
        for value, shown in (("ls " + "a" * 200, "ls " + "a" * 74 + "..."),
                             ("git diff " + "p/" * 3000, ("git diff " + "p/" * 40)[:77] + "..."),
                             ("ls -la", "ls -la"), ("a" * 80, "a" * 80)):
            with self.subTest(value=value[:12]):
                self.assertEqual(tool_log.summarize_input({"command": value})[0], f"command={shown}")
        key = "-----BEGIN RSA PRIVATE " + "KEY-----\n" + "A" * 9000   # redacted to its end
        summary, _ = tool_log.summarize_input({"content": key})
        self.assertNotIn("AAAA", summary)
        self.assertTrue(summary.endswith("..."), summary)      # shorter now, and still cut

    def test_values_past_the_end_of_the_summary_are_hashed_and_not_read(self):
        # Reading a value past its cut costs time, and the hook waits for it on every call:
        # a value that cannot be in the 400 characters of the summary is not redacted at all.
        tool_input = {f"field_{number}": "a." * 5000 for number in range(200)}
        with mock.patch.object(tool_log, "redact", wraps=tool_log.redact) as redacted:
            summary, digest = tool_log.summarize_input(tool_input)
        self.assertLess(redacted.call_count, 10)
        self.assertEqual(len(summary), 400)
        self.assertTrue(summary.startswith("field_0=" + "a." * 38 + "a...; field_1=a.a."), summary)
        self.assertTrue(summary.endswith("..."), summary)
        self.assertEqual(digest, sha256_json(tool_input))      # the hash is of the whole input
        self.assertNotEqual(digest, tool_log.summarize_input({**tool_input, "field_199": "b"})[1])
        # A few values that fit are all there, as before.
        self.assertEqual(tool_log.summarize_input({"a": "1", "b": "2", "c": "3"})[0], "a=1; b=2; c=3")

    def test_long_values_that_redaction_makes_short_are_read_five_at_most(self):
        # A long value redacted to a few characters leaves the summary far from its 400, so
        # the end of the summary does not bound the reading: the number of long values does.
        address = "a." * 2078 + "@example.org"                 # made up; no space, 4168 characters
        for count in (5, 6, 200):
            tool_input = {f"k{number}": address for number in range(count)}
            with self.subTest(count=count), mock.patch.object(tool_log, "redact", wraps=tool_log.redact) as redacted:
                summary, digest = tool_log.summarize_input(tool_input)
                self.assertLessEqual(redacted.call_count, 6)   # five values, and the summary once
                self.assertTrue(summary.startswith("; ".join(f"k{number}=[REDACTED:email]" for number in range(5))),
                                summary)
                self.assertNotIn("a.a.", summary)
                self.assertEqual(digest, sha256_json(tool_input))
        # A sixth long value keeps its name and says it was cut; a short one after it is whole.
        summary, _ = tool_log.summarize_input({**{f"k{number}": address for number in range(6)}, "timeout": 30})
        self.assertTrue(summary.endswith("k4=[REDACTED:email]; k5=...; timeout=30"), summary)
        # Five long values that stay long fill the summary by themselves: nothing changes for them.
        plain = {f"k{number}": "b" * 200 for number in range(7)}
        self.assertEqual(tool_log.summarize_input(plain)[0],
                         ("; ".join(f"k{number}={'b' * 77}..." for number in range(5)))[:397] + "...")

    def test_a_summary_that_left_values_out_says_so_even_when_redaction_made_it_short(self):
        # The names of an input are redacted with the summary, not one by one: names shaped
        # like keys fill the 400 characters, values after them are left out, and the summary
        # that remains is short. It still ends as a cut record does.
        names = ["sk-" + "Zq7" * 14 + str(number) for number in range(40)]     # made up
        summary, _ = tool_log.summarize_input(dict.fromkeys(names, 1))
        self.assertNotIn("Zq7", summary)
        self.assertLess(len(summary), 400)
        self.assertTrue(summary.startswith("[REDACTED:openai_key]=1; [REDACTED:openai_key]=1"), summary)
        self.assertTrue(summary.endswith("=1..."), summary)
        whole, _ = tool_log.summarize_input(dict.fromkeys(names[:3], 1))            # nothing left out
        self.assertEqual(whole, "; ".join(["[REDACTED:openai_key]=1"] * 3))

    def test_a_very_long_field_name_is_read_no_further_than_a_long_value(self):
        """Final review R-1020: a name of any length was redacted whole, and the session hook waited for it."""
        name = "word " * 80_000
        with mock.patch.object(tool_log, "redact", wraps=tool_log.redact) as redact:
            summary, _ = tool_log.summarize_input({name: 1})
        self.assertLessEqual(max(len(call.args[0]) for call in redact.call_args_list), 400 + tool_log.READ_PAST_CUT)
        self.assertEqual(len(summary), 400)
        self.assertTrue(summary.startswith("word word") and summary.endswith("..."), summary)

    def test_a_result_may_name_the_rule_that_ended_the_call(self):
        # session-P9: the hook allowed the call and the harness then refused it.
        self.decide("call_1")
        self.result("call_1", outcome="error", rule="harness:permission")
        self.decide("call_2")
        self.result("call_2")
        results = [(row["call_ref"], row["outcome"], row["rule"]) for row in self.rows()
                   if row["phase"] == "result"]
        self.assertEqual(results, [("call_1", "error", "harness:permission"), ("call_2", "ok", None)])

    def test_inputs_that_differ_have_different_hashes_and_any_shape_is_accepted(self):
        seen = set()
        for n, tool_input in enumerate([{"command": "ls"}, {"command": "ls -la"}, "plain text",
                                        ["a", 1], None, {"nested": {"k": [1, 2]}}]):
            summary, digest = tool_log.summarize_input(tool_input)
            self.assertIsInstance(summary, str)
            seen.add(digest)
            self.decide(f"call_{n}", tool_input=tool_input)
        self.assertEqual(len(seen), 6)
        self.assertEqual(tool_log.summarize_input({1, 2})[1], tool_log.summarize_input({2, 1})[1])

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
