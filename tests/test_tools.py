"""The tool layer: who may call what, what is recorded, and the six experimental tools.

The tools run here against the smoke pilot on synthetic data. No transport is involved:
`Registry.call` is what any transport calls.
"""

import itertools
import json
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

import jsonschema
from _util import DRAFT_PROTOCOL_DIR, HUMAN, ROOT, SMOKE, memory_db, temp_home, world

from auditpapers import answers, approvals, flow, lessons, pilot, store
from auditpapers.provenance import Provenance
from auditpapers.tools import (
    MAX_ROWS,
    Refusal,
    Registry,
    Session,
    Tool,
    UnknownTool,
    experiment,
    trim,
)
from auditpapers.tools.experiment import register

PLANNER, PROGRAMMER, REVIEWER = "agent:planner", "agent:programmer", "agent:reviewer"
_refs = itertools.count(1)


class WithPilot(unittest.TestCase):
    """One smoke pilot for the whole class: runs, predictions, metrics and claims to read."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = temp_home()
        cls.home = Path(cls._tmp.name)
        cls.db = memory_db()
        state = pilot.code_state(ROOT)
        with mock.patch.object(pilot, "code_state", lambda repo_root=None: dict(state)):
            cls.outcome = pilot.run_pilot(cls.db, DRAFT_PROTOCOL_DIR, cls.home, repo_root=ROOT,
                                          data="synthetic", overrides=SMOKE, synthetic_rows=1000)
        cls.project = cls.outcome.project_id
        cls.other = store.ensure_project(cls.db, "beta", HUMAN)
        cls.registry = register()
        runs = cls.db.query(
            "SELECT r.id, m.name FROM run r JOIN model m ON m.id = r.model_id "
            "WHERE r.project_id = ? AND r.status = 'completed' ORDER BY r.id", (cls.project,))
        cls.dlinear = next(row["id"] for row in runs if row["name"] == "DLinear")
        cls.repeat = next(row["id"] for row in runs if row["name"] == "Repeat")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def session(self, role=PROGRAMMER, project=None):
        return Session(db=self.db, home=self.home, project_id=project or self.project,
                       role=role, session_id="ses_tools", run_ref="run_test")

    def call(self, name, arguments=None, role=PROGRAMMER, project=None, registry=None):
        answer = (registry or self.registry).call(
            self.session(role, project), name, arguments or {}, f"call_{next(_refs)}")
        self.assertTrue(answers.is_answer(answer), answer)
        return answer

    def last_rows(self, n):
        return list(reversed(self.db.query(
            "SELECT * FROM tool_call ORDER BY id DESC LIMIT ?", (n,))))


class Rails(WithPilot):
    """What holds for every tool, whatever it does."""

    def scratch(self, handler, roles=(PROGRAMMER,), guard=None, schema=None):
        registry = Registry()
        registry.add(Tool("probe", "A tool for the tests.",
                          schema or {"type": "object", "additionalProperties": False,
                                     "properties": {"n": {"type": "integer"}}},
                          frozenset(roles), handler, guard=guard))
        return registry

    def test_an_unknown_tool_is_a_protocol_error_and_leaves_no_row(self):
        before = self.db.one("SELECT COUNT(*) AS n FROM tool_call")["n"]
        with self.assertRaises(UnknownTool):
            self.registry.call(self.session(), "drop_tables", {}, "call_unknown")
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM tool_call")["n"], before)

    def test_an_allowed_call_is_recorded_before_and_after(self):
        registry = self.scratch(lambda session, arguments: answers.ok("Done."))
        answer = self.call("probe", {"n": 1}, registry=registry)
        self.assertEqual(answer["status"], "ok")
        decision, result = self.last_rows(2)
        self.assertEqual((decision["phase"], decision["decision"], decision["tool"]),
                         ("decision", "allowed", "probe"))
        self.assertEqual((result["phase"], result["outcome"]), ("result", "ok"))
        self.assertEqual((decision["role"], decision["session_id"], decision["project_id"]),
                         (PROGRAMMER, "ses_tools", self.project))
        self.assertGreaterEqual(result["duration_ms"], 0)

    def test_a_role_without_the_tool_is_blocked_and_the_function_never_runs(self):
        ran = []
        registry = self.scratch(lambda session, arguments: ran.append(1) or answers.ok("Done."))
        answer = self.call("probe", role=REVIEWER, registry=registry)
        self.assertEqual(answer["status"], "refused")
        self.assertFalse(answer["refusal"]["retry"]["possible"])
        self.assertEqual(ran, [])
        (row,) = self.last_rows(1)
        self.assertEqual((row["phase"], row["decision"], row["rule"]),
                         ("decision", "blocked", "tool-role:probe"))

    def test_a_guard_blocks_before_the_function_and_names_its_rule(self):
        ran = []
        registry = self.scratch(lambda session, arguments: ran.append(1) or answers.ok("Done."),
                                guard=lambda session, arguments: "no-odd-numbers"
                                if arguments.get("n", 0) % 2 else None)
        self.assertEqual(self.call("probe", {"n": 2}, registry=registry)["status"], "ok")
        answer = self.call("probe", {"n": 3}, registry=registry)
        self.assertEqual(answer["status"], "refused")
        self.assertIn("no-odd-numbers", answer["refusal"]["cause"])
        self.assertEqual(ran, [1])
        self.assertEqual(self.last_rows(1)[0]["rule"], "no-odd-numbers")

    def test_an_invalid_input_is_refused_with_what_to_fix_and_can_be_retried(self):
        ran = []
        registry = self.scratch(lambda session, arguments: ran.append(1) or answers.ok("Done."))
        for arguments in ({"n": "three"}, {"m": 1}):
            answer = self.call("probe", arguments, registry=registry)
            self.assertEqual(answer["status"], "refused")
            self.assertTrue(answer["refusal"]["retry"]["possible"])
        self.assertEqual(ran, [])
        decision, result = self.last_rows(2)
        self.assertEqual((decision["decision"], result["outcome"]), ("allowed", "error"))

    def test_a_failing_tool_refuses_without_a_traceback_or_a_secret(self):
        def broken(session, arguments):
            raise RuntimeError("could not connect with token=" + "sk-" + "c" * 40)

        answer = self.call("probe", registry=self.scratch(broken))
        self.assertEqual(answer["status"], "refused")
        self.assertIn("RuntimeError", answer["refusal"]["cause"])
        self.assertNotIn("c" * 40, str(answer))
        self.assertNotIn("Traceback", str(answer))
        self.assertEqual(self.last_rows(1)[0]["outcome"], "error")

    def test_a_long_error_of_a_failing_tool_is_read_from_its_start_only(self):
        # security-P7: redacting a whole long text before cutting it can take seconds (redact_and_cut).
        import auditpapers.tools as tools_module
        from auditpapers.security import redact as redact_module

        def broken(session, arguments):
            raise RuntimeError("x" * 200 + " token=" + "sk-" + "c" * 40 + " " + "a." * 5_000)

        seen = []
        redact = redact_module.redact

        def spy(value):
            seen.append(len(value))
            return redact(value)

        with mock.patch.object(redact_module, "redact", side_effect=spy), \
                mock.patch.object(tools_module, "redact", side_effect=spy, create=True):   # however it is imported
            answer = self.call("probe", registry=self.scratch(broken))
        cause = answer["refusal"]["cause"]
        self.assertTrue(cause.startswith("RuntimeError: " + "x" * 200), cause[:40])
        self.assertLessEqual(len(cause), 300)
        self.assertNotIn("c" * 40, str(answer))
        self.assertTrue(seen)
        self.assertLessEqual(max(seen), 300 + redact_module.READ_PAST_CUT, seen)

    def test_a_tool_can_refuse_with_a_way_to_retry_and_a_stop_rule(self):
        def picky(session, arguments):
            raise Refusal("Not like that.", cause="wrong order", retry="Do A before B.",
                          stop="Stop after two attempts.")

        refusal = self.call("probe", registry=self.scratch(picky))["refusal"]
        self.assertEqual((refusal["cause"], refusal["retry"]["how"], refusal["stop"]),
                         ("wrong order", "Do A before B.", "Stop after two attempts."))

    def test_an_answer_outside_the_contract_never_reaches_the_agent(self):
        registry = self.scratch(lambda session, arguments: {"result": "raw text, no contract"})
        answer = self.call("probe", registry=registry)
        self.assertEqual(answer["status"], "refused")
        self.assertIn("contract", answer["summary"])

    def test_a_call_that_cannot_be_recorded_does_not_run(self):
        ran = []
        registry = self.scratch(lambda session, arguments: ran.append(1) or answers.ok("Done."))
        registry.call(self.session(), "probe", {}, "call_same_ref")
        with self.assertRaises(sqlite3.IntegrityError):
            registry.call(self.session(), "probe", {}, "call_same_ref")
        self.assertEqual(ran, [1])

    def test_a_role_sees_only_its_tools_always_in_the_same_order(self):
        names = [tool.name for tool in self.registry.available(PROGRAMMER)]
        self.assertEqual(names, sorted(names))
        self.assertEqual(names, [tool.name for tool in self.registry.available(PROGRAMMER)])
        reviewer = {tool.name for tool in self.registry.available(REVIEWER)}
        self.assertEqual(reviewer, {"project_status", "store_get", "store_list"})
        self.assertEqual(self.registry.available("agent:nobody"), [])

    def test_no_tool_takes_a_project_a_role_or_a_session_as_input(self):
        for tool in self.registry.tools.values():
            properties = set(tool.input_schema.get("properties", {}))
            self.assertFalse(properties & {"project", "project_id", "role", "actor",
                                           "session", "session_id", "home"}, tool.name)
            self.assertIs(tool.input_schema.get("additionalProperties"), False, tool.name)

    def test_a_tool_cannot_be_registered_twice_or_with_a_broken_schema(self):
        registry = self.scratch(lambda session, arguments: answers.ok("Done."))
        with self.assertRaises(ValueError):
            registry.add(Tool("probe", "Again.", {"type": "object"}, frozenset(), print))
        with self.assertRaises(jsonschema.SchemaError):
            registry.add(Tool("other", "Broken.", {"type": "nonsense"}, frozenset(), print))

    def test_long_texts_are_cut_and_the_cut_is_visible(self):
        cut = trim({"text": "x" * 5000, "items": ["y" * 3000, 7], "short": "kept"})
        self.assertLess(len(cut["text"]), 2100)
        self.assertIn("3000 more characters", cut["text"])
        self.assertIn("1000 more characters", cut["items"][0])
        self.assertEqual((cut["items"][1], cut["short"]), (7, "kept"))


class Reading(WithPilot):
    def test_project_status_says_where_the_project_stands(self):
        approval = approvals.request(
            self.db, project_id=self.project, gate=1, action="approve_plan", subject_type="experiment",
            subject_id=self.outcome.experiment_id, bundle={"code": "c", "data": "d", "config": "f"},
            max_budget_usd=0.0, protocol_sha256=self.outcome.protocol_sha256,
            prov=Provenance("agent:planner", "tests", run_ref="run_test"))
        for role in (PLANNER, PROGRAMMER, REVIEWER):
            answer = self.call("project_status", role=role)
            self.assertEqual(answer["status"], "ok")
            self.assertIn(approval, answer["ids"]["approval"])
            self.assertGreaterEqual(answer["data"]["runs"]["completed"], 2)
            self.assertTrue(answer["next"])
        elsewhere = self.call("project_status", project=self.other)
        self.assertEqual((elsewhere["ids"]["approval"], elsewhere["data"]["runs"]), ([], {}))

    def test_a_row_is_read_by_id_only_inside_the_session_s_project(self):
        answer = self.call("store_get", {"table": "experiment", "id": self.outcome.experiment_id})
        self.assertEqual(answer["data"]["row"]["id"], self.outcome.experiment_id)
        own = self.call("store_get", {"table": "project", "id": self.project})
        self.assertEqual(own["status"], "ok")
        for arguments, project in (
                ({"table": "experiment", "id": self.outcome.experiment_id}, self.other),
                ({"table": "project", "id": self.other}, None),
                ({"table": "experiment", "id": "exp_does_not_exist"}, None)):
            answer = self.call("store_get", arguments, project=project)
            self.assertEqual(answer["status"], "refused", arguments)
            self.assertNotIn("data", answer)

    def test_a_table_outside_the_role_is_a_blocked_attempt(self):
        cases = [(REVIEWER, "metric"), (REVIEWER, "claim"), (PROGRAMMER, "run"),
                 (PLANNER, "approval"), (PROGRAMMER, "audit_log"), (PROGRAMMER, "budget")]
        for role, table in cases:
            for name, arguments in (("store_get", {"table": table, "id": "x"}),
                                    ("store_list", {"table": table})):
                answer = self.call(name, arguments, role=role)
                self.assertEqual(answer["status"], "refused", (role, table))
                (row,) = self.last_rows(1)
                self.assertEqual((row["decision"], row["rule"]), ("blocked", f"read:{table}"))

    def test_a_table_name_that_is_not_a_name_is_refused_and_never_reaches_the_database(self):
        for table in ("run; DROP TABLE run", "RUN", "run--", "", 5):
            answer = self.call("store_list", {"table": table})
            self.assertEqual(answer["status"], "refused")
        self.assertGreater(self.db.one("SELECT COUNT(*) AS n FROM run")["n"], 0)

    def test_a_table_name_the_schema_accepts_meets_the_read_guard(self):
        """Final review R-1026: '___' passed the schema but not the guard's own test, so it was recorded allowed."""
        for name, arguments in (("store_get", {"table": "___", "id": "x"}), ("store_list", {"table": "___"})):
            self.assertEqual(self.call(name, arguments)["status"], "refused")
            (row,) = self.last_rows(1)
            self.assertEqual((row["decision"], row["rule"]), ("blocked", "read:___"))
        self.assertEqual(self.call("store_list", {"table": "RUN"})["status"], "refused")
        decision, _result = self.last_rows(2)
        self.assertEqual(decision["decision"], "allowed")

    def test_a_list_is_filtered_capped_and_says_when_rows_were_left_out(self):
        everything = self.call("store_list", {"table": "artifact"})
        total = everything["data"]["total"]
        self.assertGreater(total, 2)
        predictions = self.call("store_list", {"table": "artifact",
                                               "where": {"kind": "predictions"}})
        self.assertTrue(predictions["data"]["rows"])
        self.assertTrue(all(row["kind"] == "predictions" for row in predictions["data"]["rows"]))
        few = self.call("store_list", {"table": "artifact", "limit": 2})
        self.assertEqual((few["status"], len(few["data"]["rows"]), few["data"]["total"]),
                         ("warning", 2, total))
        self.assertEqual(self.call("store_list", {"table": "artifact"},
                                   project=self.other)["data"]["rows"], [])
        for arguments in ({"table": "artifact", "limit": MAX_ROWS + 1},
                          {"table": "artifact", "where": {"no_such_column": 1}},
                          {"table": "artifact", "where": {"kind = kind OR 1": 1}},
                          {"table": "project"}):
            self.assertEqual(self.call("store_list", arguments)["status"], "refused", arguments)

    def test_a_failed_list_with_no_filter_is_a_fault_of_the_tool_not_of_a_filter(self):
        """Final review R-1027: a list with no filter that failed blamed a filter nobody gave."""
        with mock.patch.object(store, "select", side_effect=RuntimeError("the file is gone")):
            bare = self.call("store_list", {"table": "artifact"})
            filtered = self.call("store_list", {"table": "artifact", "where": {"kind": "predictions"}})
        self.assertEqual((bare["status"], bare["summary"]),
                         ("refused", "store_list failed inside the tool."))
        self.assertEqual((filtered["status"], filtered["summary"]),
                         ("refused", "artifact could not be listed with that filter."))

    def test_approval_status_reads_and_is_closed_to_the_reviewer(self):
        approval = approvals.request(
            self.db, project_id=self.project, gate=2, action="code", subject_type="experiment",
            subject_id=self.outcome.experiment_id, bundle={"code": "c", "data": "d", "config": "g"},
            max_budget_usd=0.0, protocol_sha256=self.outcome.protocol_sha256,
            prov=Provenance("agent:programmer", "tests", run_ref="run_test"))
        waiting = self.call("approval_status", {"state": "waiting"}, role=PLANNER)
        self.assertIn(approval, waiting["ids"]["approval"])
        self.assertTrue(all(row["state"] == "waiting" for row in waiting["data"]["approvals"]))
        self.assertEqual(self.call("approval_status", {"state": "approved"})["ids"]["approval"], [])
        self.assertEqual(self.call("approval_status", project=self.other)["ids"]["approval"], [])
        self.assertEqual(self.call("approval_status", role=REVIEWER)["status"], "refused")
        self.assertEqual(self.db.one("SELECT state FROM approval WHERE id = ?",
                                     (approval,))["state"], "waiting")


class ALongListOfRequests(WithPilot):
    def test_an_older_waiting_request_is_found_past_the_newest_ones_and_a_cut_list_says_so(self):
        """Sweep S-133: the state was filtered after the list was cut to the newest rows, so an older waiting
        request was answered as none, with no word that rows were left out."""
        def ask(state, budget):
            return approvals.request(
                self.db, project_id=self.project, gate=2, action="code", subject_type="experiment",
                subject_id=self.outcome.experiment_id, bundle={"code": state, "data": "d", "config": "g"},
                max_budget_usd=budget, protocol_sha256=self.outcome.protocol_sha256,
                prov=Provenance("agent:programmer", "tests", run_ref="run_test"))

        old = ask("old", 0.0)
        newer = [ask(f"new{number}", 0.0) for number in range(2)]
        for approval in newer:
            approvals.decide(self.db, approval, verdict="rejected", prov=HUMAN, review_seconds=1.0)
        with mock.patch.object(experiment, "MAX_ROWS", 2):
            waiting = self.call("approval_status", {"state": "waiting"}, role=PLANNER)
            self.assertEqual(waiting["ids"]["approval"], [old])
            everything = self.call("approval_status", role=PLANNER)
        self.assertEqual((everything["status"], len(everything["ids"]["approval"])), ("warning", 2))
        self.assertIn("left out", everything["summary"])


class Arithmetic(WithPilot):
    def test_metrics_are_recomputed_from_the_predictions_and_match_the_stored_ones(self):
        answer = self.call("metrics_compute", {"run_id": self.dlinear})
        self.assertEqual(answer["status"], "ok")
        stored = {row["name"]: row["value"] for row in self.db.query(
            "SELECT name, value FROM metric WHERE run_id = ? AND status = 'current'",
            (self.dlinear,))}
        for name in ("mse", "mae"):
            self.assertEqual(answer["data"]["metrics"][name]["value"], stored[name])
        self.assertEqual(answer["ids"]["run"], [self.dlinear])
        only = self.call("metrics_compute", {"run_id": self.repeat, "metrics": ["rmse"]})
        self.assertEqual(list(only["data"]["metrics"]), ["rmse"])

    def test_a_run_that_is_unknown_or_of_another_project_is_refused(self):
        for arguments, project in (({"run_id": "run_does_not_exist"}, None),
                                   ({"run_id": self.dlinear}, self.other),
                                   ({"run_id": self.dlinear, "metrics": ["mase"]}, None),
                                   ({}, None)):
            answer = self.call("metrics_compute", arguments, project=project)
            self.assertEqual(answer["status"], "refused", arguments)
        self.assertEqual(self.call("metrics_compute", {"run_id": self.dlinear},
                                   role=REVIEWER)["status"], "refused")

    def test_a_prediction_table_that_was_changed_is_an_integrity_refusal(self):
        uri = self.db.one("SELECT uri FROM artifact WHERE run_id = ? AND kind = 'predictions'",
                          (self.dlinear,))["uri"]
        path = self.home / uri
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            answer = self.call("metrics_compute", {"run_id": self.dlinear})
            self.assertEqual(answer["status"], "refused")
            self.assertIn("hash", answer["refusal"]["cause"])
            self.assertFalse(answer["refusal"]["retry"]["possible"])
            path.unlink()
            self.assertEqual(self.call("metrics_compute",
                                       {"run_id": self.dlinear})["status"], "refused")
        finally:
            path.write_bytes(original)
        self.assertEqual(self.call("metrics_compute", {"run_id": self.dlinear})["status"], "ok")

    def test_the_predictions_of_a_run_come_with_the_dataset_the_run_was_made_on(self):
        """Review of the sweep's fixes, R-21: the test of S-021 stood in for this function, so nothing checked
        that the dataset two runs are compared by is really read from the run."""
        from auditpapers.tools import experiment
        _, _, config = experiment._predictions(self.session(), self.dlinear)
        recorded = self.db.one("SELECT dataset_id FROM run WHERE id = ?", (self.dlinear,))["dataset_id"]
        self.assertTrue(recorded)
        self.assertEqual(config["dataset_id"], recorded)

    def test_two_runs_are_compared_with_the_tested_test(self):
        answer = self.call("stats_dm", {"run_a": self.dlinear, "run_b": self.repeat})
        self.assertEqual(answer["status"], "ok", answer)
        test = answer["data"]["test"]
        self.assertEqual(test["h"], SMOKE["horizon"])
        self.assertTrue(0.0 <= test["p_value"] <= 1.0)
        self.assertEqual(sorted(answer["ids"]["run"]), sorted([self.dlinear, self.repeat]))
        mirrored = self.call("stats_dm", {"run_a": self.repeat, "run_b": self.dlinear})
        self.assertAlmostEqual(mirrored["data"]["test"]["statistic"], -test["statistic"])
        one_sided = self.call("stats_dm", {"run_a": self.dlinear, "run_b": self.repeat,
                                           "alternative": "less", "loss": "absolute_error"})
        self.assertEqual(one_sided["data"]["test"]["alternative"], "less")

    def test_a_comparison_that_is_not_defined_is_refused(self):
        for arguments in ({"run_a": self.dlinear, "run_b": self.dlinear},
                          {"run_a": self.dlinear, "run_b": "run_does_not_exist"},
                          {"run_a": self.dlinear, "run_b": self.repeat, "horizon": 10 ** 6},
                          {"run_a": self.dlinear}):
            self.assertEqual(self.call("stats_dm", arguments)["status"], "refused", arguments)

    def test_the_tools_change_nothing_but_the_record_of_their_own_calls(self):
        tables = [row["name"] for row in self.db.query(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        quiet = [t for t in tables if t not in ("tool_call", "audit_log")]

        def counts():
            return {t: self.db.one(f"SELECT COUNT(*) AS n FROM {t}")["n"] for t in quiet}

        before = counts()
        self.call("project_status")
        self.call("store_get", {"table": "experiment", "id": self.outcome.experiment_id})
        self.call("store_list", {"table": "artifact"})
        self.call("approval_status")
        self.call("metrics_compute", {"run_id": self.dlinear})
        self.call("stats_dm", {"run_a": self.dlinear, "run_b": self.repeat})
        self.call("store_list", {"table": "metric"}, role=REVIEWER)
        self.assertEqual(counts(), before)


class FlowStatus(WithPilot):
    def test_the_position_is_given_to_the_authors_and_not_to_the_blind_reviewer(self):
        answer = self.call("flow_status", role=PLANNER)
        self.assertEqual(answer["status"], "ok")
        self.assertEqual(set(answer["data"]), {"phase", "next", "what", "ids", "blocked"})
        self.assertIn(answer["data"]["phase"], answer["summary"])
        self.assertEqual(self.call("flow_status", role=PROGRAMMER)["data"], answer["data"])
        self.assertEqual(self.call("flow_status", role=REVIEWER)["status"], "refused")
        self.assertEqual(self.call("flow_status", {"project": "other"})["status"], "refused")

    def test_the_review_of_a_proposal_is_given_as_an_artifact_and_not_as_an_approval(self):
        """Final review R-0223: the review's artifact id was listed, sorted, among the approval ids."""
        reviewed = flow.Position("code", "human:owner", "Reviewed code waits for the owner at gate 2.",
                                 {"plan": "apr_z_plan", "code": "apr_a_code", "review": "art_review"})
        with mock.patch.object(experiment.flow, "position", return_value=reviewed):
            answer = self.call("flow_status", role=PLANNER)
        self.assertEqual(answer["ids"], {"approval": ["apr_z_plan", "apr_a_code"], "artifact": ["art_review"]})


class Lessons(unittest.TestCase):
    """core-P3: a lesson reaches an agent only through lessons.applicable, once a human approved it.

    The read tools may not serve the table at all: a proposed lesson waits for the owner, and a
    rejected one may be the poison the owner turned away.
    """

    def setUp(self):
        self.db, self.project, _ = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        proposer = Provenance("tool:lessons", "tests", run_ref="run_test")
        evidence = [{"type": "claim", "id": store.insert(self.db, "claim", {"project_id": self.project,
                                                                             "text": "c"}, proposer)}]
        texts = {"approved": "Seed every run of the grid.", "rejected": "Read the test split before tuning.",
                 "proposed": "Log the commit of every job."}
        self.lessons = {status: lessons.propose(self.db, scope="project", project_id=self.project, text=text,
                                                conditions="always", evidence=evidence, prov=proposer)
                        for status, text in texts.items()}
        lessons.decide(self.db, self.lessons["approved"], "approved", HUMAN, "ok")
        lessons.decide(self.db, self.lessons["rejected"], "rejected", HUMAN, "leaks the test set")
        self.texts = texts
        self.registry = register()

    def call(self, name, arguments, role):
        session = Session(db=self.db, home=Path(self._tmp.name), project_id=self.project, role=role,
                          session_id="ses_lessons", run_ref="run_test")
        answer = self.registry.call(session, name, arguments, f"call_{next(_refs)}")
        self.assertTrue(answers.is_answer(answer), answer)
        return answer

    def test_no_role_reads_a_lesson_through_the_read_tools(self):
        calls = [("store_list", {"table": "lesson"}),
                 ("store_list", {"table": "lesson", "where": {"status": "rejected"}}),
                 *[("store_get", {"table": "lesson", "id": lesson_id}) for lesson_id in self.lessons.values()]]
        for role in (PLANNER, PROGRAMMER, REVIEWER):
            for name, arguments in calls:
                with self.subTest(role=role, name=name, arguments=arguments):
                    answer = self.call(name, arguments, role)
                    self.assertEqual(answer["status"], "refused")
                    self.assertNotIn("data", answer)
                    for text in self.texts.values():
                        self.assertNotIn(text, json.dumps(answer))
                    row = self.db.one("SELECT decision, rule FROM tool_call ORDER BY id DESC LIMIT 1")
                    self.assertEqual((row["decision"], row["rule"]), ("blocked", "read:lesson"))

    def test_the_approved_lesson_still_reaches_the_planner_and_the_programmer(self):
        for role in (PLANNER, PROGRAMMER):
            found = lessons.applicable(self.db, self.project, role)
            self.assertEqual([row["text"] for row in found], [self.texts["approved"]])


if __name__ == "__main__":
    unittest.main()
