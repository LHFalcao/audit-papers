"""Every update and delete guard of the SQLite migrations fires (tests-suite-P2).

The guards are the database's half of the rule that evidence is append-only. Each one is
named below, so a guard deleted from its migration, or lost when a table is rebuilt, fails
here. Each one is then tried alone: every other trigger is set aside, one row is written in
each table around every other rule, and the statement the guard exists for must be refused
with the guard's own message, while the row stays as it was. A guard with no WHEN clause is
tried on every column it covers; a guard with one is tried on the case it is written for.

STATUS: run on SQLite. The PostgreSQL guards are in test_postgres, which needs a server.
"""
import re
import sqlite3
import unittest

from _util import memory_db

# The update and delete guards of the SQLite migrations, by name. A new guard is added here.
_NAMES = """
analysis_no_delete analysis_no_update approval_bundle_immutable approval_decided_on_record
approval_decided_once approval_no_delete approval_request_immutable approval_state_machine
approval_event_no_delete approval_event_no_update artifact_immutable artifact_no_delete
artifact_stale_one_way audit_log_no_delete audit_log_no_update binding_no_delete binding_no_update
budget_no_delete budget_no_update charter_no_delete charter_no_update citation_check_no_delete
citation_check_no_update
claim_cell_immutable claim_kind_immutable claim_no_delete claim_scope_update claim_stale_one_way
claim_text_immutable claim_evidence_immutable claim_evidence_no_delete claim_passage_no_delete
claim_passage_no_update comment_resolution_no_delete comment_resolution_no_update cost_entry_no_delete
cost_entry_no_update dataset_no_delete dataset_no_update
decision_no_delete decision_no_update dependency_no_delete dependency_no_update document_no_delete
document_no_update experiment_no_delete experiment_no_update
idea_basis_no_delete idea_basis_no_update idea_no_delete idea_no_update extraction_no_delete extraction_no_update
keep_out_list_no_delete keep_out_list_no_update
lead_no_delete lead_no_update lead_resolution_no_delete lead_resolution_no_update
lesson_decided_on_record lesson_decided_once lesson_no_delete lesson_provenance_immutable
lesson_status_one_way lesson_supersedes_scope_update lesson_text_immutable lesson_tombstone_no_delete
lesson_tombstone_no_update manuscript_no_delete manuscript_no_update manuscript_build_frozen
manuscript_build_no_delete manuscript_build_stale_one_way manuscript_build_binding_no_delete
manuscript_build_binding_no_update manuscript_outline_no_delete manuscript_outline_no_update
manuscript_review_no_delete manuscript_review_no_update
manuscript_section_no_delete manuscript_section_no_update metric_immutable metric_no_delete
metric_status_one_way model_no_delete model_no_update observation_no_delete observation_no_update
paper_no_delete paper_no_update passage_no_delete passage_no_update protocol_no_delete
protocol_no_update queue_item_identity_immutable queue_item_no_delete response_decision_no_delete
response_decision_no_update response_item_no_delete response_item_no_update resubmission_no_delete
resubmission_no_update review_comment_no_delete
review_comment_no_update review_count_no_delete review_count_no_update review_received_no_delete
review_received_no_update run_ended_stays_ended
run_identity_immutable run_no_delete run_plan_key_immutable run_provenance_immutable
screening_decision_no_delete screening_decision_no_update search_hit_no_delete search_hit_no_update
search_run_no_delete search_run_no_update statement_no_delete statement_stale_one_way
statement_text_immutable submission_identity_immutable submission_no_delete task_no_delete
task_no_update tool_call_no_delete tool_call_no_update venue_submission_no_delete
venue_submission_no_update
"""
GUARDS = frozenset(_NAMES.split())

# The columns each guard of a row's identity covers. A column dropped from a guard fails here.
COLUMNS = {
    "approval_bundle_immutable": ("id project_id gate action subject_type subject_id bundle_json "
        "bundle_sha256 max_budget_usd protocol_sha256 requested_by "
        "idempotency_key created_at"),
    "approval_request_immutable": "estimated_cost_usd actor source run_ref",
    "artifact_immutable": ("id project_id run_id kind uri sha256 format bytes actor source run_ref "
        "created_at"),
    "claim_cell_immutable": "cell_id",
    "claim_kind_immutable": "kind",
    "claim_text_immutable": "id project_id text actor source created_at",
    "lesson_provenance_immutable": "run_ref",
    "lesson_text_immutable": ("id scope project_id text conditions evidence_json version fingerprint "
        "actor source created_at"),
    "manuscript_build_frozen": ("id project_id manuscript_id outline_id tex_uri tex_sha256 bib_uri "
        "bib_sha256 made_from_json made_from_sha256 actor source run_ref "
        "created_at"),
    "metric_immutable": ("id project_id run_id predictions_artifact_id name value scale n_obs "
        "formula_ref formula_sha256 supersedes_id actor source run_ref "
        "created_at"),
    "queue_item_identity_immutable": "id project_id approval_id actor source run_ref created_at",
    "run_identity_immutable": ("id project_id experiment_id model_id dataset_id seed config_json "
        "config_sha256 code_commit code_tree_sha256 code_dirty env_json "
        "executor started_at created_at"),
    "run_plan_key_immutable": "plan_key",
    "run_provenance_immutable": "actor source run_ref",
    "statement_text_immutable": ("id project_id manuscript_id section_id position text supersedes_id "
        "withdrawn actor source run_ref created_at"),
    "submission_identity_immutable": ("id project_id approval_id idempotency_key executor spec_sha256 actor "
        "source run_ref created_at"),
}

# A guard with a WHEN clause fires on one case: the row it needs (set before the guard is
# created) and the statement it must refuse.
CASES = {
    "approval_decided_on_record": ("UPDATE approval SET state = 'waiting'", "UPDATE approval SET state = 'approved'"),
    "approval_decided_once": ("UPDATE approval SET state = 'approved'", "UPDATE approval SET review_seconds = 5"),
    "approval_state_machine": ("UPDATE approval SET state = 'rejected'", "UPDATE approval SET state = 'approved'"),
    "artifact_stale_one_way": ("UPDATE artifact SET stale = 1", "UPDATE artifact SET stale = 0"),
    "claim_scope_update": ("UPDATE experiment SET project_id = 'prj_other'", "UPDATE claim SET experiment_id = 'x'"),
    "claim_stale_one_way": ("UPDATE claim SET stale = 1", "UPDATE claim SET stale = 0"),
    "lesson_decided_on_record": ("UPDATE lesson SET status = 'proposed'", "UPDATE lesson SET status = 'approved'"),
    "lesson_decided_once": ("UPDATE lesson SET status = 'approved'", "UPDATE lesson SET decided_by = 'agent:x'"),
    "lesson_status_one_way": ("UPDATE lesson SET status = 'rejected'", "UPDATE lesson SET status = 'approved'"),
    "lesson_supersedes_scope_update": ("UPDATE lesson SET project_id = 'x'",
                                       "UPDATE lesson SET supersedes_id = id, project_id = 'prj_other'"),
    "manuscript_build_stale_one_way": ("UPDATE manuscript_build SET stale = 0",
                                       "UPDATE manuscript_build SET stale_reason = 'y'"),
    "metric_status_one_way": ("UPDATE metric SET status = 'superseded'", "UPDATE metric SET status = 'current'"),
    "run_ended_stays_ended": ("UPDATE run SET status = 'completed'", "UPDATE run SET status = 'failed'"),
    "statement_stale_one_way": ("UPDATE statement SET stale = 0", "UPDATE statement SET stale_reason = 'y'"),
}

_HEAD = re.compile(r"CREATE\s+TRIGGER\s+(\w+)\s+BEFORE\s+(UPDATE|DELETE)(?:\s+OF\s+(.+?))?\s+ON\s+(\w+)(\s+WHEN\b)?",
                   re.IGNORECASE | re.DOTALL)
_MESSAGE = re.compile(r"RAISE\(ABORT,\s*'([^']*)'\)")


def guards(db) -> dict[str, dict]:
    """Each BEFORE UPDATE or BEFORE DELETE trigger: its event, columns, table, condition and message."""
    found = {}
    for row in db.query("SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"):
        head, _, body = row["sql"].partition("BEGIN")
        match = _HEAD.match(head.strip())
        if match:
            name, event, columns, table, when = match.groups()
            found[name] = {"event": event.upper(), "table": table, "when": bool(when), "sql": row["sql"],
                           "columns": [c.strip() for c in columns.split(",")] if columns else None,
                           "message": _MESSAGE.search(body).group(1)}
    return found


def _dummy(declared: str, second: bool = False):
    declared = (declared or "").upper()
    if any(word in declared for word in ("INT", "REAL", "NUM")):
        return 2 if second else 1
    return "y" if second else "x"


class EveryGuard(unittest.TestCase):
    def setUp(self):
        self.db = memory_db()
        self.guards = guards(self.db)
        triggers = self.db.query("SELECT name FROM sqlite_master WHERE type = 'trigger'")
        for row in triggers:
            self.db.execute(f"DROP TRIGGER {row['name']}")
        self.db.execute("PRAGMA foreign_keys = OFF")
        self.db.execute("PRAGMA ignore_check_constraints = ON")
        self.columns = {}
        for table in {guard["table"] for guard in self.guards.values()}:
            info = self.db.query(f"PRAGMA table_info({table})")
            self.columns[table] = {c["name"]: c["type"] for c in info}
            needed = [c for c in info if c["notnull"] or c["pk"]]
            self.db.execute(f"INSERT INTO {table} ({', '.join(c['name'] for c in needed)}) "  # nosec B608
                            f"VALUES ({', '.join('?' for _ in needed)})", [_dummy(c["type"]) for c in needed])

    def tearDown(self):
        self.db.close()

    def rows(self, table):
        return self.db.query(f"SELECT * FROM {table}")  # nosec B608 - a table of the catalog

    def refused(self, name, statement):
        guard = self.guards[name]
        before = self.rows(guard["table"])
        with self.assertRaisesRegex(sqlite3.IntegrityError, re.escape(guard["message"])):
            self.db.execute(statement)
        self.assertEqual(self.rows(guard["table"]), before)

    def test_every_guard_is_there(self):
        self.assertEqual(GUARDS - set(self.guards), set(), "a guard is missing from the migrations")
        self.assertEqual(set(self.guards) - GUARDS, set(), "a new guard: name it in GUARDS")
        covered = {name: " ".join(guard["columns"]) for name, guard in self.guards.items()
                   if guard["columns"] and not guard["when"]}
        self.assertEqual(covered, COLUMNS)
        conditional = {name for name, guard in self.guards.items() if guard["when"]}
        self.assertEqual(conditional, set(CASES), "a guard with a WHEN clause needs its case in CASES")

    def test_every_guard_refuses_what_it_is_written_for(self):
        for name, guard in sorted(self.guards.items()):
            table = guard["table"]
            with self.subTest(guard=name):
                if name in CASES:
                    setup, statement = CASES[name]
                    self.db.execute(setup)
                    self.db.execute(guard["sql"])
                    self.refused(name, statement)
                else:
                    self.db.execute(guard["sql"])
                    if guard["event"] == "DELETE":
                        self.refused(name, f"DELETE FROM {table}")  # nosec B608
                    else:
                        for column in guard["columns"] or list(self.columns[table]):
                            value = _dummy(self.columns[table][column], second=True)
                            self.refused(name, f"UPDATE {table} SET {column} = {value!r}")  # nosec B608
                self.db.execute(f"DROP TRIGGER {name}")

    def test_only_a_matching_decision_on_record_moves_an_approval(self):
        # approval_decided_on_record looks for a decision of this approval, this project, this
        # verdict, by the human named on the approval, on this bundle. A decision that differs in
        # any one of these must not move the approval; the one that matches must.
        self.db.execute("UPDATE approval SET state = 'waiting', bundle_sha256 = 'b'")
        self.db.execute("DELETE FROM decision")
        self.db.execute(self.guards["approval_decided_on_record"]["sql"])
        approval = self.rows("approval")[0]
        match = {"id": "dec", "project_id": approval["project_id"], "subject_type": "approval",
                 "subject_id": approval["id"], "subject_sha256": "b", "verdict": "approved",
                 "approval_id": approval["id"], "actor": "human:owner", "source": "cli",
                 "created_at": "x"}
        move = "UPDATE approval SET state = 'approved', decided_by = 'human:owner'"
        wrong = {"approval_id": "another approval", "project_id": "another project",
                 "verdict": "rejected", "actor": "human:someone else", "subject_sha256": "another bundle"}
        for column, value in wrong.items():
            with self.subTest(differs_in=column):
                self.db.execute("DELETE FROM decision")
                row = dict(match, **{column: value})
                self.db.execute(f"INSERT INTO decision ({', '.join(row)}) "  # nosec B608 - fixed columns
                                f"VALUES ({', '.join('?' for _ in row)})", list(row.values()))
                self.refused("approval_decided_on_record", move)
        self.db.execute("DELETE FROM decision")
        self.db.execute(f"INSERT INTO decision ({', '.join(match)}) "  # nosec B608 - fixed columns
                        f"VALUES ({', '.join('?' for _ in match)})", list(match.values()))
        self.db.execute(move)
        self.assertEqual(self.rows("approval")[0]["state"], "approved")

    def test_a_row_without_its_guard_can_be_changed(self):
        # The check above is not empty: with no guard, the same statements go through.
        self.db.execute("UPDATE decision SET verdict = 'forged'")
        self.db.execute("UPDATE claim SET text = 'forged'")
        self.db.execute("DELETE FROM metric")
        self.assertEqual(self.rows("decision")[0]["verdict"], "forged")
        self.assertEqual(self.rows("metric"), [])


if __name__ == "__main__":
    unittest.main()
