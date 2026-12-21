"""Exercise the production guards in a disposable schema of an explicit test database.

STATUS: the PostgreSQL test runs only with AUDITPAPERS_TEST_DB_URL; without it, it is skipped,
as it is in the continuous integration, which starts no server. It was run once against a real
server, PostgreSQL 17 in a disposable container on 2026-12-20, and passed; it is not run again
on its own when a migration changes. It checks that every trigger the PostgreSQL migration files
create exists after ``migrate`` (tests-suite-G2), then tries a list of statements; the guards of
the newer tables are checked as present, not yet as firing. The reading of the trigger names
from the files runs everywhere. The charter record of migration 015 has a test of its own here:
a charter is signed in a schema, then its guards are tried. So has the internal review of
migration 016: a manuscript is built, read and its comment answered in a schema, then the guards
of the three tables are tried. So has the submission of migration 017: a keep-out list is
recorded, a build exported as a bundle and its submission recorded, then the guards are tried;
the release bundle of phase 12, which adds no table, is made and verified in the same schema.
"""

import math
import os
import re
import unittest
from uuid import uuid4

from _util import temp_home
from test_pilot import _run

from auditpapers.db import SQL_DIR, Database

_TRIGGER = re.compile(r"\bCREATE\s+(?:OR\s+REPLACE\s+)?TRIGGER\s+(\w+)", re.IGNORECASE)


def postgres_triggers() -> dict[str, str]:
    """Every trigger the PostgreSQL migrations create, and the file that creates it.

    No file drops a trigger for good: 003 drops metric_immutable and creates it again from its
    own definition, inside a DO block.
    """
    names: dict[str, str] = {}
    for path in sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / "postgres").glob("*.sql")):
        text = re.sub(r"--[^\n]*", "", path.read_text(encoding="utf-8"))
        for name in _TRIGGER.findall(text):
            names.setdefault(name, f"{path.parent.name}/{path.name}")
    return names


class PostgresTriggerNames(unittest.TestCase):
    def test_the_names_are_read_from_every_file_of_guards(self):
        files = set(postgres_triggers().values())
        for name in ("002_guards", "004_claim_evidence", "005_literature_guards", "007_agent_call_guards",
                     "008_lead_guards", "013_manuscript_guards", "014_state_guards", "015_charter_guards",
                     "016_internal_review_guards", "017_submission_guards"):
            with self.subTest(file=name):
                self.assertIn(f"postgres/{name}.sql", files)
        self.assertIn("audit_log_append_only", postgres_triggers())
        self.assertEqual(postgres_triggers()["metric_immutable"], "postgres/002_guards.sql")


@unittest.skipUnless(os.environ.get("AUDITPAPERS_TEST_DB_URL"), "no PostgreSQL test URL")
class PostgresStorage(unittest.TestCase):
    def test_migrations_guards_and_metric_precision(self):
        from psycopg.errors import RaiseException
        from psycopg.sql import SQL, Identifier

        db = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
        self.addCleanup(db.close)
        self.assertEqual(db.dialect, "postgres")
        schema_name = "audit_test_" + uuid4().hex
        schema = Identifier(schema_name)
        db._conn.execute(SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(db._conn.execute, SQL("DROP SCHEMA {} CASCADE").format(schema))
        db._conn.execute(SQL("SET search_path TO {}").format(schema))
        self.assertTrue(db.migrate())
        self.assertEqual(db.migrate(), [])
        # tests-suite-G2: every trigger of the migration files is in the database, the newer ones too.
        present = {row["tgname"] for row in db.query(
            "SELECT t.tgname FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = ? AND NOT t.tgisinternal",
            (schema_name,))}
        missing = {name: file for name, file in postgres_triggers().items() if name not in present}
        self.assertEqual(missing, {})
        with temp_home() as tmp:
            _, result = _run(tmp, db=db)
            run = result.runs[0]
            metric = db.one("SELECT value FROM metric WHERE id = ?", (run["metric_ids"]["mse"],))
            self.assertEqual(metric["value"], run["metrics"]["mse"])
            self.assertTrue(math.isfinite(metric["value"]))
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from auditpapers import audit

        # Keep the first insert uncommitted long enough for competing writers to read the head.
        db.execute("CREATE FUNCTION delay_append() RETURNS trigger AS $$ "
                   "BEGIN PERFORM pg_sleep(0.12); RETURN NEW; END; $$ LANGUAGE plpgsql")
        db.execute("CREATE TRIGGER delay_append BEFORE INSERT ON audit_log "
                   "FOR EACH ROW EXECUTE FUNCTION delay_append()")
        ready = Barrier(4)
        def append_entry(number):
            writer = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
            try:
                writer._conn.execute(SQL("SET search_path TO {}").format(schema))
                ready.wait(timeout=10)
                return audit.append(writer, actor="tool:test", action="sample", subject_type="run",
                                    subject_id=str(number))
            finally:
                writer.close()
        with ThreadPoolExecutor(max_workers=4) as workers:
            self.assertEqual(len(set(workers.map(append_entry, range(4)))), 4)
        self.assertEqual(audit.verify(db), (True, None))

        for statement in (
            "UPDATE metric SET value = value",
            "DELETE FROM metric",
            "UPDATE artifact SET sha256 = sha256",
            "UPDATE claim SET text = text",
            "UPDATE claim SET kind = kind",
            "UPDATE claim SET cell_id = cell_id",
            "UPDATE run SET config_json = config_json",
            "UPDATE run SET plan_key = plan_key",
            # migration 014: one-way states and the tables that were left open
            "UPDATE run SET actor = actor",
            "UPDATE run SET status = 'running' WHERE status <> 'running'",
            "DELETE FROM run",
            "UPDATE analysis SET kind = kind",
            "DELETE FROM analysis",
            "DELETE FROM dependency",
            "UPDATE dataset SET sha256 = sha256",
            "UPDATE protocol SET signed = signed",
            "UPDATE experiment SET name = name",
            "UPDATE model SET role = role",
            # migration 014: no row names a row of another project; level 4 of a citation is a judgment
            ("INSERT INTO metric (id, project_id, run_id, predictions_artifact_id, name, value, scale, n_obs, "
             "formula_ref, formula_sha256, actor, source, created_at) SELECT 'met_scope', 'prj_elsewhere', run_id, "
             "predictions_artifact_id, name, value, scale, n_obs, formula_ref, formula_sha256, actor, source, "
             "created_at FROM metric LIMIT 1"),
            ("INSERT INTO citation_check (id, project_id, claim_passage_id, level, outcome, method, details_json, "
             "actor, source, created_at) VALUES ('chk_level', 'prj_elsewhere', 'cps_x', 4, 'pass', "
             "'exact-substring', '{}', 'tool:citations', 'tests', '2026-12-15T00:00:00.000Z')"),
            "DELETE FROM audit_log",
            "UPDATE audit_log SET action = action",
        ):
            with self.subTest(statement=statement), self.assertRaises(RaiseException):
                db.execute(statement)

    def test_a_signed_charter_is_a_row_that_stays_as_it_was_signed(self):
        """Migration 015 on PostgreSQL: the same acts as tests/test_article_charter.py tries on SQLite."""
        from pathlib import Path

        import yaml
        from psycopg.errors import RaiseException
        from psycopg.sql import SQL, Identifier
        from test_charter import complete

        from auditpapers import charter, signing
        from auditpapers.provenance import Provenance

        db = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
        self.addCleanup(db.close)
        schema = Identifier("audit_test_" + uuid4().hex)
        db._conn.execute(SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(db._conn.execute, SQL("DROP SCHEMA {} CASCADE").format(schema))
        db._conn.execute(SQL("SET search_path TO {}").format(schema))
        db.migrate()
        owner = Provenance("human:owner", "tests")
        with temp_home() as tmp:
            folder = Path(tmp) / "charter"
            folder.mkdir()
            (folder / charter.FILE_NAME).write_text(yaml.safe_dump(complete()), encoding="utf-8")
            shown = charter.load(folder)
            out = signing.sign(db, folder, owner, shown_sha256=shown.sha256, contract="charter")
            self.assertEqual((out["already"], out["charter_recorded"]), (False, True))
            again = signing.sign(db, folder, owner, shown_sha256=shown.sha256, contract="charter")
            self.assertEqual((again["already"], again["decision_recorded"], again["charter_recorded"]),
                             (True, True, False))
        (row,) = db.query("SELECT * FROM charter")
        self.assertEqual((row["sha256"], row["decision_id"]), (shown.sha256, out["decision_id"]))
        found = charter.in_force(db, out["project_id"])
        self.assertEqual((found["article_type"], found["body"], found["signed_by"]),
                         ("reproduction", shown.body, "human:owner"))
        copy = ("INSERT INTO charter (id, project_id, name, version, sha256, article_type, body_json, decision_id, "
                "actor, source, created_at) SELECT 'chr_copy', {project}, {name}, version, repeat('b', 64), "
                "article_type, body_json, decision_id, actor, source, created_at FROM charter LIMIT 1")
        for statement in (
            "UPDATE charter SET article_type = article_type",
            "UPDATE charter SET body_json = body_json",
            "DELETE FROM charter",
            "TRUNCATE charter",
            copy.format(project="project_id", name="name"),          # not the hash its decision signed
            copy.format(project="project_id", name="'another'"),     # not the name its decision signed
        ):
            with self.subTest(statement=statement), self.assertRaises(RaiseException):
                db.execute(statement)
        self.assertEqual(len(db.query("SELECT id FROM charter")), 1)

    def test_a_reading_its_comment_and_its_answer_stay_as_they_were_recorded(self):
        """Migration 016 on PostgreSQL: the same acts as tests/test_manuscript_review.py tries on SQLite."""
        from psycopg.errors import Error, RaiseException
        from psycopg.sql import SQL, Identifier
        from test_manuscript import OUTLINE

        from auditpapers import approvals, manuscript, manuscript_build, store
        from auditpapers import manuscript_review as review
        from auditpapers.provenance import Provenance

        db = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
        self.addCleanup(db.close)
        schema = Identifier("audit_test_" + uuid4().hex)
        db._conn.execute(SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(db._conn.execute, SQL("DROP SCHEMA {} CASCADE").format(schema))
        db._conn.execute(SQL("SET search_path TO {}").format(schema))
        db.migrate()
        owner = Provenance("human:owner", "tests")
        project = store.ensure_project(db, "alpha", owner)
        paper = manuscript.create(db, project, "article", owner)
        asked = manuscript.record_outline(db, project, paper, OUTLINE, owner)
        approvals.decide(db, asked["approval"], verdict="approved", prov=owner, review_seconds=1.0)
        statement = manuscript.add_statement(db, project, paper, "results", "A sentence of the owner.", [],
                                             owner)["statement"]
        with temp_home() as tmp:
            build = manuscript_build.build(db, project, paper, tmp, owner)["build"]
        found = review.record_round(
            db, project, build, "statistician", provider="codex", model="default", family="openai", run_ref="run_pg",
            answer={"summary": "One remark.", "comments": [
                {"severity": "minor", "target_kind": "statement", "target": statement, "comment": "Unclear.",
                 "resolve_by": "Say it plainly.", "failure_scenario": "A reader takes it two ways."},
                {"severity": "minor", "target_kind": "section", "target": "appendix", "comment": "Missing.",
                 "resolve_by": "Add it.", "failure_scenario": "A reader looks for it."}]})
        self.assertEqual((len(found["comments"]), len(found["refused"])), (1, 1))
        review.resolve(db, project, found["comments"][0], "limitation", "Said as a limit.", owner, statement=statement)
        state = review.state(db, project, paper)
        self.assertEqual((state["rounds"], state["comments"], state["open"], state["closed"]), (1, 1, [], False))
        with self.assertRaises(review.ReviewError):
            review.record_round(db, project, build, "statistician", provider="codex", model="default",
                                family="openai", run_ref="run_pg", answer={"summary": "Again.", "comments": []})
        reading = ("INSERT INTO manuscript_review (id, project_id, manuscript_id, build_id, profile, provider, model, "
                   "family, summary, refused_json, actor, source, run_ref, created_at) SELECT {id}, project_id, "
                   "manuscript_id, build_id, {profile}, provider, model, {family}, summary, refused_json, {actor}, "
                   "source, run_ref, created_at FROM manuscript_review LIMIT 1")
        comment = ("INSERT INTO review_comment (id, project_id, manuscript_id, build_id, review_id, severity, "
                   "target_kind, target_id, text, resolve_by, failure_scenario, actor, source, run_ref, created_at) "
                   "SELECT {id}, project_id, manuscript_id, build_id, review_id, {severity}, {kind}, target_id, text, "
                   "resolve_by, failure_scenario, actor, source, run_ref, created_at FROM review_comment LIMIT 1")
        answer = ("INSERT INTO comment_resolution (id, project_id, comment_id, resolution, reason, statement_id, actor, "
                  "source, created_at) SELECT {id}, project_id, comment_id, {resolution}, reason, {statement}, {actor}, "
                  "source, created_at FROM comment_resolution LIMIT 1")
        for statement_sql in (
            "UPDATE manuscript_review SET summary = summary", "DELETE FROM manuscript_review",
            "UPDATE review_comment SET text = text", "DELETE FROM review_comment",
            "UPDATE comment_resolution SET reason = reason", "DELETE FROM comment_resolution",
            "TRUNCATE comment_resolution", "TRUNCATE review_comment CASCADE", "TRUNCATE manuscript_review CASCADE",
            reading.format(id="'mrv_a'", profile="'friend'", family="'google'", actor="actor"),
            comment.format(id="'cmt_a'", severity="'fatal'", kind="target_kind"),
            comment.format(id="'cmt_b'", severity="severity", kind="'figure'"),
            answer.format(id="'res_a'", resolution="'later'", statement="NULL", actor="actor"),
            answer.format(id="'res_b'", resolution="'rejected'", statement="statement_id", actor="actor"),
        ):
            with self.subTest(statement=statement_sql), self.assertRaises(RaiseException):
                db.execute(statement_sql)
        for statement_sql in (
            reading.format(id="'mrv_b'", profile="profile", family="family", actor="actor"),       # the judge read it
            reading.format(id="'mrv_c'", profile="'board'", family="'google'", actor="'agent:manuscript-reviewer'"),
            answer.format(id="'res_c'", resolution="'rejected'", statement="NULL", actor="'tool:manuscript'"),
        ):
            with self.subTest(statement=statement_sql), self.assertRaises(Error):
                db.execute(statement_sql)
        self.assertEqual([len(db.query(f"SELECT id FROM {table}")) for table in  # nosec B608
                          ("manuscript_review", "review_comment", "comment_resolution")], [1, 1, 1])

    def test_a_keep_out_list_a_bundle_and_the_owner_s_record_of_a_submission(self):
        """Migration 017 on PostgreSQL: the same acts as tests/test_submission.py tries on SQLite."""
        import datetime
        from pathlib import Path

        import yaml
        from psycopg.errors import Error, RaiseException
        from psycopg.sql import SQL, Identifier
        from test_charter import complete
        from test_manuscript import OUTLINE

        from auditpapers import (
            approvals,
            charter,
            keepout,
            manuscript,
            manuscript_build,
            release,
            signing,
            submission,
        )
        from auditpapers import manuscript_review as review
        from auditpapers.provenance import Provenance

        db = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
        self.addCleanup(db.close)
        schema = Identifier("audit_test_" + uuid4().hex)
        db._conn.execute(SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(db._conn.execute, SQL("DROP SCHEMA {} CASCADE").format(schema))
        db._conn.execute(SQL("SET search_path TO {}").format(schema))
        db.migrate()
        owner = Provenance("human:owner", "tests")
        today = datetime.date.today().isoformat()
        with temp_home() as tmp:
            home = Path(tmp) / "home"
            folder = Path(tmp) / "charter"
            home.mkdir()
            folder.mkdir()
            (folder / charter.FILE_NAME).write_text(yaml.safe_dump(complete()), encoding="utf-8")
            project = signing.sign(db, folder, owner, shown_sha256=charter.load(folder).sha256,
                                   contract="charter")["project_id"]
            paper = manuscript.create(db, project, "article", owner)
            asked = manuscript.record_outline(db, project, paper, OUTLINE, owner)
            approvals.decide(db, asked["approval"], verdict="approved", prov=owner, review_seconds=1.0)
            manuscript.add_statement(db, project, paper, "results", "A sentence of the owner.", [], owner)
            with self.assertRaises(manuscript_build.BuildError):         # an article with no list is not built
                manuscript_build.build(db, project, paper, home, owner)
            listed = Path(tmp) / "keep-out.txt"
            listed.write_text("Kestrel\n", encoding="utf-8")
            first = keepout.record(db, project, listed, home, owner)
            self.assertEqual((first["terms"], keepout.record(db, project, listed, home, owner)["already"]), (1, True))
            self.assertEqual(keepout.terms(db, project, home)[0], ("Kestrel",))
            built = manuscript_build.build(db, project, paper, home, owner)
            approvals.decide(db, built["approval"], verdict="approved", prov=owner, review_seconds=1.0)
            for profile in review.REQUIRED:
                for family in ("openai", "google") if profile == review.BOARD else ("openai",):
                    review.record_round(db, project, built["build"], profile, provider="codex", model="default",
                                        family=family, run_ref="run_pg", answer={"summary": "Read.", "comments": []})
            self.assertEqual(submission.checklist(db, project, paper, home)["failed"], [])
            bundle = submission.bundle(db, project, paper, home, owner)
            self.assertEqual(submission.bundle(db, project, paper, home, owner)["bundle"], bundle["bundle"])
            recorded = submission.record(db, project, bundle["bundle"], today, home, owner, reference="paper 1")
            with self.assertRaises(submission.SubmissionError):
                submission.record(db, project, bundle["bundle"], today, home, owner)
            made = release.make(db, project, home, owner)          # phase 12: no migration, the same tables
            self.assertEqual((made["already"], made["counts"]["builds"], made["counts"]["submissions"]),
                             (False, 1, 1))
            self.assertEqual(release.verify(db, project, made["release"], home), [])
            self.assertEqual(release.make(db, project, home, owner)["release"], made["release"])
            self.assertEqual(release.newest(db, project)["id"], made["release"])
        state = submission.state(db, project)
        self.assertEqual(([row["id"] for row in state["holding"]], state["closed"]), ([recorded["submission"]], True))
        copy = ("INSERT INTO venue_submission (id, project_id, manuscript_id, build_id, tex_sha256, bundle_id, "
                "bundle_sha256, venue, submitted_on, actor, source, created_at) SELECT {id}, project_id, "
                "manuscript_id, build_id, {tex}, {bundle}, {sha}, venue, submitted_on, {actor}, source, created_at "
                "FROM venue_submission LIMIT 1")
        for statement in (
            "UPDATE keep_out_list SET terms = terms", "DELETE FROM keep_out_list", "TRUNCATE keep_out_list",
            "UPDATE venue_submission SET venue = venue", "DELETE FROM venue_submission", "TRUNCATE venue_submission",
            copy.format(id="'vsb_a'", tex="repeat('b', 64)", bundle="bundle_id", sha="bundle_sha256", actor="actor"),
            copy.format(id="'vsb_b'", tex="tex_sha256", bundle="bundle_id", sha="repeat('b', 64)", actor="actor"),
        ):
            with self.subTest(statement=statement), self.assertRaises(RaiseException):
                db.execute(statement)
        for statement in (
            copy.format(id="'vsb_c'", tex="tex_sha256", bundle="bundle_id", sha="bundle_sha256", actor="actor"),
            copy.format(id="'vsb_d'", tex="tex_sha256", bundle="'art_nothing'", sha="bundle_sha256", actor="actor"),
            ("INSERT INTO keep_out_list (id, project_id, sha256, uri, terms, actor, source, created_at) "
             "SELECT 'kol_a', project_id, sha256, uri, terms, 'tool:submission', source, created_at FROM keep_out_list"),
        ):
            with self.subTest(statement=statement), self.assertRaises(Error):
                db.execute(statement)
        self.assertEqual([len(db.query(f"SELECT id FROM {table}")) for table in  # nosec B608
                          ("keep_out_list", "venue_submission")], [1, 1])
