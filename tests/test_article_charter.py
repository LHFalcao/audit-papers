"""The signed charter is a record (ADR-061): what an article is, read from the database.

`charter sign` writes the body it signed beside the decision, or neither. The rows are append-only,
and the charter in force is the newest one of the project. A charter signed before this existed (a
valid lock, a decision, no row) is recorded when it is signed again; nothing is signed twice.
"""
import json
import sqlite3

import yaml
from click.testing import CliRunner
from test_charter import complete
from test_views_signing import OWNER, SOMEONE, Folder, signing

from auditpapers import charter, store
from auditpapers.cli import main
from auditpapers.provenance import PermissionDenied, Provenance

NAME = complete()["id"]


class Recorded(Folder):
    def sign(self, prov=OWNER):
        return signing().sign(self.db, self.folders["charter"], prov, shown_sha256=self.load("charter").sha256,
                              contract="charter")

    def rows(self):
        return self.db.query("SELECT * FROM charter ORDER BY created_at, id")

    def test_signing_records_the_body_signed_beside_its_decision(self):
        shown = self.load("charter")
        out = self.sign()
        (row,) = self.rows()
        project = self.db.one("SELECT id, name FROM project WHERE id = ?", (row["project_id"],))
        self.assertEqual(project["name"], NAME)
        self.assertEqual((row["name"], row["version"], row["sha256"], row["article_type"]),
                         (NAME, shown.body["version"], shown.sha256, "reproduction"))
        self.assertEqual(json.loads(row["body_json"]), shown.body)
        self.assertEqual((row["decision_id"], row["actor"]), (out["decision_id"], "human:owner"))
        self.assertTrue(out["charter_recorded"])

    def test_a_refused_signature_records_nothing(self):
        path = self.folders["charter"] / charter.FILE_NAME
        body = yaml.safe_load(path.read_text(encoding="utf-8"))
        body["venue"]["template"] = None
        path.write_text(yaml.safe_dump(body), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.sign()
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.db.query("SELECT id FROM decision"), [])

    def test_the_charter_in_force_is_the_newest_signed_one(self):
        self.assertIsNone(charter.in_force(self.db, "prj_none"))
        self.sign()
        project_id = self.rows()[0]["project_id"]
        first = charter.in_force(self.db, project_id)
        self.assertEqual((first["article_type"], first["phases"]), ("reproduction", charter.TRACKS["reproduction"]))
        self.assertEqual(first["body"], self.load("charter").body)
        path = self.folders["charter"] / charter.FILE_NAME
        path.write_text(yaml.safe_dump(complete(article_type="survey", version="0.2.0")), encoding="utf-8")
        self.sign()
        newest = charter.in_force(self.db, project_id)
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual((newest["version"], newest["article_type"], newest["phases"]),
                         ("0.2.0", "survey", charter.TRACKS["survey"]))
        self.assertEqual(newest["signed_by"], "human:owner")

    def test_a_row_cannot_be_changed_or_removed(self):
        self.sign()
        for statement in ("UPDATE charter SET article_type = 'survey'", "UPDATE charter SET body_json = '{}'",
                          "UPDATE charter SET sha256 = sha256", "DELETE FROM charter"):
            with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only", msg=statement):
                self.db.execute(statement)
        self.assertEqual(len(self.rows()), 1)

    def test_only_a_person_records_a_charter(self):
        self.sign()
        row = {key: value for key, value in self.rows()[0].items()
               if key in ("project_id", "name", "version", "article_type", "body_json", "decision_id")}
        for actor in ("tool:flow", "agent:planner"):
            with self.assertRaises(PermissionDenied):
                store.insert(self.db, "charter", {**row, "sha256": "a" * 64}, Provenance(actor, "tests", run_ref="r"))

    def test_a_row_names_the_decision_that_signed_this_body_in_this_project(self):
        self.sign()
        row = {key: value for key, value in self.rows()[0].items()
               if key in ("project_id", "name", "version", "sha256", "article_type", "body_json", "decision_id")}
        other = store.ensure_project(self.db, "another-article", OWNER)
        elsewhere = store.insert(self.db, "decision", {
            "project_id": other, "subject_type": "charter", "subject_id": "another-article",
            "subject_sha256": "b" * 64, "verdict": "approved", "rationale": "charter signed"}, OWNER)
        not_a_charter = store.insert(self.db, "decision", {
            "project_id": row["project_id"], "subject_type": "protocol", "subject_id": NAME,
            "subject_sha256": "b" * 64, "verdict": "approved", "rationale": "protocol signed"}, OWNER)
        rejected = store.insert(self.db, "decision", {
            "project_id": row["project_id"], "subject_type": "charter", "subject_id": NAME,
            "subject_sha256": "b" * 64, "verdict": "rejected", "rationale": "no"}, OWNER)
        misnamed = store.insert(self.db, "decision", {
            "project_id": other, "subject_type": "charter", "subject_id": NAME,
            "subject_sha256": "b" * 64, "verdict": "approved", "rationale": "charter signed"}, OWNER)
        signed, named = "the decision that signed this body", "the project it names"
        for change, why in (({"sha256": "b" * 64}, signed),                              # not the hash it signed
                            ({"sha256": "b" * 64, "decision_id": elsewhere}, signed),     # of another project
                            ({"sha256": "b" * 64, "decision_id": not_a_charter}, signed),  # on something else
                            ({"sha256": "b" * 64, "decision_id": rejected}, signed),      # not an approval
                            ({"sha256": "b" * 64, "project_id": other, "decision_id": misnamed}, named)):
            with self.assertRaisesRegex(sqlite3.IntegrityError, why, msg=str(change)):
                store.insert(self.db, "charter", {**row, **change}, OWNER)
        self.assertEqual(len(self.rows()), 1)

    def test_a_charter_signed_before_the_record_existed_is_recorded_when_signed_again(self):
        # As the code before ADR-061 left it: a lock, a decision, no row.
        shown = self.load("charter")
        project_id = store.ensure_project(self.db, NAME, OWNER)
        decision = store.insert(self.db, "decision", {
            "project_id": project_id, "subject_type": "charter", "subject_id": NAME,
            "subject_sha256": shown.sha256, "verdict": "approved", "rationale": "charter signed"}, OWNER)
        charter.sign(self.folders["charter"], "human:owner", expected_sha256=shown.sha256)
        lock = self.lock("charter").read_bytes()
        out = self.sign(SOMEONE)
        self.assertEqual((out["already"], out["charter_recorded"]), (True, True))
        (row,) = self.rows()
        self.assertEqual((row["decision_id"], row["sha256"], row["actor"]), (decision, shown.sha256, "human:someone-else"))
        self.assertEqual(self.lock("charter").read_bytes(), lock)
        self.assertEqual(len(self.db.query("SELECT id FROM decision")), 1)
        self.assertEqual(charter.in_force(self.db, project_id)["signed_by"], "human:owner")
        again = self.sign()
        self.assertEqual((again["already"], again["charter_recorded"]), (True, False))
        self.assertEqual(len(self.rows()), 1)

    def test_a_lock_with_no_decision_in_the_database_records_no_charter(self):
        shown = self.load("charter")
        charter.sign(self.folders["charter"], "human:owner", expected_sha256=shown.sha256)
        out = self.sign()
        self.assertEqual((out["already"], out["decision_recorded"], out["charter_recorded"]), (True, False, False))
        self.assertEqual(self.rows(), [])


class TheCommand(Folder):
    def run_cli(self, *words):
        import os
        from unittest import mock
        home = self.folders["charter"].parent / "home"
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(main, list(words))

    def test_signing_again_says_when_the_record_was_missing_and_is_made_now(self):
        from auditpapers.db import connect
        folder = str(self.folders["charter"])
        first = self.run_cli("charter", "sign", "--dir", folder, "--yes")
        self.assertEqual(first.exit_code, 0, first.output)
        again = self.run_cli("charter", "sign", "--dir", folder, "--yes")
        self.assertIn("nothing written", again.output)
        db = connect(f"sqlite:///{(self.folders['charter'].parent / 'home' / 'auditpapers.sqlite').as_posix()}")
        try:
            self.assertEqual(len(db.query("SELECT id FROM charter")), 1)
        finally:
            db.close()
