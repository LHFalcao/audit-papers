"""Submission of an article (phase 10): the checklist, the bundle, the owner's record that he submitted.

Code prepares and checks; it never submits. The checklist says of each item `passed`, `failed` or
`the owner's judgment`. A bundle is the files of one build, copied and checked again, made only
from the newest build when it is approved, reviewed and not stale. The submission is a row only a
person writes. The venue, the terms and the texts are made up.
"""
import datetime
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import HUMAN, agent, temp_home, tool
from test_charter import complete
from test_charter_venue import ASKED
from test_manuscript_review import Reviewing, comment, said

from auditpapers import charter, invalidation, keepout, signing, submission
from auditpapers.submission import FAILED, OWNERS, PASSED, SubmissionError

TODAY = datetime.date.today().isoformat()


class FailingCommit:
    """A connection whose COMMIT fails, as SQLite's does when a reader holds the file past the busy timeout."""

    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, *args):
        if sql == "COMMIT":
            raise sqlite3.OperationalError("database is locked")
        return self.conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self.conn, name)


class Submitting(Reviewing):
    """An article whose newest build is approved, was read by every required profile, and has a keep-out list."""

    def setUp(self):
        super().setUp()
        tmp = temp_home()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = Path(self.home)
        self.sign()
        self.list_terms("Kestrel")
        self.build = self.built(approved=True)
        self.read_by_all()

    def sign(self, version="0.1.0", **venue):
        body = complete(id="alpha", version=version)
        body["venue"] = {**body["venue"], "page_limit": 9, "requirements": [ASKED], **venue}
        folder = self.root / "charter"
        folder.mkdir(exist_ok=True)
        (folder / charter.FILE_NAME).write_text(yaml.safe_dump(body), encoding="utf-8")
        signing.sign(self.db, folder, HUMAN, shown_sha256=charter.load(folder).sha256, contract="charter")
        return body

    def list_terms(self, *terms):
        path = self.root / "keep-out.txt"
        path.write_text("".join(f"{term}\n" for term in terms), encoding="utf-8")
        return keepout.record(self.db, self.alpha, path, self.home, HUMAN)

    def checklist(self):
        found = submission.checklist(self.db, self.alpha, self.paper, self.home)
        return found, {item["key"]: item for item in found["items"]}

    def bundle(self, prov=HUMAN):
        return submission.bundle(self.db, self.alpha, self.paper, self.home, prov)

    def submitted(self, bundle, on=TODAY, prov=HUMAN, **more):
        return submission.record(self.db, self.alpha, bundle, on, self.home, prov, **more)

    def packages(self):
        return self.db.one("SELECT COUNT(*) AS n FROM artifact WHERE kind = 'package'")["n"]

    def file_of(self, name="main.tex"):
        column = "tex_uri" if name == "main.tex" else "bib_uri"
        return self.home / self.db.one(f"SELECT {column} AS uri FROM manuscript_build WHERE id = ?",  # nosec B608
                                       (self.build,))["uri"]


class TheChecklist(Submitting):
    def test_code_passes_what_it_can_check_and_leaves_the_rest_to_the_owner(self):
        found, items = self.checklist()
        self.assertEqual((found["build"], found["failed"]), (self.build, []))
        for key in ("build", "files", "review", "keep_out", "hygiene", "ai_statement", "template_named"):
            self.assertEqual(items[key]["state"], PASSED, key)
        for key in ("template_followed", "ai_policy", "ai_footnote", "page_limit", "requirement_1"):
            self.assertEqual(items[key]["state"], OWNERS, key)
        self.assertEqual({item["state"] for item in found["items"]} - {PASSED, OWNERS}, set())
        self.assertIn("the internal review is closed: every required profile read a build", items["review"]["what"])

    def test_the_policy_on_ai_and_what_the_venue_asks_are_shown_as_they_were_quoted(self):
        _, items = self.checklist()
        venue = complete()["venue"]
        self.assertIn(venue["ai_policy"]["quoted_text"], items["ai_policy"]["what"])
        self.assertIn(venue["ai_policy"]["url"], items["ai_policy"]["what"])
        self.assertIn(venue["template"], items["template_named"]["what"])
        self.assertIn("9 pages", items["page_limit"]["what"])
        self.assertIn("not checked: no PDF is made here", items["page_limit"]["what"])
        for shown in ASKED.values():
            self.assertIn(shown, items["requirement_1"]["what"])

    def test_a_charter_that_states_no_limit_and_no_requirement_says_so(self):
        self.sign("0.2.0", page_limit=None, requirements=[])
        _, items = self.checklist()
        self.assertIn("states no page limit", items["page_limit"]["what"])
        self.assertNotIn("requirement_1", items)

    def test_a_build_not_approved_or_stale_fails(self):
        self.state("One more sentence of the owner.", section="introduction")
        newer = self.built()
        found, items = self.checklist()
        self.assertEqual((found["build"], items["build"]["state"]), (newer, FAILED))
        self.assertIn("not approved at gate 4", items["build"]["what"])
        self.assertIn("build", found["failed"])

    def test_a_review_that_is_not_closed_fails(self):
        self.read("language_editor", answer=said(comment("statement", self.first)))
        found, items = self.checklist()
        self.assertEqual(items["review"]["state"], FAILED)
        self.assertIn("1 comment(s) wait", items["review"]["what"])
        self.assertEqual(found["failed"], ["review"])

    def test_a_file_changed_after_the_build_fails(self):
        with self.file_of().open("a", encoding="utf-8") as handle:
            handle.write("% a line added by hand\n")
        _, items = self.checklist()
        self.assertEqual(items["files"]["state"], FAILED)
        self.assertIn("changed after the build", items["files"]["what"])

    def test_a_term_listed_after_the_build_fails_and_is_not_repeated(self):
        self.list_terms("Kestrel", "error")
        _, items = self.checklist()
        self.assertEqual(items["keep_out"]["state"], FAILED)
        self.assertIn("main.tex", items["keep_out"]["what"])
        self.assertNotIn("'error'", items["keep_out"]["what"])
        self.assertIn("another list", items["keep_out"]["what"])      # the build was checked against another

    def test_a_manuscript_with_no_build_has_one_failed_item(self):
        from auditpapers import manuscript
        other = manuscript.create(self.db, self.alpha, "letter", HUMAN)
        found = submission.checklist(self.db, self.alpha, other, self.home)
        self.assertEqual((found["build"], found["failed"]), (None, ["build"]))

    def test_a_project_that_is_not_an_article_has_no_checklist(self):
        with self.assertRaisesRegex(SubmissionError, "is not an article"):
            submission.checklist(self.db, self.beta, self.paper, self.home)


class TheBundle(Submitting):
    def test_it_is_the_files_of_the_build_and_nothing_else_recorded_as_a_package(self):
        found = self.bundle()
        folder = Path(found["folder"])
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["main.tex", "references.bib"])
        for name in ("main.tex", "references.bib"):
            self.assertEqual((folder / name).read_bytes(), self.file_of(name).read_bytes())
        row = self.db.one("SELECT * FROM artifact WHERE id = ?", (found["bundle"],))
        self.assertEqual((row["kind"], row["sha256"], row["stale"], row["actor"]),
                         ("package", found["sha256"], 0, "tool:submission"))
        self.assertEqual(self.home / row["uri"], folder)
        self.assertEqual(submission.bundle_hash(folder), found["sha256"])
        self.assertEqual((found["build"], found["already"]), (self.build, False))
        self.assertEqual([listed["build"] for listed in submission.bundles(self.db, self.alpha)
                          if listed["bundle"] == found["bundle"]], [self.build])

    def test_a_second_export_of_the_same_build_gives_the_same_bundle(self):
        first, again = self.bundle(), self.bundle()
        self.assertEqual((again["bundle"], again["already"]), (first["bundle"], True))
        self.assertEqual(self.packages(), 1)

    def test_any_failed_item_stops_the_export_and_nothing_is_written(self):
        self.read("language_editor", answer=said(comment("statement", self.first)))
        with self.assertRaisesRegex(SubmissionError, "review"):
            self.bundle()
        self.assertEqual(self.packages(), 0)
        self.assertFalse((self.home / submission.FOLDER).exists())

    def test_a_failed_commit_removes_the_new_folder_and_keeps_the_earlier_bundle(self):
        """Final review R-0823: a bundle whose COMMIT failed left its folder on disk, named by no row."""
        earlier = Path(self.bundle()["folder"])
        (earlier / "notes.txt").write_text("added later\n", encoding="utf-8")   # it no longer holds: a new one is made
        with mock.patch.object(self.db, "_conn", FailingCommit(self.db._conn)), \
                self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
            self.bundle()
        self.assertEqual(self.packages(), 1)
        self.assertEqual(sorted(earlier.parent.iterdir()), [earlier])
        self.assertTrue((earlier / "main.tex").is_file())

    def test_a_keep_out_term_or_a_hygiene_finding_in_a_file_stops_it(self):
        self.list_terms("error")
        with self.assertRaisesRegex(SubmissionError, "keep_out"):
            self.bundle()
        self.list_terms("Kestrel")
        text = self.file_of("references.bib")
        text.write_text(text.read_text(encoding="utf-8") + "% contact a.person" + "@university.example.net\n",
                        encoding="utf-8")
        with self.assertRaisesRegex(SubmissionError, "files"):          # changed after the build: caught first
            self.bundle()
        self.assertEqual(self.packages(), 0)

    def test_the_hygiene_check_reads_every_file(self):
        _, items = self.checklist()
        self.assertEqual(items["hygiene"]["state"], PASSED)
        line = "% contact a.person" + "@university.example.net\n"
        self.assertEqual(submission.file_findings({"references.bib": "@misc{a}\n" + line}, ()),
                         {"hygiene": ["references.bib, line 2: an e-mail address"], "keep_out": []})
        self.assertEqual(submission.file_findings({"main.tex": "On the Kestrel cluster.\nKestrel again.\n"},
                                                  ("Kestrel",)),
                         {"hygiene": [], "keep_out": ["main.tex, line 1", "main.tex, line 2"]})

    def test_an_agent_does_not_export_and_a_project_that_is_not_an_article_has_no_bundle(self):
        with self.assertRaisesRegex(SubmissionError, "a person or a tool"):
            self.bundle(agent("agent:writer"))
        with self.assertRaisesRegex(SubmissionError, "is not an article"):
            submission.bundle(self.db, self.beta, self.paper, self.home, HUMAN)

    def test_a_bundle_goes_stale_with_its_build(self):
        found = self.bundle()
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        self.assertEqual(self.db.one("SELECT stale FROM artifact WHERE id = ?", (found["bundle"],))["stale"], 1)


class TheOwnerSRecord(Submitting):
    def test_the_owner_records_that_he_submitted_one_bundle(self):
        bundle = self.bundle()
        found = self.submitted(bundle["bundle"], reference="paper 1234")
        (row,) = self.db.query("SELECT * FROM venue_submission")
        self.assertEqual((row["id"], row["build_id"], row["bundle_id"], row["bundle_sha256"], row["submitted_on"],
                          row["reference"], row["actor"]),
                         (found["submission"], self.build, bundle["bundle"], bundle["sha256"], TODAY, "paper 1234",
                          "human:owner"))
        self.assertEqual(row["venue"], complete()["venue"]["name"])
        self.assertEqual(row["tex_sha256"], self.db.one("SELECT tex_sha256 FROM manuscript_build WHERE id = ?",
                                                        (self.build,))["tex_sha256"])

    def test_only_a_person_records_it_and_once_for_a_bundle(self):
        bundle = self.bundle()["bundle"]
        for prov in (agent("agent:writer"), tool(name="tool:submission")):
            with self.subTest(actor=prov.actor), self.assertRaises((SubmissionError, PermissionError)):
                self.submitted(bundle, prov=prov)
        self.submitted(bundle)
        with self.assertRaisesRegex(SubmissionError, "already recorded as submitted"):
            self.submitted(bundle)
        self.assertEqual(self.count("venue_submission"), 1)

    def test_the_day_is_a_day_that_has_come(self):
        bundle = self.bundle()["bundle"]
        tomorrow = (datetime.date.today() + datetime.timedelta(days=2)).isoformat()
        for day, why in (("21/12/2026", "YYYY-MM-DD"), ("2026-13-01", "YYYY-MM-DD"), (tomorrow, "has not come")):
            with self.subTest(day=day), self.assertRaisesRegex(SubmissionError, why):
                self.submitted(bundle, on=day)
        self.assertEqual(self.count("venue_submission"), 0)

    def test_what_is_recorded_is_a_bundle_that_still_holds(self):
        bundle = self.bundle()
        with self.assertRaisesRegex(SubmissionError, "is not a bundle of this project"):
            self.submitted("art_nothing")
        with (Path(bundle["folder"]) / "main.tex").open("a", encoding="utf-8") as handle:
            handle.write("% changed by hand\n")
        with self.assertRaisesRegex(SubmissionError, "is not the bundle that was exported"):
            self.submitted(bundle["bundle"])
        self.assertEqual(self.count("venue_submission"), 0)

    def test_a_bundle_whose_build_went_stale_is_not_recorded(self):
        bundle = self.bundle()["bundle"]
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        with self.assertRaisesRegex(SubmissionError, "stale"):
            self.submitted(bundle)

    def test_the_database_keeps_the_record(self):
        bundle = self.bundle()
        self.submitted(bundle["bundle"])
        for sql in ("UPDATE venue_submission SET venue = venue", "DELETE FROM venue_submission"):
            with self.subTest(sql=sql), self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                self.db.execute(sql)
        first = self.build
        self.state("One more sentence of the owner.", section="introduction")
        self.build = self.built(approved=True)
        self.read_by_all()
        other = self.bundle()
        self.assertNotEqual(other["bundle"], bundle["bundle"])
        tex = {row["id"]: row["tex_sha256"] for row in self.db.query("SELECT id, tex_sha256 FROM manuscript_build")}
        # A row that would be right: the second bundle, of the second build. Each row below is wrong in one thing.
        right = {"build": f"'{self.build}'", "tex": f"'{tex[self.build]}'", "bundle": f"'{other['bundle']}'",
                 "sha": f"'{other['sha256']}'", "actor": "actor"}
        copy = ("INSERT INTO venue_submission (id, project_id, manuscript_id, build_id, tex_sha256, bundle_id, "
                "bundle_sha256, venue, submitted_on, actor, source, created_at) SELECT {id}, project_id, "
                "manuscript_id, {build}, {tex}, {bundle}, {sha}, venue, submitted_on, {actor}, source, created_at "
                "FROM venue_submission")
        rows = {"vsb_a": ({"tex": "'" + "b" * 64 + "'"}, "holds this text"),          # not the text of the build
                "vsb_b": ({"build": f"'{first}'", "tex": f"'{tex[first]}'"}, "a bundle of this build"),
                "vsb_c": ({"sha": "'" + "b" * 64 + "'"}, "a bundle of this build"),     # not the hash exported
                "vsb_d": ({"bundle": "'art_nothing'"}, "a bundle of this build|FOREIGN KEY"),
                "vsb_e": ({"build": f"'{first}'", "tex": f"'{tex[first]}'", "bundle": f"'{bundle['bundle']}'",
                           "sha": f"'{bundle['sha256']}'"}, "UNIQUE"),                 # the same bundle twice
                "vsb_f": ({"actor": "'tool:submission'"}, "CHECK")}
        for name, (changed, why) in rows.items():
            with self.subTest(row=name), self.assertRaisesRegex(sqlite3.IntegrityError, why):
                self.db.execute(copy.format(id=f"'{name}'", **(right | changed)))
        self.assertEqual(self.count("venue_submission"), 1)
        self.submitted(other["bundle"])                                     # and the right one is recorded
        self.assertEqual(self.count("venue_submission"), 2)


class WhereTheSubmissionStands(Submitting):
    def state_of(self):
        return submission.state(self.db, self.alpha)

    def test_nothing_exported_then_a_bundle_then_a_submission(self):
        self.assertEqual((self.state_of()["bundles"], self.state_of()["closed"]), ([], False))
        bundle = self.bundle()["bundle"]
        found = self.state_of()
        self.assertEqual(([row["bundle"] for row in found["bundles"]], found["submissions"], found["closed"]),
                         ([bundle], [], False))
        self.assertIn("no submission is recorded", submission.sentence(found))
        recorded = self.submitted(bundle)["submission"]
        found = self.state_of()
        self.assertEqual(([row["id"] for row in found["submissions"]], found["closed"]), ([recorded], True))
        self.assertIn(f"submitted to {complete()['venue']['name']} on {TODAY}", submission.sentence(found))

    def test_a_submission_whose_build_went_stale_no_longer_closes_it(self):
        self.submitted(self.bundle()["bundle"])
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        found = self.state_of()
        self.assertFalse(found["closed"])
        self.assertIn("went stale", submission.sentence(found))


if __name__ == "__main__":
    unittest.main()
