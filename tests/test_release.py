"""The release bundle of an article (phase 12): a folder, a manifest, a hash for every item.

`release.make` writes what the article stands on, as the records hold it: the signed charter and
protocols with the decisions that signed them, the datasets, the code state of each run, the hash
of each prediction table, the metrics and the analyses, the approved builds, the internal review
with the owner's answers, the decisions, the submissions. `release.verify` computes every hash
again. Nothing closes a phase here: archiving stays the owner's act. The article is made up.
"""
import json
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, agent, tool
from test_manuscript_review import comment, said
from test_submission import FailingCommit, Submitting

from auditpapers import charter, ledger, manuscript_review, release, store, submission
from auditpapers.hashing import sha256_bytes
from auditpapers.release import ReleaseError


class Releasing(Submitting):
    def make(self, prov=HUMAN):
        return release.make(self.db, self.alpha, self.home, prov)

    def held(self, found, name):
        return json.loads((Path(found["folder"]) / name).read_text(encoding="utf-8"))

    def releases(self):
        return self.db.one("SELECT COUNT(*) AS n FROM artifact WHERE kind = 'package' AND format = 'release'")["n"]


class TheRelease(Releasing):
    def test_every_file_of_it_is_in_the_manifest_with_its_hash(self):
        found = self.make()
        folder = Path(found["folder"])
        manifest = self.held(found, "manifest.json")
        on_disk = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
        self.assertEqual(on_disk, sorted([item["path"] for item in manifest["items"]] + ["manifest.json"]))
        for item in manifest["items"]:
            data = (folder / item["path"]).read_bytes()
            self.assertEqual((item["sha256"], item["bytes"]), (sha256_bytes(data), len(data)), item["path"])
        row = self.db.one("SELECT * FROM artifact WHERE id = ?", (found["release"],))
        self.assertEqual((row["kind"], row["format"], row["actor"], row["stale"]), ("package", "release",
                                                                                   "tool:release", 0))
        self.assertEqual(row["sha256"], sha256_bytes((folder / "manifest.json").read_bytes()))
        self.assertEqual((self.home / row["uri"], found["sha256"], found["already"]), (folder, row["sha256"], False))
        self.assertEqual((manifest["release"], manifest["project"], manifest["made_by"]),
                         (found["release"], "alpha", "human:owner"))

    def test_it_holds_what_the_article_stands_on(self):
        self.sign("0.2.0")
        bundle = self.bundle()["bundle"]
        recorded = self.submitted(bundle)["submission"]
        found = self.make()
        folder = Path(found["folder"])
        charters = sorted(path.name for path in (folder / "charter").iterdir())
        # Sweep S-119: the hash is in the name, so two charters signed under one version are two files.
        hashes = [row["sha256"][:12] for row in self.db.query("SELECT sha256 FROM charter ORDER BY created_at, id")]
        self.assertEqual(charters, [f"0.1.0-{hashes[0]}.json", f"0.2.0-{hashes[1]}.json"])
        self.assertEqual(self.held(found, f"charter/0.2.0-{hashes[1]}.json"),
                         charter.in_force(self.db, self.alpha)["body"])
        signed = self.held(found, "signatures.json")
        self.assertEqual(sorted((row["subject_type"], row["verdict"]) for row in signed),
                         [("charter", "approved"), ("charter", "approved")])
        self.assertEqual({row["subject_sha256"] for row in signed},
                         {row["sha256"] for row in self.db.query("SELECT sha256 FROM charter")})
        (run,) = self.held(found, "runs.json")
        self.assertEqual(set(run), {"id", "experiment_id", "model_id", "dataset_id", "status", "seed", "config_sha256",
                                    "code_commit", "code_tree_sha256", "code_dirty", "executor"})
        (table,) = self.held(found, "predictions.json")
        self.assertEqual((table["sha256"], table["run_id"]), ("a" * 64, run["id"]))
        self.assertEqual([row["id"] for row in self.held(found, "metrics.json")], [self.metric])
        builds = sorted(path.name for path in (folder / "builds").iterdir())
        approved = [row["subject_id"] for row in self.db.query(
            "SELECT subject_id FROM approval WHERE gate = 4 AND subject_type = 'manuscript_build' "
            "AND state = 'approved' ORDER BY subject_id")]
        self.assertEqual((builds, self.build in builds), (approved, True))
        self.assertEqual((folder / "builds" / self.build / "main.tex").read_bytes(), self.file_of().read_bytes())
        self.assertIn("statements", self.held(found, f"builds/{self.build}/made_from.json"))
        review = self.held(found, "review.json")
        self.assertEqual((len(review["readings"]), review["comments"], review["resolutions"]),
                         (self.count("manuscript_review"), [], []))
        decisions = self.held(found, "decisions.json")
        self.assertEqual(len(decisions["decisions"]), self.count("decision"))
        self.assertEqual({row["gate"] for row in decisions["approvals"]}, {1, 4})
        self.assertEqual([row["id"] for row in self.held(found, "submissions.json")], [recorded])
        counts = self.held(found, "manifest.json")["counts"]
        self.assertEqual((counts["charters"], counts["builds"], counts["runs"], counts["submissions"]),
                         (2, len(approved), 1, 1))

    def test_a_comment_and_the_owner_s_answer_are_in_it(self):
        reading = self.read("language_editor", answer=said(comment("statement", self.first)))
        manuscript_review.resolve(self.db, self.alpha, reading["comments"][0], "rejected", "The record says this.",
                                  HUMAN)
        review = json.loads((Path(self.make()["folder"]) / "review.json").read_text(encoding="utf-8"))
        self.assertEqual(([row["id"] for row in review["comments"]], [row["resolution"] for row in review["resolutions"]]),
                         (reading["comments"], ["rejected"]))

    def test_what_is_named_by_its_hash_only_is_said_and_the_keep_out_list_stays_out(self):
        found = self.make()
        manifest = self.held(found, "manifest.json")
        self.assertIn("the prediction tables", " ".join(manifest["not_in_it"]))
        self.assertIn("the keep-out list", " ".join(manifest["not_in_it"]))
        listed = self.db.one("SELECT sha256 FROM keep_out_list")["sha256"]
        for path in Path(found["folder"]).rglob("*"):
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                self.assertNotIn(listed, text, path.name)
                self.assertNotIn("private/keep-out", text, path.name)

    def test_the_position_of_the_day_is_written_in_it(self):
        manifest = self.held(self.make(), "manifest.json")
        phases = {row["number"]: row["state"] for row in manifest["position"]}
        self.assertEqual((phases[0], phases[8], phases[9], phases[12]), ("closed", "closed", "closed", "not started"))

    def test_a_second_release_of_the_same_records_is_the_first(self):
        first, again = self.make(), self.make()
        self.assertEqual((again["release"], again["already"], self.releases()), (first["release"], True, 1))
        self.state("One more sentence of the owner.", section="introduction")
        self.built(approved=True)
        newer = self.make()
        self.assertEqual((newer["already"], self.releases()), (False, 2))
        self.assertNotEqual(newer["release"], first["release"])
        self.assertEqual(release.newest(self.db, self.alpha)["id"], newer["release"])

    def test_a_failed_commit_removes_the_new_folder_and_keeps_the_earlier_release(self):
        """Final review R-0823: a release whose COMMIT failed left its folder on disk, named by no row."""
        earlier = Path(self.make()["folder"])
        (earlier / "notes.txt").write_text("added later\n", encoding="utf-8")   # it no longer holds: a new one is made
        with mock.patch.object(self.db, "_conn", FailingCommit(self.db._conn)), \
                self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
            self.make()
        self.assertEqual(self.releases(), 1)
        self.assertEqual(sorted(earlier.parent.iterdir()), [earlier])
        self.assertTrue((earlier / "manifest.json").is_file())

    def test_an_approved_build_whose_file_changed_stops_it(self):
        with self.file_of().open("a", encoding="utf-8") as handle:
            handle.write("% a line added by hand\n")
        with self.assertRaisesRegex(ReleaseError, f"{self.build}.*changed after the build"):
            self.make()
        self.assertEqual(self.releases(), 0)
        self.assertFalse((self.home / release.FOLDER).exists())

    def test_what_to_look_at_before_publishing_is_listed_and_stops_nothing(self):
        self.assertEqual(self.make()["look"], [])
        store.insert(self.db, "decision", {
            "project_id": self.alpha, "subject_type": "note", "subject_id": "n1", "subject_sha256": "c" * 64,
            "verdict": "approved", "rationale": "Asked a.person" + "@university.example.net about it."}, HUMAN)
        self.list_terms("Kestrel", "error")
        found = self.make()
        look = " | ".join(found["look"])
        self.assertRegex(look, r"decisions\.json, line \d+: an e-mail address")
        self.assertRegex(look, rf"builds/{self.build}/main\.tex, line \d+: a term of the keep-out list")
        self.assertNotIn("'error'", look)
        self.assertEqual((found["already"], self.held(found, "manifest.json")["look"]), (False, found["look"]))

    def test_an_agent_does_not_release_and_a_project_that_is_not_an_article_has_none(self):
        with self.assertRaisesRegex(ReleaseError, "a person"):
            self.make(agent("agent:writer"))
        with self.assertRaisesRegex(ReleaseError, "a person"):
            self.make(tool())
        with self.assertRaisesRegex(ReleaseError, "is not an article"):
            release.make(self.db, self.beta, self.home, HUMAN)
        self.assertEqual(self.releases(), 0)

    def test_a_release_is_not_a_submission_bundle_and_a_bundle_is_not_a_release(self):
        bundle = self.bundle()["bundle"]
        found = self.make()
        self.assertEqual([row["bundle"] for row in submission.bundles(self.db, self.alpha)], [bundle])
        with self.assertRaisesRegex(submission.SubmissionError, "is not a bundle of this project"):
            self.submitted(found["release"])
        self.assertEqual([row["id"] for row in release.releases(self.db, self.alpha)], [found["release"]])
        self.assertEqual(release.verify(self.db, self.alpha, bundle, self.home),
                         [f"{bundle} is not a release of this project"])

    def test_an_archived_article_is_still_released(self):
        ledger.set_project_status(self.db, self.alpha, "archived", HUMAN, reason="the article is done")
        self.assertFalse(self.make()["already"])


class TheVerification(Releasing):
    def setUp(self):
        super().setUp()
        self.found = self.make()
        self.folder = Path(self.found["folder"])

    def verify(self, release_id=None):
        return release.verify(self.db, self.alpha, release_id or self.found["release"], self.home)

    def test_a_release_as_it_was_written_holds(self):
        self.assertEqual(self.verify(), [])

    def test_a_file_changed_by_hand_is_named(self):
        with (self.folder / "builds" / self.build / "main.tex").open("a", encoding="utf-8") as handle:
            handle.write("% changed by hand\n")
        self.assertEqual(self.verify(), [f"builds/{self.build}/main.tex is not the file the manifest names"])

    def test_a_file_gone_and_a_file_that_was_not_there_are_named(self):
        (self.folder / "runs.json").unlink()
        (self.folder / "notes.txt").write_text("added later\n", encoding="utf-8")
        self.assertEqual(self.verify(), ["runs.json is missing", "notes.txt is not in the manifest"])

    def test_a_manifest_that_is_not_the_one_recorded_is_said_first(self):
        manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        manifest["items"] = [item for item in manifest["items"] if item["path"] != "runs.json"]
        (self.folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        found = self.verify()
        self.assertEqual(found[0], "manifest.json is not the manifest that was recorded")
        self.assertIn("runs.json is not in the manifest", found)

    def test_a_manifest_of_another_shape_cannot_be_read_and_stops_nothing(self):
        """Final review R-0023: a manifest edited by hand into another shape ended the verification in a traceback."""
        row = release.newest(self.db, self.alpha)
        for text in ('{"items": [1]}', '{"items": [{"path": 1, "sha256": "a"}]}', "[1, 2]"):
            with self.subTest(text=text):
                (self.folder / "manifest.json").write_text(text, encoding="utf-8")
                self.assertEqual(self.verify(), ["manifest.json is not the manifest that was recorded",
                                                 "manifest.json cannot be read"])
                self.assertIsNone(release.not_in(self.db, self.alpha, row, self.home))
        self.assertFalse(self.make()["already"])     # a release whose manifest cannot be read is not the same one

    def test_a_folder_gone_or_an_id_that_is_no_release_is_said(self):
        self.assertEqual(self.verify("art_nothing"), ["art_nothing is not a release of this project"])
        import shutil
        shutil.rmtree(self.folder)
        (problem,) = self.verify()
        self.assertIn("is missing", problem)

    def test_it_does_not_follow_the_records_after_the_day_of_the_release(self):
        from auditpapers import invalidation
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        self.assertEqual(self.verify(), [])          # the folder is what was written; the position says what is newer


if __name__ == "__main__":
    unittest.main()
