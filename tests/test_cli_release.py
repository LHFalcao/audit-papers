"""The release bundle from the command line: `article release` and `article verify-release`.

A rehearsal with placeholder content in a scratch home; no command here asks a model.
"""
import json
import unittest
from pathlib import Path

from test_cli_submission import Rehearsal


class TheReleaseCommands(Rehearsal):
    def setUp(self):
        super().setUp()
        self.listed("Kestrel")
        self.state(r"The model reaches an error of \res{m1}.")
        self.build = self.built_and_read()

    def folder(self):
        row = self.db.one("SELECT uri FROM artifact WHERE kind = 'package' AND format = 'release' "
                          "ORDER BY created_at DESC, id DESC")
        return self.home / row["uri"]

    def test_a_release_is_written_verified_and_shown_in_the_position(self):
        said = self.run_ok("article", "release", "--project", "alpha")
        release_id = self.db.one("SELECT id FROM artifact WHERE format = 'release'")["id"]
        self.assertIn(f"release {release_id}: {self.folder()}", said)
        self.assertRegex(said, r"1 charter\(s\), 0 signed protocol\(s\), 1 run\(s\), 1 prediction table\(s\) by their "
                               r"hash, 1 metric\(s\), 1 approved build\(s\)")
        self.assertIn("nothing was found to look at before publishing it", said)
        self.assertIn("not in it:", said)
        self.assertIn("auditpapers project status alpha archived", said)
        self.assertIn("already made", self.run_ok("article", "release", "--project", "alpha"))
        said = self.run_ok("article", "verify-release", "--project", "alpha")
        self.assertRegex(said, rf"the release {release_id} holds: \d+ file\(s\) match the manifest")
        self.assertIn(release_id, self.run_ok("article", "verify-release", "--project", "alpha", release_id))
        status = self.run_ok("article", "status", "--project", "alpha")
        self.assertRegex(status, rf"phase 12 archive +open +lessons of the article: none; release bundle {release_id}")
        found = json.loads(self.run_ok("article", "release", "--project", "alpha", "--json"))
        self.assertEqual((found["release"], found["already"]), (release_id, True))

    def test_a_file_changed_by_hand_fails_the_verification_and_is_named(self):
        self.run_ok("article", "release", "--project", "alpha")
        with (self.folder() / "builds" / self.build / "main.tex").open("a", encoding="utf-8") as handle:
            handle.write("% changed by hand\n")
        said = self.run_refused("article", "verify-release", "--project", "alpha")
        self.assertIn(f"problem: builds/{self.build}/main.tex is not the file the manifest names", said)
        self.assertIn("no longer holds", said)

    def test_what_to_look_at_is_printed(self):
        self.listed("Kestrel", "reaches")
        said = self.run_ok("article", "release", "--project", "alpha")
        self.assertRegex(said, rf"look at: builds/{self.build}/main\.tex, line \d+: a term of the keep-out list")
        self.assertIn("line(s) to read before the folder leaves this machine", said)
        self.assertNotIn("nothing was found to look at", said)

    def test_refusals_are_sentences(self):
        self.assertIn("no release of this article was made", self.run_refused("article", "verify-release",
                                                                              "--project", "alpha"))
        from _util import HUMAN

        from auditpapers import store
        store.ensure_project(self.db, "a-pilot", HUMAN)
        self.assertIn("is not an article", self.run_refused("article", "release", "--project", "a-pilot"))
        Path(self.home / self.db.one("SELECT tex_uri FROM manuscript_build")["tex_uri"]).write_text("gone\n")
        self.assertIn("is not released as it is", self.run_refused("article", "release", "--project", "alpha"))


if __name__ == "__main__":
    unittest.main()
