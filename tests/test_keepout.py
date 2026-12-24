"""The keep-out list as a record of the article (manuscript choice M-11, option c).

The owner writes the terms the texts of the article must not hold, one per line. The file is
copied under `private/` of the home; the database keeps its hash and where it is, never a term.
Every build reads the list on record, and an article with no list on record is not built.
The terms and the texts are made up.
"""
import json
import sqlite3
import unittest
from pathlib import Path

import yaml
from _util import HUMAN, agent, temp_home, tool
from test_charter import complete
from test_manuscript import World, approve

from auditpapers import charter, hygiene, keepout, manuscript_build, signing
from auditpapers.hashing import sha256_file
from auditpapers.manuscript_build import BuildError


class Listed(World):
    def setUp(self):
        super().setUp()
        tmp = temp_home()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "home"

    def listed(self, *terms, name="keep-out.txt"):
        path = self.root / name
        path.write_text("# what the text must not hold\n" + "".join(f"{term}\n" for term in terms), encoding="utf-8")
        return path

    def record(self, *terms, prov=HUMAN):
        return keepout.record(self.db, self.alpha, self.listed(*terms), self.home, prov)

    def an_article(self):
        folder = self.root / "charter"
        folder.mkdir(exist_ok=True)
        (folder / charter.FILE_NAME).write_text(yaml.safe_dump(complete(id="alpha")), encoding="utf-8")
        signing.sign(self.db, folder, HUMAN, shown_sha256=charter.load(folder).sha256, contract="charter")


class WhereATermIs(unittest.TestCase):
    """Sweep S-013: a term was searched as the literal string, so a name of two words passed with a tie, a line
    break, two spaces or a command between its words, and a term with an escaped character never matched."""

    def test_a_term_of_several_words_is_found_however_latex_spaces_them(self):
        for text in ("by Jane Doe here", "by Jane~Doe here", "by Jane\nDoe here", "by Jane  Doe here",
                     r"by \emph{Jane} Doe here", r"by Jane\ Doe here", r"by Jane\,Doe here", "by JANE doe here",
                     r"by \textbf{Jane Doe} here"):
            with self.subTest(text):
                self.assertEqual(len(keepout.hits(text, "Jane Doe")), 1)
        for text in ("by Janet Doe here", "by Jane Doering here", "Jane. Doe", "JaneDoe"):
            with self.subTest(text):
                self.assertEqual(keepout.hits(text, "Jane Doe"), [])

    def test_a_term_with_a_character_latex_escapes_is_found_as_it_is_printed(self):
        self.assertEqual(len(keepout.hits(r"funded by R\&D of Acme", "R&D")), 1)
        self.assertEqual(len(keepout.hits(r"the file a\_b is here", "a_b")), 1)
        self.assertEqual(len(keepout.hits("plain R&D too", "R&D")), 1)

    def test_a_hit_is_where_the_term_begins_in_the_text_as_written(self):
        text = "one\ntwo \\emph{Jane}~Doe"
        (hit,) = keepout.hits(text, "Jane Doe")
        self.assertEqual(text[hit:hit + 4], "Jane")
        twice = "Kestrel and kestrel."
        self.assertEqual([twice[at:at + 7] for at in keepout.hits(twice, "Kestrel")], ["Kestrel", "kestrel"])


class TheRecord(Listed):
    def test_the_database_keeps_the_hash_and_where_the_file_is_and_no_term(self):
        path = self.listed("Kestrel", "Blue Lab")
        found = keepout.record(self.db, self.alpha, path, self.home, HUMAN)
        (row,) = self.db.query("SELECT * FROM keep_out_list")
        self.assertEqual((found["record"], found["already"], found["terms"]), (row["id"], False, 2))
        self.assertEqual((row["sha256"], row["terms"], row["actor"]), (sha256_file(path), 2, "human:owner"))
        self.assertTrue(row["uri"].startswith(f"private/keep-out/{self.alpha}/"))
        self.assertEqual((self.home / row["uri"]).read_bytes(), path.read_bytes())
        for value in row.values():
            self.assertNotIn("Kestrel", str(value))
        terms, listed = keepout.terms(self.db, self.alpha, self.home)
        self.assertEqual((terms, listed["id"], listed["sha256"]), (("Kestrel", "Blue Lab"), row["id"], row["sha256"]))

    def test_the_copy_kept_is_the_bytes_that_were_hashed_even_if_the_file_changes_meanwhile(self):
        """Sweep S-095: the file was read once for the hash and once more for the copy."""
        from unittest import mock
        path = self.listed("Kestrel")
        real = Path.read_bytes

        def read_then_changed(read):
            raw = real(read)
            if read == path:
                path.write_text("Another\n", encoding="utf-8")       # an editor saves right after the read
            return raw

        with mock.patch.object(Path, "read_bytes", read_then_changed):
            found = keepout.record(self.db, self.alpha, path, self.home, HUMAN)
        (row,) = self.db.query("SELECT * FROM keep_out_list")
        self.assertEqual(sha256_file(self.home / row["uri"]), found["sha256"])
        self.assertEqual(keepout.terms(self.db, self.alpha, self.home)[0], ("Kestrel",))

    def test_the_same_file_again_writes_nothing_and_a_new_one_takes_its_place(self):
        first = self.record("Kestrel")
        again = self.record("Kestrel")
        self.assertEqual((again["record"], again["already"]), (first["record"], True))
        self.assertEqual(self.count("keep_out_list"), 1)
        newer = self.record("Kestrel", "Heron")
        self.assertEqual(keepout.terms(self.db, self.alpha, self.home)[0], ("Kestrel", "Heron"))
        self.assertEqual(keepout.in_force(self.db, self.alpha)["id"], newer["record"])
        self.assertEqual(self.count("keep_out_list"), 2)
        self.assertEqual(keepout.terms(self.db, self.beta, self.home), ((), None))

    def test_a_file_saved_with_a_byte_order_mark_keeps_its_first_term_and_its_first_comment(self):
        """Sweep S-011: the mark stayed glued to the first line, so the first term never matched any text."""
        path = self.root / "bom.txt"
        path.write_bytes("\ufeffKestrel\nBlue Lab\n".encode("utf-8"))
        found = keepout.record(self.db, self.alpha, path, self.home, HUMAN)
        self.assertEqual((found["terms"], keepout.terms(self.db, self.alpha, self.home)[0]), (2, ("Kestrel", "Blue Lab")))
        path.write_bytes("\ufeff# a comment first\nHeron\n".encode("utf-8"))
        found = keepout.record(self.db, self.alpha, path, self.home, HUMAN)
        self.assertEqual((found["terms"], keepout.terms(self.db, self.alpha, self.home)[0]), (1, ("Heron",)))

    def test_a_list_with_no_term_is_a_list(self):
        found = self.record()
        self.assertEqual((found["terms"], keepout.terms(self.db, self.alpha, self.home)[0]), (0, ()))
        self.assertIsNotNone(keepout.in_force(self.db, self.alpha))

    def test_only_a_person_records_it(self):
        for prov in (agent("agent:writer"), tool(name="tool:manuscript")):
            with self.subTest(actor=prov.actor), self.assertRaises((keepout.KeepOutError, PermissionError)):
                self.record("Kestrel", prov=prov)
        self.assertEqual(self.count("keep_out_list"), 0)
        self.assertFalse((self.home / "private").exists())

    def test_a_file_that_is_missing_or_is_not_text_is_refused(self):
        with self.assertRaisesRegex(keepout.KeepOutError, "cannot be read"):
            keepout.record(self.db, self.alpha, self.root / "nothing.txt", self.home, HUMAN)
        binary = self.root / "list.bin"
        binary.write_bytes(b"\xff\xfe\x00term")
        with self.assertRaisesRegex(keepout.KeepOutError, "UTF-8"):
            keepout.record(self.db, self.alpha, binary, self.home, HUMAN)
        self.assertEqual(self.count("keep_out_list"), 0)

    def test_a_copy_changed_or_gone_is_refused_and_never_read_as_no_list(self):
        found = self.record("Kestrel")
        copy = self.home / self.db.one("SELECT uri FROM keep_out_list WHERE id = ?", (found["record"],))["uri"]
        copy.write_text("Heron\n", encoding="utf-8")
        with self.assertRaisesRegex(keepout.KeepOutError, "is not the file that was recorded"):
            keepout.terms(self.db, self.alpha, self.home)
        copy.unlink()
        with self.assertRaisesRegex(keepout.KeepOutError, "is not under the home"):
            keepout.terms(self.db, self.alpha, self.home)
        self.record("Kestrel")                       # the same file again puts the copy back
        self.assertEqual(keepout.terms(self.db, self.alpha, self.home)[0], ("Kestrel",))
        self.assertEqual(self.count("keep_out_list"), 1)

    def test_an_article_with_no_list_is_told_and_a_project_that_is_not_one_is_not(self):
        self.assertIsNone(keepout.missing(self.db, self.alpha))
        self.an_article()
        self.assertIn("no keep-out list on record", keepout.missing(self.db, self.alpha))
        self.record()
        self.assertIsNone(keepout.missing(self.db, self.alpha))

    def test_the_rows_stay_as_they_were_recorded(self):
        self.record("Kestrel")
        for sql in ("UPDATE keep_out_list SET terms = terms", "DELETE FROM keep_out_list"):
            with self.subTest(sql=sql), self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                self.db.execute(sql)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("INSERT INTO keep_out_list (id, project_id, sha256, uri, terms, actor, source, created_at) "
                            "SELECT 'kol_tool', project_id, sha256, uri, terms, 'tool:manuscript', source, created_at "
                            "FROM keep_out_list")


class TheBuild(Listed):
    def setUp(self):
        super().setUp()
        self.state(r"The model reaches an error of \res{m1} on the Kestrel cluster.", [self.bound()])

    def build(self):
        return manuscript_build.build(self.db, self.alpha, self.paper, self.home, HUMAN)

    def test_a_build_is_checked_against_the_list_on_record(self):
        self.record("Kestrel")
        with self.assertRaisesRegex(BuildError, "M005"):
            self.build()
        self.assertEqual(self.count("manuscript_build"), 0)
        listed = self.record("Heron")
        found = self.build()
        made = json.loads(self.db.one("SELECT made_from_json FROM manuscript_build WHERE id = ?",
                                      (found["build"],))["made_from_json"])
        self.assertEqual(made["keep_out"], {"record": listed["record"], "sha256": listed["sha256"]})

    def test_a_list_that_cannot_be_read_stops_the_build(self):
        found = self.record("Heron")
        (self.home / self.db.one("SELECT uri FROM keep_out_list WHERE id = ?", (found["record"],))["uri"]).unlink()
        with self.assertRaisesRegex(BuildError, "is not under the home"):
            self.build()

    def test_an_article_with_no_list_on_record_is_not_built(self):
        self.an_article()
        with self.assertRaisesRegex(BuildError, "no keep-out list on record"):
            self.build()
        self.assertEqual(self.count("manuscript_build"), 0)
        self.record()
        approve(self.db, self.build()["approval"])

    def test_a_project_that_is_not_an_article_is_built_without_one(self):
        found = self.build()
        made = json.loads(self.db.one("SELECT made_from_json FROM manuscript_build WHERE id = ?",
                                      (found["build"],))["made_from_json"])
        self.assertIsNone(made["keep_out"])


class Hygiene(unittest.TestCase):
    """The checks the repository's hygiene test and the export of a bundle both make on a text."""

    def test_a_clean_text_has_no_finding(self):
        self.assertEqual(hygiene.findings("The model reaches an error of 0.42 on the test split.\n"), [])
        self.assertEqual(hygiene.findings("Write to someone" + "@example.org or see human" + ":owner.\n"), [])

    def test_an_address_a_personal_path_a_person_and_a_secret_are_found(self):
        at = "a.person" + "@"
        for text, said in ((f"Contact {at}university.example.net.", "an e-mail address"),
                           ("Stored under /ho" + "me/someone/data.", "a path of a personal machine"),
                           ("Approved by human" + ":a-person.", "names a person"),
                           ("key = sk-" + "ant-api03-" + "A" * 40, "a secret")):
            with self.subTest(said=said):
                found = hygiene.findings("A first line.\n" + text + "\n")
                self.assertEqual(len(found), 1, found)
                self.assertIn(said, found[0])
                self.assertIn("line 2", found[0])

    def test_a_stand_in_of_the_tests_is_a_person_unless_it_is_allowed(self):
        text = "decided by human" + ":someone"
        self.assertEqual(len(hygiene.findings(text)), 1)
        self.assertEqual(hygiene.findings(text, people=("owner", "someone")), [])


if __name__ == "__main__":
    unittest.main()
