"""What the venue asks for, in the charter: a page limit and its requirements, each quoted (phase 10).

They are optional fields of `venue`. A charter that gains them is a new body: the owner is shown
them and signs a new version. The venue and its texts are made up.
"""
import unittest

import yaml
from _util import HUMAN
from click.testing import CliRunner
from test_charter import Directory, complete

from auditpapers import charter, signing
from auditpapers.cli import main
from auditpapers.contracts import ContractError
from auditpapers.db import connect

ASKED = {"asks": "an appendix that says how to run the code",
         "quoted_text": "Submissions must include a reproducibility appendix.",
         "url": "https://example.org/call#artifacts"}


def with_venue(**more) -> dict:
    body = complete()
    body["venue"] = {**body["venue"], **more}
    return body


class WhatTheVenueAsksFor(Directory):
    def test_a_charter_may_state_a_page_limit_and_the_requirements_of_the_venue(self):
        loaded = charter.load(self.write(with_venue(page_limit=9, requirements=[ASKED])))
        self.assertEqual((loaded.body["venue"]["page_limit"], loaded.body["venue"]["requirements"]), (9, [ASKED]))
        self.assertEqual(charter.missing_for_signature(loaded.body), [])
        plain = charter.load(self.write(complete()))
        self.assertNotIn("page_limit", plain.body["venue"])
        self.assertNotEqual(plain.sha256, loaded.sha256)

    def test_a_requirement_is_quoted_with_where_it_was_read_and_a_limit_is_a_number_of_pages(self):
        for venue in ({"requirements": [{k: v for k, v in ASKED.items() if k != "quoted_text"}]},
                      {"requirements": [{**ASKED, "quoted_text": ""}]},
                      {"requirements": [{**ASKED, "url": ""}]},
                      {"requirements": [{**ASKED, "met": True}]},
                      {"requirements": "a reproducibility appendix"},
                      {"page_limit": 0}, {"page_limit": "nine"}, {"pages": 9}):
            with self.subTest(venue=venue), self.assertRaises(ContractError):
                charter.load(self.write(with_venue(**venue)))

    def test_the_owner_is_shown_them_before_he_signs(self):
        self.write(with_venue(page_limit=9, requirements=[ASKED]))
        done = CliRunner().invoke(main, ["charter", "show", "--dir", str(self.dir)])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("page limit 9", done.output)
        for shown in ASKED.values():
            self.assertIn(shown, done.output)
        self.write(complete())
        done = CliRunner().invoke(main, ["charter", "show", "--dir", str(self.dir)])
        self.assertIn("no page limit stated", done.output)
        self.assertIn("no requirement of the venue is recorded", done.output)

    def test_signing_them_is_a_new_version_on_record(self):
        self.home.mkdir()
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        first = signing.sign(db, self.write(complete()), HUMAN, shown_sha256=charter.load(self.dir).sha256,
                             contract="charter")
        newer = with_venue(page_limit=9, requirements=[ASKED]) | {"version": "0.2.0"}
        (self.dir / charter.FILE_NAME).write_text(yaml.safe_dump(newer), encoding="utf-8")
        second = signing.sign(db, self.dir, HUMAN, shown_sha256=charter.load(self.dir).sha256, contract="charter")
        self.assertEqual((first["charter_recorded"], second["charter_recorded"]), (True, True))
        found = charter.in_force(db, second["project_id"])
        self.assertEqual((found["version"], found["body"]["venue"]["page_limit"],
                          found["body"]["venue"]["requirements"]), ("0.2.0", 9, [ASKED]))
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM charter")["n"], 2)


if __name__ == "__main__":
    unittest.main()
