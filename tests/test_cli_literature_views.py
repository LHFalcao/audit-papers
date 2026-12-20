"""Literature views read; `literature sign` records the version it signs.

cli-P9 and walkthrough-P7: the views (status, papers, claims, minutes, fields, next) used
to record the signed protocol version in the person's name when no row held it yet.
"""

import unittest
from pathlib import Path

import yaml
from _util import temp_home
from click.testing import CliRunner
from test_literature import REVIEW

from auditpapers.cli import main
from auditpapers.db import connect


class Views(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name).resolve()
        self.home = root / "home"
        self.dir = root / "review"
        self.dir.mkdir()
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(REVIEW), encoding="utf-8")
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "AUDITPAPERS_HUMAN": None}

    def invoke(self, *words):
        return CliRunner().invoke(main, list(words), env=self.env)

    def acts(self):
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        try:
            return [row["action"] for row in db.query("SELECT action FROM audit_log ORDER BY seq")]
        finally:
            db.close()

    def test_sign_records_the_version_and_a_view_writes_nothing(self):
        signed = self.invoke("literature", "sign", "--dir", str(self.dir), "--yes")
        self.assertEqual(signed.exit_code, 0, signed.output)
        acts = self.acts()
        self.assertIn("insert:protocol", acts)
        for view in (["status"], ["papers"], ["claims"], ["minutes"], ["next"], ["fields", "pap_none"]):
            with self.subTest(view[0]):
                shown = self.invoke("literature", *view, "--dir", str(self.dir))
                if view[0] != "fields":                  # fields refuses a paper it does not know
                    self.assertEqual(shown.exit_code, 0, shown.output)
                self.assertIsNone(shown.exception if not isinstance(shown.exception, SystemExit) else None)
                self.assertEqual(self.acts(), acts)

    def test_a_view_of_a_version_not_recorded_writes_nothing_and_says_so(self):
        from auditpapers import protocol as protocol_mod
        from auditpapers import store
        from auditpapers.provenance import Provenance

        protocol_mod.sign(self.dir, "human:owner", "review_protocol")
        self.assertEqual(self.invoke("init").exit_code, 0)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        store.ensure_project(db, REVIEW["id"], Provenance("human:owner", "tests"))
        db.close()
        acts = self.acts()
        shown = self.invoke("literature", "status", "--dir", str(self.dir))
        self.assertNotEqual(shown.exit_code, 0, shown.output)
        self.assertIn("not recorded", shown.output)
        self.assertIn("literature sign", shown.output)
        self.assertEqual(self.acts(), acts)

    def test_sign_on_a_body_already_signed_records_a_version_missing_from_the_database(self):
        """cli-check-5: a home whose review was signed before `literature sign` recorded the version."""
        from auditpapers import protocol as protocol_mod
        from auditpapers import store
        from auditpapers.provenance import Provenance

        protocol_mod.sign(self.dir, "human:owner", "review_protocol")
        self.assertEqual(self.invoke("init").exit_code, 0)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        store.ensure_project(db, REVIEW["id"], Provenance("human:owner", "tests"))
        db.close()
        signed = self.invoke("literature", "sign", "--dir", str(self.dir))
        self.assertEqual(signed.exit_code, 0, signed.output)
        self.assertIn("already signed", signed.output)
        self.assertIn("insert:protocol", self.acts())
        acts = self.acts()
        shown = self.invoke("literature", "status", "--dir", str(self.dir))
        self.assertEqual(shown.exit_code, 0, shown.output)
        again = self.invoke("literature", "sign", "--dir", str(self.dir))
        self.assertEqual(again.exit_code, 0, again.output)
        self.assertEqual(self.acts(), acts)


if __name__ == "__main__":
    unittest.main()
