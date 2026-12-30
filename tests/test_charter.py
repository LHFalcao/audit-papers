"""Project charter: one article, its venue, its constraints, signed by the owner."""

import gc
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from _util import ROOT
from click.testing import CliRunner

from auditpapers import charter
from auditpapers.cli import main
from auditpapers.contracts import ContractError, errors_for
from auditpapers.db import connect

EXAMPLE = ROOT / "protocols" / "examples" / "charter"


def body(**changes) -> dict:
    loaded = yaml.safe_load((EXAMPLE / charter.FILE_NAME).read_text(encoding="utf-8"))
    loaded.update(changes)
    return loaded


def complete(**changes) -> dict:
    loaded = body(**changes)
    loaded["venue"]["template"] = "example-journal-style 2026"
    loaded["venue"]["ai_policy"] = {"url": "https://example.org/policy",
                                    "quoted_text": "Authors must disclose the use of generative tools.",
                                    "read_on": "2026-12-04"}
    return loaded


class Directory(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-", ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(gc.collect)
        self.dir = Path(self._tmp.name) / "project"
        self.dir.mkdir()
        self.home = Path(self._tmp.name) / "var"

    def write(self, payload: dict) -> Path:
        (self.dir / charter.FILE_NAME).write_text(yaml.safe_dump(payload), encoding="utf-8")
        return self.dir


class Contract(unittest.TestCase):
    def test_the_example_is_a_valid_unsigned_draft(self):
        loaded = charter.load(EXAMPLE)
        self.assertFalse(loaded.signed)
        self.assertEqual(loaded.body["status"], "draft")
        self.assertFalse((EXAMPLE / charter.LOCK_NAME).exists())

    def test_malformed_charters_are_rejected(self):
        self.assertEqual(errors_for("charter", body()), [])
        for broken in (body(article_type="opinion"), body(budget_usd=-1), body(owner_only=[]),
                       {k: v for k, v in body().items() if k != "venue"}, body(extra="x")):
            self.assertTrue(errors_for("charter", broken))

    def test_the_article_type_selects_the_phases(self):
        self.assertEqual(charter.TRACKS["new_method"], tuple(range(13)))
        self.assertNotIn(2, charter.TRACKS["reproduction"])
        self.assertEqual(charter.TRACKS["survey"], (0, 1, 7, 8, 9, 10, 11, 12))
        for phases in charter.TRACKS.values():
            self.assertTrue(set(phases) <= set(charter.PHASES))
            self.assertEqual(phases[0], 0)


class Rules(Directory):
    def test_a_section_cannot_belong_to_the_agent_and_to_the_owner(self):
        self.write(body(writing={"agent_drafts": ["methods", "results"], "owner_rewrites": ["results"]}))
        with self.assertRaises(charter.CharterError):
            charter.load(self.dir)

    def test_private_data_needs_the_cluster(self):
        private = body(data={"classification": "private", "private_data_may_go_to": ["cluster_manual"]},
                       compute={"executors": ["local_cpu", "kaggle"], "gpu_hours_ceiling": 1})
        self.write(private)
        with self.assertRaises(charter.CharterError):
            charter.load(self.dir)
        self.write(body(data={"classification": "public", "private_data_may_go_to": ["cluster_manual"]}))
        with self.assertRaises(charter.CharterError):
            charter.load(self.dir)

    def test_a_contract_violation_is_reported_as_such(self):
        self.write(body(article_type="opinion"))
        with self.assertRaises(ContractError):
            charter.load(self.dir)


class Signing(Directory):
    def test_signing_waits_for_what_only_the_owner_can_fill(self):
        self.write(body())
        self.assertEqual(charter.missing_for_signature(charter.load(self.dir).body),
                         ["venue.ai_policy.url", "venue.ai_policy.quoted_text", "venue.ai_policy.read_on",
                          "venue.template"])
        with self.assertRaises(charter.CharterError):
            charter.sign(self.dir, "human:owner")
        self.assertFalse((self.dir / charter.LOCK_NAME).exists())

    def test_blank_text_does_not_count_as_a_recorded_policy(self):
        blank = complete()
        blank["venue"]["ai_policy"]["quoted_text"] = "   "
        self.write(blank)
        with self.assertRaises(charter.CharterError):
            charter.sign(self.dir, "human:owner")

    def test_only_a_human_signs(self):
        self.write(complete())
        for actor in ("agent:planner", "tool:pilot"):
            with self.assertRaises(PermissionError):
                charter.sign(self.dir, actor)
        signed = charter.sign(self.dir, "human:owner")
        self.assertTrue(signed.signed)
        self.assertEqual(signed.signed_by, "human:owner")

    def test_editing_a_signed_charter_unsigns_it(self):
        self.write(complete())
        first = charter.sign(self.dir, "human:owner")
        self.write(complete(budget_usd=50))
        edited = charter.load(self.dir)
        self.assertFalse(edited.signed)
        self.assertNotEqual(edited.sha256, first.sha256)

    def test_status_field_alone_does_not_change_the_hash(self):
        self.write(complete())
        draft = charter.load(self.dir).sha256
        self.write(complete(status="signed"))
        self.assertEqual(charter.load(self.dir).sha256, draft)

    def test_the_lock_says_who_signed_and_when(self):
        self.write(complete())
        signed = charter.sign(self.dir, "human:owner")
        lock = json.loads((self.dir / charter.LOCK_NAME).read_text(encoding="utf-8"))
        self.assertEqual((signed.signed_by, signed.signed_at), ("human:owner", lock["signed_at"]))
        self.assertEqual(charter.load(self.dir).signed_at, lock["signed_at"])

    def test_the_body_signed_is_the_body_shown(self):
        # cli-M1: the file is read again when signing; a body edited since it was shown is not signed.
        self.write(complete())
        shown = charter.load(self.dir).sha256
        self.write(complete(budget_usd=99))
        with self.assertRaisesRegex(charter.CharterError, "changed since it was shown"):
            charter.sign(self.dir, "human:owner", expected_sha256=shown)
        self.assertFalse((self.dir / charter.LOCK_NAME).exists())
        signed = charter.sign(self.dir, "human:owner", expected_sha256=charter.load(self.dir).sha256)
        self.assertTrue(signed.signed)

    def test_an_edit_after_signing_leaves_no_signer_and_no_date(self):
        self.write(complete())
        charter.sign(self.dir, "human:owner")
        self.write(complete(budget_usd=99))
        edited = charter.load(self.dir)
        self.assertEqual((edited.signed, edited.signed_by, edited.signed_at), (False, None, None))


class CommandLine(Directory):
    def run_cli(self, *args):
        env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "AUDITPAPERS_HUMAN": None}
        return CliRunner().invoke(main, ["charter", *args], env=env)

    def test_show_lists_the_phases_and_what_is_missing(self):
        shown = self.run_cli("show", "--dir", str(EXAMPLE))
        self.assertEqual(shown.exit_code, 0, shown.output)
        self.assertIn("NO (draft)", shown.output)
        self.assertIn("phases    0 charter, 1 literature, 3 study design", shown.output)
        self.assertNotIn("ideation", shown.output)
        self.assertIn("to sign   fill in: venue.ai_policy.url", shown.output)

    def test_a_lock_that_is_not_the_object_this_code_writes_is_refused_in_one_line(self):
        """Final review R-0099: a charter.lock.json that is JSON but not an object ended every charter
        command in a traceback (AttributeError), and one that is not JSON did not name the file."""
        directory = str(self.write(complete()))
        for text in ("[]", "null", "{"):
            (self.dir / charter.LOCK_NAME).write_text(text, encoding="utf-8")
            for words in (("show", "--dir", directory), ("sign", "--dir", directory, "--yes")):
                with self.subTest(text=text, words=words[0]):
                    done = self.run_cli(*words)
                    self.assertEqual(done.exit_code, 1, done.output)
                    self.assertIsInstance(done.exception, SystemExit, done.exception)
                    self.assertIn("charter.lock.json is not a lock file", done.output)
            self.assertEqual((self.dir / charter.LOCK_NAME).read_text(encoding="utf-8"), text)

    def test_sign_is_refused_until_the_policy_is_recorded_then_recorded_as_a_decision(self):
        directory = str(self.write(body()))
        refused = self.run_cli("sign", "--dir", directory, "--yes")
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn("venue.ai_policy.quoted_text", refused.output)
        self.write(complete())
        signed = self.run_cli("sign", "--dir", directory, "--yes")
        self.assertEqual(signed.exit_code, 0, signed.output)
        self.assertIn("signed by human:owner", signed.output)
        self.assertNotIn("to sign", self.run_cli("show", "--dir", directory).output)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        row = db.one("SELECT d.subject_type, d.subject_sha256, d.actor, p.name FROM decision d "
                     "JOIN project p ON p.id = d.project_id")
        self.assertEqual((row["subject_type"], row["actor"], row["name"]),
                         ("charter", "human:owner", "example-reproduction-study"))
        self.assertEqual(row["subject_sha256"], charter.load(self.dir).sha256)


if __name__ == "__main__":
    unittest.main()
