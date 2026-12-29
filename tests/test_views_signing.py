"""Signing a protocol or a charter: once, the body shown, and recorded with its decision (cli-P3, cli-M1)."""

import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import DRAFT_PROTOCOL_DIR, ROOT, agent, memory_db, temp_home
from click.testing import CliRunner
from test_charter import complete

from auditpapers import charter, protocol
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.provenance import Provenance

EXAMPLES = ROOT / "protocols" / "examples"
OWNER = Provenance("human:owner", "tests")
SOMEONE = Provenance("human:someone-else", "tests")


def signing():
    from auditpapers import signing as module
    return module


class Folder(unittest.TestCase):
    """A copy of an unsigned protocol of each contract, and a complete charter, in a temporary folder."""

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        # The study keeps its place among the files its protocol names by relative path (the manifest of
        # its dataset, the pinned manifest of a third-party model): `study sign` reads them before it signs.
        self.folders = {"protocol": root / "pilot", "review_protocol": root / "review",
                        "study_protocol": root / "protocols" / "examples" / "study", "charter": root / "charter"}
        shutil.copytree(DRAFT_PROTOCOL_DIR, self.folders["protocol"])
        shutil.copytree(EXAMPLES / "literature-review", self.folders["review_protocol"])
        shutil.copytree(EXAMPLES / "study", self.folders["study_protocol"])
        for named in ("protocols/dlinear-etth1-h96/dataset_manifest.yaml", "third_party/patchtst/manifest.yaml"):
            (root / named).parent.mkdir(parents=True)
            shutil.copy(ROOT / named, root / named)
        self.folders["charter"].mkdir()
        (self.folders["charter"] / charter.FILE_NAME).write_text(yaml.safe_dump(complete()), encoding="utf-8")
        self.db = memory_db()
        self.addCleanup(self.db.close)

    def load(self, contract):
        folder = self.folders[contract]
        return charter.load(folder) if contract == "charter" else protocol.load(folder, contract)

    def lock(self, contract) -> Path:
        return self.folders[contract] / (charter.LOCK_NAME if contract == "charter" else protocol.LOCK_NAME)

    def edit(self, contract):
        """Change the body on disk, as an editor saving the file would."""
        path = self.folders[contract] / (charter.FILE_NAME if contract == "charter" else "protocol.yaml")
        body = yaml.safe_load(path.read_text(encoding="utf-8"))
        body["version"] = str(body["version"]) + "-edited"
        path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")

    def decisions(self):
        return self.db.query("SELECT d.subject_type, d.subject_id, d.subject_sha256, d.actor, d.rationale "
                             "FROM decision d ORDER BY d.created_at, d.id")

    def projects(self):
        return [row["name"] for row in self.db.query("SELECT name FROM project")]


class ProtocolSign(Folder):
    def test_the_lock_says_who_signed_and_when(self):
        signed = protocol.sign(self.folders["protocol"], "human:owner")
        lock = json.loads(self.lock("protocol").read_text(encoding="utf-8"))
        self.assertEqual((signed.signed, signed.signed_by, signed.signed_at), (True, "human:owner", lock["signed_at"]))
        self.assertEqual(self.load("protocol").signed_at, lock["signed_at"])

    def test_the_body_signed_is_the_body_shown(self):
        shown = self.load("protocol").sha256
        self.edit("protocol")
        with self.assertRaisesRegex(protocol.ProtocolChanged, "changed since it was shown"):
            protocol.sign(self.folders["protocol"], "human:owner", expected_sha256=shown)
        self.assertFalse(self.lock("protocol").exists())

    def test_a_new_version_of_a_signed_body_is_signed_anew(self):
        first = protocol.sign(self.folders["protocol"], "human:owner")
        self.edit("protocol")
        second = protocol.sign(self.folders["protocol"], "human:someone-else")
        self.assertNotEqual(second.sha256, first.sha256)
        self.assertEqual((second.signed, second.signed_by), (True, "human:someone-else"))


class TheOwnersAct(Folder):
    """signing.sign: what the sign commands are to call."""

    def test_a_first_signature_writes_the_lock_and_one_decision_for_the_hash_shown(self):
        for contract in ("protocol", "review_protocol", "study_protocol", "charter"):
            with self.subTest(contract=contract):
                shown = self.load(contract)
                out = signing().sign(self.db, self.folders[contract], OWNER, shown_sha256=shown.sha256,
                                     contract=contract)
                self.assertEqual((out["already"], out["sha256"], out["signed_by"]), (False, shown.sha256, "human:owner"))
                self.assertTrue(self.load(contract).signed)
                decision = self.decisions()[-1]
                self.assertEqual((decision["subject_type"], decision["subject_id"], decision["subject_sha256"],
                                  decision["actor"]),
                                 ("charter" if contract == "charter" else "protocol", shown.body["id"], shown.sha256,
                                  "human:owner"))
                self.assertEqual(decision["rationale"], signing().RATIONALE[contract])
                self.assertIn(shown.body["id"], self.projects())

    def test_a_body_already_signed_is_not_signed_again_and_no_decision_is_added(self):
        shown = self.load("study_protocol").sha256
        signing().sign(self.db, self.folders["study_protocol"], OWNER, shown_sha256=shown, contract="study_protocol")
        lock = self.lock("study_protocol").read_bytes()
        out = signing().sign(self.db, self.folders["study_protocol"], SOMEONE, shown_sha256=shown,
                             contract="study_protocol")
        self.assertEqual((out["already"], out["signed_by"], out["decision_recorded"]), (True, "human:owner", True))
        self.assertTrue(out["signed_at"])
        self.assertEqual(self.lock("study_protocol").read_bytes(), lock)
        self.assertEqual(len(self.decisions()), 1)

    def test_a_signature_whose_decision_was_never_recorded_is_said(self):
        # The sign commands wrote the lock before opening the database: a failure there left a
        # signed folder with no decision. Signing again writes nothing, and says so.
        protocol.sign(self.folders["protocol"], "human:owner")
        out = signing().sign(self.db, self.folders["protocol"], OWNER, shown_sha256=self.load("protocol").sha256)
        self.assertEqual((out["already"], out["decision_recorded"]), (True, False))
        self.assertEqual((self.decisions(), self.projects()), ([], []))

    def test_a_body_changed_since_it_was_shown_is_not_signed_and_nothing_is_recorded(self):
        for contract in ("study_protocol", "charter"):
            with self.subTest(contract=contract):
                shown = self.load(contract).sha256
                self.edit(contract)
                with self.assertRaisesRegex(signing().SigningError, "changed since it was shown"):
                    signing().sign(self.db, self.folders[contract], OWNER, shown_sha256=shown, contract=contract)
                self.assertFalse(self.lock(contract).exists())
        self.assertEqual((self.decisions(), self.projects()), ([], []))

    def test_the_checks_run_again_on_the_body_that_is_signed(self):
        shown = self.load("study_protocol")
        with self.assertRaisesRegex(signing().SigningError, "a file the design names is missing"):
            signing().sign(self.db, self.folders["study_protocol"], OWNER, shown_sha256=shown.sha256,
                           contract="study_protocol", check=lambda found: ["a file the design names is missing"])
        self.assertFalse(self.lock("study_protocol").exists())
        self.assertEqual((self.decisions(), self.projects()), ([], []))

    def test_a_lock_that_cannot_be_written_records_no_decision(self):
        shown = self.load("protocol").sha256
        with mock.patch.object(Path, "write_text", side_effect=OSError("read-only folder")), \
                self.assertRaises(OSError):
            signing().sign(self.db, self.folders["protocol"], OWNER, shown_sha256=shown)
        self.assertFalse(self.lock("protocol").exists())
        self.assertEqual((self.decisions(), self.projects()), ([], []))

    def test_a_failure_after_the_lock_was_written_puts_the_earlier_lock_back(self):
        folder = self.folders["protocol"]
        protocol.sign(folder, "human:owner")
        earlier = self.lock("protocol").read_bytes()
        self.edit("protocol")                                   # the earlier signature is of another body
        shown = self.load("protocol").sha256
        real, calls = protocol.load, []

        def failing_reload(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:                                  # the reload after the lock is written
                raise RuntimeError("the reload failed")
            return real(*args, **kwargs)

        with mock.patch.object(protocol, "load", side_effect=failing_reload), \
                self.assertRaisesRegex(RuntimeError, "reload failed"):
            signing().sign(self.db, folder, SOMEONE, shown_sha256=shown)
        self.assertEqual(self.lock("protocol").read_bytes(), earlier)
        self.assertFalse(self.load("protocol").signed)
        self.assertEqual((self.decisions(), self.projects()), ([], []))

    def test_a_signed_review_has_its_version_on_record_with_its_decision(self):
        """Final review R-0046: the row of a signed review was written by the command after the signature,
        so signing.sign alone left a signed review with no recorded version."""
        shown = self.load("review_protocol")
        out = signing().sign(self.db, self.folders["review_protocol"], OWNER, shown_sha256=shown.sha256,
                             contract="review_protocol")
        rows = self.db.query("SELECT project_id, name, sha256, signed FROM protocol")
        self.assertEqual([(row["project_id"], row["name"], row["sha256"], bool(row["signed"])) for row in rows],
                         [(out["project_id"], shown.body["id"], shown.sha256, True)])

    def test_a_review_whose_version_cannot_be_recorded_is_not_signed(self):
        """Final review R-0046: a failure between the signature of a review and the write of its version
        left a lock and a decision with no version; the three now stand or fall together."""
        from auditpapers import literature
        folder = self.folders["review_protocol"]
        protocol.sign(folder, "human:owner", "review_protocol")
        earlier = self.lock("review_protocol").read_bytes()
        self.edit("review_protocol")                            # the earlier signature is of another body
        shown = self.load("review_protocol").sha256
        with mock.patch.object(literature, "register_protocol", side_effect=RuntimeError("the write failed")), \
                self.assertRaisesRegex(RuntimeError, "the write failed"):
            signing().sign(self.db, folder, SOMEONE, shown_sha256=shown, contract="review_protocol")
        self.assertEqual(self.lock("review_protocol").read_bytes(), earlier)
        self.assertEqual((self.decisions(), self.projects(), self.db.query("SELECT id FROM protocol")), ([], [], []))

    def test_a_charter_body_on_record_is_not_signed_again_whatever_its_lock_says(self):
        """Final review R-0028: a charter whose body the database holds as signed, its lock gone or holding another body, ended in sqlite3.IntegrityError."""
        folder, path = self.folders["charter"], self.folders["charter"] / charter.FILE_NAME
        first = path.read_bytes()
        signing().sign(self.db, folder, OWNER, shown_sha256=self.load("charter").sha256, contract="charter")
        self.lock("charter").unlink()                           # the lock was deleted, or never committed
        with self.assertRaisesRegex(signing().SigningError,
                                    r"already on record as signed.*lock file charter\.lock\.json is missing"
                                    r".*nothing was signed"):
            signing().sign(self.db, folder, OWNER, shown_sha256=self.load("charter").sha256, contract="charter")
        self.assertFalse(self.lock("charter").exists())
        self.assertEqual(len(self.decisions()), 1)
        self.edit("charter")                                    # a second body signed, then the file edited back
        signing().sign(self.db, folder, OWNER, shown_sha256=self.load("charter").sha256, contract="charter")
        second = self.lock("charter").read_bytes()
        path.write_bytes(first)
        with self.assertRaisesRegex(signing().SigningError, "already on record as signed") as refused:
            signing().sign(self.db, folder, OWNER, shown_sha256=self.load("charter").sha256, contract="charter")
        self.assertNotIn("missing", str(refused.exception))
        self.assertEqual(self.lock("charter").read_bytes(), second)
        self.assertEqual(len(self.decisions()), 2)

    def test_only_a_human_signs_and_a_refusal_records_nothing(self):
        shown = self.load("charter").sha256
        with self.assertRaises(PermissionError):
            signing().sign(self.db, self.folders["charter"], agent("agent:planner"), shown_sha256=shown,
                           contract="charter")
        self.assertFalse(self.lock("charter").exists())
        self.assertEqual((self.decisions(), self.projects()), ([], []))

    def test_a_charter_with_a_field_only_the_owner_fills_still_empty_is_not_signed(self):
        body = complete()
        body["venue"]["template"] = ""
        (self.folders["charter"] / charter.FILE_NAME).write_text(yaml.safe_dump(body), encoding="utf-8")
        with self.assertRaisesRegex(charter.CharterError, "venue.template"):
            signing().sign(self.db, self.folders["charter"], OWNER, shown_sha256=self.load("charter").sha256,
                           contract="charter")
        self.assertEqual((self.decisions(), self.projects()), ([], []))


class TheCommands(Folder):
    """views-R2: what a sign command says and records agrees with the lock it leaves.

    The commands sign through signing.sign: a second signature by someone else writes nothing,
    and what is printed names the signer the lock holds.
    """

    def run_cli(self, group, contract, human):
        env = {"AUDITPAPERS_HOME": str(Path(self._tmp.name) / "home"), "AUDITPAPERS_DB_URL": None,
               "AUDITPAPERS_HUMAN": human}
        folder = [str(self.folders[contract])] if group == "study" else ["--dir", str(self.folders[contract])]
        return CliRunner().invoke(main, [group, "sign", *folder, "--yes"], env=env)

    def test_signing_again_as_someone_else_says_and_records_what_the_lock_holds(self):
        for group, contract in (("protocol", "protocol"), ("literature", "review_protocol"),
                                ("study", "study_protocol"), ("charter", "charter")):
            with self.subTest(command=group):
                for human in ("human:owner", "human:someone-else"):
                    out = self.run_cli(group, contract, human)
                    self.assertEqual(out.exit_code, 0, out.output)
                signer = json.loads(self.lock(contract).read_text(encoding="utf-8"))["signed_by"]
                self.assertIn(signer, out.output)
                self.assertNotIn(f"signed by {({'human:owner', 'human:someone-else'} - {signer}).pop()}", out.output)
                db = connect(f"sqlite:///{(Path(self._tmp.name) / 'home' / 'auditpapers.sqlite').as_posix()}")
                newest = db.one("SELECT actor FROM decision WHERE subject_id = ? ORDER BY created_at DESC, id DESC "
                                "LIMIT 1", (self.load(contract).body["id"],))
                db.close()
                self.assertEqual(newest["actor"], signer)


if __name__ == "__main__":
    unittest.main()
