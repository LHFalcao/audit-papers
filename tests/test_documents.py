"""The file of a paper: fetched from an open archive, or registered by hand; never guessed."""

import gc
import http.client
import sqlite3
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import HUMAN, agent, tool, world
from click.testing import CliRunner
from test_literature import REVIEW, record

from auditpapers import documents, literature, store
from auditpapers.cli import main
from auditpapers.data.fetch import HashMismatch
from auditpapers.db import connect
from auditpapers.hashing import sha256_file

PDF = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
FETCH = "tool:fetch"


class Downloader:
    def __init__(self, content=PDF):
        self.content, self.urls = content, []

    def __call__(self, url, target, timeout=120):
        self.urls.append(url)
        Path(target).write_bytes(self.content)


class Files(unittest.TestCase):
    def setUp(self):
        self.db, self.a, self.b = world()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.preprint = literature.register_paper(self.db, self.a, record(doi=None), tool(name="tool:arxiv"))
        self.published = literature.register_paper(
            self.db, self.a, record(arxiv_id=None, openalex_id=None), tool(name="tool:crossref"))

    def fetch(self, paper_id, download=None, **extra):
        return documents.fetch_pdf(self.db, self.a, paper_id, home=self.home, prov=tool(name=FETCH),
                                   download=download or Downloader(), **extra)

    def test_the_open_pdf_is_fetched_once_from_the_address_the_record_gives(self):
        download = Downloader()
        out = self.fetch(self.preprint, download)
        self.assertEqual(download.urls, ["https://arxiv.org/pdf/2205.13504v3"])
        self.assertEqual((out["version"], out["new"]), ("arxiv:2205.13504v3", True))
        self.assertEqual(sha256_file(self.home / out["uri"]), out["sha256"])
        row = self.db.one("SELECT * FROM artifact WHERE id = ?", (out["artifact_id"],))
        self.assertEqual((row["kind"], row["format"], row["actor"], row["source"]),
                         ("paper", "pdf", FETCH, f"paper:{self.preprint}@arxiv:2205.13504v3"))
        again = self.fetch(self.preprint, download)
        self.assertEqual((again["artifact_id"], again["new"], len(download.urls)), (out["artifact_id"], False, 1))
        self.assertEqual(documents.waiting(self.db, self.a), [])

    def test_a_download_cut_short_is_an_error_of_this_paper_not_a_traceback(self):
        class Cut:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def geturl(self):
                return "https://arxiv.org/pdf/2205.13504v3"

            def __init__(self, error):
                self.error = error

            def read(self, *args):
                raise self.error

        failures = (lambda request, timeout: Cut(http.client.IncompleteRead(b"%PDF-1.5")),
                    lambda request, timeout: Cut(ssl.SSLError(1, "[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC]")),
                    mock.Mock(side_effect=TimeoutError("timed out")))
        for failure in failures:
            with mock.patch.object(documents.urllib.request, "urlopen", failure), \
                    self.assertRaises(literature.LiteratureError) as raised:
                documents._http_download("https://arxiv.org/pdf/2205.13504v3", self.home / "paper.pdf", timeout=1)
            self.assertIn("could not be downloaded", str(raised.exception))
        self.assertEqual(self.db.query("SELECT id FROM artifact"), [])

    def test_a_file_shorter_than_the_server_announced_is_not_stored(self):
        """Sweep S-142: a connection closed early reads as an ordinary end, and the first bytes look like a PDF."""
        import io
        from types import MappingProxyType

        class Short(io.BytesIO):
            headers = MappingProxyType({"Content-Length": "5000"})

            def geturl(self):
                return "https://arxiv.org/pdf/2205.13504v3"

        with mock.patch.object(documents.urllib.request, "urlopen", lambda request, timeout: Short(b"%PDF-1.5 cut")), \
                self.assertRaises(literature.LiteratureError) as raised:
            documents._http_download("https://arxiv.org/pdf/2205.13504v3", self.home / "paper.pdf", timeout=1)
        self.assertIn("ended at 12 of the 5000 bytes announced", str(raised.exception))

    def test_a_paper_without_an_open_copy_is_not_fetched(self):
        download = Downloader()
        with self.assertRaises(documents.NotOpen):
            self.fetch(self.published, download)
        unversioned = literature.register_paper(
            self.db, self.a, record(doi=None, arxiv_id="2310.06625", openalex_id=None, title="Another work"),
            tool(name="tool:openalex"))
        with self.assertRaises(documents.NotOpen):
            self.fetch(unversioned, download)
        self.assertEqual(download.urls, [])
        self.assertEqual(documents.waiting(self.db, self.a), [self.preprint, unversioned])

    def test_a_record_without_a_version_is_completed_by_asking_the_archive_once(self):
        unversioned = literature.register_paper(
            self.db, self.a, record(doi=None, arxiv_id="2310.06625", openalex_id=None, title="Another work"),
            tool(name="tool:openalex"))
        self.assertIn(unversioned, documents.waiting(self.db, self.a))
        asked, download = [], Downloader()
        def versions(base):
            asked.append(base)
            return 4
        out = self.fetch(unversioned, download, versions=versions)
        self.assertEqual((out["version"], download.urls, asked),
                         ("arxiv:2310.06625v4", ["https://arxiv.org/pdf/2310.06625v4"], ["2310.06625"]))
        again = self.fetch(unversioned, download, versions=versions)
        self.assertEqual((again["new"], asked, len(download.urls)), (False, ["2310.06625"], 1))
        self.assertNotIn(unversioned, documents.waiting(self.db, self.a))
        with self.assertRaises(documents.NotOpen):
            self.fetch(self.published, download, versions=versions)
        unknown = literature.register_paper(
            self.db, self.a, record(doi=None, arxiv_id="2401.00001", openalex_id=None, title="A third work"),
            tool(name="tool:openalex"))
        with self.assertRaises(documents.NotOpen):
            self.fetch(unknown, download, versions=lambda base: None)

    def test_what_is_not_a_pdf_is_not_stored(self):
        for content in (b"<html><body>Sign in to continue</body></html>", b""):
            with self.assertRaises(literature.LiteratureError):
                self.fetch(self.preprint, Downloader(content))
        self.assertEqual(self.db.query("SELECT id FROM artifact"), [])
        self.assertFalse((self.home / "bronze").exists())

    def test_only_an_open_archive_over_https_counts_as_open(self):
        for url, expected in {
            "https://arxiv.org/pdf/2205.13504v3": True,
            "https://export.arxiv.org/pdf/2205.13504v3": True,
            "http://arxiv.org/pdf/2205.13504v3": False,
            "https://arxiv.org.example.net/pdf/2205.13504v3": False,
            "https://notarxiv.org/pdf/2205.13504v3": False,
            "https://publisher.example/article.pdf": False,
        }.items():
            self.assertEqual(documents._open_host(url), expected, url)

    def test_a_stored_file_that_changed_is_an_error_not_a_new_download(self):
        download = Downloader()
        out = self.fetch(self.preprint, download)
        (self.home / out["uri"]).write_bytes(PDF + b"tampered")
        with self.assertRaises(HashMismatch):
            self.fetch(self.preprint, download)
        self.assertEqual(len(download.urls), 1)

    def test_the_owner_registers_a_file_downloaded_by_hand(self):
        local = self.home / "downloads" / "article.pdf"
        local.parent.mkdir()
        local.write_bytes(PDF)
        out = documents.register_pdf(self.db, self.a, self.published, local, home=self.home, prov=HUMAN)
        self.assertEqual(out["version"], f"file:{sha256_file(local)}")
        self.assertTrue(local.exists())
        again = documents.register_pdf(self.db, self.a, self.published, local, home=self.home, prov=HUMAN)
        self.assertEqual((again["artifact_id"], again["new"]), (out["artifact_id"], False))
        self.assertEqual([kept["version"] for kept in documents.stored(self.db, self.a, self.published)],
                         [out["version"]])
        with self.assertRaises(literature.LiteratureError):
            documents.register_pdf(self.db, self.a, self.published, local, home=self.home, prov=tool(name=FETCH))
        page = self.home / "downloads" / "page.pdf"
        page.write_bytes(b"<html>")
        with self.assertRaises(literature.LiteratureError):
            documents.register_pdf(self.db, self.a, self.published, page, home=self.home, prov=HUMAN)

    def test_an_agent_fetches_nothing_and_projects_do_not_mix(self):
        with self.assertRaises(literature.LiteratureError):
            documents.fetch_pdf(self.db, self.a, self.preprint, home=self.home,
                                prov=agent("agent:librarian"), download=Downloader())
        with self.assertRaises(literature.LiteratureError):
            documents.fetch_pdf(self.db, self.b, self.preprint, home=self.home, prov=tool(name=FETCH),
                                download=Downloader())
        self.fetch(self.preprint)
        self.assertEqual(documents.stored(self.db, self.b, self.preprint), [])
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE artifact SET sha256 = 'x'")


class TheCurrentVersion(unittest.TestCase):
    def test_the_archive_is_asked_after_a_pause_and_no_answer_is_no_version(self):
        """Final review R-0059: the question of an identifier's current version, with its pause, was built
        inside the command and run by no test."""
        from types import SimpleNamespace

        from auditpapers.registries.base import RegistryError
        events = []

        class Client:
            def __init__(self, answer):
                self.answer = answer

            def lookup(self, base, *, retrieved_at):
                events.append(("asked", base))
                if isinstance(self.answer, Exception):
                    raise self.answer
                return SimpleNamespace(record=self.answer)

        with mock.patch.object(documents, "PAUSE_S", 0.25), \
                mock.patch.object(documents.time, "sleep", side_effect=lambda s: events.append(("pause", s))):
            self.assertEqual(documents.current_version(Client({"arxiv_id": "2310.06625v4"}))("2310.06625"), 4)
            self.assertEqual(events, [("pause", 0.25), ("asked", "2310.06625")])
            self.assertIsNone(documents.current_version(Client(None))("2310.06625"))
            self.assertIsNone(documents.current_version(Client(RegistryError("not reachable")))("2310.06625"))


class CommandLine(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(gc.collect)
        self.home = Path(self._tmp.name) / "var"
        self.dir = Path(self._tmp.name) / "review"
        self.dir.mkdir()
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(REVIEW), encoding="utf-8")
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "AUDITPAPERS_HUMAN": None}

    def run_cli(self, *args, download=None):
        with mock.patch.object(documents, "_http_download", download or Downloader()), \
                mock.patch.object(documents, "PAUSE_S", 0):
            return CliRunner().invoke(main, ["literature", *args, "--dir", str(self.dir)], env=self.env)

    def test_fetch_all_then_add_one_by_hand(self):
        self.assertEqual(CliRunner().invoke(main, ["init"], env=self.env).exit_code, 0)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        project = store.ensure_project(db, REVIEW["id"], HUMAN)
        first = literature.register_paper(db, project, record(doi=None), tool(name="tool:arxiv"))
        second = literature.register_paper(
            db, project, record(doi=None, arxiv_id="2310.06625v4", openalex_id=None, title="Another work"),
            tool(name="tool:arxiv"))
        closed = literature.register_paper(
            db, project, record(arxiv_id=None, openalex_id=None), tool(name="tool:crossref"))
        self.assertNotEqual(self.run_cli("fetch-pdf").exit_code, 0)
        download = Downloader()
        fetched = self.run_cli("fetch-pdf", "--all", download=download)
        self.assertEqual(fetched.exit_code, 0, fetched.output)
        self.assertEqual(fetched.output.count("fetched "), 2)
        self.assertEqual(len(download.urls), 2)
        self.assertIn("no paper is waiting", self.run_cli("fetch-pdf", "--all").output)
        self.assertIn("kept    ", self.run_cli("fetch-pdf", first).output)
        refused = self.run_cli("fetch-pdf", closed)
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn("add-pdf", refused.output)
        local = Path(self._tmp.name) / "article.pdf"
        local.write_bytes(PDF)
        added = self.run_cli("add-pdf", closed, str(local))
        self.assertEqual(added.exit_code, 0, added.output)
        self.assertIn("stored  ", added.output)
        self.assertEqual(len(documents.stored(db, project, second)), 1)


if __name__ == "__main__":
    unittest.main()
