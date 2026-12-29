"""Registry client and the recorded search: nothing is sent unplanned, everything returned is kept."""

import copy
import gc
import http.client
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import yaml
from _util import HUMAN, agent, tool, world
from click.testing import CliRunner
from test_literature import QUERY, REVIEW, TEXT

from auditpapers import leads, literature, protocol, store
from auditpapers.cli import main
from auditpapers.contracts import errors_for
from auditpapers.db import connect
from auditpapers.hashing import sha256_file
from auditpapers.provenance import Provenance
from auditpapers.registries import base, crossref, openalex

PAGE = json.loads((Path(__file__).parent / "fixtures" / "openalex_works_page.json").read_text(encoding="utf-8"))
NOW = "2026-12-03T00:00:00.000Z"
CREDENTIAL = "placeholder-for-tests"


class FakeTransport:
    """Answers with the given pages in order and remembers what was asked."""

    def __init__(self, *pages):
        self.pages = list(pages) or [PAGE]
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        return json.dumps(self.pages[min(len(self.calls), len(self.pages)) - 1]).encode("utf-8")


def last_page():
    page = copy.deepcopy(PAGE)
    page["meta"]["next_cursor"] = None
    page["results"] = page["results"][:1]
    page["results"][0]["id"] = "https://openalex.org/W1"
    page["results"][0]["doi"] = "https://doi.org/10.5555/third"
    page["results"][0]["ids"] = {}
    page["results"][0]["locations"] = []
    page["results"][0]["title"] = "A third work"
    return page


class Mapping(unittest.TestCase):
    def test_a_returned_work_becomes_a_valid_record(self):
        first, second = (openalex.to_record(work, NOW) for work in PAGE["results"])
        for record in (first, second):
            self.assertEqual(errors_for("bibliographic_record", record), [])
        self.assertEqual((first["doi"], first["arxiv_id"], first["openalex_id"], first["year"]),
                         ("10.1609/aaai.v37i9.26317", "2205.13504", "W4382203079", 2023))
        self.assertEqual(first["authors"], ["Ailing Zeng", "Muxi Chen", "Lei Zhang", "Qiang Xu"])
        self.assertEqual(first["venue"], "Proceedings of the AAAI Conference on Artificial Intelligence")
        self.assertEqual((first["open_access"], first["retracted"], first["license"]), (True, False, None))
        self.assertTrue(first["abstract"].startswith("Recently, there has been a surge of Transformer-based"))
        self.assertIsNone(second["abstract"])
        self.assertEqual((second["doi"], second["arxiv_id"]), ("10.48550/arxiv.2310.06625", "2310.06625"))

    def test_the_preprint_doi_and_the_arxiv_id_are_the_same_work(self):
        second = openalex.to_record(PAGE["results"][1], NOW)
        self.assertEqual(literature.dedup_key(second), "arxiv:2310.06625")
        only_doi = dict(second, arxiv_id=None)
        only_arxiv = dict(second, doi=None, arxiv_id="arXiv:2310.06625v4")
        self.assertEqual(literature.dedup_key(only_doi), literature.dedup_key(only_arxiv))

    def test_a_work_without_title_or_id_is_not_turned_into_a_record(self):
        untitled = dict(PAGE["results"][0], title=None, display_name=None)
        self.assertIsNone(openalex.to_record(untitled, NOW))
        self.assertIsNone(openalex.to_record(dict(PAGE["results"][0], id="https://openalex.org/A1"), NOW))

    def test_abstract_is_rebuilt_in_word_order(self):
        self.assertEqual(openalex.abstract_text({"b": [1, 3], "a": [0], "c": [2]}), "a b c b")
        self.assertIsNone(openalex.abstract_text(None))

    def test_filters_carry_the_window_and_refuse_injection(self):
        text = openalex.filter_text({"type": "article", "is_retracted": False}, {"from_year": 2021, "to_year": 2026})
        self.assertEqual(text, "from_publication_date:2021-01-01,is_retracted:false,"
                               "to_publication_date:2026-12-31,type:article")
        for bad in ({"Type": "x"}, {"type": "a,is_oa:true"}, {"type": ""}, {"1type": "x"}):
            with self.assertRaises(base.RegistryError):
                openalex.filter_text(bad, None)


class Client(unittest.TestCase):
    def search(self, transport, key=None, limit=2, **extra):
        client = openalex.OpenAlex(credential=key, transport=transport)
        return client.search(QUERY, limit=limit, retrieved_at=NOW, **extra)

    def test_one_page_is_enough_when_the_limit_fits(self):
        transport = FakeTransport()
        found = self.search(transport)
        self.assertEqual(len(transport.calls), 1)
        url, headers = transport.calls[0]
        self.assertTrue(url.startswith("https://api.openalex.org/works?search="))
        self.assertIn("per_page=2", url)
        self.assertIn("cursor=%2A", url)
        self.assertNotIn("Authorization", headers)
        self.assertEqual((found.n_returned, found.n_matched, len(found.records)), (2, 94086, 2))
        self.assertFalse(found.complete)
        self.assertEqual(found.note, "cut at the protocol limit")
        self.assertAlmostEqual(found.cost_usd, 0.001)

    def test_without_a_key_only_the_first_page_is_read(self):
        transport = FakeTransport()
        found = self.search(transport, limit=5)
        self.assertEqual(len(transport.calls), 1)
        self.assertIn("no API key", found.note)
        self.assertEqual(found.n_returned, 2)

    def test_with_a_key_the_cursor_is_followed_and_the_key_stays_out_of_the_url(self):
        transport = FakeTransport(PAGE, last_page())
        found = self.search(transport, key=CREDENTIAL, limit=5)
        self.assertEqual(len(transport.calls), 2)
        self.assertIn("cursor=" + PAGE["meta"]["next_cursor"][:20], transport.calls[1][0])
        for url, headers in transport.calls:
            self.assertNotIn(CREDENTIAL, url)
            self.assertEqual(headers["Authorization"].split(), ["Bearer", CREDENTIAL])
        self.assertNotIn(CREDENTIAL, json.dumps(found.urls) + json.dumps(found.pages))
        self.assertEqual((found.n_returned, len(found.records)), (3, 3))
        self.assertAlmostEqual(found.cost_usd, 0.002)
        # Sweep S-117: the registry ended before the limit of 5; the note said the limit had cut the search.
        self.assertEqual(found.note, "the registry stopped sending before the limit: 3 of 94086 retrieved; "
                                     "run the search again")
        self.assertEqual(base.short_note(5, 94086, 5), "cut at the protocol limit")

    def test_a_registry_that_redirects_is_an_error_and_the_key_goes_nowhere_else(self):
        """Sweep S-118: urllib followed a redirect and sent the Authorization header to the new host."""
        import http.server
        import threading

        seen = []

        class Redirecting(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization")))
                if self.path == "/works":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Redirecting)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        request = base.urllib.request.Request(f"http://127.0.0.1:{server.server_port}/works",
                                              headers={"Authorization": "Bearer " + CREDENTIAL})
        with self.assertRaises(base.urllib.error.HTTPError) as raised:
            base._open(request, timeout=5)
        self.assertEqual(raised.exception.code, 302)
        self.assertEqual([path for path, _ in seen], ["/works"])

    def test_the_limit_cuts_what_is_kept(self):
        found = self.search(FakeTransport(), limit=1)
        self.assertEqual((found.n_returned, len(found.records)), (1, 1))

    def test_scope_and_filters_reach_the_request(self):
        transport = FakeTransport()
        self.search(transport, scope="title_abstract", filters={"type": "article"},
                    window={"from_year": 2021, "to_year": 2026})
        url = transport.calls[0][0]
        self.assertIn("search.title_and_abstract=", url)
        self.assertIn("filter=from_publication_date%3A2021-01-01%2Cto_publication_date%3A2026-12-31%2Ctype%3Aarticle",
                      url)
        with self.assertRaises(base.RegistryError):
            self.search(FakeTransport(), scope="everything")

    def test_unusable_answers_and_oversized_requests_are_errors(self):
        with self.assertRaises(base.RegistryError):
            self.search(lambda url, headers: b"<html>busy</html>")
        with self.assertRaises(base.RegistryError):
            self.search(lambda url, headers: b'{"error": "nope"}')
        client = openalex.OpenAlex(transport=FakeTransport())
        with self.assertRaises(base.RegistryError):
            client.search("term " * 1000, limit=2, retrieved_at=NOW)

    def test_a_page_whose_results_or_meta_are_of_another_kind_is_not_a_result_page(self):
        """Final review R-0012: `"results": null` or a `meta` that is a string ended in a
        TypeError or AttributeError past the check of the page."""
        for change in ({"results": None}, {"results": {"a": 1}}, {"meta": "busy"}, {"meta": [1]}):
            with self.subTest(change), self.assertRaisesRegex(base.RegistryError, "not a result page"):
                self.search(FakeTransport(dict(copy.deepcopy(PAGE), **change)))
        found = self.search(FakeTransport({"results": [], "meta": None}))      # an empty last page
        self.assertEqual((found.n_returned, found.records), (0, []))

    def test_untitled_works_are_counted_not_hidden(self):
        page = copy.deepcopy(PAGE)
        page["results"][1]["title"] = page["results"][1]["display_name"] = None
        found = self.search(FakeTransport(page))
        self.assertEqual((found.n_returned, len(found.records), found.skipped),
                         (2, 1, ["https://openalex.org/W4387561305"]))

    def test_plain_http_is_refused(self):
        with mock.patch("auditpapers.registries.base._open",
                        side_effect=AssertionError("network call attempted")), \
                self.assertRaises(base.RegistryError):
            openalex._http_get("http://api.openalex.org/works", {})


class Answer:
    """A stand-in for what ``urlopen`` returns: its ``read`` gives the body or raises."""

    def __init__(self, error=None, body=b"{}"):
        self.error, self.body = error, body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *args):
        if self.error is not None:
            raise self.error
        return self.body


class WireFailures(unittest.TestCase):
    """The one https GET: whatever goes wrong on the wire is a registry error, never a traceback."""

    def get(self, opened):
        with mock.patch.object(base, "_open", opened):
            return base.http_get("https://api.crossref.org/works/x", {}, name="Crossref", timeout=1)

    def test_a_good_answer_is_returned(self):
        self.assertEqual(self.get(lambda request, timeout: Answer(body=b"ok")), b"ok")

    def test_a_stall_or_a_dropped_connection_is_a_registry_error(self):
        def refuse(error):
            def opened(request, timeout):
                raise error
            return opened

        failures = {
            "read timeout": lambda request, timeout: Answer(TimeoutError("The read operation timed out")),
            "open timeout": refuse(TimeoutError("timed out")),
            "cut short": lambda request, timeout: Answer(http.client.IncompleteRead(b"{\"mess")),
            "reset": lambda request, timeout: Answer(ConnectionResetError(104, "Connection reset by peer")),
            "remote closed": refuse(http.client.RemoteDisconnected("Remote end closed connection")),
            "bad status": refuse(http.client.BadStatusLine("HTTP/1.1 9x")),
            "not reached": refuse(urllib.error.URLError("no route")),
        }
        for what, opened in failures.items():
            with self.assertRaises(base.RegistryError, msg=what) as raised:
                self.get(opened)
            self.assertIsNone(raised.exception.status, what)
            self.assertIn("Crossref", str(raised.exception), what)

    def test_a_lead_whose_registry_stalls_is_recorded_and_stays_waiting(self):
        db, project, _ = world()
        self.addCleanup(db.close)
        lead_id = leads.add(db, project, channel="owner", given="10.1609/aaai.v37i9.26317", prov=HUMAN)

        def stalled(request, timeout):
            return Answer(TimeoutError("The read operation timed out"))

        with mock.patch.object(base, "_open", stalled):
            out = leads.resolve(db, project, lead_id, clients={"crossref": crossref.Crossref()},
                                prov=tool(name="tool:resolver"))
        self.assertEqual(out["outcome"], "unresolved")
        self.assertTrue(out["reason"].startswith("registry-error"), out["reason"])
        self.assertEqual(leads.pending(db, project), [lead_id])
        self.assertEqual(len(db.query("SELECT id FROM lead_resolution")), 1)


class RecordedSearch(unittest.TestCase):
    def setUp(self):
        self.db, self.a, _ = world()
        self.addCleanup(self.db.close)
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-", ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name) / "var"
        self.dir = Path(self._tmp.name) / "review"
        self.dir.mkdir()
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(REVIEW), encoding="utf-8")

    def run_search(self, transport, proto=None, **changes):
        args = {"project_id": self.a, "protocol": proto or protocol.sign(self.dir, "human:owner", "review_protocol"),
                "registry": "openalex", "query": QUERY, "client": openalex.OpenAlex(transport=transport),
                "home": self.home, "prov": tool(name="tool:openalex")}
        args.update(changes)
        return literature.run_search(self.db, **args)

    def test_nothing_is_sent_for_an_unsigned_protocol_or_an_unplanned_query(self):
        transport = FakeTransport()
        with self.assertRaises(literature.LiteratureError):
            self.run_search(transport, proto=protocol.load(self.dir, "review_protocol"))
        with self.assertRaises(literature.LiteratureError):
            self.run_search(transport, query="a query nobody planned")
        with self.assertRaises(literature.LiteratureError):
            self.run_search(transport, registry="crossref")
        self.assertEqual(transport.calls, [])
        self.assertFalse(self.home.exists())

    def test_the_raw_response_is_kept_and_the_search_row_points_at_it(self):
        transport = FakeTransport()
        out = self.run_search(transport)
        run = self.db.one("SELECT * FROM search_run WHERE id = ?", (out["search_run_id"],))
        stored = self.home / run["response_uri"]
        self.assertEqual(sha256_file(stored), run["response_sha256"])
        raw = json.loads(stored.read_text(encoding="utf-8"))
        self.assertEqual(raw["pages"], [PAGE])
        self.assertEqual(raw["urls"], [transport.calls[0][0]])
        self.assertEqual((run["n_hits"], run["n_matched"], run["protocol_signed"]), (2, 94086, 1))
        self.assertEqual(json.loads(run["filters_json"]),
                         {"scope": "all", "filters": {}, "window": {"from_year": 2021, "to_year": 2026}})
        self.assertIn("from_publication_date%3A2021-01-01", transport.calls[0][0])
        self.assertEqual((out["n_returned"], out["n_matched"], len(out["paper_ids"])), (2, 94086, 2))
        titles = [r["title"] for r in self.db.query("SELECT title FROM paper ORDER BY id")]
        self.assertEqual(titles[0], "Are Transformers Effective for Time Series Forecasting?")

    def test_running_the_same_search_again_adds_a_run_not_papers(self):
        first = self.run_search(FakeTransport())
        second = self.run_search(FakeTransport())
        self.assertNotEqual(first["search_run_id"], second["search_run_id"])
        self.assertEqual(first["paper_ids"], second["paper_ids"])
        self.assertEqual(len(self.db.query("SELECT id FROM paper")), 2)
        self.assertEqual(len(self.db.query("SELECT id FROM search_run")), 2)

    def test_a_client_for_another_registry_is_refused(self):
        client = openalex.OpenAlex(transport=FakeTransport())
        client.name = "crossref"
        with self.assertRaises(literature.LiteratureError):
            self.run_search(FakeTransport(), client=client)


class DocumentVersion(unittest.TestCase):
    def setUp(self):
        self.db, self.a, _ = world()
        self.addCleanup(self.db.close)
        self.paper_id = literature.register_paper(self.db, self.a, openalex.to_record(PAGE["results"][0], NOW),
                                                  tool(name="tool:openalex"))

    def add(self, version):
        return literature.add_document(self.db, project_id=self.a, paper_id=self.paper_id, text=TEXT,
                                       version=version, extractor="pdftotext 24.02", access="open",
                                       prov=tool(name="tool:ingest"))

    def test_version_identifiers(self):
        self.assertEqual(literature.version_ref("arxiv:arXiv:2205.13504v3"), ("arxiv", "2205.13504v3"))
        self.assertEqual(literature.version_ref("doi:https://doi.org/10.1609/AAAI.v37i9.26317"),
                         ("doi", "10.1609/aaai.v37i9.26317"))
        self.assertEqual(literature.version_ref("file:" + "a" * 64), ("file", "a" * 64))
        for bad in ("arXiv v3", "arxiv:2205.13504", "doi:nothing", "file:abc", "v3", ""):
            with self.assertRaises(literature.LiteratureError):
                literature.version_ref(bad)

    def test_a_text_is_never_filed_under_another_work(self):
        for foreign in ("arxiv:2310.06625v4", "doi:10.5555/other"):
            with self.assertRaises(literature.LiteratureError):
                self.add(foreign)
        self.assertEqual(self.db.query("SELECT id FROM document"), [])

    def test_the_stored_version_is_the_normalized_identifier(self):
        out = self.add("arxiv:https://arxiv.org/abs/2205.13504v3")
        row = self.db.one("SELECT version FROM document WHERE id = ?", (out["document_id"],))
        self.assertEqual(row["version"], "arxiv:2205.13504v3")

    def test_the_citation_names_the_version_that_was_read(self):
        claim = store.insert(self.db, "claim", {"project_id": self.a, "experiment_id": None, "text": "c"},
                             agent("agent:librarian"))
        quote = "LTSF-Linear outperforms existing complex Transformer-based models in all cases"
        for version, expected in (("doi:10.1609/aaai.v37i9.26317", "pass"), ("file:" + "b" * 64, None)):
            out = self.add(version) if version.startswith("doi") else literature.add_document(
                self.db, project_id=self.a, paper_id=self.paper_id, text=TEXT + "\n\nAnother copy.",
                version=version, extractor="x", access="manual", prov=tool(name="tool:ingest"))
            link = literature.cite(self.db, project_id=self.a, claim_id=claim, passage_id=out["passage_ids"][1],
                                   quote=quote, prov=tool(name="tool:citations"))
            state = {s["claim_passage_id"]: s for s in
                     literature.citation_status(self.db, project_id=self.a, claim_id=claim)}[link]
            self.assertEqual(state["levels"][2], expected)
        detail = self.db.one("SELECT details_json FROM citation_check WHERE level = 2")
        self.assertEqual(json.loads(detail["details_json"]), {"cite_as": "doi:10.1609/aaai.v37i9.26317"})


class CommandLine(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-", ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(gc.collect)
        self.home = Path(self._tmp.name) / "var"
        self.dir = Path(self._tmp.name) / "review"
        self.dir.mkdir()
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(REVIEW), encoding="utf-8")
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "OPENALEX_API_KEY": None,
                    "AUDITPAPERS_HUMAN": None}

    def run_cli(self, *args, transport=None):
        with mock.patch.object(openalex, "_http_get", transport or FakeTransport()):
            return CliRunner().invoke(main, ["literature", *args], env=self.env)

    def database(self):
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        return db

    def test_a_returned_work_outside_the_record_s_contract_stops_the_search_in_one_line(self):
        """Final review R-0012: a work whose year the contract of a record refuses ended
        `literature search` in a traceback."""
        directory = str(self.dir)
        self.assertEqual(self.run_cli("sign", "--dir", directory, "--yes").exit_code, 0)
        page = copy.deepcopy(PAGE)
        page["results"][0]["publication_year"] = 1400
        searched = self.run_cli("search", "--dir", directory, transport=FakeTransport(page))
        self.assertIsInstance(searched.exception, SystemExit, repr(searched.exception))
        self.assertIn("does not fit the contract of a bibliographic record", searched.output)
        self.assertEqual(self.database().query("SELECT id FROM paper"), [])

    def test_from_protocol_to_decision(self):
        directory = str(self.dir)
        shown = self.run_cli("show", "--dir", directory)
        self.assertEqual(shown.exit_code, 0, shown.output)
        self.assertIn("NO (draft)", shown.output)

        transport = FakeTransport()
        refused = self.run_cli("search", "--dir", directory, transport=transport)
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn("not signed", refused.output)
        self.assertEqual(transport.calls, [])

        signed = self.run_cli("sign", "--dir", directory, "--yes")
        self.assertEqual(signed.exit_code, 0, signed.output)
        self.assertIn("signed by human:owner", signed.output)

        searched = self.run_cli("search", "--dir", directory, transport=transport)
        self.assertEqual(searched.exit_code, 0, searched.output)
        self.assertIn("matched 94086, retrieved 2, papers 2", searched.output)
        self.assertIn("no API key: only the first page was read", searched.output)

        listed = self.run_cli("papers", "--dir", directory, "--pending")
        self.assertEqual(listed.exit_code, 0, listed.output)
        paper_id = listed.output.split()[0]
        self.assertTrue(paper_id.startswith("pap_"))
        self.assertIn("[untouched]", listed.output)

        no_criterion = self.run_cli("decide", paper_id, "exclude", "--dir", directory)
        self.assertNotEqual(no_criterion.exit_code, 0)
        decided = self.run_cli("decide", paper_id, "exclude", "--dir", directory, "--criterion", "E2",
                               "--reason", "about anomaly detection")
        self.assertEqual(decided.exit_code, 0, decided.output)

        status = self.run_cli("status", "--dir", directory)
        self.assertEqual(status.exit_code, 0, status.output)
        self.assertIn("title_abstract  papers 2: decided include 0, exclude 1, unsure 0; proposed only 0; "
                      "untouched 1", status.output)
        self.assertEqual(len(self.run_cli("papers", "--dir", directory, "--pending").output.splitlines()), 1)

    def test_an_edited_protocol_has_no_searches_of_its_own(self):
        directory = str(self.dir)
        self.run_cli("sign", "--dir", directory, "--yes")
        self.run_cli("search", "--dir", directory)
        edited = dict(REVIEW, question="Another question.")
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(edited), encoding="utf-8")
        status = self.run_cli("status", "--dir", directory)
        self.assertNotEqual(status.exit_code, 0)
        self.assertIn("no recorded search", status.output)
        self.assertNotEqual(self.run_cli("search", "--dir", directory).exit_code, 0)

    def test_trace_says_whether_a_claim_can_be_cited(self):
        directory = str(self.dir)
        self.run_cli("sign", "--dir", directory, "--yes")
        self.run_cli("search", "--dir", directory)
        db = self.database()
        project_id = db.one("SELECT id FROM project WHERE name = ?", (REVIEW["id"],))["id"]
        paper_id = db.one("SELECT id FROM paper WHERE doi = ?", ("10.1609/aaai.v37i9.26317",))["id"]
        out = literature.add_document(db, project_id=project_id, paper_id=paper_id, text=TEXT,
                                      version="arxiv:2205.13504v3", extractor="pdftotext 24.02", access="open",
                                      prov=tool(name="tool:ingest"))
        claim = store.insert(db, "claim", {"project_id": project_id, "experiment_id": None,
                                           "text": "A linear model beats the Transformer baselines."},
                             agent("agent:librarian"))
        link = literature.cite(db, project_id=project_id, claim_id=claim, passage_id=out["passage_ids"][1],
                               quote="LTSF-Linear outperforms existing complex Transformer-based models",
                               prov=tool(name="tool:citations"))
        pending = self.run_cli("trace", claim, "--project", REVIEW["id"])
        self.assertNotEqual(pending.exit_code, 0)
        self.assertIn("read as  arxiv:2205.13504v3  passage 1, page 1", pending.output)
        self.assertIn("level 4 (the passage supports the claim) is not checked", pending.output)
        self.assertIn("    sentence Surprisingly, our results show that LTSF-Linear outperforms", pending.output)
        self.assertNotIn("CAUTION", pending.output)
        literature.check(db, project_id=project_id, claim_passage_id=link, level=4, outcome="pass",
                         method="human-judgment", prov=Provenance("human:owner", "tests"))
        usable = self.run_cli("trace", claim, "--project", REVIEW["id"])
        self.assertEqual(usable.exit_code, 0, usable.output)
        self.assertIn("every citation passed the four checks", usable.output)
        self.assertNotIn("usable:", usable.output)                     # sweep S-068: the list is not read here
        # Sweep S-097: stored words that are no longer in the stored passage ended `verify` in an exception.
        with mock.patch.object(literature, "quote_context", side_effect=literature.QuoteNotFound("gone")):
            status = literature.citation_status(db, project_id=project_id, claim_id=claim)
            problems = literature.verify(db, claim, project_id=project_id)
        self.assertEqual((status[0]["verified"], status[0]["context"]["not_found"]), (False, True))
        self.assertTrue(any("the quote is not in the passage" in problem for problem in problems), problems)


if __name__ == "__main__":
    unittest.main()
