"""Leads: a suggestion is not a paper until the issuer of its identifier says so."""

import gc
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import HUMAN, agent, tool, world
from click.testing import CliRunner
from test_literature import REVIEW

from auditpapers import leads, literature, store
from auditpapers.cli import main
from auditpapers.contracts import errors_for
from auditpapers.db import connect
from auditpapers.hashing import sha256_file
from auditpapers.provenance import PermissionDenied
from auditpapers.registries import arxiv, crossref
from auditpapers.registries import doi as doi_registry
from auditpapers.registries.base import RegistryError

FIXTURES = Path(__file__).parent / "fixtures"
FEED = (FIXTURES / "arxiv_feed.xml").read_bytes()
WORK = (FIXTURES / "crossref_work.json").read_bytes()
EMPTY_FEED = (b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
              b'<opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">0'
              b"</opensearch:totalResults></feed>")
ERROR_FEED = (b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>'
              b"<id>http://arxiv.org/api/errors#incorrect_id_format_for_9999.99999</id>"
              b"<title>Error</title><summary>incorrect id format</summary></entry></feed>")
NOW = "2026-12-06T00:00:00.000Z"
DLINEAR = "Are Transformers Effective for Time Series Forecasting?"
# The fixture feed with its second entry given the title of the first: two works carry one title.
TWICE_FEED = FEED.replace(b"iTransformer: Inverted Transformers Are Effective for Time Series Forecasting",
                          DLINEAR.encode())
RESOLVER = "tool:resolver"


class Wire:
    """Answers by the first matching part of the URL and remembers what was asked."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append(url)
        for part, answer in self.answers.items():
            if part in url:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise RegistryError("not found", status=404)


def clients(arxiv_answers=None, crossref_answers=None, doi_answers=None):
    wires = {"arxiv": Wire(arxiv_answers or {"api/query": FEED}),
             "crossref": Wire(crossref_answers if crossref_answers is not None else {"/works": WORK}),
             "doi": Wire(doi_answers or {})}
    made = {"arxiv": arxiv.Arxiv(transport=wires["arxiv"], sleep=lambda seconds: None),
            "crossref": crossref.Crossref(transport=wires["crossref"]),
            "doi": doi_registry.DoiResolver(transport=wires["doi"])}
    return made, wires


class Parsing(unittest.TestCase):
    def test_identifiers_and_links_are_read_as_what_they_carry(self):
        cases = {
            "2205.13504": ("arxiv", "2205.13504"),
            "arXiv:2205.13504v3": ("arxiv", "2205.13504v3"),
            "https://arxiv.org/abs/2205.13504": ("arxiv", "2205.13504"),
            "https://arxiv.org/pdf/2205.13504v2.pdf": ("arxiv", "2205.13504v2"),
            "10.1609/AAAI.v37i9.26317": ("doi", "10.1609/aaai.v37i9.26317"),
            "https://doi.org/10.1609/aaai.v37i9.26317": ("doi", "10.1609/aaai.v37i9.26317"),
            "doi:10.48550/arXiv.2205.13504": ("arxiv", "2205.13504"),
            "https://openreview.net/forum?id=abc": ("url", "https://openreview.net/forum?id=abc"),
            DLINEAR: ("title", "aretransformerseffectivefortimeseriesforecasting"),
        }
        for given, expected in cases.items():
            self.assertEqual(leads.parse(given), expected, given)

    def test_a_doi_in_a_link_is_read_without_its_percent_escapes(self):
        sici = "10.1002/(sici)1097-0258(19980430)17:8<857::aid-sim777>3.0.co;2-e"
        escaped = ("https://doi.org/10.1002/%28SICI%291097-0258%2819980430%2917%3A8%3C857%3A%3AAID-SIM777"
                   "%3E3.0.CO%3B2-E")
        plain = "https://dx.doi.org/10.1002/(SICI)1097-0258(19980430)17:8<857::AID-SIM777>3.0.CO;2-E"
        for link in (escaped, plain):
            self.assertEqual(leads.parse(link), ("doi", sici), link)

    def test_what_is_neither_an_identifier_nor_a_title_is_refused(self):
        for given in ("", "   ", "DLinear", "10.1609/"):
            with self.assertRaises(literature.LiteratureError):
                leads.parse(given)


class Clients(unittest.TestCase):
    def test_an_arxiv_entry_becomes_a_valid_record(self):
        total, entries = arxiv.parse_feed(FEED)
        first, second = (arxiv.to_record(entry, NOW) for entry in entries)
        self.assertEqual(total, 2)
        for record in (first, second):
            self.assertEqual(errors_for("bibliographic_record", record), [])
        self.assertEqual((first["title"], first["arxiv_id"], first["year"], first["doi"]),
                         (DLINEAR, "2205.13504v3", 2022, None))
        self.assertEqual(first["authors"], ["Ailing Zeng", "Muxi Chen", "Lei Zhang", "Qiang Xu"])
        self.assertEqual(first["pdf_url"], "https://arxiv.org/pdf/2205.13504v3")
        self.assertTrue(first["abstract"].endswith("forecasting (LTSF) task."))
        self.assertEqual((second["venue"], second["doi"]), ("ICLR 2024", "10.5555/example.published"))
        self.assertEqual(literature.dedup_key(first), "arxiv:2205.13504")

    def test_a_feed_with_a_document_type_or_an_entity_is_refused(self):
        for raw in (b'<?xml version="1.0"?><!DOCTYPE feed [<!ENTITY a "b">]><feed/>', b"<html></html>", b"{}"):
            with self.assertRaises(RegistryError):
                arxiv.parse_feed(raw)

    def test_an_unknown_arxiv_id_is_no_work_either_way(self):
        for feed in (EMPTY_FEED, ERROR_FEED):
            made, _ = clients({"api/query": feed})
            self.assertIsNone(made["arxiv"].lookup("2205.13504", retrieved_at=NOW).record)

    def test_an_answer_about_another_work_is_no_answer(self):
        made, wires = clients()
        self.assertIsNone(made["arxiv"].lookup("2401.00001", retrieved_at=NOW).record)
        self.assertIn("id_list=2401.00001", wires["arxiv"].calls[0])
        self.assertIsNone(made["crossref"].lookup("10.5555/other", retrieved_at=NOW).record)

    def test_the_arxiv_query_is_built_from_the_plan(self):
        window = {"from_year": 2022, "to_year": 2024}
        self.assertEqual(
            arxiv.search_text("linear forecasting", "all", {"cat": "cs.LG"}, window),
            "all:linear AND all:forecasting AND cat:cs.LG AND submittedDate:[202201010000 TO 202412312359]")
        self.assertEqual(arxiv.search_text("long-term", "title_abstract", None, None),
                         "(ti:long OR abs:long) AND (ti:term OR abs:term)")
        self.assertEqual(arxiv.search_text('ti:"time series" AND cat:stat.ML', "all", None, None),
                         '(ti:"time series" AND cat:stat.ML)')
        for filters in ({"is_oa": True}, {"cat": "cs.LG OR all:x"}):
            with self.assertRaises(RegistryError):
                arxiv.search_text("x", "all", filters, None)

    def test_a_search_pages_with_a_pause_and_stops_at_the_limit(self):
        pauses = []
        wire = Wire({"api/query": FEED})
        client = arxiv.Arxiv(transport=wire, sleep=pauses.append)
        with mock.patch.object(arxiv, "PAGE_SIZE", 2):
            found = client.search("transformers", limit=3, retrieved_at=NOW)
        self.assertEqual((len(wire.calls), pauses, found.n_returned, found.n_matched), (2, [arxiv.PAUSE_S], 3, 2))
        self.assertIn("start=2", wire.calls[1])
        self.assertIn("max_results=1", wire.calls[1])
        self.assertTrue(all(url.startswith("https://export.arxiv.org/api/query?") for url in found.urls))

    def test_a_crossref_work_becomes_a_valid_record(self):
        record = crossref.to_record(json.loads(WORK)["message"], NOW)
        self.assertEqual(errors_for("bibliographic_record", record), [])
        self.assertEqual((record["doi"], record["year"], record["work_type"]),
                         ("10.1609/aaai.v37i9.26317", 2023, "journal-article"))
        self.assertEqual(record["authors"], ["Ailing Zeng", "Muxi Chen", "Lei Zhang", "Qiang Xu"])
        self.assertTrue(record["abstract"].startswith("Recently, there has been a surge"))
        self.assertNotIn("<", record["abstract"])
        self.assertTrue(record["pdf_url"].endswith("/26089"))

    def test_an_unknown_doi_is_no_work_and_another_failure_is_a_failure(self):
        made, wires = clients(crossref_answers={})
        found = made["crossref"].lookup("10.1609/AAAI.v37i9.26317", retrieved_at=NOW)
        self.assertIsNone(found.record)
        self.assertEqual(wires["crossref"].calls, ["https://api.crossref.org/works/10.1609%2Faaai.v37i9.26317"])
        made, _ = clients(crossref_answers={"/works": RegistryError("Crossref answered 503", status=503)})
        with self.assertRaises(RegistryError):
            made["crossref"].lookup("10.1609/aaai.v37i9.26317", retrieved_at=NOW)

    def test_a_title_matches_exactly_one_work_or_nothing(self):
        items = [{"DOI": "10.5555/near", "title": ["Transformers in Time-Series Forecasting"]},
                 json.loads(WORK)["message"]]
        listing = json.dumps({"message": {"items": items}}).encode()
        made, _ = clients(crossref_answers={"query.bibliographic": listing})
        found = made["crossref"].find_title("are transformers effective, for time series forecasting", retrieved_at=NOW)
        self.assertEqual(found.record["doi"], "10.1609/aaai.v37i9.26317")
        self.assertIsNone(made["crossref"].find_title("Transformers in Time Series", retrieved_at=NOW).record)
        twice = json.dumps({"message": {"items": [items[1], dict(items[1], DOI="10.5555/copy")]}}).encode()
        made, _ = clients(crossref_answers={"query.bibliographic": twice})
        self.assertIsNone(made["crossref"].find_title(DLINEAR, retrieved_at=NOW).record)

    def test_an_arxiv_title_is_asked_as_a_phrase_then_by_its_longer_words(self):
        pauses = []
        wire = Wire({"ti%3A%22": EMPTY_FEED, "api/query": FEED})
        client = arxiv.Arxiv(transport=wire, sleep=pauses.append)
        found = client.find_title(DLINEAR, retrieved_at=NOW)
        self.assertEqual((found.record["arxiv_id"], len(found.earlier), pauses), ("2205.13504v3", 1, [arxiv.PAUSE_S]))
        self.assertIn("ti%3A%22Are+Transformers+Effective+for+Time+Series+Forecasting%22", wire.calls[0])
        self.assertIn("ti%3ATransformers+AND+ti%3AEffective+AND+ti%3ATime", wire.calls[1])
        self.assertNotIn("ti%3AAre", wire.calls[1])
        at_once = arxiv.Arxiv(transport=Wire({"api/query": FEED}), sleep=pauses.append)
        self.assertEqual(at_once.find_title(DLINEAR, retrieved_at=NOW).earlier, [])
        self.assertIsNone(client.find_title("Are Transformers Effective", retrieved_at=NOW).record)

    def test_an_arxiv_title_several_works_carry_is_not_resolved_by_a_later_answer(self):
        """Final review R-0810: two exact titles in the phrase answer were forgotten when the word query
        then returned one of them, and that one was taken as the work."""
        wire = Wire({"ti%3A%22": TWICE_FEED, "api/query": FEED})
        found = arxiv.Arxiv(transport=wire, sleep=lambda seconds: None).find_title(DLINEAR, retrieved_at=NOW)
        self.assertEqual((found.record, found.matches, len(wire.calls)), (None, 2, 1))

    def test_doi_org_says_whether_a_doi_exists(self):
        made, wires = clients(doi_answers={"10.5281/zenodo.1": b'{"responseCode": 1}'})
        self.assertTrue(made["doi"].exists("10.5281/zenodo.1"))
        self.assertFalse(made["doi"].exists("10.5555/nothing"))
        self.assertEqual(wires["doi"].calls[0], "https://doi.org/api/handles/10.5281/zenodo.1")

    def test_registries_are_asked_over_https_only(self):
        # The guard is on what `http_get` opens through (review of the sweep's fixes, R-10 and R-20: it
        # was on urlopen, which is no longer called, so a lost check would have reached the network).
        with mock.patch("auditpapers.registries.base._open",
                        side_effect=AssertionError("network call attempted")) as opened:
            for module in (arxiv, crossref, doi_registry):
                with self.assertRaises(RegistryError):
                    module._http_get("http://example.org/", {})
        opened.assert_not_called()


class Resolution(unittest.TestCase):
    def setUp(self):
        self.db, self.a, self.b = world()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)

    def lead(self, given, channel="owner", prov=HUMAN, **extra):
        return leads.add(self.db, self.a, channel=channel, given=given, prov=prov, **extra)

    def resolve(self, lead_id, made=None, **extra):
        return leads.resolve(self.db, self.a, lead_id, clients=made or clients()[0],
                             prov=tool(name=RESOLVER), home=self.home, **extra)

    def test_an_arxiv_lead_becomes_a_paper_from_the_registry_record(self):
        out = self.resolve(self.lead("https://arxiv.org/abs/2205.13504"))
        self.assertEqual((out["outcome"], out["is_new"], out["resolver"]), ("resolved", True, "arxiv"))
        paper = self.db.one("SELECT * FROM paper WHERE id = ?", (out["paper_id"],))
        self.assertEqual((paper["title"], paper["registry"], paper["actor"], paper["arxiv_id"]),
                         (DLINEAR, "arxiv", RESOLVER, "2205.13504v3"))
        row = self.db.one("SELECT * FROM lead_resolution WHERE id = ?", (out["resolution_id"],))
        self.assertEqual(sha256_file(self.home / row["response_uri"]), row["response_sha256"])

    def test_two_channels_naming_one_work_give_one_paper(self):
        first = self.resolve(self.lead("2205.13504"))
        again = self.resolve(self.lead("arXiv:2205.13504v3", channel="professor"))
        by_doi = self.resolve(self.lead("10.48550/arXiv.2205.13504", channel="references:pap_x"))
        self.assertEqual({first["paper_id"]}, {again["paper_id"], by_doi["paper_id"]})
        self.assertEqual((first["is_new"], again["is_new"], by_doi["is_new"]), (True, False, False))
        self.assertEqual(len(self.db.query("SELECT id FROM paper")), 1)

    def test_the_same_suggestion_from_the_same_channel_is_one_lead(self):
        self.assertEqual(self.lead("2205.13504"), self.lead(" arxiv:2205.13504 "))
        self.assertNotEqual(self.lead("2205.13504"), self.lead("2205.13504", channel="professor"))

    def test_a_doi_is_asked_of_crossref(self):
        out = self.resolve(self.lead("https://doi.org/10.1609/aaai.v37i9.26317"))
        self.assertEqual((out["outcome"], out["resolver"]), ("resolved", "crossref"))

    def test_an_identifier_that_names_nothing_stays_a_lead(self):
        made, _ = clients({"api/query": EMPTY_FEED}, crossref_answers={})
        memory = self.lead("2401.99999", channel="memory:model", prov=agent("agent:librarian"), tool="some-model")
        out = self.resolve(memory, made)
        self.assertEqual((out["outcome"], out["paper_id"]), ("unresolved", None))
        self.assertTrue(out["reason"].startswith("not-found"))
        out = self.resolve(self.lead("10.5555/invented"), made)
        self.assertTrue(out["reason"].startswith("not-found"))
        self.assertEqual(self.db.query("SELECT id FROM paper"), [])

    def test_a_real_doi_crossref_does_not_hold_is_not_called_invented(self):
        made, _ = clients(crossref_answers={}, doi_answers={"10.5281/zenodo.1": b'{"responseCode": 1}'})
        out = self.resolve(self.lead("10.5281/zenodo.1"), made)
        self.assertTrue(out["reason"].startswith("other-agency"))

    def test_a_title_needs_an_exact_match(self):
        listing = json.dumps({"message": {"items": [json.loads(WORK)["message"]]}}).encode()
        made, wires = clients({"api/query": EMPTY_FEED}, crossref_answers={"query.bibliographic": listing})
        out = self.resolve(self.lead(DLINEAR, channel="assistant:search"), made)
        self.assertEqual((out["outcome"], out["resolver"]), ("resolved", "crossref"))
        self.assertEqual(len(wires["arxiv"].calls), 2)
        near = self.resolve(self.lead("Are Transformers Really Effective for Time Series Forecasting?",
                                      channel="assistant:search"), made)
        self.assertTrue(near["reason"].startswith("no-exact-title-match"))

    def test_every_answer_to_a_title_is_kept_and_a_second_version_is_pointed_out(self):
        listing = json.dumps({"message": {"items": [json.loads(WORK)["message"]]}}).encode()
        made, _ = clients({"api/query": EMPTY_FEED}, crossref_answers={"query.bibliographic": listing})
        published = self.resolve(self.lead(DLINEAR, channel="assistant:search"), made)
        row = self.db.one("SELECT * FROM lead_resolution WHERE id = ?", (published["resolution_id"],))
        kept = json.loads((self.home / row["response_uri"]).read_text(encoding="utf-8"))
        self.assertEqual([part["registry"] for part in kept], ["arxiv", "arxiv", "crossref"])
        self.assertEqual(sha256_file(self.home / row["response_uri"]), row["response_sha256"])
        self.assertEqual(published["same_title"], [])
        preprint = self.resolve(self.lead("2205.13504"))
        self.assertEqual(preprint["same_title"], [published["paper_id"]])
        self.assertEqual(len(self.db.query("SELECT id FROM paper")), 2)

    def test_a_link_without_an_identifier_is_not_followed(self):
        made, wires = clients()
        out = self.resolve(self.lead("https://openreview.net/forum?id=abc"), made)
        self.assertTrue(out["reason"].startswith("unsupported"))
        self.assertEqual([wire.calls for wire in wires.values()], [[], [], []])

    def test_a_registry_that_cannot_be_reached_leaves_the_lead_waiting(self):
        down, _ = clients({"api/query": RegistryError("arXiv could not be reached")})
        lead_id = self.lead("2205.13504")
        self.assertEqual(leads.pending(self.db, self.a), [lead_id])
        self.assertTrue(self.resolve(lead_id, down)["reason"].startswith("registry-error"))
        self.assertEqual(leads.pending(self.db, self.a), [lead_id])
        self.assertEqual(self.resolve(lead_id)["outcome"], "resolved")
        self.assertEqual(leads.pending(self.db, self.a), [])
        self.assertEqual(len(self.db.query("SELECT id FROM lead_resolution")), 2)

    def test_an_agent_may_suggest_and_nothing_more(self):
        lead_id = self.lead("2205.13504", channel="memory:model", prov=agent("agent:librarian"))
        with self.assertRaises(literature.LiteratureError):
            leads.resolve(self.db, self.a, lead_id, clients=clients()[0], prov=agent("agent:librarian"))
        with self.assertRaises(PermissionDenied):
            store.insert(self.db, "lead_resolution", {"project_id": self.a, "lead_id": lead_id},
                         agent("agent:librarian"))
        with self.assertRaises(PermissionDenied):
            self.lead("2205.13504", channel="memory:model", prov=agent("agent:programmer"))
        with self.assertRaises(literature.LiteratureError):
            self.lead("2310.06625", prov=agent("agent:librarian"))
        with self.assertRaises(literature.LiteratureError):
            self.lead("2310.06625", channel="Not A Channel")

    def test_the_database_refuses_what_the_code_refuses(self):
        lead_id = self.lead("2205.13504")
        columns = "id, project_id, lead_id, outcome, reason, actor, source, run_ref, created_at"
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(f"INSERT INTO lead_resolution ({columns}) VALUES (?,?,?,?,?,?,?,?,?)",
                            ("lrs_x", self.a, lead_id, "unresolved", "not-found", "agent:librarian", "t", "r", NOW))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(f"INSERT INTO lead_resolution ({columns}) VALUES (?,?,?,?,?,?,?,?,?)",
                            ("lrs_y", self.a, lead_id, "resolved", None, RESOLVER, "t", "r", NOW))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(
                "INSERT INTO lead (id, project_id, channel, kind, given, identifier, actor, source, run_ref, "
                "created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("led_x", self.a, "owner", "arxiv", "2310.06625", "2310.06625", "agent:librarian", "t", "r", NOW))
        for statement in ("UPDATE lead SET channel = 'x'", "DELETE FROM lead"):
            with self.assertRaises(sqlite3.IntegrityError):
                self.db.execute(statement)

    def test_a_lead_of_another_project_is_not_found(self):
        lead_id = self.lead("2205.13504")
        with self.assertRaises(literature.LiteratureError):
            leads.resolve(self.db, self.b, lead_id, clients=clients()[0], prov=tool(name=RESOLVER))

    def test_the_report_counts_each_channel(self):
        nothing, _ = clients({"api/query": EMPTY_FEED}, crossref_answers={})
        self.resolve(self.lead("2205.13504"))
        self.resolve(self.lead("2205.13504", channel="memory:model", prov=agent("agent:librarian")))
        self.resolve(self.lead("2401.99999", channel="memory:model", prov=agent("agent:librarian")), nothing)
        self.lead("2402.00001", channel="memory:model", prov=agent("agent:librarian"))
        self.resolve(self.lead("https://doi.org/10.1609/aaai.v37i9.26317", channel="professor"))
        report = {row["channel"]: row for row in leads.channel_report(self.db, self.a)}
        self.assertEqual(report["owner"], {"channel": "owner", "leads": 1, "resolved": 1, "new_papers": 1,
                                           "named_nothing": 0, "other_unresolved": 0, "not_asked": 0,
                                           "only_here": 0})
        self.assertEqual(report["memory:model"], {"channel": "memory:model", "leads": 3, "resolved": 1,
                                                  "new_papers": 0, "named_nothing": 1, "other_unresolved": 0,
                                                  "not_asked": 1, "only_here": 0})
        self.assertEqual((report["professor"]["new_papers"], report["professor"]["only_here"]), (1, 1))

    def test_a_title_several_works_carry_is_ambiguous_not_named_nothing(self):
        work = json.loads(WORK)["message"]
        twice = json.dumps({"message": {"items": [work, dict(work, DOI="10.5555/extended")]}}).encode()
        made, _ = clients({"api/query": EMPTY_FEED}, crossref_answers={"query.bibliographic": twice})
        out = self.resolve(self.lead(DLINEAR, channel="memory:model", prov=agent("agent:librarian")), made)
        self.assertEqual(out["outcome"], "unresolved")
        self.assertTrue(out["reason"].startswith("several-exact-title-matches"), out["reason"])
        nothing, _ = clients({"api/query": EMPTY_FEED}, crossref_answers={"query.bibliographic": b'{"message": {}}'})
        invented = self.resolve(self.lead("An Invented Title About Forecasting", channel="memory:model",
                                          prov=agent("agent:librarian")), nothing)
        self.assertTrue(invented["reason"].startswith("no-exact-title-match"), invented["reason"])
        (row,) = leads.channel_report(self.db, self.a)
        self.assertEqual((row["named_nothing"], row["other_unresolved"]), (1, 1))

    def test_a_title_several_arxiv_works_carry_is_not_resolved_by_crossref(self):
        """Final review R-0810: when arXiv held two works with the exact title, Crossref was asked next and
        its one work was registered as the paper."""
        listing = json.dumps({"message": {"items": [json.loads(WORK)["message"]]}}).encode()
        made, wires = clients({"api/query": TWICE_FEED}, crossref_answers={"query.bibliographic": listing})
        out = self.resolve(self.lead(DLINEAR, channel="assistant:search"), made)
        self.assertEqual(out["outcome"], "unresolved")
        self.assertTrue(out["reason"].startswith("several-exact-title-matches"), out["reason"])
        self.assertIn("(asked arxiv)", out["reason"])
        self.assertEqual(wires["crossref"].calls, [])

    def test_a_lead_resolved_again_still_counts_the_paper_it_brought(self):
        lead_id = self.lead("2205.13504")
        self.assertTrue(self.resolve(lead_id)["is_new"])
        again = self.resolve(lead_id)
        self.assertEqual((again["outcome"], again["is_new"]), ("resolved", False))
        (row,) = leads.channel_report(self.db, self.a)
        self.assertEqual((row["leads"], row["resolved"], row["new_papers"]), (1, 1, 1))
        other = self.resolve(self.lead("arXiv:2205.13504v3", channel="professor"))
        self.assertFalse(other["is_new"])
        report = {row["channel"]: row for row in leads.channel_report(self.db, self.a)}
        self.assertEqual((report["owner"]["new_papers"], report["professor"]["new_papers"]), (1, 0))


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

    def run_cli(self, *args, arxiv_wire=None, crossref_wire=None):
        with mock.patch.object(arxiv, "_http_get", arxiv_wire or Wire({"api/query": FEED})), \
                mock.patch.object(crossref, "_http_get", crossref_wire or Wire({})), \
                mock.patch.object(doi_registry, "_http_get", Wire({})):
            return CliRunner().invoke(main, ["literature", *args, "--dir", str(self.dir)], env=self.env)

    def test_the_owner_adds_a_paper_and_reads_the_channels(self):
        added = self.run_cli("add", "https://arxiv.org/abs/2205.13504")
        self.assertEqual(added.exit_code, 0, added.output)
        self.assertIn("new paper, from arxiv", added.output)
        self.assertIn(DLINEAR, added.output)
        again = self.run_cli("add", "2205.13504v3")
        self.assertIn("already known", again.output)
        invented = self.run_cli("add", "10.5555/invented")
        self.assertEqual(invented.exit_code, 0, invented.output)
        self.assertIn("not-found", invented.output)
        refused = self.run_cli("add", "DLinear")
        self.assertNotEqual(refused.exit_code, 0)
        listing = self.run_cli("leads")
        self.assertIn("channel  owner: 3 leads, 2 resolved (1 new, 1 found by no other channel or search), "
                      "1 named nothing", listing.output)
        self.assertIn("open     ", listing.output)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        self.assertEqual([row["actor"] for row in db.query("SELECT actor FROM lead")], ["human:owner"] * 3)
        self.assertEqual({row["actor"] for row in db.query("SELECT actor FROM paper")}, {RESOLVER})

    def test_a_resolved_work_outside_the_record_s_contract_is_refused_in_one_line(self):
        """Final review R-0012: a Crossref title made only of markup becomes an empty title, and
        `literature add` and `resolve` ended in a traceback."""
        work = json.loads(WORK)
        work["message"]["title"] = ["<i></i>"]
        wire = Wire({"/works": json.dumps(work).encode("utf-8")})
        added = self.run_cli("add", "10.1609/aaai.v37i9.26317", crossref_wire=wire)
        self.assertIsInstance(added.exception, SystemExit, repr(added.exception))
        self.assertIn("does not fit the contract of a bibliographic record", added.output)
        again = self.run_cli("resolve", crossref_wire=wire)             # the lead still waits
        self.assertIsInstance(again.exception, SystemExit, repr(again.exception))
        self.assertIn("does not fit the contract of a bibliographic record", again.output)

    def test_a_paper_added_by_hand_is_screened_under_the_signed_protocol(self):
        tiers = [{"id": "T1", "label": "conferences", "venues": ["AAAI"]},
                 {"id": "T3", "label": "not peer reviewed", "venues": ["arXiv"]}]
        review = dict(REVIEW, review_kind="targeted", venue_tiers=tiers)
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(review), encoding="utf-8")
        shown = self.run_cli("show")
        self.assertIn("kind      targeted", shown.output)
        self.assertIn("tier      T1 (conferences): AAAI", shown.output)
        self.assertEqual(self.run_cli("add", "2205.13504").exit_code, 0)
        unsigned = self.run_cli("papers")
        self.assertNotEqual(unsigned.exit_code, 0)
        self.assertIn("not signed", unsigned.output)
        self.assertEqual(self.run_cli("sign", "--yes").exit_code, 0)
        self.assertEqual(self.run_cli("add", "10.1609/aaai.v37i9.26317",
                                      crossref_wire=Wire({"/works": WORK})).exit_code, 0)
        listed = self.run_cli("papers", "--pending")
        self.assertEqual(listed.exit_code, 0, listed.output)
        self.assertEqual(listed.output.count("[untouched]"), 2)
        self.assertIn("[T3]", listed.output)
        self.assertIn("[T1]", listed.output)
        published = next(line.split()[0] for line in listed.output.splitlines() if "[T1]" in line)
        decided = CliRunner().invoke(main, ["literature", "decide", published, "include", "--dir", str(self.dir)],
                                     env=self.env)
        self.assertEqual(decided.exit_code, 0, decided.output)
        status = self.run_cli("status")
        self.assertIn("venue tiers, all: T1 1, T3 1", status.output)
        self.assertIn("venue tiers, included: T1 1", status.output)

    def test_a_protocol_with_a_venue_in_two_tiers_is_not_signed(self):
        tiers = [{"id": "T1", "label": "a", "venues": ["AAAI"]}, {"id": "T2", "label": "b", "venues": ["aaai"]}]
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, venue_tiers=tiers)), encoding="utf-8")
        self.assertIn("PROBLEM", self.run_cli("show").output)
        refused = self.run_cli("sign", "--yes")
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn("is in tiers T1 and T2", refused.output)

    def test_resolve_asks_again_about_what_could_not_be_asked(self):
        down = Wire({"api/query": RegistryError("arXiv could not be reached")})
        self.assertIn("registry-error", self.run_cli("add", "2205.13504", arxiv_wire=down).output)
        retried = self.run_cli("resolve")
        self.assertIn("resolved", retried.output)
        self.assertIn("no lead is waiting", self.run_cli("resolve").output)


if __name__ == "__main__":
    unittest.main()
