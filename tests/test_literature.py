"""Literature layer: the model does not cite from memory."""

import json
import sqlite3
import unittest
from pathlib import Path

import yaml
from _util import ROOT, agent, temp_home, tool, world

from auditpapers import literature, protocol, store
from auditpapers.contracts import ContractError, errors_for
from auditpapers.provenance import PermissionDenied, Provenance

lit = literature

REVIEW = {
    "id": "ltsf-linear-baselines",
    "version": "0.1.0",
    "status": "draft",
    "question": "Which long-horizon forecasting papers compare against a linear baseline?",
    "searches": [{"registry": "openalex", "query": "long-term time series forecasting linear"}],
    "window": {"from_year": 2021, "to_year": 2026},
    "languages": ["en"],
    "inclusion_criteria": [{"id": "I1", "text": "Reports MSE on a public long-horizon benchmark."}],
    "exclusion_criteria": [{"id": "E1", "text": "No quantitative evaluation."},
                           {"id": "E2", "text": "Not about forecasting."}],
    "screening": {"stages": ["title_abstract", "full_text"], "human_sample_fraction": 0.2,
                  "unsure_goes_to": "human"},
    "extraction_fields": [
        {"name": "dataset", "type": "string", "description": "Benchmark the result is reported on."},
        {"name": "mse", "type": "number", "description": "MSE as printed, horizon 96."},
        {"name": "code_released", "type": "boolean", "description": "Is code released?"},
    ],
    "appraisal": [{"id": "Q1", "text": "Are baselines tuned with the same budget?"}],
    "limits": {"max_records_per_search": 50},
}
QUERY = REVIEW["searches"][0]["query"]


def human() -> Provenance:
    return Provenance("human:owner", "tests")


def record(**changes) -> dict:
    base = {"registry": "openalex", "title": "Are Transformers Effective for Time Series Forecasting?",
            "authors": ["Ailing Zeng", "Muxi Chen"], "year": 2023, "venue": "AAAI",
            "doi": "10.1609/aaai.v37i9.26317", "arxiv_id": "2205.13504v3", "openalex_id": "W4281557260",
            "abstract": "We question the validity of this line of research.", "license": "CC-BY-4.0",
            "open_access": True, "retrieved_at": "2026-12-03T00:00:00.000Z"}
    base.update(changes)
    return base


TEXT = (
    "Are Transformers Effective for Time Series Forecasting?\n\n"
    "Surprisingly, our results show that LTSF-Linear outperforms existing complex\n"
    "Transformer-based models in all cases, and often by a large margin.\n\n"
    "\fOn ETTh1 with horizon 96, DLinear reaches an MSE of 0.375 and an MAE of 0.399,\n"
    "while the Repeat baseline stays at 1.295.\n\n"
    "We release the code at a public repository \u201cfor reproducibility\u201d.\n"
)


class World(unittest.TestCase):
    def setUp(self):
        self.db, self.a, self.b = world()
        self.addCleanup(self.db.close)
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name) / "review"
        self.dir.mkdir()
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(REVIEW), encoding="utf-8")

    def proto(self, signed=True):
        if signed:
            return protocol.sign(self.dir, "human:owner", "review_protocol")
        return protocol.load(self.dir, "review_protocol")

    def protocol_id(self):
        return lit.register_protocol(self.db, self.a, self.proto(), human())

    def search(self, records, **changes):
        args = {"project_id": self.a, "protocol": self.proto(), "registry": "openalex", "query": QUERY,
                "records": records, "prov": tool(name="tool:openalex")}
        args.update(changes)
        return lit.record_search(self.db, **args)

    def paper(self, project=None, **changes):
        return lit.register_paper(self.db, project or self.a, record(**changes), tool(name="tool:openalex"))

    def document(self, paper_id=None, text=TEXT):
        paper_id = paper_id or self.paper()
        out = lit.add_document(self.db, project_id=self.a, paper_id=paper_id, text=text, version="arxiv:2205.13504v3",
                               extractor="pdftotext 24.02", access="open", prov=tool(name="tool:ingest"))
        return paper_id, out

    def claim(self, text="LTSF-Linear beats Transformer baselines on ETTh1."):
        return store.insert(self.db, "claim", {"project_id": self.a, "experiment_id": None, "text": text},
                            agent("agent:librarian"))


class Identifiers(unittest.TestCase):
    def test_doi_spellings_collapse_to_one(self):
        for spelling in ("10.1609/AAAI.v37i9.26317", "https://doi.org/10.1609/aaai.v37i9.26317",
                         " doi:10.1609/aaai.v37i9.26317 "):
            self.assertEqual(lit.normalize_doi(spelling), "10.1609/aaai.v37i9.26317")

    def test_malformed_doi_is_refused(self):
        for bad in ("", "11.1609/x", "10.16/x", "10.1609/", "doi.org/10.1609"):
            with self.assertRaises(lit.LiteratureError):
                lit.normalize_doi(bad)

    def test_arxiv_identifier_and_version(self):
        self.assertEqual(lit.normalize_arxiv_id("arXiv:2205.13504v3"), ("2205.13504", 3))
        self.assertEqual(lit.normalize_arxiv_id("https://arxiv.org/pdf/2205.13504.pdf"), ("2205.13504", None))
        self.assertEqual(lit.normalize_arxiv_id("cs/0112017v1"), ("cs/0112017", 1))
        self.assertEqual(lit.normalize_arxiv_id("math.GT/0309136"), ("math.gt/0309136", None))

    def test_malformed_arxiv_identifier_is_refused(self):
        for bad in ("2213.13504", "22051.3504", "2205.135", "arxiv", "2205.13504v"):
            with self.assertRaises(lit.LiteratureError):
                lit.normalize_arxiv_id(bad)

    def test_dedup_key_prefers_doi_then_arxiv_then_title(self):
        self.assertEqual(lit.dedup_key(record()), "doi:10.1609/aaai.v37i9.26317")
        self.assertEqual(lit.dedup_key(record(doi=None)), "arxiv:2205.13504")
        bare = record(doi=None, arxiv_id=None, openalex_id=None)
        respelled = dict(bare, title="are transformers effective for time-series forecasting")
        self.assertEqual(lit.dedup_key(bare), lit.dedup_key(respelled))
        self.assertNotEqual(lit.dedup_key(bare), lit.dedup_key(dict(bare, year=2022)))


class Text(unittest.TestCase):
    def test_matching_form_changes_typography_not_words(self):
        self.assertEqual(lit.matching_form("e\ufb03cient  \u201cmodel\u201d \u2013 re-\n sult\u00ads"),
                         'efficient "model" - re- sults')

    def test_passages_follow_paragraphs_and_pages(self):
        passages = lit.split_passages(TEXT)
        self.assertEqual([p["ordinal"] for p in passages], [0, 1, 2, 3])
        self.assertEqual([p["page"] for p in passages], [1, 1, 2, 2])
        self.assertTrue(passages[1]["text"].startswith("Surprisingly, our results"))
        self.assertNotIn("\n", passages[1]["text"])
        for p in passages:
            self.assertEqual(lit.matching_form(TEXT[p["char_start"]:p["char_end"]]), p["text"])

    def test_text_without_page_breaks_has_no_page(self):
        self.assertEqual([p["page"] for p in lit.split_passages("one paragraph\n\nanother one")], [None, None])

    def test_a_verbatim_quote_is_located_across_a_line_break(self):
        passage = lit.split_passages(TEXT)[1]["text"]
        quote = "outperforms existing complex\nTransformer-based models in all cases"
        self.assertEqual(lit.locate_quote(quote, passage)[1], passage.index("outperforms"))

    def test_altered_quotes_are_refused(self):
        passage = lit.split_passages(TEXT)[2]["text"]
        for altered in (
            "DLinear reaches an MSE of 0.357 and an MAE of 0.399",          # digits swapped
            "DLinear achieves an MSE of 0.375 and an MAE of 0.399",         # one word changed
            "DLinear reaches an MSE of 0.375 ... the Repeat baseline",      # ellipsis
            "DLinear reaches an MSE of 0.375, while the Repeat baseline",   # sentence stitched
        ):
            with self.assertRaises(lit.QuoteNotFound):
                lit.locate_quote(altered, passage)

    def test_a_quote_too_short_to_mean_anything_is_refused(self):
        with self.assertRaises(lit.LiteratureError):
            lit.locate_quote("DLinear", lit.split_passages(TEXT)[2]["text"])

    def test_a_quote_that_inverts_its_sentence_is_flagged(self):
        passage = lit.matching_form(
            "Contrary to earlier reports, it is not the case that the Transformer baseline outperforms "
            "the linear model on ETTh1. The gain appears only at horizon 720, however.")
        inverted = lit.quote_context("the Transformer baseline outperforms the linear model on ETTh1", passage)
        self.assertEqual((inverted["whole_sentence"], inverted["negations"]), (False, ["not"]))
        self.assertTrue(inverted["sentence"].startswith("Contrary to earlier reports"))
        narrowed = lit.quote_context("The gain appears", passage)
        self.assertEqual((narrowed["negations"], narrowed["hedges"]), ([], ["however", "only"]))

    def test_a_whole_sentence_leaves_nothing_out(self):
        passage = lit.matching_form("The model doesn't use attention. We release the code. Results follow.")
        whole = lit.quote_context("We release the code.", passage)
        self.assertEqual(whole, {"sentence": "We release the code.", "whole_sentence": True,
                                 "negations": [], "hedges": []})
        self.assertEqual(lit.quote_context("The model", passage)["negations"], ["doesn't"])

    def test_abbreviations_do_not_end_a_sentence(self):
        passage = lit.matching_form("Zeng et al. report that the baseline cannot be beaten; see Fig. 2 for "
                                    "details. Another sentence.")
        context = lit.quote_context("see Fig. 2 for details", passage)
        self.assertEqual(context["negations"], ["cannot"])
        self.assertNotIn("Another sentence", context["sentence"])

    def test_number_must_be_written_as_a_number(self):
        quote = "an MSE of 0.375 and an MAE of .399 over 1,000 windows at horizon 96."
        for value in (0.375, 0.399, 1000, 96):
            self.assertTrue(lit._number_in(value, quote), value)
        for value in (0.37, 0.75, 375, 100, 9, 6, 96.5, 1e-7):
            self.assertFalse(lit._number_in(value, quote), value)
        self.assertTrue(lit._number_in(0.375, "MSE 0.3750"))
        self.assertTrue(lit._number_in(96.0, "horizon 96"))
        self.assertFalse(lit._number_in(96, "horizon 96.5"))


class Contracts(unittest.TestCase):
    def test_review_protocol_contract(self):
        self.assertEqual(errors_for("review_protocol", REVIEW), [])
        for broken in (dict(REVIEW, searches=[]), dict(REVIEW, exclusion_criteria=[]),
                       {k: v for k, v in REVIEW.items() if k != "question"},
                       dict(REVIEW, searches=[{"registry": "google_scholar", "query": "x"}])):
            self.assertTrue(errors_for("review_protocol", broken))

    def test_the_example_protocol_is_a_valid_unsigned_draft(self):
        example = protocol.load(ROOT / "protocols" / "examples" / "literature-review", "review_protocol")
        self.assertFalse(example.signed)
        self.assertEqual(example.body["status"], "draft")
        self.assertFalse((example.directory / protocol.LOCK_NAME).exists())

    def test_exclusion_needs_a_criterion_and_a_reported_value_needs_a_quote(self):
        self.assertTrue(errors_for("screening_decision",
                                   {"paper_id": "p", "stage": "title_abstract", "verdict": "exclude"}))
        self.assertTrue(errors_for("extraction_record",
                                   {"paper_id": "p", "field": "mse", "reported": True, "value": 0.3}))
        self.assertEqual(errors_for("extraction_record",
                                    {"paper_id": "p", "field": "mse", "reported": False}), [])


class Sources(World):
    def test_an_agent_cannot_create_a_paper(self):
        with self.assertRaises(lit.LiteratureError):
            lit.register_paper(self.db, self.a, record(), agent("agent:librarian"))
        with self.assertRaises(PermissionDenied):
            store.insert(self.db, "paper", {"project_id": self.a}, agent("agent:librarian"))

    def test_the_database_itself_refuses_a_paper_from_an_agent(self):
        row = ("pap_x", self.a, "doi:10.1/x", "openalex", "t", "[]", "{}", "0" * 64,
               "agent:librarian", "memory", "run", "now")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(
                "INSERT INTO paper (id, project_id, dedup_key, registry, title, authors_json, record_json, "
                "record_sha256, actor, source, run_ref, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)

    def test_a_record_typed_by_hand_is_a_humans(self):
        manual = record(registry="manual")
        with self.assertRaises(lit.LiteratureError):
            lit.register_paper(self.db, self.a, manual, tool())
        self.assertTrue(lit.register_paper(self.db, self.a, manual, human()).startswith("pap_"))

    def test_the_same_work_is_stored_once_per_project(self):
        first = self.paper()
        again = self.paper(doi="https://doi.org/10.1609/AAAI.V37I9.26317", title="Another spelling")
        self.assertEqual(first, again)
        self.assertNotEqual(first, self.paper(project=self.b))
        stored = self.db.one("SELECT * FROM paper WHERE id = ?", (first,))
        self.assertEqual((stored["doi"], stored["arxiv_id"]), ("10.1609/aaai.v37i9.26317", "2205.13504v3"))

    def test_malformed_records_are_refused(self):
        with self.assertRaises(ContractError):
            self.paper(title="")
        with self.assertRaises(lit.LiteratureError):
            self.paper(doi="not-a-doi")

    def test_a_search_needs_a_signed_protocol_that_planned_it(self):
        with self.assertRaises(lit.LiteratureError):
            self.search([record()], protocol=self.proto(signed=False))
        with self.assertRaises(lit.LiteratureError):
            self.search([record()], query="something else")
        with self.assertRaises(lit.LiteratureError):
            self.search([record(registry="crossref")], registry="crossref")
        self.assertEqual(self.db.query("SELECT id FROM search_run"), [])
        self.assertEqual(self.db.query("SELECT id FROM paper"), [])

    def test_editing_the_protocol_after_signing_blocks_further_searches(self):
        self.search([record()])
        edited = dict(REVIEW, question="A different question, written after the first results.")
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(edited), encoding="utf-8")
        with self.assertRaises(lit.LiteratureError):
            self.search([record()], protocol=protocol.load(self.dir, "review_protocol"))

    def test_the_database_itself_refuses_a_search_without_a_signed_protocol(self):
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "search_run", {
                "project_id": self.a, "protocol_id": self.protocol_id(), "protocol_signed": False,
                "registry": "openalex", "query": QUERY, "filters_json": "{}", "executed_at": "now",
                "n_hits": 0, "response_sha256": "0" * 64}, tool())

    def test_a_search_records_the_response_and_its_ranking(self):
        records = [record(), record(doi="10.5555/second", arxiv_id=None, openalex_id="W2", title="Second"),
                   record(title="Duplicate of the first")]
        out = self.search(records)
        run = self.db.one("SELECT * FROM search_run WHERE id = ?", (out["search_run_id"],))
        self.assertEqual((run["n_hits"], len(out["paper_ids"])), (3, 2))
        self.assertEqual(len(run["response_sha256"]), 64)
        ranks = self.db.query("SELECT paper_id, hit_rank FROM search_hit ORDER BY hit_rank")
        self.assertEqual([(r["paper_id"], r["hit_rank"]) for r in ranks],
                         [(out["paper_ids"][0], 1), (out["paper_ids"][1], 2)])

    def test_a_refused_search_leaves_nothing_behind(self):
        records = [record(), record(registry="crossref", doi="10.5555/other")]
        with self.assertRaises(lit.LiteratureError):
            self.search(records)
        self.assertEqual(self.db.query("SELECT id FROM paper"), [])

    def test_document_is_stored_once_and_split_into_passages(self):
        paper_id, out = self.document()
        self.assertEqual(len(out["passage_ids"]), 4)
        self.assertEqual(self.document(paper_id)[1], out)
        with self.assertRaises(lit.LiteratureError):
            self.document(paper_id, text=" \n\n ")

    def test_sources_are_append_only(self):
        paper_id, out = self.document()
        for statement, value in (("UPDATE paper SET title = 'x' WHERE id = ?", paper_id),
                                 ("DELETE FROM paper WHERE id = ?", paper_id),
                                 ("UPDATE passage SET text = 'x' WHERE id = ?", out["passage_ids"][0]),
                                 ("DELETE FROM document WHERE id = ?", out["document_id"])):
            with self.assertRaises(sqlite3.DatabaseError):
                self.db.execute(statement, (value,))

    def test_a_passage_cannot_point_across_projects(self):
        _, out = self.document()
        other = self.paper(project=self.b)
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "document", {
                "project_id": self.a, "paper_id": other, "version": "v1", "access": "open",
                "extractor": "x", "text_sha256": "0" * 64, "n_chars": 1, "n_passages": 1}, tool())
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "passage", {
                "project_id": self.b, "document_id": out["document_id"], "ordinal": 9, "char_start": 0,
                "char_end": 1, "text": "x", "text_sha256": "0" * 64}, tool())


class Screening(World):
    def setUp(self):
        super().setUp()
        out = self.search([record(), record(doi="10.5555/second", arxiv_id=None, openalex_id="W2",
                                             title="Second")])
        self.pid, self.found = out["protocol_id"], out["paper_ids"]

    def screen(self, paper, verdict, prov, stage="title_abstract", **extra):
        return lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=paper, stage=stage,
                          verdict=verdict, prov=prov, **extra)

    def status(self, stage="title_abstract"):
        return lit.screening_status(self.db, project_id=self.a, protocol_id=self.pid, stage=stage)

    def test_an_agents_decision_is_a_proposal(self):
        self.screen(self.found[0], "include", agent("agent:librarian"))
        rows = {r["paper_id"]: r for r in self.status()}
        self.assertEqual(rows[self.found[0]], {"paper_id": self.found[0], "proposed": "include",
                                               "verdict": None, "criterion": None})
        self.assertEqual(rows[self.found[1]]["proposed"], None)

    def test_the_humans_decision_binds_and_survives_a_later_proposal(self):
        self.screen(self.found[0], "include", agent("agent:librarian"))
        self.screen(self.found[0], "exclude", human(), criterion="E2")
        self.screen(self.found[0], "include", agent("agent:librarian"))
        row = {r["paper_id"]: r for r in self.status()}[self.found[0]]
        self.assertEqual((row["verdict"], row["criterion"], row["proposed"]), ("exclude", "E2", "include"))

    def test_an_exclusion_names_a_criterion_of_the_protocol(self):
        for extra in ({}, {"criterion": "E9"}, {"criterion": "I1"}):
            with self.assertRaises((lit.LiteratureError, ContractError)):
                self.screen(self.found[0], "exclude", agent("agent:librarian"), **extra)
        with self.assertRaises(lit.LiteratureError):
            self.screen(self.found[0], "include", agent("agent:librarian"), criterion="E1")

    def test_full_text_screening_needs_the_full_text(self):
        with self.assertRaises(lit.LiteratureError):
            self.screen(self.found[0], "include", agent("agent:librarian"), stage="full_text")
        self.document(self.found[0])
        self.assertTrue(self.screen(self.found[0], "include", agent("agent:librarian"), stage="full_text"))

    def test_other_agents_cannot_screen_and_the_librarian_screens_blind(self):
        with self.assertRaises(PermissionDenied):
            self.screen(self.found[0], "include", agent("agent:programmer"))
        with self.assertRaises(PermissionDenied):
            store.select(self.db, "screening_decision", project_id=self.a, actor="agent:librarian")
        self.assertEqual(len(store.select(self.db, "paper", project_id=self.a, actor="agent:librarian")), 2)

    def test_the_digest_moves_with_every_decision(self):
        def digest():
            return lit.screening_digest(self.db, project_id=self.a, protocol_id=self.pid, stage="title_abstract")

        before = digest()
        self.assertEqual(before, digest())
        self.screen(self.found[0], "include", agent("agent:librarian"))
        proposed = digest()
        self.screen(self.found[0], "include", human())
        self.assertEqual(len({before, proposed, digest()}), 3)

    def test_decisions_are_append_only(self):
        row = self.screen(self.found[0], "unsure", agent("agent:librarian"))
        with self.assertRaises(sqlite3.DatabaseError):
            self.db.execute("UPDATE screening_decision SET verdict = 'include' WHERE id = ?", (row,))


class Extraction(World):
    def setUp(self):
        super().setUp()
        self.pid = self.protocol_id()
        self.paper_id, out = self.document()
        self.passages = out["passage_ids"]

    def extract(self, field, prov=None, **kwargs):
        return lit.extract(self.db, project_id=self.a, protocol_id=self.pid, paper_id=self.paper_id,
                           field=field, prov=prov or agent("agent:librarian"), **kwargs)

    def test_a_value_is_stored_with_the_words_it_was_read_from(self):
        row_id = self.extract("mse", value=0.375, passage_id=self.passages[2],
                              quote="DLinear reaches an MSE of 0.375")
        row = self.db.one("SELECT * FROM extraction WHERE id = ?", (row_id,))
        self.assertEqual((row["value_json"], row["reported"], row["quote"]),
                         ("0.375", 1, "DLinear reaches an MSE of 0.375"))

    def test_a_number_that_is_not_in_the_quote_is_refused(self):
        with self.assertRaises(lit.LiteratureError):
            self.extract("mse", value=0.357, passage_id=self.passages[2],
                         quote="DLinear reaches an MSE of 0.375")

    def test_a_quote_that_is_not_in_the_passage_is_refused(self):
        with self.assertRaises(lit.QuoteNotFound):
            self.extract("mse", value=0.375, passage_id=self.passages[1],
                         quote="DLinear reaches an MSE of 0.375")
        with self.assertRaises(lit.QuoteNotFound):
            self.extract("dataset", value="ETTh2", passage_id=self.passages[2], quote="On ETTh2 with horizon 96")

    def test_not_reported_is_a_recordable_answer(self):
        row = self.db.one("SELECT * FROM extraction WHERE id = ?", (self.extract("code_released"),))
        self.assertEqual((row["reported"], row["value_json"], row["passage_id"]), (0, None, None))

    def test_typographic_quotes_do_not_break_a_verbatim_quote(self):
        self.assertTrue(self.extract("code_released", value=True, passage_id=self.passages[3],
                                     quote='public repository "for reproducibility"'))

    def test_field_and_type_come_from_the_protocol(self):
        with self.assertRaises(lit.LiteratureError):
            self.extract("sample_size", value=10, passage_id=self.passages[2], quote="horizon 96")
        with self.assertRaises(lit.LiteratureError):
            self.extract("mse", value="0.375", passage_id=self.passages[2], quote="an MSE of 0.375")
        with self.assertRaises(lit.LiteratureError):
            self.extract("mse", value=True, passage_id=self.passages[2], quote="an MSE of 0.375")

    def test_a_passage_of_another_paper_is_refused_by_code_and_by_the_database(self):
        other = self.paper(doi="10.5555/other", arxiv_id=None, openalex_id="W9", title="Other")
        with self.assertRaises(lit.LiteratureError):
            lit.extract(self.db, project_id=self.a, protocol_id=self.pid, paper_id=other, field="mse",
                        prov=agent("agent:librarian"), value=0.375, passage_id=self.passages[2],
                        quote="an MSE of 0.375")
        base = {"project_id": self.a, "protocol_id": self.pid, "field": "mse", "reported": 1,
                "value_json": "0.375", "passage_id": self.passages[2]}
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "extraction", dict(base, paper_id=other, quote="an MSE of 0.375"), tool())
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "extraction", dict(base, paper_id=self.paper_id, quote="an MSE of 0.357"),
                         tool())
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "extraction", dict(base, paper_id=self.paper_id, quote=None), tool())


class Citations(World):
    def setUp(self):
        super().setUp()
        self.paper_id, out = self.document()
        self.passages = out["passage_ids"]
        self.claim_id = self.claim()
        self.quote = "LTSF-Linear outperforms existing complex Transformer-based models in all cases"

    def cite(self, prov=None, **changes):
        args = {"project_id": self.a, "claim_id": self.claim_id, "passage_id": self.passages[1],
                "quote": self.quote, "prov": prov or tool(name="tool:citations")}
        args.update(changes)
        return lit.cite(self.db, **args)

    def status(self):
        return lit.citation_status(self.db, project_id=self.a, claim_id=self.claim_id)

    def test_an_agent_cannot_write_the_link(self):
        with self.assertRaises(lit.LiteratureError):
            self.cite(prov=agent("agent:librarian"))
        with self.assertRaises(PermissionDenied):
            store.insert(self.db, "claim_passage", {"project_id": self.a}, agent("agent:librarian"))
        with self.assertRaises(PermissionDenied):
            store.insert(self.db, "citation_check", {"project_id": self.a}, agent("agent:reviewer"))

    def test_a_fabricated_quote_never_becomes_a_citation(self):
        with self.assertRaises(lit.QuoteNotFound):
            self.cite(quote="LTSF-Linear outperforms every Transformer-based model by a large margin")
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "claim_passage", {
                "project_id": self.a, "claim_id": self.claim_id, "passage_id": self.passages[1],
                "relation": "supports", "quote": "words that are simply not in the passage"}, tool())
        self.assertEqual(self.db.query("SELECT id FROM claim_passage"), [])

    def test_citing_records_what_a_program_can_check(self):
        link = self.cite()
        self.assertEqual(self.cite(quote=self.quote.replace(" existing ", "\nexisting ")), link)
        (state,) = self.status()
        self.assertEqual(state["levels"], {1: "pass", 2: "pass", 3: "pass", 4: None})
        self.assertFalse(state["verified"])

    def test_what_the_quote_leaves_out_is_recorded_with_the_located_passage(self):
        text = TEXT + "\nIt is not true that DLinear outperforms every Transformer on every dataset we tried.\n"
        _, out = self.document(self.paper(doi="10.5555/hedged", arxiv_id="2205.13504v3", openalex_id="W77"),
                               text=text)
        self.cite(passage_id=out["passage_ids"][-1], quote="DLinear outperforms every Transformer on every dataset")
        details = json.loads(self.db.one(
            "SELECT details_json FROM citation_check WHERE level = 3 ORDER BY id DESC")["details_json"])
        self.assertEqual((details["whole_sentence"], details["left_out_negations"]), (False, ["not"]))
        (state,) = self.status()
        self.assertEqual(state["context"]["negations"], ["not"])
        self.assertEqual(state["levels"][3], "pass")

    def test_a_hand_typed_record_does_not_prove_the_reference_exists(self):
        manual = lit.register_paper(self.db, self.a, record(registry="manual", doi="10.5555/manual"), human())
        _, out = self.document(manual)
        self.cite(passage_id=out["passage_ids"][1])
        self.assertIsNone(self.status()[0]["levels"][1])

    def test_only_a_human_settles_whether_the_words_support_the_claim(self):
        link = self.cite()

        def check(**kw):
            return lit.check(self.db, project_id=self.a, claim_passage_id=link, **kw)

        check(level=4, outcome="pass", method="model-judgment", prov=tool(name="tool:citations"))
        self.assertEqual(self.status()[0]["levels"][4], "proposed")
        self.assertFalse(self.status()[0]["verified"])
        with self.assertRaises(lit.LiteratureError):
            check(level=4, outcome="pass", method="human-judgment", prov=tool(name="tool:citations"))
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "citation_check", {
                "project_id": self.a, "claim_passage_id": link, "level": 4, "outcome": "pass",
                "method": "human-judgment", "details_json": "{}"}, tool(name="tool:citations"))
        with self.assertRaises(lit.LiteratureError):
            check(level=3, outcome="pass", method="human-judgment", prov=human())
        check(level=4, outcome="pass", method="human-judgment", prov=human())
        self.assertTrue(self.status()[0]["verified"])
        self.assertEqual(lit.verify(self.db, self.claim_id, project_id=self.a), [])

    def test_a_later_failure_withdraws_the_citation(self):
        link = self.cite()
        lit.check(self.db, project_id=self.a, claim_passage_id=link, level=4, outcome="pass",
                  method="human-judgment", prov=human())
        self.assertTrue(self.status()[0]["verified"])
        lit.check(self.db, project_id=self.a, claim_passage_id=link, level=2, outcome="fail",
                  method="version-match", prov=tool(name="tool:citations"),
                  details={"read": "arXiv v3", "cited": "AAAI 2023"})
        self.assertFalse(self.status()[0]["verified"])
        problems = lit.verify(self.db, self.claim_id, project_id=self.a)
        self.assertEqual(len(problems), 1)
        self.assertIn("level 2", problems[0])

    def test_trace_goes_from_the_claim_to_the_registry_record(self):
        self.cite()
        (row,) = lit.trace(self.db, self.claim_id, project_id=self.a)
        self.assertEqual((row["paper_id"], row["doi"], row["document_version"], row["passage_page"]),
                         (self.paper_id, "10.1609/aaai.v37i9.26317", "arxiv:2205.13504v3", 1))
        self.assertEqual(lit.trace(self.db, self.claim_id, project_id=self.b), [])
        uncited = self.claim(text="uncited")
        self.assertEqual(lit.verify(self.db, uncited, project_id=self.a), [f"claim {uncited} cites no passage"])

    def test_a_claim_cannot_cite_a_passage_of_another_project(self):
        other_claim = store.insert(self.db, "claim", {"project_id": self.b, "experiment_id": None, "text": "x"},
                                   agent("agent:librarian"))
        with self.assertRaises(lit.LiteratureError):
            lit.cite(self.db, project_id=self.b, claim_id=other_claim, passage_id=self.passages[1],
                     quote=self.quote, prov=tool(name="tool:citations"))
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(self.db, "claim_passage", {
                "project_id": self.b, "claim_id": other_claim, "passage_id": self.passages[1],
                "relation": "supports", "quote": self.quote}, tool())

    def test_checks_are_append_only_and_logged(self):
        link = self.cite()
        with self.assertRaises(sqlite3.DatabaseError):
            self.db.execute("DELETE FROM citation_check WHERE claim_passage_id = ?", (link,))
        with self.assertRaises(sqlite3.DatabaseError):
            self.db.execute("UPDATE claim_passage SET quote = 'x' WHERE id = ?", (link,))
        logged = self.db.query("SELECT action FROM audit_log WHERE subject_id = ?", (link,))
        self.assertEqual([r["action"] for r in logged], ["insert:claim_passage"])


class ExperimentSide(World):
    def test_the_pilot_tables_are_untouched_by_the_new_layer(self):
        art = store.insert(self.db, "artifact", {"project_id": self.a, "run_id": None, "kind": "report",
                                                 "uri": "u", "sha256": "a" * 64, "format": "md", "bytes": 1}, tool())
        claim = self.claim()
        store.insert(self.db, "claim_evidence", {"project_id": self.a, "claim_id": claim, "artifact_id": art,
                                                 "relation": "supports"}, tool())
        self.assertEqual(lit.trace(self.db, claim, project_id=self.a), [])


TIERS = [
    {"id": "T1", "label": "main conferences", "venues": ["NeurIPS", "ICLR", "AAAI", "KDD"]},
    {"id": "T2", "label": "journals", "venues": ["International Journal of Forecasting", "TMLR"]},
    {"id": "T3", "label": "not peer reviewed", "venues": ["arXiv"]},
]


class VenueTiers(unittest.TestCase):
    def tier(self, venue, arxiv_id=None, tiers=TIERS):
        return lit.venue_tier({"venue_tiers": tiers}, {"venue": venue, "arxiv_id": arxiv_id})

    def test_a_listed_name_matches_as_whole_words(self):
        cases = {
            "Proceedings of the AAAI Conference on Artificial Intelligence": "T1",
            "ICLR 2024": "T1",
            "international journal of forecasting": "T2",
            "arXiv (Cornell University)": "T3",
            "Journal of Forecasting": None,
            "KDDI Research Reports": None,
            "Proceedings of the aaai fan club": None,
            "Pattern Recognition": None,
        }
        for venue, expected in cases.items():
            self.assertEqual(self.tier(venue)["tier"], expected, venue)
        self.assertEqual(self.tier("ICLR 2024")["matched"], "ICLR")

    def test_a_preprint_without_a_venue_counts_as_arxiv_and_nothing_else_is_guessed(self):
        self.assertEqual(self.tier(None, arxiv_id="2205.13504v3")["tier"], "T3")
        self.assertEqual(self.tier(None)["note"], "no venue recorded")
        self.assertEqual(self.tier("AAAI", tiers=[])["note"], "the protocol lists no venue tiers")

    def test_a_workshop_is_not_its_conference(self):
        venue = "NeurIPS 2023 Workshop on Time Series in the Age of Large Models"
        self.assertEqual((self.tier(venue)["tier"], self.tier(venue)["note"]),
                         (None, "a workshop, and no listed venue is one"))
        with_workshops = [*TIERS, {"id": "T4", "label": "workshops", "venues": ["NeurIPS Workshop"]}]
        self.assertIsNone(self.tier(venue, tiers=with_workshops)["tier"])  # words not in a row
        named = [*TIERS, {"id": "T4", "label": "workshops", "venues": ["Workshop on Time Series"]}]
        self.assertEqual(self.tier(venue, tiers=named)["tier"], "T4")

    def test_a_venue_of_two_tiers_gets_none(self):
        out = self.tier("ICLR 2024, extended in TMLR")
        self.assertEqual((out["tier"], out["note"]), (None, "matches venues of tiers T1 and T2"))

    def test_the_schema_takes_the_new_fields_and_the_old_protocol(self):
        self.assertEqual(errors_for("review_protocol", REVIEW), [])
        full = dict(REVIEW, review_kind="targeted", venue_tiers=TIERS)
        self.assertEqual(errors_for("review_protocol", full), [])
        self.assertTrue(errors_for("review_protocol", dict(full, review_kind="complete")))
        self.assertTrue(errors_for("review_protocol", dict(full, venue_tiers=[{"id": "T1", "venues": ["X"]}])))

    def test_what_the_schema_cannot_say_is_reported(self):
        self.assertEqual(lit.protocol_problems(dict(REVIEW, venue_tiers=TIERS)), [])
        twice = [*TIERS, {"id": "T3", "label": "again", "venues": ["aaai"]}]
        self.assertEqual(lit.protocol_problems(dict(REVIEW, venue_tiers=twice)),
                         ["venue_tiers: id 'T3' is used twice", "venue_tiers: 'aaai' is in tiers T1 and T3"])
        repeated = dict(REVIEW, exclusion_criteria=[{"id": "E1", "text": "a"}, {"id": "E1", "text": "b"}])
        self.assertEqual(lit.protocol_problems(repeated), ["exclusion_criteria: id 'E1' is used twice"])


if __name__ == "__main__":
    unittest.main()
