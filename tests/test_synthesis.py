"""Statements are built from words already located; a second reader proposes; the owner judges."""

import gc
import json
import unittest
from unittest import mock

from _util import HUMAN, agent, tool
from click.testing import CliRunner
from test_literature import QUERY, TEXT, World, record

from auditpapers import cli, roles, store, synthesis
from auditpapers import literature as lit
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.provenance import PermissionDenied, check_write
from auditpapers.providers.base import Capabilities, FakeProvider, QuotaExceeded

ANTHROPIC = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")
OTHER_TEXT = (
    "A Time Series is Worth 64 Words\n\n"
    "\fOn ETTh1 with horizon 96, PatchTST reaches an MSE of 0.370, below the linear model.\n\n"
    "In contrast to earlier work, we find that the linear baseline is not competitive on Traffic.\n"
)
ZENG_MSE = {"ref": "Zeng2023:2", "quote": "DLinear reaches an MSE of 0.375 and an MAE of 0.399", "relation": "supports"}
NIE_MSE = {"ref": "Nie2022:1", "quote": "PatchTST reaches an MSE of 0.370, below the linear model", "relation": "supports"}


def statement(text, *evidence):
    return {"text": text, "evidence": list(evidence)}


def provider(*script, name="fake", model="fake-1"):
    return FakeProvider(name=name, model=model, capabilities=ANTHROPIC,
                        script=[item if isinstance(item, (str, Exception)) else json.dumps(item)
                                for item in script])


def build(db, project, proto):
    """Two included papers, each with a text and one reported extraction per passage of interest."""
    out = lit.record_search(db, project_id=project, protocol=proto, registry="openalex", query=QUERY,
                            prov=tool(name="tool:openalex"), records=[
                                record(),
                                record(doi="10.5555/patch", arxiv_id="2211.14730v2", openalex_id="W2",
                                       title="A Time Series is Worth 64 Words", authors=["Yuqi Nie"], year=2022)])
    pid, (zeng, nie) = out["protocol_id"], out["paper_ids"]
    for paper, text, version in ((zeng, TEXT, "arxiv:2205.13504v3"), (nie, OTHER_TEXT, "arxiv:2211.14730v2")):
        doc = lit.add_document(db, project_id=project, paper_id=paper, text=text, version=version,
                               extractor="pdftotext", access="open", prov=tool(name="tool:reader"))
        lit.screen(db, project_id=project, protocol_id=pid, paper_id=paper, stage="title_abstract",
                   verdict="include", prov=HUMAN)
        passages = db.query("SELECT id, text FROM passage WHERE document_id = ? ORDER BY ordinal", (doc["document_id"],))
        for passage in passages[1:]:
            lit.extract(db, project_id=project, protocol_id=pid, paper_id=paper, field="dataset",
                        value="ETTh1" if "ETTh1" in passage["text"] else "other",
                        passage_id=passage["id"], quote=passage["text"][:40], prov=agent("agent:extractor"))
    return pid, zeng, nie


class Checks(World):
    def setUp(self):
        super().setUp()
        self.pid, self.zeng, self.nie = build(self.db, self.a, self.proto())
        _, self.shown = synthesis.evidence(self.db, self.a, self.pid)

    def test_the_evidence_is_the_passages_extractions_point_to_under_a_key_per_paper(self):
        text, shown = synthesis.evidence(self.db, self.a, self.pid)
        self.assertEqual(sorted(shown), ["Nie2022:1", "Nie2022:2", "Zeng2023:1", "Zeng2023:2", "Zeng2023:3"])
        self.assertIn("PAPER Zeng2023\n[Zeng2023:1] Surprisingly, our results show", text)
        for absent in ("Are Transformers Effective", self.zeng, "10.1609", "Ailing", "AAAI"):
            self.assertNotIn(absent, text)

    def test_keys_are_stable_and_two_papers_of_one_author_and_year_differ(self):
        papers = [{"id": "pap_b", "authors_json": '["Ailing Zeng"]', "year": 2023},
                  {"id": "pap_a", "authors_json": '["A. Zeng", "B"]', "year": 2023},
                  {"id": "pap_c", "authors_json": "[]", "year": None}]
        self.assertEqual(synthesis.cite_keys(papers), {"pap_a": "Zeng2023", "pap_b": "Zeng2023b", "pap_c": "Paper"})

    def test_a_statement_with_exact_words_for_every_paper_it_names_passes(self):
        good = statement("Zeng2023 reports an MSE of 0.375 on ETTh1, and Nie2022 reports 0.370.", ZENG_MSE, NIE_MSE)
        self.assertIsNone(synthesis.check_statement(good, self.shown))

    def test_what_fails_and_why(self):
        cases = {
            "the quote is not in Zeng2023:2": statement(
                "Zeng2023 reports an MSE of 0.375.", dict(ZENG_MSE, quote="DLinear reaches an MSE of 0.375 on all data")),
            "Zeng2023:9 is not a passage of the evidence": statement(
                "Zeng2023 reports an MSE of 0.375.", dict(ZENG_MSE, ref="Zeng2023:9")),
            "names Nie2022 and quotes nothing from it": statement(
                "Zeng2023 and Nie2022 both report an MSE of 0.375.", ZENG_MSE),
            "names no paper of the evidence": statement("Linear models reach an MSE of 0.375 on ETTh1.", ZENG_MSE),
            "the number 0.37 is not written in any quote": statement("Zeng2023 reports an MSE of 0.37.", ZENG_MSE),
            "the number 24 is not written in any quote": statement(
                "Zeng2023 reports an MSE of 0.375, 24 percent below the Transformers.", ZENG_MSE),
            "the number 2 is not written in any quote": statement(
                "Zeng2023 reports 0.375, which makes 2 papers on ETTh1.", ZENG_MSE),
            "no passage is cited in support": statement(
                "Zeng2023 reports an MSE of 0.375.", dict(ZENG_MSE, relation="contradicts")),
            "two passages of Zeng2023 are cited": statement(
                "Zeng2023 reports an MSE of 0.375 and that the linear model wins in all cases.", ZENG_MSE,
                {"ref": "Zeng2023:1", "relation": "supports",
                 "quote": "LTSF-Linear outperforms existing complex Transformer-based models in all cases"}),
        }
        for expected, given in cases.items():
            self.assertIn(expected, synthesis.check_statement(given, self.shown) or "passed")

    def test_the_year_in_a_key_is_not_a_number_of_the_statement(self):
        self.assertIsNone(synthesis.check_statement(
            statement("Zeng2023 reports an MSE of 0.375 for DLinear.", ZENG_MSE), self.shown))

    def test_a_flagged_passage_is_not_quoted_from(self):
        shown = {**self.shown, "Zeng2023:2": {**self.shown["Zeng2023:2"], "flagged": True}}
        self.assertIn("instruction-like", synthesis.check_statement(
            statement("Zeng2023 reports an MSE of 0.375.", ZENG_MSE), shown))


class Synthesizing(World):
    def setUp(self):
        super().setUp()
        self._home = self.dir.parent / "var"
        self.pid, self.zeng, self.nie = build(self.db, self.a, self.proto())

    def synthesize(self, *statements_, given=None):
        given = given or provider({"statements": list(statements_)})
        return synthesis.synthesize(self.db, self.a, self.pid, providers=[given], run_ref="run_test",
                                    home=self._home), given

    def test_a_statement_that_passes_becomes_a_claim_with_checked_citations(self):
        good = statement("Zeng2023 reports an MSE of 0.375 on ETTh1, and Nie2022 reports 0.370.", ZENG_MSE, NIE_MSE)
        bad = statement("Zeng2023 reports an MSE of 0.37.", ZENG_MSE)
        given = provider({"statements": [good, bad]}, {"statements": [bad]})
        out, _ = self.synthesize(given=given)
        self.assertIn("Review question: Which long-horizon forecasting papers", given.calls[0])
        self.assertEqual((len(out["recorded"]), out["rounds"], [row["why"] for row in out["refused"]]),
                         (1, 2, ["the number 0.37 is not written in any quote of the statement"] * 2))
        self.assertEqual(len(out["refused_at_the_end"]), 1)
        claim = self.db.one("SELECT * FROM claim WHERE id = ?", (out["recorded"][0]["claim_id"],))
        self.assertEqual((claim["actor"], claim["assessment"]), ("agent:synthesizer", "proposed"))
        self.assertTrue(claim["source"].startswith(f"synthesis:{self.pid}:fake/fake-1@"))
        status = lit.citation_status(self.db, project_id=self.a, claim_id=claim["id"])
        self.assertEqual([(row["levels"][1], row["levels"][2], row["levels"][3], row["levels"][4], row["verified"])
                          for row in status], [("pass", "pass", "pass", None, False)] * 2)
        links = self.db.query("SELECT actor FROM claim_passage")
        self.assertEqual({row["actor"] for row in links}, {"tool:synthesis-check"})
        stored = json.loads((self._home / out["report_uri"]).read_text(encoding="utf-8"))
        self.assertEqual((len(stored["recorded"]), len(stored["refused"]), stored["papers_shown"]), (1, 2, 2))

    def test_what_failed_is_asked_once_more_and_told_only_which_check_failed(self):
        good = statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE)
        wide = statement("Zeng2023 reports an MSE of 0.375 and that the linear model wins in all cases.", ZENG_MSE,
                         {"ref": "Zeng2023:1", "relation": "supports",
                          "quote": "LTSF-Linear outperforms existing complex Transformer-based models in all cases"})
        split = statement("Zeng2023 reports that LTSF-Linear outperforms Transformer-based models in all cases.",
                          {"ref": "Zeng2023:1", "relation": "supports",
                           "quote": "LTSF-Linear outperforms existing complex Transformer-based models in all cases"})
        given = provider({"statements": [good, wide]}, {"statements": [split, good]})
        out, _ = self.synthesize(given=given)
        self.assertEqual((out["rounds"], len(out["recorded"]), len(out["refused"]), out["refused_at_the_end"]),
                         (2, 2, 1, []))
        self.assertEqual([row["round"] for row in out["recorded"]], [1, 2])
        second = given.calls[1].split("<<<UNTRUSTED-DATA")[0]
        self.assertIn("failed: two passages of Zeng2023 are cited", second)
        self.assertIn("Zeng2023 reports an MSE of 0.375 and that the linear model wins", second)
        self.assertNotIn("Zeng2023 reports an MSE of 0.375 on ETTh1.", second)
        self.assertEqual(len(synthesis.statements(self.db, self.a, self.pid)), 2)
        self.assertEqual([row["attempt_no"] for row in self.db.query("SELECT attempt_no FROM task ORDER BY id")],
                         [1, 2])

    def test_there_is_nothing_to_synthesize_before_an_extraction_points_to_a_passage(self):
        out = self.search([record(doi="10.5555/lonely", arxiv_id=None, openalex_id="W7", title="Lonely")])
        with self.assertRaises(lit.LiteratureError):
            synthesis.synthesize(self.db, self.b, out["protocol_id"], providers=[provider()], run_ref="run_test")

    def test_strength_is_counted_from_the_papers_cited_on_each_side(self):
        against = {"ref": "Nie2022:2", "relation": "contradicts",
                   "quote": "we find that the linear baseline is not competitive on Traffic"}
        out, _ = self.synthesize(
            statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE),
            statement("Zeng2023 and Nie2022 both report an MSE for their models.", ZENG_MSE, NIE_MSE),
            statement("Zeng2023 reports that the linear model wins, and Nie2022 reports the contrary on Traffic.",
                      {"ref": "Zeng2023:1", "relation": "supports",
                       "quote": "LTSF-Linear outperforms existing complex Transformer-based models in all cases"},
                      against))
        labels = [synthesis.strength(self.db, self.a, row["claim_id"]) for row in out["recorded"]]
        self.assertEqual([found["label"] for found in labels], ["single source", "several sources", "contested"])
        self.assertEqual((labels[2]["papers_supporting"], labels[2]["papers_contradicting"],
                          labels[2]["usable"], labels[2]["waiting_for_owner"]), (1, 1, 0, 2))

    def test_the_second_reader_proposes_and_only_the_owner_makes_a_citation_usable(self):
        out, _ = self.synthesize(statement("Zeng2023 reports an MSE of 0.375 on ETTh1, and Nie2022 reports 0.370.",
                                           ZENG_MSE, NIE_MSE))
        claim_id = out["recorded"][0]["claim_id"]
        reader = provider({"verdict": "supports", "reason": "the passage gives 0.375"},
                          {"verdict": "does_not_support", "reason": "the passage does not say 0.370 is for ETTh1"},
                          name="codex", model="default")
        found = synthesis.challenge(self.db, self.a, self.pid, providers=[reader], run_ref="run_test")
        self.assertEqual([(row["verdict"], row["agrees"]) for row in found],
                         [("supports", True), ("does_not_support", False)])
        first = reader.calls[0]
        self.assertIn("Words quoted from it:\nDLinear reaches an MSE of 0.375 and an MAE of 0.399", first)
        self.assertIn("On ETTh1 with horizon 96, DLinear reaches", first)
        self.assertIn("The passage comes from the paper the statement calls Zeng2023.", first)
        self.assertIn("calls Nie2022.", reader.calls[1])
        for absent in ("Zeng2023:2", "claimed", self.zeng, "Are Transformers Effective"):
            self.assertNotIn(absent, first)
        self.assertNotIn("PatchTST reaches", first)
        status = lit.citation_status(self.db, project_id=self.a, claim_id=claim_id)
        self.assertEqual([(row["levels"][4], row["verified"]) for row in status],
                         [("proposed", False), ("fail", False)])
        self.assertEqual(synthesis.challenge(self.db, self.a, self.pid, providers=[reader], run_ref="run_test"), [])
        before = synthesis.strength(self.db, self.a, claim_id)
        self.assertEqual((before["second_reader_disagrees"], before["waiting_for_owner"], before["usable"]),
                         (1, 2, 0))
        rows = self.db.query("SELECT actor, method FROM citation_check WHERE level = 4")
        self.assertEqual({(row["actor"], row["method"]) for row in rows}, {("tool:challenge", "model-judgment")})
        for link, supports in zip(status, (True, True), strict=True):
            synthesis.judge(self.db, self.a, link["claim_passage_id"], supports=supports, prov=HUMAN)
        found = synthesis.strength(self.db, self.a, claim_id)
        self.assertEqual((found["usable"], found["waiting_for_owner"], found["label"]), (2, 0, "several sources"))
        self.assertEqual(synthesis.fourth_check(self.db, status[1]["claim_passage_id"]),
                         {"by": "owner", "outcome": "pass", "verdict": None})
        with self.assertRaises(lit.LiteratureError):
            synthesis.judge(self.db, self.a, status[0]["claim_passage_id"], supports=True,
                            prov=tool(name="tool:challenge"))

    def test_a_passage_that_shows_only_part_is_said_to_and_does_not_pass(self):
        self.synthesize(statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE))
        reader = provider({"verdict": "supports_part", "reason": "it gives the MSE"})
        found = synthesis.challenge(self.db, self.a, self.pid, providers=[reader], run_ref="run_test")
        self.assertEqual((found[0]["verdict"], found[0]["agrees"]), ("supports_part", False))
        link = self.db.one("SELECT id FROM claim_passage")["id"]
        self.assertEqual(synthesis.fourth_check(self.db, link),
                         {"by": "second reader", "outcome": "fail", "verdict": "supports_part"})

    def test_asking_again_keeps_the_earlier_statements_and_lists_the_latest(self):
        first, _ = self.synthesize(statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE))
        again = synthesis.synthesize(self.db, self.a, self.pid, run_ref="run_second", providers=[provider(
            {"statements": [statement("Nie2022 reports an MSE of 0.370 for PatchTST.", NIE_MSE)]})])
        listed = synthesis.statements(self.db, self.a, self.pid)
        self.assertEqual([row["id"] for row in listed], [again["recorded"][0]["claim_id"]])
        self.assertEqual(len(synthesis.statements(self.db, self.a, self.pid, every_run=True)), 2)
        self.assertNotEqual(first["recorded"][0]["claim_id"], again["recorded"][0]["claim_id"])

    def test_a_usage_limit_ends_the_second_reading_and_the_rest_waits(self):
        self.synthesize(statement("Zeng2023 reports an MSE of 0.375 on ETTh1, and Nie2022 reports 0.370.",
                                  ZENG_MSE, NIE_MSE))
        reader = provider({"verdict": "supports", "reason": "it says so"}, QuotaExceeded("quota reached"))
        found = synthesis.challenge(self.db, self.a, self.pid, providers=[reader], run_ref="run_test")
        self.assertEqual([row.get("stopped") for row in found], [None, True])
        again = provider({"verdict": "supports", "reason": "it says so"})
        self.assertEqual(len(synthesis.challenge(self.db, self.a, self.pid, providers=[again], run_ref="run_test")), 1)

    def test_neither_role_writes_a_citation_or_a_check(self):
        check_write("agent:synthesizer", "claim")
        for actor in ("agent:synthesizer", "agent:challenger"):
            for table in ("claim_passage", "citation_check", "passage", "paper", "extraction", "decision",
                          "screening_decision"):
                with self.assertRaises(PermissionDenied, msg=(actor, table)):
                    check_write(actor, table)
        with self.assertRaises(PermissionDenied):
            check_write("agent:challenger", "claim")
        self.assertEqual([item.name for item in roles.load("challenger").inputs], ["statement", "passage", "paper"])
        self.assertEqual([item.name for item in roles.load("synthesizer").inputs],
                         ["evidence", "earlier_defects", "question"])


class CommandLine(World):
    def setUp(self):
        super().setUp()
        self.addCleanup(gc.collect)
        self.home = self.dir.parent / "var"
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "AUDITPAPERS_HUMAN": None}
        self.proto()

    def run_cli(self, *args, claude=None, codex=None):
        with mock.patch.object(cli, "ClaudeCodeProvider", lambda: claude), \
                mock.patch.object(cli, "CodexProvider", lambda: codex):
            return CliRunner().invoke(main, ["literature", *args, "--dir", str(self.dir)], env=self.env)

    def test_synthesize_challenge_judge_and_read_the_claims(self):
        self.assertEqual(CliRunner().invoke(main, ["init"], env=self.env).exit_code, 0)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        project = store.ensure_project(db, self.proto().body["id"], HUMAN)
        build(db, project, self.proto())
        good = statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE)
        bad = statement("Zeng2023 reports an MSE of 0.37.", ZENG_MSE)
        made = self.run_cli("synthesize", claude=provider({"statements": [good, bad]}, {"statements": [bad]},
                                                          name="claude-code", model="default"))
        self.assertEqual(made.exit_code, 0, made.output)
        self.assertIn("shown    5 passages of 2 papers", made.output)
        self.assertIn("1 statement(s) recorded in 2 call(s); 2 refused by the checks along the way, "
                      "1 still refused at the end", made.output)
        read = self.run_cli("challenge", "--provider", "codex", codex=provider(
            {"verdict": "supports", "reason": "the passage gives 0.375"}, name="codex", model="default"))
        self.assertIn("agrees", read.output)
        self.assertIn("1 of 1 citations", read.output)
        listed = self.run_cli("claims")
        self.assertIn("[single source: 1 supporting, 0 contradicting; 0 of 1 citations usable]", listed.output)
        self.assertIn("second reader agrees, waiting for you", listed.output)
        link = db.one("SELECT id FROM claim_passage")["id"]
        judged = CliRunner().invoke(main, ["literature", "judge", link, "supports", "--dir", str(self.dir)],
                                    env=self.env)
        self.assertEqual(judged.exit_code, 0, judged.output)
        listed = self.run_cli("claims")
        self.assertIn("1 of 1 citations usable", listed.output)
        self.assertIn("confirmed by you", listed.output)


if __name__ == "__main__":
    unittest.main()
