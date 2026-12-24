"""Gate 6 on the command line: `literature submit`, what the inbox shows, and scripted answers
in place of a model on the four literature commands (a scratch home only).

No real provider is reachable here: the two adapters of the command line are replaced in
`setUp` by one that fails the test if it is ever built.
"""

import contextlib
import gc
import io
import json
from pathlib import Path
from unittest import mock

from _util import HUMAN, no_real_provider, tool
from click.testing import CliRunner
from test_literature import QUERY, TEXT, World, include, record
from test_manuscript import OUTLINE
from test_synthesis import NIE_MSE, ZENG_MSE, build, provider, statement

from auditpapers import (
    approvals,
    cli,
    literature_gate,
    manuscript,
    measure,
    screening,
    store,
    synthesis,
)
from auditpapers import literature as lit
from auditpapers.cli import main
from auditpapers.db import connect

ONE = "Zeng2023 reports an MSE of 0.375 on ETTh1."
GEMINI = "gemini-4-hydrogen-medium"


class CommandLine(World):
    def setUp(self):
        super().setUp()
        self.addCleanup(gc.collect)

        def never():
            raise AssertionError("a real provider was about to be built in a test")

        for name in ("ClaudeCodeProvider", "CodexProvider", "AntigravityProvider"):
            patcher = mock.patch.object(cli, name, never)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.home = self.dir.parent / "scratch-home"
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "AUDITPAPERS_HUMAN": None}
        self.signed = self.proto()
        self.assertEqual(self.invoke("init").exit_code, 0)
        self.file_db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.file_db.close)
        self.project = store.ensure_project(self.file_db, self.signed.body["id"], HUMAN)

    def invoke(self, *words, env=None):
        return CliRunner().invoke(main, list(words), env=env or self.env)

    def literature(self, *words, env=None):
        return self.invoke("literature", *words, "--dir", str(self.dir), env=env)

    def answers(self, *items):
        path = Path(self._tmp.name) / f"answers-{len(list(Path(self._tmp.name).glob('answers-*')))}.json"
        path.write_text(json.dumps(list(items)), encoding="utf-8")
        return str(path)

    def approvals(self):
        return self.file_db.one("SELECT COUNT(*) AS n FROM approval")["n"]


class Submit(CommandLine):
    def test_what_is_missing_is_listed_and_nothing_is_asked_then_the_list_is_asked_and_shown(self):
        out = lit.record_search(self.file_db, project_id=self.project, protocol=self.signed, registry="openalex",
                                query=QUERY, records=[record(), record(
                                    doi="10.5555/third", arxiv_id="2401.00001v1", openalex_id="W3",
                                    title="A Third\x1b[31m Paper", authors=["Ana Lima"], year=2024)],
                                prov=tool(name="tool:openalex"))
        zeng, lima = out["paper_ids"]
        refused = self.literature("submit", "--part", "inclusion")
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn(f"missing  {zeng} has no decision of the owner at title_abstract", refused.output)
        self.assertIn("3 thing(s) stand between this review and a request for the inclusion list; nothing was asked",
                      refused.output)
        self.assertEqual(self.approvals(), 0)
        lit.add_document(self.file_db, project_id=self.project, paper_id=zeng, text=TEXT, version="arxiv:2205.13504v3",
                         extractor="pdftotext", access="open", prov=tool(name="tool:reader"))
        include(self.file_db, self.project, out["protocol_id"], zeng)
        lit.screen(self.file_db, project_id=self.project, protocol_id=out["protocol_id"], paper_id=lima,
                   stage="title_abstract", verdict="include", prov=HUMAN)
        asked = self.literature("submit", "--part", "inclusion")
        self.assertEqual(asked.exit_code, 0, asked.output)
        (row,) = self.file_db.query("SELECT id, gate, action, requested_by FROM approval")
        self.assertEqual((row["gate"], row["action"], row["requested_by"]), (6, "approve_inclusion", "tool:literature"))
        self.assertIn(f"asked    {row['id']}  gate 6, the inclusion list of {self.signed.body['id']}", asked.output)
        twice = self.literature("submit", "--part", "inclusion")      # it waits and nothing changed
        self.assertEqual(twice.exit_code, 0, twice.output)
        self.assertIn(f"waiting  {row['id']}  gate 6, the inclusion list of {self.signed.body['id']}: it already waits "
                      "for you in the inbox", twice.output)
        self.assertNotIn("asked    ", twice.output)
        self.assertEqual(self.approvals(), 1)
        shown = self.invoke("inbox", "show", row["id"])
        self.assertEqual(shown.exit_code, 0, shown.output)
        for line in ("gate       6 (citations)  action approve_inclusion",
                     "list       the inclusion list of the review, at the stages title_abstract, full_text",
                     f"search     openalex  found 2  {QUERY}", "papers     2 distinct",
                     "excluded   at title_abstract: none", "not retrieved  1 (included by title and abstract",
                     f"  {lima}  A Third?[31m Paper", "included   1",
                     f"  {zeng}  Are Transformers Effective for Time Series Forecasting?",
                     "this is what the request was made for"):
            self.assertIn(line, shown.output)
        self.assertNotIn("\x1b", shown.output)
        lit.screen(self.file_db, project_id=self.project, protocol_id=out["protocol_id"], paper_id=lima,
                   stage="title_abstract", verdict="exclude", criterion="E1", prov=HUMAN)
        shown = self.invoke("inbox", "show", row["id"])
        self.assertIn("this is NOT what the request was made for. Changed since the request: the owner's decisions. "
                      "An approval will be refused and the request cancelled", shown.output)
        approved = self.invoke("inbox", "approve", row["id"])
        self.assertNotEqual(approved.exit_code, 0)
        self.assertIn("the inclusion list changed after the request", approved.output)
        again = self.literature("submit", "--part", "inclusion")
        self.assertEqual(again.exit_code, 0, again.output)
        newest = self.file_db.one("SELECT id FROM approval ORDER BY created_at DESC, id DESC LIMIT 1")["id"]
        self.assertEqual(self.invoke("inbox", "approve", newest).exit_code, 0)
        (found,) = literature_gate.state(self.file_db, self.project)
        self.assertEqual(found["inclusion"], {"approval": newest, "state": "approved", "current": True})
        before = self.approvals()
        once_more = self.literature("submit", "--part", "inclusion")
        self.assertEqual(once_more.exit_code, 0, once_more.output)
        self.assertIn(f"approved {newest}  gate 6, the inclusion list of {self.signed.body['id']}: it is approved and "
                      "the records are what was approved; nothing was asked", once_more.output)
        self.assertNotIn("asked", once_more.output.replace("nothing was asked", ""))
        self.assertEqual(self.approvals(), before)

    def test_a_list_he_rejected_is_asked_again_by_the_same_command(self):
        pid, _, _ = build(self.file_db, self.project, self.signed)
        self.assertEqual(self.literature("submit", "--part", "inclusion").exit_code, 0)
        (first,) = self.file_db.query("SELECT id FROM approval")
        self.assertEqual(self.invoke("inbox", "reject", first["id"], "--reason", "not yet").exit_code, 0)
        again = self.literature("submit", "--part", "inclusion")
        self.assertEqual(again.exit_code, 0, again.output)
        newest = self.file_db.one("SELECT id, state FROM approval ORDER BY created_at DESC, id DESC LIMIT 1")
        self.assertNotEqual(newest["id"], first["id"])
        self.assertEqual(newest["state"], "waiting")
        self.assertIn(f"asked    {newest['id']}", again.output)
        self.assertEqual(self.invoke("inbox", "approve", newest["id"]).exit_code, 0)
        self.assertEqual(literature_gate.state(self.file_db, self.project)[0]["inclusion"]["state"], "approved")
        self.assertEqual(pid, literature_gate.state(self.file_db, self.project)[0]["protocol_id"])

    def test_a_list_at_the_full_text_only_does_not_say_included_by_title_and_abstract(self):
        row = {"state": "waiting"}
        found = {"part": "inclusion", "stages": ["full_text"], "searches": [], "distinct": 1, "excluded": {"full_text": {}},
                 "not_retrieved": [{"paper_id": "pap_1", "title": "A Paper"}], "included": [], "waiting": [],
                 "same": True, "changed": []}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli._echo_gate_six(found, row)
        self.assertIn("not retrieved  1 (no text stored: neither included nor excluded)", out.getvalue())
        self.assertNotIn("title and abstract", out.getvalue())
        found["stages"] = ["title_abstract", "full_text"]
        found["excluded"]["title_abstract"] = {}
        with contextlib.redirect_stdout(out):
            cli._echo_gate_six(found, row)
        self.assertIn("not retrieved  1 (included by title and abstract, no text stored: neither included nor "
                      "excluded)", out.getvalue())

    def test_what_stops_an_approval_is_said_under_a_request_that_waits(self):
        found = {"part": "inclusion", "stages": ["title_abstract"], "searches": [], "distinct": 1,
                 "excluded": {"title_abstract": {}}, "not_retrieved": [], "included": [], "waiting": [],
                 "same": True, "changed": [], "problems": ["pap_1 has no decision of the owner at title_abstract"]}
        for state, said in (("waiting", True), ("cancelled", False)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli._echo_gate_six(found, {"state": state})
            self.assertEqual("an approval will be refused: pap_1 has no decision of the owner at title_abstract"
                             in out.getvalue(), said, state)

    def test_the_citations_are_asked_and_shown_with_the_relation_recorded(self):
        pid, _, _ = build(self.file_db, self.project, self.signed)
        refused = self.literature("submit", "--part", "citations")
        self.assertIn("missing  no statement of a synthesis is recorded for this review", refused.output)
        made = self.literature("synthesize", "--provider", "answers", "--answers",
                               self.answers({"statements": [statement(ONE, ZENG_MSE)]}))
        self.assertEqual(made.exit_code, 0, made.output)
        (claim,) = synthesis.statements(self.file_db, self.project, pid)
        (link,) = lit.citation_status(self.file_db, project_id=self.project, claim_id=claim["id"])
        refused = self.literature("submit", "--part", "citations")
        self.assertIn(f"missing  the citation {link['claim_passage_id']} of {claim['id']} has no judgment", refused.output)
        self.assertEqual(self.literature("judge", link["claim_passage_id"], "supports").exit_code, 0)
        asked = self.literature("submit", "--part", "citations")
        self.assertEqual(asked.exit_code, 0, asked.output)
        (row,) = self.file_db.query("SELECT id FROM approval")
        shown = self.invoke("inbox", "show", row["id"])
        cited = (f"      {link['claim_passage_id']}  recorded as: supports  paper Zeng2023  your judgment: supports  "
                 "usable")
        for line in ("statements 1, of the newest synthesis, as they are recorded now",
                     f"  {claim['id']}  [single source; 1 citation(s), 1 usable]", f"      {ONE}", cited,
                     '          "DLinear reaches an MSE of 0.375 and an MAE of 0.399"',
                     "this is what the request was made for"):
            self.assertIn(line, shown.output)
        self.assertEqual(self.invoke("inbox", "approve", row["id"]).exit_code, 0)
        zeng = self.file_db.one("SELECT id FROM paper WHERE title LIKE 'Are Transformers%'")["id"]
        lit.screen(self.file_db, project_id=self.project, protocol_id=pid, paper_id=zeng, stage="full_text",
                   verdict="exclude", criterion="E1", prov=HUMAN)        # the cited paper leaves the list
        shown = self.invoke("inbox", "show", row["id"])
        self.assertIn(f"      {link['claim_passage_id']}  recorded as: supports  paper Zeng2023  your judgment: supports  "
                      "NOT usable (its paper is not on the inclusion list)", shown.output)
        self.assertIn("this is NOT what the request was made for. Changed since the request: the checks of the "
                      "citations.", shown.output)
        self.assertIn("citation(s), 0 usable, 1 of a paper not on the inclusion list]", shown.output)

    def test_a_name_that_is_not_a_person_s_asks_nothing(self):
        build(self.file_db, self.project, self.signed)
        refused = self.literature("submit", "--part", "inclusion", env={**self.env, "AUDITPAPERS_HUMAN": "agent:screener"})
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn("the owner asks for gate 6", refused.output)
        self.assertEqual(self.approvals(), 0)

    def test_a_version_that_is_not_recorded_asks_nothing_and_records_nothing(self):
        before = self.file_db.one("SELECT COUNT(*) AS n FROM protocol")["n"]
        refused = self.literature("submit", "--part", "inclusion")
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn("not recorded", refused.output)
        self.assertEqual((self.file_db.one("SELECT COUNT(*) AS n FROM protocol")["n"], self.approvals()), (before, 0))


class JudgeAsksFirst(CommandLine):
    """A refusal that marks manuscript text stale for good says what it marks and asks before it writes."""

    def setUp(self):
        super().setUp()
        pid, _, _ = build(self.file_db, self.project, self.signed)
        out = synthesis.synthesize(self.file_db, self.project, pid, run_ref="run_test", home=self.home, providers=[
            provider({"statements": [statement(ONE, ZENG_MSE)]})])
        (link,) = lit.citation_status(self.file_db, project_id=self.project, claim_id=out["recorded"][0]["claim_id"])
        self.link = link["claim_passage_id"]

    def written(self):
        synthesis.judge(self.file_db, self.project, self.link, supports=True, prov=HUMAN)
        paper = manuscript.create(self.file_db, self.project, "article", HUMAN)
        approvals.decide(self.file_db, manuscript.record_outline(self.file_db, self.project, paper, OUTLINE,
                                                                 HUMAN)["approval"],
                         verdict="approved", prov=HUMAN, review_seconds=None)
        return manuscript.add_statement(self.file_db, self.project, paper, "results", r"As shown before \cite{k1}.",
                                        [{"key": "k1", "kind": "citation", "record": self.link}], HUMAN)["statement"]

    def judge(self, *more, typed=None, verdict="does-not-support"):
        return CliRunner().invoke(main, ["literature", "judge", self.link, verdict, "--dir", str(self.dir),
                                         *more], env=self.env, input=typed)

    def test_a_judgment_that_supports_asks_nothing(self):
        cited = self.written()
        done = self.judge(verdict="supports")
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertNotIn("stale", done.output)
        self.assertEqual(self.stale(cited), 0)

    def stale(self, statement_id):
        return self.file_db.one("SELECT stale FROM statement WHERE id = ?", (statement_id,))["stale"]

    def test_it_lists_what_goes_stale_and_writes_nothing_without_his_yes(self):
        cited = self.written()
        for typed in ("n\n", None):                           # he says no; or nobody is there to answer
            refused = self.judge(typed=typed)
            self.assertNotEqual(refused.exit_code, 0)
            self.assertIn(f"statement {cited}", refused.output)
            self.assertIn("go stale for good", refused.output)
            self.assertEqual((self.stale(cited), synthesis.fourth_check(self.file_db, self.link)["outcome"]), (0, "pass"))

    def test_with_his_yes_it_records_and_says_what_was_marked(self):
        cited = self.written()
        done = self.judge(typed="y\n")
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn(f"marked stale: statement {cited}", done.output)
        self.assertEqual((self.stale(cited), synthesis.fourth_check(self.file_db, self.link)["outcome"]), (1, "fail"))

    def test_yes_on_the_command_line_asks_nothing(self):
        cited = self.written()
        done = self.judge("--yes")
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertNotIn("[y/N]", done.output)
        self.assertEqual(self.stale(cited), 1)

    def test_a_refusal_that_marks_nothing_asks_nothing(self):
        done = self.judge()
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertNotIn("stale", done.output)
        self.assertEqual(synthesis.fourth_check(self.file_db, self.link)["outcome"], "fail")


class ScriptedAnswers(CommandLine):
    def setUp(self):
        super().setUp()
        self.pid, self.zeng, self.nie = build(self.file_db, self.project, self.signed)

    def test_the_four_commands_take_answers_and_record_in_a_stand_in_s_name(self):
        verdict = {"verdict": "include", "criterion": None, "reason": "the abstract reports MSE on ETTh1"}
        screened = self.literature("screen", "--provider", "answers", "--answers", self.answers(verdict, verdict))
        self.assertEqual(screened.exit_code, 0, screened.output)
        self.assertIn("include 2, exclude 0, unsure 0, failed 0", screened.output)
        sources = {row["source"] for row in self.file_db.query(
            "SELECT source FROM screening_decision WHERE actor LIKE 'agent:%'")}
        self.assertEqual(len(sources), 1)
        self.assertIn("answers-screener/scripted", next(iter(sources)))
        made = self.literature("synthesize", "--provider", "answers", "--answers",
                               self.answers({"statements": [statement(ONE, ZENG_MSE)]}))
        self.assertEqual(made.exit_code, 0, made.output)
        self.assertIn("1 statement(s) recorded in 1 call(s)", made.output)
        read = self.literature("challenge", "--provider", "answers", "--answers",
                               self.answers({"verdict": "supports", "reason": "the passage gives 0.375"}))
        self.assertEqual(read.exit_code, 0, read.output)
        self.assertIn("1 of 1 citations: the second reader agrees", read.output)
        asked = self.literature("extract", "--provider", "answers", "--answers",
                                self.answers({"fields": []}, {"fields": []}), "--limit", "1")
        self.assertEqual(asked.exit_code, 0, asked.output)       # an empty answer is refused by the checks, twice
        self.assertEqual({row["provider"] for row in self.file_db.query("SELECT provider FROM task")},
                         {"answers-screener", "answers-synthesizer", "answers-challenger", "answers-extractor"})

    def third(self, *script):
        """The Antigravity adapter replaced by a stand-in of the same name and family; the models it was built with."""
        no_real_provider(self)
        from auditpapers.providers.base import Capabilities, FakeProvider

        made = []

        def stand_in(model):
            made.append(model)
            return FakeProvider(name="antigravity", model=model, script=[
                item if isinstance(item, Exception) else json.dumps(item) for item in script],
                capabilities=Capabilities(billing="subscription", family="google", auth_context="x"))

        patcher = mock.patch.object(cli, "AntigravityProvider", side_effect=stand_in)
        patcher.start()
        self.addCleanup(patcher.stop)
        return made

    def test_the_third_family_screens_and_is_the_second_reader_as_one_named_gemini_model(self):
        verdict = {"verdict": "include", "criterion": None, "reason": "the abstract reports MSE on ETTh1"}
        made = self.third(verdict, verdict)
        screened = self.literature("screen", "--provider", "antigravity", "--model", GEMINI, "--limit", "5")
        self.assertEqual(screened.exit_code, 0, screened.output)
        self.assertIn(f"screener:antigravity/{GEMINI}: include 2, exclude 0, unsure 0, failed 0", screened.output)
        self.assertEqual(made, [GEMINI])
        self.assertEqual({screening.family(row["source"]) for row in self.file_db.query(
            "SELECT source FROM screening_decision WHERE actor LIKE 'agent:%'")}, {f"screener:antigravity/{GEMINI}"})
        self.assertEqual(self.literature("synthesize", "--provider", "answers", "--answers", self.answers(
            {"statements": [statement(ONE, ZENG_MSE)]})).exit_code, 0)
        self.third({"verdict": "supports", "reason": "the passage gives 0.375"})
        read = self.literature("challenge", "--provider", "antigravity", "--model", GEMINI, "--limit", "5")
        self.assertEqual(read.exit_code, 0, read.output)
        self.assertIn("1 of 1 citations: the second reader agrees", read.output)
        details = json.loads(self.file_db.one(
            "SELECT details_json FROM citation_check WHERE level = 4")["details_json"])
        self.assertTrue(details["challenger"].startswith(f"challenger:antigravity/{GEMINI}@"), details)

    def test_a_batch_of_the_third_family_stops_at_the_first_call_that_does_not_answer(self):
        from auditpapers.providers.base import ProviderError

        verdict = {"verdict": "include", "criterion": None, "reason": "the abstract reports MSE on ETTh1"}
        self.third(ProviderError("words of a limit nobody has seen"), verdict)
        screened = self.literature("screen", "--provider", "antigravity", "--model", GEMINI, "--limit", "5")
        self.assertEqual(screened.exit_code, 0, screened.output)
        self.assertIn("stopped ", screened.output)
        self.assertIn("words of a limit nobody has seen", screened.output)
        self.assertIn("include 0, exclude 0, unsure 0, failed 1", screened.output)
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM task WHERE provider = 'antigravity'")["n"], 1)
        self.assertEqual(self.file_db.one(
            "SELECT COUNT(*) AS n FROM screening_decision WHERE actor LIKE 'agent:%'")["n"], 0)
        self.assertEqual(self.literature("synthesize", "--provider", "answers", "--answers", self.answers(
            {"statements": [statement("Zeng2023 reports an MSE of 0.375 on ETTh1, and Nie2022 reports 0.370.",
                                      ZENG_MSE, NIE_MSE)]})).exit_code, 0)
        self.third(ProviderError("again"), {"verdict": "supports", "reason": "it says so"})
        read = self.literature("challenge", "--provider", "antigravity", "--model", GEMINI, "--limit", "5")
        self.assertEqual(read.exit_code, 0, read.output)
        self.assertIn("stopped ", read.output)
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM citation_check WHERE level = 4")["n"], 0)
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM task WHERE provider = 'antigravity'")["n"], 2)

    def test_the_third_family_is_refused_with_no_model_no_limit_or_in_a_command_that_does_not_take_it(self):
        made = self.third()
        for name in ("screen", "challenge"):
            said = self.literature(name, "--provider", "antigravity", "--limit", "1")
            self.assertNotEqual(said.exit_code, 0)
            self.assertIn("needs --model", said.output)
            said = self.literature(name, "--provider", "antigravity", "--model", GEMINI)
            self.assertNotEqual(said.exit_code, 0)
            self.assertIn("needs --limit", said.output)
            for model in ("default", "claude-sonnet-5-5", "gemini-pro-orchestrator"):
                said = self.literature(name, "--provider", "antigravity", "--model", model, "--limit", "1")
                self.assertIn("single Gemini model", said.output)
            said = self.literature(name, "--provider", "claude", "--model", GEMINI)
            self.assertNotEqual(said.exit_code, 0)
            self.assertIn("--model goes with --provider antigravity", said.output)
            said = self.literature(name, "--provider", "antigravity", "--model", GEMINI, "--limit", "1",
                                   "--answers", self.answers({}))
            self.assertNotEqual(said.exit_code, 0)
            self.assertIn("--answers goes with --provider answers", said.output)
        for name in ("extract", "synthesize"):
            said = self.literature(name, "--provider", "antigravity")
            self.assertEqual(said.exit_code, 2, said.output)
        self.assertEqual(made, [])
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM task")["n"], 0)

    def test_answers_are_refused_outside_a_scratch_home_and_without_their_file(self):
        path = self.answers({"statements": []})
        main = Path(self._tmp.name) / "a-project"
        main.mkdir()
        (main / "AGENTS.md").write_text("a placeholder\n", encoding="utf-8")
        for name in ("screen", "extract", "synthesize", "challenge"):
            with self.subTest(name):
                no_file = self.literature(name, "--provider", "answers")
                self.assertIn("--provider answers needs --answers FILE", no_file.output)
                stray = self.literature(name, "--answers", path)
                self.assertNotEqual(stray.exit_code, 0)
                self.assertIn("--answers goes with --provider answers", stray.output)
                # A folder shaped like the main home (`var` beside an AGENTS.md), inside the temporary
                # directory: the real one is never named here, so a regression cannot open it.
                refused = self.literature(name, "--provider", "answers", "--answers", path,
                                          env={**self.env, "AUDITPAPERS_HOME": str(main / "var")})
                self.assertNotEqual(refused.exit_code, 0)
                self.assertIn("AUDITPAPERS_HOME names the main home", refused.output)
                self.assertIn("is not recorded in the main database", refused.output)
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM task")["n"], 0)
        self.assertFalse((main / "var").exists())

    def test_an_answers_file_that_is_not_a_list_is_refused(self):
        path = Path(self._tmp.name) / "answers-bad.json"
        path.write_text('{"statements": []}', encoding="utf-8")
        refused = self.literature("synthesize", "--provider", "answers", "--answers", str(path))
        self.assertIn("the answers file is a JSON list of answers", refused.output)


class TheStandInOwner(CommandLine):
    def test_it_includes_on_the_full_text_what_has_a_text_and_waits_and_nothing_else(self):
        out = lit.record_search(self.file_db, project_id=self.project, protocol=self.signed, registry="openalex",
                                query=QUERY, records=[
                                    record(),
                                    record(doi="10.5555/patch", arxiv_id="2211.14730v2", openalex_id="W2",
                                           title="A Time Series is Worth 64 Words", authors=["Yuqi Nie"], year=2022),
                                    record(doi="10.5555/third", arxiv_id="2401.00001v1", openalex_id="W3",
                                           title="A Third Paper", authors=["Ana Lima"], year=2024),
                                    record(doi="10.5555/fourth", arxiv_id="2401.00002v1", openalex_id="W4",
                                           title="A Fourth Paper", authors=["Rui Melo"], year=2024)],
                                prov=tool(name="tool:openalex"))
        pid, (zeng, nie, lima, melo) = out["protocol_id"], out["paper_ids"]
        lit.add_document(self.file_db, project_id=self.project, paper_id=melo, text=TEXT, version="arxiv:2401.00002v1",
                         extractor="pdftotext", access="open", prov=tool(name="tool:reader"))
        for stage, verdict in (("title_abstract", "include"), ("full_text", "unsure")):   # his to decide, not the script's
            lit.screen(self.file_db, project_id=self.project, protocol_id=pid, paper_id=melo, stage=stage,
                       verdict=verdict, prov=HUMAN)
        lit.add_document(self.file_db, project_id=self.project, paper_id=zeng, text=TEXT, version="arxiv:2205.13504v3",
                         extractor="pdftotext", access="open", prov=tool(name="tool:reader"))
        lit.add_document(self.file_db, project_id=self.project, paper_id=lima, text=TEXT, version="arxiv:2401.00001v1",
                         extractor="pdftotext", access="open", prov=tool(name="tool:reader"))
        for paper in (zeng, nie):                         # Nie has no text; Lima has one and no decision at all
            lit.screen(self.file_db, project_id=self.project, protocol_id=pid, paper_id=paper,
                       stage="title_abstract", verdict="include", prov=HUMAN)
        said = self.invoke("measure", "review-standin", "full-text", "--dir", str(self.dir))
        self.assertEqual(said.exit_code, 0, said.output)
        self.assertIn("full-text: written by the script in the owner's place: {'include': 1}", said.output)
        listed = lit.inclusion(self.file_db, project_id=self.project, protocol_id=pid)
        self.assertEqual({row["paper_id"]: row["state"] for row in listed["papers"]},
                         {zeng: "included", nie: "not retrieved", lima: "undecided", melo: "unsure"})
        row = self.file_db.one("SELECT rationale, actor FROM screening_decision WHERE stage = 'full_text' "
                               "AND paper_id = ?", (zeng,))
        self.assertEqual((row["rationale"], row["actor"]), (measure.SCRIPT_REASON, "human:owner"))
        again = measure.review_standin(self.file_db, self.home, self.project, pid, what="full-text", family="")
        self.assertEqual(again["written_by_script"], {})
        said = self.invoke("measure", "review-standin", "full-text", "--dir", str(self.dir))
        self.assertEqual(said.exit_code, 0, said.output)
        self.assertIn("full-text: written by the script in the owner's place: nothing", said.output)
