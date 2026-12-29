"""The owner decides first and blind; the clock measures what a decision costs."""

import gc
import json
import unittest
from unittest import mock

from _util import HUMAN, agent
from click.testing import CliRunner
from test_literature import World
from test_synthesis import ZENG_MSE, build, provider, statement

from auditpapers import cli, leads, measure, screening, store, synthesis
from auditpapers import literature as lit
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.provenance import Provenance


class Owner(World):
    def setUp(self):
        super().setUp()
        self.addCleanup(gc.collect)
        self.home = self.dir.parent / "var"
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "AUDITPAPERS_HUMAN": None}
        self.proto()
        self.assertEqual(CliRunner().invoke(main, ["init"], env=self.env).exit_code, 0)
        self.file_db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.file_db.close)
        self.project = store.ensure_project(self.file_db, self.proto().body["id"], HUMAN)
        self.pid, self.zeng, self.nie = build(self.file_db, self.project, self.proto())

    def run_cli(self, *args, claude=None):
        with mock.patch.object(cli, "ClaudeCodeProvider", lambda: claude):
            return CliRunner().invoke(main, ["literature", *args, "--dir", str(self.dir)], env=self.env)

    def test_the_helper_leaves_no_real_adapter_within_reach_of_a_command(self):
        """Sweep S-139: only the Claude adapter was replaced, so a flipped branch of the command's choice of
        provider would have started the program of another vendor. Nothing is built here: the names are read."""
        self.run_cli("status")
        for name in ("ClaudeCodeProvider", "CodexProvider", "AntigravityProvider"):
            self.assertEqual(getattr(cli, name).__name__, "never", name)

    def test_the_next_paper_is_shown_without_any_proposal_and_the_decision_is_timed(self):
        third = lit.register_paper(self.file_db, self.project, {
            "registry": "manual", "title": "A paper not yet decided", "authors": ["Someone"], "year": 2024,
            "abstract": "We forecast long horizons.", "retrieved_at": "2026-12-07T00:00:00.000Z"}, HUMAN)
        lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=third,
                   stage="title_abstract", verdict="exclude", criterion="E2",
                   prov=Provenance("agent:screener", screening._source("claude-code", "default"),
                                   run_ref="run_test"))
        shown = self.run_cli("next")
        self.assertEqual(shown.exit_code, 0, shown.output)
        self.assertIn(f"paper {third}   (1 waiting)", shown.output)
        self.assertIn("Title: A paper not yet decided", shown.output)
        self.assertIn("E2: Not about forecasting.", shown.output)
        for absent in ("proposed", "exclude (E2)", "screener", "claude-code"):
            self.assertNotIn(absent, shown.output.split("then:")[0])
        clock = json.loads((self.home / "literature_timer.json").read_text(encoding="utf-8"))
        clock["started"] -= 90
        (self.home / "literature_timer.json").write_text(json.dumps(clock), encoding="utf-8")
        decided = self.run_cli("decide", third, "include")
        self.assertEqual(decided.exit_code, 0, decided.output)
        self.assertIn("(1.5 min)", decided.output)
        self.assertIn("claude-code/default had proposed: exclude (E2)", decided.output)
        self.assertFalse((self.home / "literature_timer.json").exists())
        self.assertIn("no paper is waiting", self.run_cli("next").output)
        found = screening.owner_minutes(self.file_db, self.project, self.pid)
        self.assertEqual((found["decisions"], round(found["minutes"], 1)), (1, 1.5))

    def test_triage_asks_at_the_keyboard_and_records_each_answer_timed(self):
        for paper in (self.zeng, self.nie):       # undo the fixture's decisions: latest human row binds
            lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=paper,
                       stage="title_abstract", verdict="unsure", prov=HUMAN)
        third = lit.register_paper(self.file_db, self.project, {
            "registry": "manual", "title": "A paper not yet decided", "authors": ["Someone"], "year": 2024,
            "abstract": None, "retrieved_at": "2026-12-07T00:00:00.000Z"}, HUMAN)
        lead_id = leads.add(self.file_db, self.project, channel="owner", given="A paper not yet decided at all",
                            prov=HUMAN)
        store.insert(self.file_db, "lead_resolution", {
            "project_id": self.project, "lead_id": lead_id, "outcome": "resolved", "paper_id": third,
            "is_new": True, "resolver": "manual"}, Provenance("tool:resolver", "tests", run_ref="run_test"))
        out = CliRunner().invoke(main, ["literature", "triage", "--dir", str(self.dir)], env=self.env,
                                 input="x\ne\nE9\nE2\nq\n")
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertEqual(out.output.count("Inclusion criteria"), 1)
        self.assertIn("recorded", out.output)
        self.assertIn("exclude (E2)", out.output)
        self.assertIn("1 decision(s) recorded in this sitting", out.output)
        row = self.file_db.one("SELECT verdict, criterion, review_seconds, actor FROM screening_decision "
                               "ORDER BY id DESC")
        self.assertEqual((row["verdict"], row["criterion"], row["actor"]), ("exclude", "E2", "human:owner"))
        self.assertIsNotNone(row["review_seconds"])

    def test_triage_says_what_a_screener_had_proposed_after_the_answer(self):
        """Final review R-0432: the lines of triage that say what a screener had proposed were run by no test;
        they are printed after the answer, indented under its line."""
        third = lit.register_paper(self.file_db, self.project, {
            "registry": "manual", "title": "A paper not yet decided", "authors": ["Someone"], "year": 2024,
            "abstract": "We forecast long horizons.", "retrieved_at": "2026-12-07T00:00:00.000Z"}, HUMAN)
        lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=third,
                   stage="title_abstract", verdict="exclude", criterion="E2",
                   prov=Provenance("agent:screener", screening._source("claude-code", "default"),
                                   run_ref="run_test"))
        out = CliRunner().invoke(main, ["literature", "triage", "--dir", str(self.dir)], env=self.env,
                                 input="i\nq\n")
        self.assertEqual(out.exit_code, 0, out.output)
        before, after = out.output.split("recorded ", 1)
        self.assertNotIn("had proposed", before)
        self.assertIn("\n    claude-code/default had proposed: exclude (E2)\n", after)

    def test_a_script_stands_in_for_the_owner_only_in_a_scratch_home_and_says_so(self):
        third = lit.register_paper(self.file_db, self.project, {
            "registry": "manual", "title": "A paper not yet decided", "authors": ["Someone"], "year": 2024,
            "abstract": "We forecast.", "retrieved_at": "2026-12-07T00:00:00.000Z"}, HUMAN)
        lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=third,
                   stage="title_abstract", verdict="exclude", criterion="E2",
                   prov=Provenance("agent:screener", screening._source("claude-code", "default"), run_ref="r"))
        refused = CliRunner().invoke(main, ["measure", "review-standin", "screening", "--dir", str(self.dir)],
                                     env=self.env)
        self.assertNotEqual(refused.exit_code, 0)
        self.assertIn("scratch", refused.output)
        with self.assertRaises(PermissionError):
            measure.review_standin(self.file_db, self.home, self.project, self.pid, what="screening",
                                   family="screener:claude-code/default")
        scratch = self.home.parent / "scratch-review"
        found = measure.review_standin(self.file_db, scratch, self.project, self.pid, what="screening",
                                       family="screener:claude-code/default")
        self.assertEqual(found["written_by_script"], {"exclude": 1})
        row = self.file_db.one("SELECT verdict, criterion, rationale, actor, source, review_seconds "
                               "FROM screening_decision ORDER BY id DESC")
        self.assertEqual((row["verdict"], row["criterion"], row["actor"], row["review_seconds"]),
                         ("exclude", "E2", "human:owner", None))
        self.assertIn("not reviewed by a person", row["rationale"])
        self.assertIn("script", row["source"])
        synthesis.synthesize(self.file_db, self.project, self.pid, run_ref="run_test", providers=[provider(
            {"statements": [statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE)]})])
        synthesis.challenge(self.file_db, self.project, self.pid, run_ref="run_test", providers=[provider(
            {"verdict": "supports_part", "reason": "only the MSE"})])
        found = measure.review_standin(self.file_db, scratch, self.project, self.pid, what="citations", family="")
        self.assertEqual(found["written_by_script"], {"does not support": 1})
        link = self.file_db.one("SELECT id FROM claim_passage")["id"]
        self.assertEqual(synthesis.fourth_check(self.file_db, link)["by"], "owner")
        again = measure.review_standin(self.file_db, scratch, self.project, self.pid, what="citations", family="")
        self.assertEqual(again["written_by_script"], {})

    def test_a_decision_made_without_the_clock_or_for_another_item_is_not_timed(self):
        self.run_cli("next", "--citations")
        again = self.run_cli("decide", self.zeng, "include")
        self.assertNotIn("min)", again.output)
        row = self.file_db.one("SELECT review_seconds FROM screening_decision ORDER BY id DESC")
        self.assertIsNone(row["review_seconds"])
        with self.assertRaises(lit.LiteratureError):
            lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=self.zeng,
                       stage="title_abstract", verdict="include", review_seconds=3.0,
                       prov=agent("agent:screener"))

    def test_the_next_citation_is_shown_without_the_second_reader_and_the_judgment_is_timed(self):
        synthesis.synthesize(self.file_db, self.project, self.pid, run_ref="run_test", providers=[provider(
            {"statements": [statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE)]})])
        synthesis.challenge(self.file_db, self.project, self.pid, run_ref="run_test", providers=[provider(
            {"verdict": "does_not_support", "reason": "the passage also gives the MAE"})])
        shown = self.run_cli("next", "--citations")
        link = self.file_db.one("SELECT id FROM claim_passage")["id"]
        self.assertIn(f"citation {link}   (1 waiting)", shown.output)
        self.assertIn("statement  Zeng2023 reports an MSE of 0.375 on ETTh1.", shown.output)
        self.assertIn("paper      Zeng2023, page 2", shown.output)
        self.assertIn('quoted     "DLinear reaches an MSE of 0.375 and an MAE of 0.399"', shown.output)
        self.assertIn("sentence   On ETTh1 with horizon 96, DLinear reaches", shown.output)
        for absent in ("does_not_support", "second reader", "the passage also gives"):
            self.assertNotIn(absent, shown.output)
        judged = CliRunner().invoke(main, ["literature", "judge", link, "supports", "--dir", str(self.dir)],
                                    env=self.env)
        self.assertEqual(judged.exit_code, 0, judged.output)
        self.assertIn("min)", judged.output)
        self.assertIn("the second reader had said: does_not_support", judged.output)
        self.assertIn("no citation is waiting", self.run_cli("next", "--citations").output)
        self.assertEqual(synthesis.owner_minutes(self.file_db, self.project, self.pid)["decisions"], 1)
        minutes = self.run_cli("minutes")
        self.assertIn("screening  0 timed decision(s)", minutes.output)
        self.assertIn("citations  1 timed decision(s)", minutes.output)


if __name__ == "__main__":
    unittest.main()
