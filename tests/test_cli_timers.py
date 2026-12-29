"""The owner's review clocks: kept until a decision is recorded, and never a number that is not one.

cli-P8: the literature clock was removed before the decision was checked, and removed when
another item was decided; `inbox approve --seconds inf` stored inf, and nan stored NULL.
"""

import gc
import json
import time
import unittest
from unittest import mock

from _util import HUMAN
from click.testing import CliRunner
from test_cli_flow import WithHome
from test_literature import World
from test_synthesis import build

from auditpapers import literature as lit
from auditpapers import screening, store
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.provenance import Provenance


class LiteratureClock(World):
    def setUp(self):
        super().setUp()
        self.addCleanup(gc.collect)
        self.home = self.dir.parent / "var-review"
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None, "AUDITPAPERS_HUMAN": None}
        self.proto()
        self.assertEqual(CliRunner().invoke(main, ["init"], env=self.env).exit_code, 0)
        self.file_db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.file_db.close)
        self.project = store.ensure_project(self.file_db, self.proto().body["id"], HUMAN)
        self.pid, self.zeng, self.nie = build(self.file_db, self.project, self.proto())
        self.third = lit.register_paper(self.file_db, self.project, {
            "registry": "manual", "title": "A paper not yet decided", "authors": ["Someone"], "year": 2024,
            "abstract": "We forecast long horizons.", "retrieved_at": "2026-12-07T00:00:00.000Z"}, HUMAN)
        lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=self.third,
                   stage="title_abstract", verdict="exclude", criterion="E2",
                   prov=Provenance("agent:screener", screening._source("claude-code", "default"),
                                   run_ref="run_test"))
        self.clock = self.home / "literature_timer.json"

    def run_cli(self, *args):
        return CliRunner().invoke(main, ["literature", *args, "--dir", str(self.dir)], env=self.env)

    def shown_a_minute_ago(self):
        shown = self.run_cli("next")
        self.assertEqual(shown.exit_code, 0, shown.output)
        timer = json.loads(self.clock.read_text(encoding="utf-8"))
        self.assertEqual(timer["item"], self.third)
        timer["started"] = time.time() - 60
        self.clock.write_text(json.dumps(timer), encoding="utf-8")

    def test_a_refused_decision_keeps_the_clock_and_the_retry_is_timed(self):
        self.shown_a_minute_ago()
        refused = self.run_cli("decide", self.third, "exclude")
        self.assertNotEqual(refused.exit_code, 0, refused.output)
        self.assertTrue(self.clock.exists())
        done = self.run_cli("decide", self.third, "exclude", "--criterion", "E2")
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("(1.0 min)", done.output)
        self.assertFalse(self.clock.exists())

    def test_a_decision_of_another_stage_neither_takes_the_time_nor_clears_the_clock(self):
        """Sweep S-070: the clock was matched on the paper alone, so a full-text decision took it."""
        self.shown_a_minute_ago()
        with mock.patch("auditpapers.cli.literature.screen", return_value="scr_full") as screen:
            other = self.run_cli("decide", self.third, "include", "--stage", "full_text")
        self.assertEqual(other.exit_code, 0, other.output)
        self.assertIsNone(screen.call_args.kwargs["review_seconds"])
        self.assertNotIn("min)", other.output)
        self.assertTrue(self.clock.exists())
        done = self.run_cli("decide", self.third, "exclude", "--criterion", "E2")
        self.assertIn("(1.0 min)", done.output)

    def test_deciding_another_item_leaves_the_clock_of_the_item_shown(self):
        self.shown_a_minute_ago()
        other = self.run_cli("decide", self.zeng, "include")
        self.assertEqual(other.exit_code, 0, other.output)
        self.assertNotIn("min)", other.output)
        self.assertTrue(self.clock.exists())
        done = self.run_cli("decide", self.third, "include")
        self.assertIn("(1.0 min)", done.output)

    def test_a_paper_decided_in_triage_leaves_no_clock_for_a_later_decision(self):
        """Final review R-0431: triage decided the paper `next` had shown and left its clock, so a later
        decision of that paper took all the time since `next` as its review seconds."""
        self.shown_a_minute_ago()
        triaged = CliRunner().invoke(main, ["literature", "triage", "--dir", str(self.dir)], env=self.env,
                                     input="u\nq\n")
        self.assertEqual(triaged.exit_code, 0, triaged.output)
        self.assertIn(f"--- 1 waiting --- {self.third}", triaged.output)
        self.assertFalse(self.clock.exists())
        again = self.run_cli("decide", self.third, "include")
        self.assertEqual(again.exit_code, 0, again.output)
        self.assertNotIn("min)", again.output)
        last = self.file_db.one("SELECT review_seconds FROM screening_decision WHERE paper_id = ? "
                                "ORDER BY created_at DESC, id DESC", (self.third,))
        self.assertIsNone(last["review_seconds"])


class InboxSeconds(WithHome):
    def test_seconds_that_are_not_a_finite_number_are_refused_and_nothing_is_decided(self):
        plan = self.world.ask(1, "session:s", "agent:planner")
        for verb in ("approve", "reject"):
            for value in ("inf", "-inf", "nan"):
                with self.subTest(verb=verb, value=value):
                    done = self.runner.invoke(main, ["inbox", verb, plan, "--seconds", value, "--reason", "r"])
                    self.assertNotEqual(done.exit_code, 0, done.output)
                    self.assertIn("finite", done.output)
                    self.assertEqual(self.db.one("SELECT state FROM approval WHERE id = ?", (plan,))["state"],
                                     "waiting")


if __name__ == "__main__":
    unittest.main()
