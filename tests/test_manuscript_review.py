"""The internal review of a manuscript (phase 9): readings, comments and the owner's answers.

A reading is one profile, run on one model family, reading one build. A comment is a proposal
that points at something of that build; one that points at nothing is refused and kept with the
reading. No judge is of the family that wrote the text (ADR-047). Only a person resolves a
comment. The phase is closed for a manuscript when its newest build is approved and not stale,
every required profile read a build that is not stale, the board with two families, no comment
is without an answer, and a judge whose comment was answered "fix" read a later build.
The numbers and the texts are made up.
"""
import json
import sqlite3
import unittest

from _util import HUMAN, agent, temp_home, tool
from test_agents import SUBSCRIPTION
from test_manuscript import WRITER, World, a_claim, approve

from auditpapers import invalidation, manuscript, manuscript_build, store
from auditpapers import manuscript_review as review
from auditpapers.agents import writer
from auditpapers.provenance import PermissionDenied, check_write
from auditpapers.providers.base import FakeProvider, RunContext

REVIEWER = "agent:manuscript-reviewer"
CODEX = ("codex", "default", "openai")
GEMINI = ("gemini", "default", "google")
CLAUDE = ("claude-code", "default", "anthropic")


def comment(kind, target, severity="major", text="The sentence says more than the record."):
    return {"severity": severity, "target_kind": kind, "target": target, "comment": text,
            "resolve_by": "Say only what the record holds.",
            "failure_scenario": "A reader takes the sentence for a result the runs did not give."}


def said(*comments, summary="Read from the first statement to the last."):
    return {"summary": summary, "comments": list(comments)}


class Reviewing(World):
    """An article with a build: two statements of the owner, one of them bound to a metric and a claim."""

    def setUp(self):
        super().setUp()
        tmp = temp_home()
        self.addCleanup(tmp.cleanup)
        self.home = tmp.name
        self.claim = a_claim(self.db, self.alpha)
        self.first = self.state(r"The model reaches an error of \res{m1}.",
                                [self.bound(), self.bound("c1", self.claim, "claim")])["statement"]
        self.second = self.state("Why this matters is the owner's to say.", section="introduction")["statement"]
        self.build = self.built()

    def built(self, approved=False):
        found = manuscript_build.build(self.db, self.alpha, self.paper, self.home, HUMAN)
        if approved:
            approve(self.db, found["approval"])
        return found["build"]

    def read(self, profile="statistician", judge=CODEX, answer=None, build=None, run="run_review"):
        provider, model, family = judge
        return review.record_round(self.db, self.alpha, build or self.build, profile, provider=provider, model=model,
                                   family=family, answer=answer or said(), run_ref=run)

    def read_by_all(self, build=None, but=()):
        for profile in review.REQUIRED:
            if profile in but:
                continue
            self.read(profile, build=build)
            if profile == review.BOARD:
                self.read(profile, GEMINI, build=build)

    def resolve(self, comment_id, how="rejected", reason="The record says exactly this.", **more):
        return review.resolve(self.db, self.alpha, comment_id, how, reason, HUMAN, **more)

    def state_of(self):
        return review.state(self.db, self.alpha, self.paper)

    def written_by_a_model(self, provider="claude-code"):
        """A statement the writer proposed through a recorded call of ``provider``; then a new build."""
        keyed = writer.records(self.db, self.alpha, self.paper, metrics=(self.metric,))
        ctx = RunContext(db=self.db, run_id=f"wrt_{provider}", project_id=self.alpha, agent="agent:writer")
        answer = {"statements": [{"text": r"The error is \res{m1} on the test split.", "bindings": ["m1"]}],
                  "missing": []}
        found = writer.propose(ctx, [FakeProvider(name=provider, capabilities=SUBSCRIPTION, script=[json.dumps(answer)])],
                               self.paper, "results", keyed)
        self.assertEqual(found["problems"], [])
        return self.built()


class AReading(Reviewing):
    def test_it_records_who_read_which_build_and_what_was_said(self):
        found = self.read("statistician", answer=said(comment("statement", self.first), comment("section", "results")))
        row = self.db.one("SELECT * FROM manuscript_review WHERE id = ?", (found["review"],))
        self.assertEqual((row["build_id"], row["profile"], row["provider"], row["model"], row["family"]),
                         (self.build, "statistician", "codex", "default", "openai"))
        self.assertEqual((row["actor"], row["run_ref"], row["refused_json"]), ("tool:manuscript", "run_review", "[]"))
        rows = self.db.query("SELECT * FROM review_comment WHERE review_id = ? ORDER BY id", (found["review"],))
        self.assertEqual([(r["actor"], r["target_kind"], r["target_id"], r["severity"]) for r in rows],
                         [(REVIEWER, "statement", self.first, "major"), (REVIEWER, "section", "results", "major")])
        self.assertEqual(found["comments"], [r["id"] for r in rows])
        self.assertTrue(all(r["failure_scenario"] and r["resolve_by"] and r["build_id"] == self.build for r in rows))

    def test_a_reading_that_found_nothing_is_still_a_record(self):
        found = self.read(answer=said(summary="Nothing to say."))
        self.assertEqual(found["comments"], [])
        self.assertEqual(self.db.one("SELECT summary FROM manuscript_review")["summary"], "Nothing to say.")

    def test_a_comment_points_at_a_statement_a_claim_a_run_a_section_or_a_citation_of_the_build(self):
        run = self.db.one("SELECT run_id FROM metric WHERE id = ?", (self.metric,))["run_id"]
        found = self.read(answer=said(comment("statement", self.first), comment("claim", self.claim),
                                      comment("run", run), comment("section", "introduction")))
        self.assertEqual((len(found["comments"]), found["refused"]), (4, []))

    def test_what_a_comment_may_point_at_is_known_for_every_kind_the_contract_lists(self):
        """Final review R-0723: the kinds of targets() were spelled apart from TARGETS, which the answers read."""
        self.assertEqual(set(review.targets(self.db, self.alpha, self.build)), set(review.TARGETS))

    def test_a_citation_is_pointed_at_by_its_key(self):
        link = self.citation()
        self.state(r"Linear models were compared before \citep{zeng2023}.", [self.bound("zeng2023", link, "citation")])
        build = self.built()
        found = self.read(build=build, answer=said(comment("citation", "zeng2023"), comment("citation", "smith1999")))
        self.assertEqual(len(found["comments"]), 1)
        self.assertIn("smith1999", found["refused"][0]["why"])

    def test_a_comment_that_points_at_nothing_of_the_build_is_refused_and_kept_with_the_reading(self):
        elsewhere = a_claim(self.db, self.alpha)                 # a claim of the project no statement rests on
        later = self.state("A statement written after the build.")["statement"]
        found = self.read(answer=said(comment("statement", "stm_nothing"), comment("statement", later),
                                      comment("claim", elsewhere), comment("run", "run_nothing"),
                                      comment("section", "appendix"), comment("statement", self.first)))
        self.assertEqual(len(found["comments"]), 1)
        self.assertEqual(len(found["refused"]), 5)
        kept = json.loads(self.db.one("SELECT refused_json FROM manuscript_review")["refused_json"])
        self.assertEqual([item["target"] for item in kept], ["stm_nothing", later, elsewhere, "run_nothing", "appendix"])
        self.assertTrue(all("of this build" in item["why"] for item in kept))
        self.assertEqual(self.count("review_comment"), 1)

    def test_an_answer_outside_the_lists_is_refused_whole(self):
        for answer in (said(comment("statement", self.first, severity="fatal")), said(comment("figure", "f1")),
                       {"summary": " ", "comments": []}):
            with self.subTest(answer=answer), self.assertRaises(review.ReviewError):
                self.read(answer=answer)
        self.assertEqual((self.count("manuscript_review"), self.count("review_comment")), (0, 0))

    def test_only_a_listed_profile_reads(self):
        with self.assertRaises(review.ReviewError) as raised:
            self.read("friend")
        self.assertIn("statistician", str(raised.exception))

    def test_a_stale_build_is_not_read(self):
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        with self.assertRaises(review.ReviewError) as raised:
            self.read()
        self.assertIn("stale", str(raised.exception))

    def test_a_build_of_another_project_is_not_read(self):
        with self.assertRaises(review.ReviewError):
            review.record_round(self.db, self.beta, self.build, "statistician", provider="codex", model="default",
                                family="openai", answer=said(), run_ref="run_review")

    def test_a_judge_reads_a_build_once_and_another_family_may_read_it_too(self):
        self.read("board")
        with self.assertRaises(review.ReviewError) as raised:
            self.read("board")
        self.assertIn("already read", str(raised.exception))
        self.read("board", GEMINI)
        self.read("statistician")
        self.assertEqual(self.count("manuscript_review"), 3)

    def test_a_judge_reads_at_most_three_builds_of_a_manuscript(self):
        self.read()
        for number in range(2):
            self.state(f"One more sentence, number {'two' if number else 'one'}.")
            self.read(build=self.built())
        self.state("And a last one.")
        with self.assertRaises(review.ReviewError) as raised:
            self.read(build=self.built())
        self.assertIn("three", str(raised.exception))


class TheFamilyThatWroteTheText(Reviewing):
    def test_a_text_no_agent_wrote_is_read_by_any_family(self):
        self.assertEqual(review.writers(self.db, self.alpha, self.build),
                         {"providers": [], "families": [], "unknown": []})
        self.read(judge=CLAUDE)

    def test_a_judge_of_the_writer_s_family_is_refused(self):
        build = self.written_by_a_model("claude-code")
        self.assertEqual(review.writers(self.db, self.alpha, build),
                         {"providers": ["claude-code"], "families": ["anthropic"], "unknown": []})
        with self.assertRaises(review.ReviewError) as raised:
            self.read(judge=("another-claude", "default", "anthropic"), build=build)
        self.assertIn("anthropic", str(raised.exception))
        self.read(judge=CODEX, build=build)

    def test_a_statement_an_agent_drafted_and_the_owner_reworded_still_counts(self):
        self.written_by_a_model("claude-code")
        (drafted,) = [row["id"] for row in manuscript.statements(self.db, self.alpha, self.paper)
                      if row["actor"] == "agent:writer"]
        self.state(r"On the test split the error is \res{m1}.", [self.bound()], supersedes=drafted)
        build = self.built()
        self.assertEqual(review.writers(self.db, self.alpha, build)["families"], ["anthropic"])
        with self.assertRaises(review.ReviewError):
            self.read(judge=CLAUDE, build=build)

    def test_the_provider_that_wrote_is_refused_whatever_family_it_declares(self):
        build = self.written_by_a_model("answers")                    # a stand-in: its family is not known
        self.assertEqual(review.writers(self.db, self.alpha, build)["providers"], ["answers"])
        with self.assertRaises(review.ReviewError) as raised:
            self.read(judge=("answers", "scripted", "scripted"), build=build)
        self.assertIn("answers", str(raised.exception))
        self.read(judge=("answers-a", "scripted", "standin-a"), build=build)

    def test_a_statement_whose_writer_is_not_on_record_keeps_every_judge_out(self):
        written = self.state("Written in an agent's name with no call on record.", prov=WRITER)["statement"]
        build = self.built()
        self.assertEqual(review.writers(self.db, self.alpha, build)["unknown"], [written])
        with self.assertRaises(review.ReviewError) as raised:
            self.read(build=build)
        self.assertIn(written, str(raised.exception))

    def test_the_families_code_knows_are_the_ones_the_adapters_declare(self):
        from auditpapers.providers.cli_adapters import (
            AntigravityProvider,
            ClaudeCodeProvider,
            CodexProvider,
        )

        made = [ClaudeCodeProvider(), CodexProvider(), AntigravityProvider(model="gemini-4-hydrogen-medium")]
        for adapter in made:
            self.assertEqual(review.FAMILIES[adapter.name], adapter.capabilities.family)
        self.assertEqual({adapter.name for adapter in made}, set(review.FAMILIES))
        self.assertEqual(len(set(review.FAMILIES.values())), 3)          # three providers, three families

    def test_a_text_the_third_family_wrote_is_not_judged_by_it(self):
        build = self.written_by_a_model("antigravity")
        self.assertEqual(review.writers(self.db, self.alpha, build),
                         {"providers": ["antigravity"], "families": ["google"], "unknown": []})
        with self.assertRaises(review.ReviewError) as raised:
            self.read(judge=("another-google", "gemini-x", "google"), build=build)
        self.assertIn("google", str(raised.exception))
        self.read(judge=CODEX, build=build)

    def test_a_text_by_claude_closes_with_a_board_of_the_two_other_families(self):
        build = self.written_by_a_model("claude-code")
        for profile in review.REQUIRED:
            self.read(profile, build=build)
        def board_lacks_a_family():
            return [item for item in review.state(self.db, self.alpha, self.paper)["missing"] if "openai" in item]

        self.assertEqual(len(board_lacks_a_family()), 1)
        self.read(review.BOARD, ("antigravity", "gemini-4-hydrogen-medium", "google"), build=build)
        self.assertEqual(board_lacks_a_family(), [])
        rows = self.db.query("SELECT family FROM manuscript_review WHERE profile = ? AND build_id = ?",
                             (review.BOARD, build))
        self.assertEqual(sorted(row["family"] for row in rows), ["google", "openai"])


class WhoWritesWhat(Reviewing):
    def test_a_reading_is_written_by_code_a_comment_by_the_reviewer_an_answer_by_a_person(self):
        check_write("tool:manuscript", "manuscript_review")
        check_write(REVIEWER, "review_comment")
        for actor, table in ((REVIEWER, "manuscript_review"), ("agent:writer", "review_comment"),
                             ("tool:manuscript", "review_comment"), (REVIEWER, "comment_resolution"),
                             ("tool:manuscript", "comment_resolution"), (REVIEWER, "statement")):
            with self.subTest(actor=actor, table=table), self.assertRaises(PermissionDenied):
                check_write(actor, table)

    def test_only_a_person_resolves_a_comment(self):
        (target,) = self.read(answer=said(comment("statement", self.first)))["comments"]
        for prov in (agent(REVIEWER), tool(name="tool:manuscript")):
            with self.subTest(actor=prov.actor), self.assertRaises(PermissionDenied):
                review.resolve(self.db, self.alpha, target, "rejected", "No.", prov)
        self.assertEqual(self.count("comment_resolution"), 0)


class TheOwnerSAnswer(Reviewing):
    def setUp(self):
        super().setUp()
        self.target, self.other = self.read(answer=said(comment("statement", self.first),
                                                        comment("section", "results", "minor")))["comments"]

    def test_a_comment_is_answered_with_a_reason(self):
        self.resolve(self.target, "fix", "The sentence will name the split.")
        row = self.db.one("SELECT * FROM comment_resolution")
        self.assertEqual((row["comment_id"], row["resolution"], row["actor"]), (self.target, "fix", "human:owner"))
        listed = {item["id"]: item for item in review.comments(self.db, self.alpha, self.paper)}
        self.assertEqual((listed[self.target]["resolution"], listed[self.other]["resolution"]), ("fix", None))
        self.assertEqual((listed[self.target]["profile"], listed[self.target]["family"]), ("statistician", "openai"))

    def test_an_answer_outside_the_three_or_without_a_reason_is_refused(self):
        for how, reason in (("later", "Not now."), ("rejected", "  "), ("fix", "")):
            with self.subTest(how=how), self.assertRaises(review.ReviewError):
                self.resolve(self.target, how, reason)
        with self.assertRaises(review.ReviewError):
            review.resolve(self.db, self.beta, self.target, "rejected", "No.", HUMAN)
        with self.assertRaises(review.ReviewError):
            self.resolve("cmt_nothing")

    def test_a_limitation_may_name_the_statement_that_states_it(self):
        stated = self.state("The runs cover one dataset only.", section="discussion")["statement"]
        self.resolve(self.target, "limitation", "One dataset only.", statement=stated)
        self.assertEqual(self.db.one("SELECT statement_id FROM comment_resolution")["statement_id"], stated)
        other = manuscript.create(self.db, self.alpha, "another", HUMAN)
        approve(self.db, manuscript.record_outline(self.db, self.alpha, other,
                                                   {"sections": [{"key": "results", "title": "Results",
                                                                  "role": "results", "says": "What came out."}],
                                                    "open": []}, HUMAN)["approval"])
        elsewhere = self.state("A sentence of another manuscript.", paper=other)["statement"]
        for how, statement in (("limitation", elsewhere), ("limitation", "stm_nothing"), ("rejected", stated)):
            with self.subTest(how=how, statement=statement), self.assertRaises(review.ReviewError):
                self.resolve(self.other, how, "A reason.", statement=statement)

    def test_the_answer_given_last_is_the_one_in_force(self):
        self.resolve(self.target, "rejected")
        self.resolve(self.target, "fix", "On second reading the comment holds.")
        (found,) = [item for item in review.comments(self.db, self.alpha, self.paper) if item["id"] == self.target]
        self.assertEqual((found["resolution"], found["reason"]), ("fix", "On second reading the comment holds."))
        self.assertEqual(self.count("comment_resolution"), 2)


class WhatClosesThePhase(Reviewing):
    def setUp(self):
        super().setUp()
        approve(self.db, self.db.one("SELECT id FROM approval WHERE subject_id = ?", (self.build,))["id"])

    def test_nothing_read_is_not_closed_and_says_who_is_to_read(self):
        found = self.state_of()
        self.assertFalse(found["closed"])
        self.assertEqual(found["build"], self.build)
        self.assertEqual(len(found["missing"]), len(review.REQUIRED))
        self.assertTrue(any("board" in line and "two" in line for line in found["missing"]))

    def test_every_required_profile_and_a_board_of_two_families_close_it(self):
        self.read_by_all()
        found = self.state_of()
        self.assertEqual((found["closed"], found["missing"], found["open"], found["rereads"]), (True, [], [], []))
        self.assertNotIn("language_editor", review.REQUIRED)

    def test_a_board_of_one_family_does_not(self):
        for profile in review.REQUIRED:
            self.read(profile)
        found = self.state_of()
        self.assertFalse(found["closed"])
        self.assertEqual(len(found["missing"]), 1)
        self.assertIn("openai", found["missing"][0])

    def test_a_comment_without_an_answer_keeps_it_open(self):
        (target,) = self.read("language_editor", answer=said(comment("statement", self.first, "minor")))["comments"]
        self.read_by_all()
        self.assertEqual((self.state_of()["closed"], self.state_of()["open"]), (False, [target]))
        self.resolve(target, "limitation", "Said as a limit of the study.")
        self.assertTrue(self.state_of()["closed"])

    def test_a_build_that_is_not_approved_or_is_stale_keeps_it_open(self):
        self.read_by_all()
        self.state("One more sentence.")
        newer = self.built()
        found = self.state_of()
        self.assertEqual((found["closed"], found["build"]), (False, newer))
        self.assertIn("gate 4", found["missing"][0])
        approve(self.db, self.db.one("SELECT id FROM approval WHERE subject_id = ?", (newer,))["id"])
        self.assertTrue(self.state_of()["closed"])          # the readings of the earlier build still count (E2)
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        found = self.state_of()
        self.assertFalse(found["closed"])
        self.assertIn("stale", found["missing"][0])

    def test_a_reading_of_a_build_that_went_stale_no_longer_counts(self):
        self.read_by_all()
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        metric = self.db.one("SELECT id FROM metric WHERE project_id = ? AND status = 'current'", (self.alpha,))["id"]
        self.state(r"The model reaches an error of \res{m1}.",
                   [self.bound(record=metric), self.bound("c1", self.claim, "claim")], supersedes=self.first)
        newer = self.built(approved=True)
        found = self.state_of()
        self.assertEqual((found["closed"], len(found["missing"])), (False, len(review.REQUIRED)))
        self.read_by_all(build=newer)
        self.assertTrue(self.state_of()["closed"])

    def test_after_a_fix_the_judge_whose_comment_it_was_reads_a_later_build(self):
        (target,) = self.read("statistician", answer=said(comment("statement", self.first)))["comments"]
        self.read_by_all(but=("statistician",))
        self.resolve(target, "fix", "The sentence will name the split.")
        found = self.state_of()
        self.assertFalse(found["closed"])
        self.assertEqual([(item["profile"], item["family"], item["comment"]) for item in found["rereads"]],
                         [("statistician", "openai", target)])
        self.state(r"On the test split the model reaches an error of \res{m1}.",
                   [self.bound(), self.bound("c1", self.claim, "claim")], supersedes=self.first)
        newer = self.built(approved=True)
        self.assertEqual(len(self.state_of()["rereads"]), 1)           # a new build is not yet a new reading
        self.read("statistician", GEMINI, build=newer)
        self.assertEqual(len(self.state_of()["rereads"]), 1)           # nor is the reading of another judge
        self.read("statistician", build=newer)
        self.assertEqual((self.state_of()["closed"], self.state_of()["rereads"]), (True, []))

    def test_after_three_readings_a_fix_is_the_owner_s_to_check(self):
        self.read_by_all(but=("statistician",))
        self.read("statistician")
        for wording in ("first", "second"):
            self.state(f"A sentence added for the {wording} time.")
            last = self.read("statistician", build=self.built(approved=True),
                             answer=said(comment("statement", self.first)))
        for target in self.state_of()["open"]:
            self.resolve(target, "fix", "Reworded.")
        found = self.state_of()
        self.assertEqual((found["closed"], found["rereads"], found["open"]), (True, [], []))
        self.assertEqual(len(last["comments"]), 1)

    def test_it_is_said_in_one_sentence(self):
        self.assertIn("is to read", review.sentence(self.state_of()))
        self.read_by_all()
        self.assertIn("closed", review.sentence(self.state_of()))

    def test_a_manuscript_with_no_build_has_nothing_to_read(self):
        draft = manuscript.create(self.db, self.alpha, "draft", HUMAN)
        found = review.state(self.db, self.alpha, draft)
        self.assertEqual((found["closed"], found["build"], found["rounds"]), (False, None, 0))


class TheDatabaseKeepsThem(Reviewing):
    def setUp(self):
        super().setUp()
        self.round = self.read(answer=said(comment("statement", self.first)))
        (self.target,) = self.round["comments"]
        self.resolve(self.target)

    def kept_out(self, sql, params=(), said=None):
        with self.assertRaisesRegex(sqlite3.IntegrityError, said or "."):
            self.db.execute(sql, params)

    def test_no_row_is_changed_or_removed(self):
        for table, column in (("manuscript_review", "summary"), ("review_comment", "text"),
                              ("comment_resolution", "reason")):
            with self.subTest(table=table):
                self.kept_out(f"UPDATE {table} SET {column} = {column}", said="append-only")   # nosec B608
                self.kept_out(f"DELETE FROM {table}", said="append-only")                         # nosec B608

    def test_a_reading_outside_the_lists_or_of_a_stale_build_is_refused(self):
        copy = ("INSERT INTO manuscript_review (id, project_id, manuscript_id, build_id, profile, provider, model, "
                "family, summary, refused_json, actor, source, run_ref, created_at) SELECT ?, project_id, "
                "manuscript_id, build_id, ?, provider, model, ?, summary, refused_json, ?, source, run_ref, created_at "
                "FROM manuscript_review LIMIT 1")
        self.kept_out(copy, ("mrv_a", "friend", "google", "tool:manuscript"), "listed profile")
        self.kept_out(copy, ("mrv_b", "statistician", "openai", "tool:manuscript"), "UNIQUE")
        self.kept_out(copy, ("mrv_c", "board", "google", REVIEWER), "CHECK")
        self.db.execute(copy, ("mrv_d", "board", "google", "tool:manuscript"))
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        self.kept_out(copy, ("mrv_e", "board", "meta", "tool:manuscript"), "stale build")

    def test_a_comment_outside_the_lists_or_of_another_reading_s_build_is_refused(self):
        copy = ("INSERT INTO review_comment (id, project_id, manuscript_id, build_id, review_id, severity, target_kind, "
                "target_id, text, resolve_by, failure_scenario, actor, source, run_ref, created_at) SELECT ?, "
                "project_id, manuscript_id, ?, review_id, ?, ?, target_id, text, resolve_by, failure_scenario, ?, "
                "source, run_ref, created_at FROM review_comment LIMIT 1")
        self.kept_out(copy, ("cmt_a", self.build, "fatal", "statement", REVIEWER), "critical, major or minor")
        self.kept_out(copy, ("cmt_b", self.build, "minor", "figure", REVIEWER), "points at")
        self.kept_out(copy, ("cmt_c", self.build, "minor", "statement", "tool:manuscript"), "CHECK")
        self.state("One more sentence.")
        self.kept_out(copy, ("cmt_d", self.built(), "minor", "statement", REVIEWER), "FOREIGN KEY")
        self.db.execute(copy, ("cmt_e", self.build, "minor", "statement", REVIEWER))

    def test_an_answer_outside_the_three_or_not_a_person_s_is_refused(self):
        copy = ("INSERT INTO comment_resolution (id, project_id, comment_id, resolution, reason, statement_id, actor, "
                "source, created_at) SELECT ?, ?, comment_id, ?, reason, ?, ?, source, created_at "
                "FROM comment_resolution LIMIT 1")
        self.kept_out(copy, ("res_a", self.alpha, "later", None, "human:owner"), "fix, limitation or rejected")
        self.kept_out(copy, ("res_b", self.alpha, "rejected", self.first, "human:owner"), "only a limitation")
        self.kept_out(copy, ("res_c", self.alpha, "rejected", None, "tool:manuscript"), "CHECK")
        self.kept_out(copy, ("res_d", self.beta, "rejected", None, "human:owner"), "FOREIGN KEY")
        self.db.execute(copy, ("res_e", self.alpha, "limitation", self.first, "human:owner"))

    def test_every_row_went_through_the_store(self):
        for table, row_id in (("manuscript_review", self.round["review"]), ("review_comment", self.target)):
            logged = self.db.one("SELECT actor, action FROM audit_log WHERE subject_type = ? AND subject_id = ?",
                                 (table, row_id))
            self.assertEqual(logged["action"], f"insert:{table}")
        self.assertEqual(store.get(self.db, "review_comment", self.target, project_id=self.alpha,
                                   actor="human:owner")["review_id"], self.round["review"])


if __name__ == "__main__":
    unittest.main()
