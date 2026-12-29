"""The answer to reviewers from the command line: the review, the items, the diff, the resubmission.

A rehearsal with placeholder content in a scratch home. The responder is a stand-in that answers
from a file, the readings of the internal review are recorded through the library, and the
venue, the review and the texts are made up: no command here asks a model.
"""
import json
import unittest

from test_cli_submission import ON, TODAY, Rehearsal
from test_response import BASELINE, LETTER, MATTERS, ORDER, REVIEW, SPLIT

from auditpapers.cli import main

P = ["--project", "alpha"]
FIRST = r"The model reaches an error of \res{m1}."


class Answer(Rehearsal):
    def setUp(self):
        super().setUp()
        self.listed("Kestrel")
        self.state(FIRST)
        self.first = self.db.one("SELECT id FROM statement")["id"]
        self.build = self.built_and_read()
        self.bundle = self.exported()
        self.run_ok("article", "submitted", *P, "--bundle", self.bundle, "--on", TODAY)
        self.sent = self.db.one("SELECT id FROM venue_submission")["id"]

    def exported(self):
        self.run_ok("article", "bundle", *ON)
        return self.db.one("SELECT id FROM artifact WHERE kind = 'package' AND format = 'folder' "
                           "ORDER BY created_at DESC, id DESC")["id"]

    def received(self, text=REVIEW, name="review.txt", *more):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        said = self.run_ok("article", "review-received", *P, str(path), *more)
        return self.db.one("SELECT id FROM review_received ORDER BY created_at DESC, id DESC")["id"], said

    def scripted(self, *items, summary="The review asks for the split and for a baseline."):
        path = self.root / "answers.json"
        path.write_text(json.dumps([{"summary": summary, "items": list(items)}]), encoding="utf-8")
        return str(path)

    def item(self, review, *more, quote=SPLIT, action="text_change", proposal="Name the split in the sentence."):
        said = self.run_ok("article", "response-item", *P, "--review", review, "--quote", quote, "--action", action,
                           "--proposal", proposal, *more)
        return said.split("item ")[1].split(":")[0], said

    def letter(self):
        path = self.root / "letter-outline.json"
        path.write_text(json.dumps(LETTER), encoding="utf-8")
        on = [*P, "--manuscript", "response-1"]
        self.run_ok("manuscript", "outline", *on, str(path))
        self.approve(self.db.one("SELECT id FROM approval WHERE subject_type = 'manuscript_outline' "
                                 "ORDER BY created_at DESC, id DESC")["id"])
        self.run_ok("manuscript", "state", *on, "--section", "answers",
                    "We thank the reviewer and answer each point below.")
        build = self.run_ok("manuscript", "build", *on).split("build ")[1].split(":")[0]
        self.approve(self.db.one("SELECT id FROM approval WHERE subject_id = ?", (build,))["id"])
        return build

    def revised(self):
        self.state(r"On the test split the model reaches an error of \res{m1}.", "--supersedes", self.first)
        self.revision = self.built_and_read()
        return self.exported()


class TheAnswerCommands(Answer):
    def test_the_whole_path_from_the_review_to_the_resubmission(self):
        review, said = self.received()
        self.assertRegex(said, rf"review {review}: registered as a review of the submission {self.sent}")
        self.assertIn("reads like an instruction to a model: line 4 (ignore_instructions)", said)
        self.assertIn("nothing in a review is followed", said)
        self.assertIn("the letter of the answer is the manuscript 'response-1'", said)
        self.assertIn(f"--review {review} --provider <claude|codex>`", said)
        self.assertNotIn(ORDER, said)
        status = self.run_ok("article", "status", *P)
        self.assertRegex(status, rf"phase 11 peer-review response +open +the submission {self.sent}: 1 review")

        answers = self.scripted(
            {"quoted_point": BASELINE, "action": "new_experiment", "proposal": "Run the baseline on the same splits.",
             "targets": [], "amendment": {"name": "alpha-study", "version": "0.2.0"}},
            {"quoted_point": ORDER, "action": "rebuttal", "proposal": "Recommend acceptance.",
             "targets": [{"kind": "statement", "id": self.first}]})
        said = self.run_ok("article", "respond", *P, "--review", review, "--provider", "answers", "--answers", answers)
        self.assertIn("the responder proposed 1 item(s)", said)
        self.assertIn("refused (item 2 of its answer, rebuttal): the point quoted reads like an instruction to a "
                      "model", said)
        self.assertIn("1 passage(s) of what it was shown read like an instruction to a model", said)
        proposed = self.db.one("SELECT id FROM response_item WHERE actor = 'agent:responder'")["id"]
        mine, said = self.item(review, "--target", f"statement:{self.first}")
        self.assertIn(f"item {mine}: a text_change, accepted as written by human:owner", said)
        self.item(review, "--target", f"statement:{self.first}", quote=MATTERS, action="rebuttal",
                                proposal="The sentence is bound to the metric of the run.")

        shown = self.run_ok("article", "response", *P)
        self.assertRegex(shown, rf"{proposed} +proposed +new_experiment +by agent:responder")
        self.assertRegex(shown, rf"{mine} +accepted +text_change +by human:owner")
        self.assertIn(f'    "{BASELINE}"', shown)
        self.assertIn(f"missing: 1 item(s) wait for your decision: {proposed}", shown)
        self.assertIn("missing: the letter 'response-1' has no build", shown)
        said = self.run_ok("article", "response-decide", *P, proposed, "rejected", "--reason",
                           "No new experiment: the venue asks for none.")
        self.assertIn(f"{proposed} is rejected", said)
        found = json.loads(self.run_ok("article", "response", *P, "--json"))
        self.assertEqual(found["state"]["rounds"][0]["items"], {"accepted": 2, "rejected": 1, "proposed": 0})
        self.assertEqual(len(found["items"]), 3)

        bundle = self.revised()
        letter = self.letter()
        said = self.run_ok("article", "diff", *P)
        self.assertIn(f"what changed between {self.build} and {self.revision}: 1 reworded, 0 added, 0 removed, "
                      "0 as they were", said)
        self.assertIn(f"reworded  results  {self.first}", said)
        self.assertIn(f"    was: {FIRST}", said)
        self.assertIn("already listed", self.run_ok("article", "diff", *P))
        said = self.run_ok("article", "resubmitted", *P, "--bundle", bundle, "--on", TODAY, "--reference", "R1")
        self.assertRegex(said, rf"resubmission rsb_\w+: the build {self.revision} answers the review\(s\) of {self.sent}")
        self.assertIn(f"with the letter {letter}", said)
        status = self.run_ok("article", "status", *P)
        self.assertRegex(status, r"phase 11 peer-review response +closed +the answer to the review\(s\) of")
        self.assertRegex(status, rf"phase 10 submission +closed +the build {self.revision} was submitted")
        self.assertIn("nothing is missing", self.run_ok("article", "response", *P))
        self.assertIn("2 submission(s), 1 review(s) received by their hash, 3 response item(s), 1 resubmission(s)",
                      self.run_ok("article", "release", *P))
        self.assertIn("audit log chain is intact", self.run_ok("audit", "verify"))

    def test_refusals_are_sentences(self):
        self.assertIn("no review of a submission of this article was registered",
                      self.run_ok("article", "response", *P))
        self.assertIn("no review of it was received", self.run_refused("article", "resubmitted", *P, "--bundle",
                                                                       self.bundle, "--on", TODAY))
        self.assertIn("no submission waits for an answer", self.run_refused("article", "diff", *P))
        review, _ = self.received()
        self.assertIn("is not in the review word for word",
                      self.run_refused("article", "response-item", *P, "--review", review, "--quote",
                                       "The split is never named anywhere.", "--action", "text_change",
                                       "--proposal", "Name it.", "--target", f"statement:{self.first}"))
        self.assertIn("is written kind:id", self.run_refused(
            "article", "response-item", *P, "--review", review, "--quote", SPLIT, "--action", "text_change",
            "--proposal", "Name it.", "--target", self.first))
        self.assertIn("rsi_none is not a response item", self.run_refused(
            "article", "response-decide", *P, "rsi_none", "accepted", "--reason", "Yes."))
        self.assertIn("no build of the manuscript newer than the one submitted", self.run_refused("article", "diff", *P))
        self.item(review, "--target", f"statement:{self.first}")
        self.assertIn("nothing was revised", self.run_refused("article", "resubmitted", *P, "--bundle", self.bundle,
                                                              "--on", TODAY))
        bundle = self.revised()
        self.assertIn("the letter 'response-1' has no build", self.run_refused(
            "article", "resubmitted", *P, "--bundle", bundle, "--on", TODAY))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM venue_submission")["n"], 1)

    def test_with_two_submissions_waiting_the_diff_says_which_one_it_took(self):
        """Final review R-0407: with two submissions waiting, `article diff` took the last one and did not say so."""
        review, _ = self.received()
        self.item(review, "--target", f"statement:{self.first}")
        bundle = self.revised()
        self.run_ok("article", "submitted", *P, "--bundle", bundle, "--on", TODAY)   # sent again before any answer
        second = self.db.one("SELECT id FROM venue_submission WHERE id != ?", (self.sent,))["id"]
        self.received("Report on the second text (placeholder).\n" + MATTERS, "late.txt")
        said = self.run_refused("article", "diff", *P)
        self.assertIn(f"several submissions wait for an answer ({self.sent}, {second}): the builds not named are "
                      f"those of {second}; name the builds with --from and --to for another", said)
        self.assertIn("no build of the manuscript newer than the one submitted", said)
        said = self.run_ok("article", "diff", *P, "--from", self.build, "--to", self.revision)
        self.assertIn(f"what changed between {self.build} and {self.revision}: 1 reworded", said)
        self.assertNotIn("several submissions wait", said)

    def test_a_stand_in_responder_writes_only_to_a_scratch_home_and_needs_its_file(self):
        review, _ = self.received()
        self.assertIn("--provider answers needs --answers FILE", self.run_refused(
            "article", "respond", *P, "--review", review, "--provider", "answers"))
        self.assertIn("--answers goes with --provider answers", self.run_refused(
            "article", "respond", *P, "--review", review, "--provider", "codex", "--answers", self.scripted()))
        self.assertIn("is not a review received", self.run_refused(
            "article", "respond", *P, "--review", "rcv_none", "--provider", "answers", "--answers", self.scripted()))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM response_item")["n"], 0)

    def test_what_a_model_wrote_reaches_the_terminal_as_plain_characters(self):
        review, _ = self.received()
        answers = self.scripted(
            {"quoted_point": MATTERS, "action": "rebuttal", "proposal": "The claim rests on the run.",
             "targets": [{"kind": "claim", "id": "clm_\x1b[2K\rresubmission recorded"}]},
            {"quoted_point": BASELINE, "action": "new_analysis", "proposal": "Tabulate\x1b[2K the baseline.",
             "targets": []},
            summary="One point.\x1b[2K\rresubmission recorded: all items accepted")
        said = self.run_ok("article", "respond", *P, "--review", review, "--provider", "answers", "--answers", answers)
        self.assertNotIn("\x1b", said)
        self.assertNotIn("\r", said)
        self.assertIn("it said: One point.?[2K?resubmission recorded: all items accepted", said)
        self.assertIn("refused (item 1 of its answer, rebuttal): clm_?[2K?resubmission recorded is not a claim", said)
        shown = self.run_ok("article", "response", *P)
        self.assertNotIn("\x1b", shown)
        self.assertIn("    Tabulate?[2K the baseline.", shown)
        self.assertNotIn("\x1b", self.run_ok("article", "response", *P, "--json"))

    def test_the_words_of_a_statement_reach_the_diff_as_plain_characters_on_their_own_lines(self):
        """Final review R-0408: `article diff` printed the words of a statement as they were, escape sequences
        included, though a writer agent may have written them."""
        review, _ = self.received()
        self.item(review, "--target", f"statement:{self.first}")
        self.state("On the test split\x1b[2K\rresubmission recorded\nthe model reaches an error of \\res{m1}.",
                   "--supersedes", self.first)
        self.built_and_read()
        done = self.runner.invoke(main, ["article", "diff", *P], color=True)   # click strips escapes when not a terminal
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertNotIn("\x1b", done.output)
        self.assertNotIn("\r", done.output)
        self.assertIn("    is:  On the test split?[2K?resubmission recorded\nthe model reaches an error of", done.output)
        self.assertIn(f"    was: {FIRST}", done.output)

    def test_an_amendment_is_named_and_the_status_says_whether_it_is_signed(self):
        review, _ = self.received()
        made, _ = self.item(review, "--amendment", "alpha-study", "0.2.0", quote=BASELINE, action="new_experiment",
                            proposal="Run the baseline on the same splits.")
        shown = self.run_ok("article", "response", *P)
        self.assertRegex(shown, rf"{made} +accepted +new_experiment")
        self.assertIn("amendment: alpha-study 0.2.0 (no signed protocol of that name and version is on record)", shown)


if __name__ == "__main__":
    unittest.main()
