"""Ideation on the command line: `article idea`, `ideas`, `ideate`, `select-idea`, `reject-idea`,
what the inbox shows of an idea, and a study that names one.

No real provider is reachable here: the base class replaces the two adapters of the command line
by one that fails the test if it is ever built. The papers, statements and ideas are made up.
"""

import json
from pathlib import Path
from unittest import mock

import _study
import yaml
from _util import HUMAN
from test_charter import complete
from test_cli_literature_gate import ONE, CommandLine
from test_synthesis import NIE_MSE, ZENG_MSE, build, provider, statement

from auditpapers import charter, ideas, signing, synthesis
from auditpapers import literature as lit

SECOND = "Nie2022 reports an MSE of 0.370 on ETTh1."
MINE = "A patch decomposition lowers the error on long horizons"
REFUTED = "The error on horizons above 336 is not lower than that of the linear baseline"
WHY = "it reports the error the idea would lower"


def proposal(contribution, rests_on="S1", **more):
    return {"contribution": contribution, "refuted_if": REFUTED, "rests_on": [{"ref": rests_on, "why": WHY}]} | more


class Article(CommandLine):
    """A scratch home with an article of a new method whose review has one statement that may be shown."""

    def setUp(self):
        super().setUp()
        self.name = self.signed.body["id"]
        folder = Path(self._tmp.name) / "charter"
        folder.mkdir()
        (folder / charter.FILE_NAME).write_text(
            yaml.safe_dump(complete(id=self.name, article_type="new_method")), encoding="utf-8")
        signing.sign(self.file_db, folder, HUMAN, shown_sha256=charter.load(folder).sha256, contract="charter")
        self.pid, self.zeng, self.nie = build(self.file_db, self.project, self.signed)
        out = synthesis.synthesize(self.file_db, self.project, self.pid, run_ref="run_test", home=self.home, providers=[
            provider({"statements": [statement(ONE, ZENG_MSE), statement(SECOND, NIE_MSE)]})])
        self.first, self.second = (row["claim_id"] for row in out["recorded"])
        (link,) = lit.citation_status(self.file_db, project_id=self.project, claim_id=self.first)
        synthesis.judge(self.file_db, self.project, link["claim_passage_id"], supports=True, prov=HUMAN)
        self.tasks = self.count("task")                # the calls of the synthesis above

    def ok(self, *words):
        done = self.invoke(*words)
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output

    def refused(self, *words, env=None):
        done = self.invoke(*words, env=env)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertNotIsInstance(done.exception, AssertionError, done.exception)
        return done.output

    def mine(self, text=MINE, *more):
        said = self.ok("article", "idea", "--project", self.name, "--text", text, "--refuted-if", REFUTED, *more)
        return said.split()[1], said

    def ideate(self, *proposals):
        return self.ok("article", "ideate", "--project", self.name, "--provider", "answers", "--answers",
                       self.answers({"summary": "Long horizons are left open.", "ideas": list(proposals)}))

    def count(self, table):
        return self.file_db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]  # nosec B608 - a name written in the test

    def ids(self):
        return [row["id"] for row in self.file_db.query("SELECT id FROM idea ORDER BY id")]


class TheOwnersIdea(Article):
    def test_it_is_recorded_and_printed_with_what_it_rests_on(self):
        idea, said = self.mine(MINE, "--rests-on", f"{self.first}:it says where the error is reported",
                               "--rests-on", f"{self.nie}: the closest method")
        self.assertEqual(self.ids(), [idea])
        self.assertIn(f"recorded   {idea}  in the name of human:owner", said)
        self.assertIn(f"rests on   statement {self.first}: it says where the error is reported", said)
        self.assertIn(f'"{ONE}"', said)
        self.assertIn(f"closest    paper {self.nie}  A Time Series is Worth 64 Words (2022): the closest method", said)
        self.assertIn(f"nothing is asked yet: `auditpapers article select-idea {idea}` sends it to gate 1", said)
        self.assertEqual(self.approvals(), 0)

    def test_with_nothing_named_it_rests_on_no_record(self):
        _, said = self.mine()
        self.assertIn("rests on no record", said)

    def test_what_it_rests_on_is_an_id_and_a_reason(self):
        for value in ("no colon here", f"{self.first}:", ":a reason"):
            said = self.refused("article", "idea", "--project", self.name, "--text", MINE, "--refuted-if", REFUTED,
                                "--rests-on", value)
            self.assertIn("--rests-on takes <id>:<why>", said)
        self.assertEqual(self.count("idea"), 0)

    def test_a_refusal_of_the_library_is_one_line(self):
        said = self.refused("article", "idea", "--project", self.name, "--text", "It helps", "--refuted-if", REFUTED)
        self.assertIn("Error: too few words to tell it from another idea", said)
        said = self.refused("article", "idea", "--project", self.name, "--text", MINE, "--refuted-if", REFUTED,
                            "--rests-on", "clm_unknown:why")
        self.assertIn("Error: clm_unknown is no statement of the review and no paper of this article", said)
        self.assertIn("project 'no-such' not found",
                      self.refused("article", "idea", "--project", "no-such", "--text", MINE, "--refuted-if", REFUTED))


class TheIdeator(Article):
    def test_scripted_answers_record_what_passes_and_each_refusal_is_printed(self):
        said = self.ideate(proposal("Channel mixing gives no gain on long horizons"),
                           proposal("An idea that names a statement nobody showed it", rests_on="S2"),
                           proposal("A look-back of 720 steps\x1b[31m helps a linear model"))
        first, second = self.ids()
        self.assertIn("shown     1 statement(s) of 1 review(s); 1 left out (a citation not usable, or none)", said)
        self.assertIn("asked     answers-ideator once", said)
        self.assertIn("summary   Long horizons are left open.", said)
        self.assertIn(f"proposed  {first}  Channel mixing gives no gain on long horizons", said)
        self.assertIn(f"proposed  {second}  A look-back of 720 steps?[31m helps a linear model", said)
        self.assertIn("refused   proposal 2: names the statement S2, which it was not shown", said)
        self.assertIn(f"recorded  2 idea(s) in the name of agent:ideator; none is asked: `auditpapers article ideas "
                      f"--project {self.name}`", said)
        self.assertNotIn("\x1b", said)
        self.assertEqual({row["actor"] for row in self.file_db.query("SELECT actor FROM idea")}, {"agent:ideator"})
        self.assertEqual(self.file_db.one("SELECT provider FROM task ORDER BY id DESC LIMIT 1")["provider"], "answers-ideator")
        self.assertEqual(self.approvals(), 0)

    def test_answers_are_refused_outside_a_scratch_home_and_without_their_file(self):
        path = self.answers({"summary": "s", "ideas": [proposal("Channel mixing gives no gain on long horizons")]})
        main = Path(self._tmp.name) / "a-project"
        main.mkdir()
        (main / "AGENTS.md").write_text("a placeholder\n", encoding="utf-8")
        words = ("article", "ideate", "--project", self.name, "--provider")
        self.assertIn("--provider answers needs --answers FILE", self.refused(*words, "answers"))
        self.assertIn("--answers goes with --provider answers", self.refused(*words, "claude", "--answers", path))
        # A folder shaped like the main home (`var` beside an AGENTS.md), inside the temporary directory:
        # the real one is never named here, so a regression cannot open it.
        said = self.refused(*words, "answers", "--answers", path, env={**self.env, "AUDITPAPERS_HOME": str(main / "var")})
        self.assertIn("AUDITPAPERS_HOME names the main home", said)
        self.assertIn("what a stand-in ideator answers is not recorded in the main database", said)
        self.assertFalse((main / "var").exists())
        self.assertEqual((self.count("idea"), self.count("task")), (0, self.tasks))

    def test_with_nothing_to_show_it_stops_before_any_provider_is_built(self):
        (link,) = lit.citation_status(self.file_db, project_id=self.project, claim_id=self.first)
        synthesis.judge(self.file_db, self.project, link["claim_passage_id"], supports=False, prov=HUMAN)
        for name in ("claude", "codex"):
            said = self.refused("article", "ideate", "--project", self.name, "--provider", name)
            self.assertIn("Error: there is nothing to show the ideator: the reviews of this article hold 2 statement(s)", said)
        self.assertEqual((self.count("idea"), self.count("task")), (0, self.tasks))

    def test_a_provider_is_named_on_the_command(self):
        done = self.invoke("article", "ideate", "--project", self.name)
        self.assertEqual(done.exit_code, 2, done.output)
        self.assertIn("Missing option '--provider'", done.output)


class TheGate(Article):
    def test_an_idea_is_sent_shown_rejected_with_a_reason_and_listed_with_it(self):
        idea, _ = self.mine(MINE, "--rests-on", f"{self.first}:it says where the error is reported",
                            "--rests-on", f"{self.nie}:the closest method")
        said = self.ok("article", "select-idea", idea)
        (asked,) = [row["id"] for row in self.file_db.query("SELECT id FROM approval")]
        self.assertIn(f"asked     {asked}  gate 1, approve_idea, idea {idea}", said)
        self.assertIn(f"auditpapers inbox show {asked}", said)
        self.assertIn(asked, self.ok("inbox", "list"))
        shown = self.ok("inbox", "show", asked)
        self.assertIn(f"subject    idea:{idea}", shown)
        self.assertIn(f"idea       {idea}  written by human:owner at ", shown)
        self.assertIn(f"           contribution  {MINE}", shown)
        self.assertIn(f"           refuted if    {REFUTED}", shown)
        self.assertIn(f"rests on   statement {self.first}: it says where the error is reported", shown)
        self.assertIn(f'           "{ONE}"   citations usable today: 1 of 1', shown)
        self.assertIn(f"closest    paper {self.nie}  A Time Series is Worth 64 Words (2022): the closest method", shown)
        self.assertEqual(shown.rstrip().splitlines()[-1],
                         "not checked  whether the idea is new: no code and no role of this system says so")
        self.assertIn("Error: this idea waits at gate 1", self.refused("article", "select-idea", idea))
        self.assertIn("Error: this idea waits at gate 1", self.refused("article", "reject-idea", idea, "--reason", "no"))
        self.ok("inbox", "reject", asked, "--reason", "the baseline already does this")
        listed = self.ok("article", "ideas", "--project", self.name)
        self.assertIn(f"idea      {idea}  rejected   by human:owner", listed)
        self.assertIn(f"request {asked}", listed)
        self.assertIn("          reason     the baseline already does this", listed)
        self.assertEqual(listed.rstrip().splitlines()[-1], "no idea is approved")
        self.assertIn(f"Error: this idea was rejected: {asked} (the baseline already does this). Other words are "
                      "another idea", self.refused("article", "select-idea", idea))

    def test_a_citation_refused_since_the_request_is_counted_as_it_stands(self):
        idea, _ = self.mine(MINE, "--rests-on", f"{self.first}:it says where the error is reported")
        self.ok("article", "select-idea", idea)
        (asked,) = [row["id"] for row in self.file_db.query("SELECT id FROM approval")]
        (link,) = lit.citation_status(self.file_db, project_id=self.project, claim_id=self.first)
        synthesis.judge(self.file_db, self.project, link["claim_passage_id"], supports=False, prov=HUMAN)
        self.assertIn("citations usable today: 0 of 1", self.ok("inbox", "show", asked))
        self.ok("inbox", "approve", asked)                      # the approval of an idea does not end with a citation

    def test_an_idea_never_sent_is_rejected_by_one_command_with_its_reason(self):
        idea, _ = self.mine()
        said = self.ok("article", "reject-idea", idea, "--reason", "not this one")
        decision = self.file_db.one("SELECT id, approval_id FROM decision WHERE subject_type = 'idea'")
        self.assertIn(f"rejected  {idea}  decision {decision['id']}", said)
        self.assertEqual((decision["approval_id"], self.approvals()), (None, 0))
        listed = self.ok("article", "ideas", "--project", self.name)
        self.assertIn(f"idea      {idea}  rejected   by human:owner", listed)
        self.assertIn("          reason     not this one", listed)
        self.assertIn("Error: this idea was rejected (not this one)", self.refused("article", "select-idea", idea))
        done = self.invoke("article", "reject-idea", idea)
        self.assertEqual(done.exit_code, 2, done.output)        # a reason is asked by the command itself
        self.assertIn("Error: no idea ide_unknown is recorded",
                      self.refused("article", "reject-idea", "ide_unknown", "--reason", "no"))

    def test_the_listing_names_the_idea_of_the_article_and_prints_as_json(self):
        self.assertIn("no idea is recorded", self.ok("article", "ideas", "--project", self.name))
        first, _ = self.mine()
        second, _ = self.mine("Channel mixing gives no gain on long horizons")
        self.ok("article", "select-idea", second)
        self.ok("article", "select-idea", first)
        asked = {row["subject_id"]: row["id"] for row in self.file_db.query("SELECT id, subject_id FROM approval")}
        self.ok("inbox", "approve", asked[second])
        listed = self.ok("article", "ideas", "--project", self.name)
        self.assertEqual(listed.rstrip().splitlines()[-1],
                         f"the idea of the article: {second} (approved at gate 1, {asked[second]})")
        self.assertIn(f"idea      {first}  waiting   by human:owner", listed)
        self.assertIn("          rests on no record", listed)
        self.ok("inbox", "approve", asked[first])
        listed = self.ok("article", "ideas", "--project", self.name)
        self.assertEqual(listed.rstrip().splitlines()[-1],
                         f"the idea of the article: {first} (decided last); also approved: {second}")
        found = json.loads(self.ok("article", "ideas", "--project", self.name, "--json"))
        self.assertEqual([item["id"] for item in found["ideas"]], [first, second])
        self.assertEqual((found["approved"]["id"], found["approved"]["others"]), (first, [second]))


    def test_the_json_listing_escapes_the_words_of_an_agent(self):
        """Final review R-0404: `article ideas --json` printed a direction override and a C1 control of the ideator as they are."""
        words = "A patch decomposition \u202elowers\u009b the error on long horizons"
        self.ideate(proposal(words))
        printed = self.ok("article", "ideas", "--project", self.name, "--json")
        self.assertNotIn("\u202e", printed)
        self.assertNotIn("\u009b", printed)
        self.assertEqual([item["contribution"] for item in json.loads(printed)["ideas"]], [words])


class AStudyOfTheIdea(Article):
    def a_study(self, idea, name="the-study"):
        return _study.write(Path(self._tmp.name) / name, _study.body() | {"id": name, "article": self.name, "idea": idea})

    def test_the_whole_of_phase_two_from_the_proposals_to_a_signed_study(self):
        """Two ideas from the stand-in ideator and one of the owner; one rejected and proposed again (refused);
        one approved; a study that names it is signed; the article reads phase 2 closed."""
        self.assertRegex(self.ok("article", "status", "--project", self.name), r"phase  2 ideation +not started")
        self.ideate(proposal("Channel mixing gives no gain on long horizons"),
                    proposal("A look-back of 720 steps helps a linear model"))
        theirs, kept = self.ids()
        mine, _ = self.mine()
        self.assertRegex(self.ok("article", "status", "--project", self.name), r"phase  2 ideation +open")
        self.ok("article", "reject-idea", theirs, "--reason", "mixing was settled by the review")
        said = self.ideate(proposal("channel mixing gives NO gain, on long horizons."),
                           proposal("Channel mixing gives a gain on long horizons"))
        self.assertIn(f"refused   proposal 1: its words are those of an idea that was rejected ({theirs})", said)
        self.assertIn("recorded  1 idea(s)", said)
        folder = self.a_study(mine)
        self.assertIn(f"idea {mine}: the idea is verified at signing", self.ok("study", "check", str(folder)))
        self.assertIn(f"Error: the protocol cannot be signed: the idea {mine} was not sent to gate 1",
                      self.refused("study", "sign", str(folder), "--yes"))
        self.ok("article", "select-idea", mine)
        asked = self.file_db.one("SELECT id FROM approval WHERE subject_id = ?", (mine,))["id"]
        self.assertIn(f"Error: the protocol cannot be signed: the idea {mine} waits at gate 1 ({asked})",
                      self.refused("study", "sign", str(folder), "--yes"))
        self.ok("inbox", "approve", asked)
        self.ok("study", "sign", str(folder), "--yes")
        status = self.ok("article", "status", "--project", self.name)
        self.assertRegex(status, r"phase  2 ideation +closed")
        self.assertIn(f"the idea of the article is {mine}, approved at gate 1 ({asked})", status)
        self.assertEqual(len(self.ids()), 4)
        self.assertEqual(ideas.state(self.file_db, self.project)["not_asked"], 2)
        self.assertTrue(kept)

    def test_a_check_opens_no_database(self):
        folder = self.a_study("ide_0123456789abcdefghijkl")
        elsewhere = Path(self._tmp.name) / "a-home-nobody-made"
        done = self.invoke("study", "check", str(folder), env={**self.env, "AUDITPAPERS_HOME": str(elsewhere)})
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("idea ide_0123456789abcdefghijkl: the idea is verified at signing", done.output)
        self.assertFalse(elsewhere.exists())
        plain = _study.write(Path(self._tmp.name) / "plain", _study.body() | {"id": "plain"})
        self.assertNotIn("idea", self.ok("study", "check", str(plain)))

    def test_a_draft_is_not_asked_for_under_an_idea_that_is_not_approved(self):
        from _util import ROOT
        asked = yaml.safe_load((ROOT / "protocols" / "examples" / "study" / "request.yaml").read_text(encoding="utf-8"))
        mine, _ = self.mine()
        asked |= {"article": self.name, "idea": mine}
        request = Path(self._tmp.name) / "request.yaml"
        request.write_text(yaml.safe_dump(asked), encoding="utf-8")
        out = Path(self._tmp.name) / "draft"
        with mock.patch("auditpapers.cli.study_planner.propose", side_effect=AssertionError("a planner was asked")):
            said = self.refused("study", "draft", str(request), "--out", str(out))
        self.assertIn(f"Error: the request cannot be drafted: the idea {mine} was not sent to gate 1", said)
        self.assertFalse(out.exists())
