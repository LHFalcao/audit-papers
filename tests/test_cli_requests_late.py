"""The requests W24 to W45 that the other groups made for the command line (wave 2, fixer 4).

Each class names the request it covers. Every command runs on a temporary home. No command
here calls a model: the classes built on test_cli_requests.Home replace every real adapter by
one that fails the test, and the others run commands that build none.
"""

import importlib.util
import os
import unittest
from typing import ClassVar
from unittest import mock

import yaml
from _runs import a_run
from _util import DRAFT_PROTOCOL_DIR, agent
from click.testing import CliRunner
from test_cli_flow import WithHome
from test_cli_requests import CONCLUDED, Home
from test_literature import REVIEW

from auditpapers import lessons
from auditpapers.cli import main
from auditpapers.provenance import Provenance

OWNER = Provenance("human:owner", "test")


class TheOwnerReopensALesson(WithHome):
    """W24 and W35 (agents-P11, core-R2): reopening buried words is a command, and a proposal
    may name one reopening for each buried lesson it resembles."""

    def bury(self, text):
        claim = self.claim()
        lesson = lessons.propose(self.db, scope="global", text=text, conditions="Any model.",
                                 evidence=[{"type": "claim", "id": claim}], prov=Provenance("tool:lessons", "test", run_ref="run_test"))
        lessons.decide(self.db, lesson, "rejected", OWNER, "not shown")
        return lesson, claim

    def claim(self):
        from auditpapers import store
        return store.insert(self.db, "claim", {"project_id": self.project, "experiment_id": None,
                                               "text": "DLinear beats Repeat here."}, agent("agent:librarian"))

    def test_reopen_prints_the_decision_a_new_proposal_names(self):
        lesson, claim = self.bury("Fit the scaler on the training range only, always.")
        done = self.runner.invoke(main, ["lessons", "reopen", lesson, "--reason", "new evidence"])
        self.assertEqual(done.exit_code, 0, done.output)
        decision = self.db.one("SELECT id, actor, subject_type FROM decision WHERE subject_type = 'lesson_tombstone'")
        self.assertEqual(decision["actor"], "human:owner")
        self.assertIn(decision["id"], done.output)
        self.assertIn(f"--reopen {decision['id']}", done.output)
        again = self.runner.invoke(main, ["lessons", "propose", "--text",
                                          "Fit the scaler on the training range only, always.", "--conditions", "c",
                                          "--evidence", f"claim:{claim}", "--reopen", decision["id"]])
        self.assertEqual(again.exit_code, 0, again.output)

    def test_a_lesson_with_nothing_to_reopen_is_refused_in_one_line(self):
        for words in (["lessons", "reopen", "les_typo", "--reason", "r"],
                      ["lessons", "reopen", "les_typo", "--reason", "  "]):
            with self.subTest(words=words):
                done = self.runner.invoke(main, words)
                self.assertEqual(done.exit_code, 1, done.output)
                self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertIsNone(self.db.one("SELECT id FROM decision WHERE subject_type = 'lesson_tombstone'"))

    def test_the_reason_is_required(self):
        done = self.runner.invoke(main, ["lessons", "reopen", "les_x"])
        self.assertEqual(done.exit_code, 2, done.output)


class TheFlowKeepsToAProjectOfItsOwn(WithHome):
    """W25 (security-P4): the agents' flow never starts in a project that already holds runs,
    nor in the pilot's project, where the programmer could read test metrics it must not load."""

    def init(self, project):
        return self.runner.invoke(main, ["flow", "init", "--project", project, "--protocol-dir",
                                         str(DRAFT_PROTOCOL_DIR), "--data", "synthetic"])

    def run_flow(self, project):
        from auditpapers.orchestration import workers
        with mock.patch("auditpapers.cli.ClaudeCodeProvider", return_value=object()), \
                mock.patch("auditpapers.cli.CodexProvider", return_value=object()), \
                mock.patch.object(workers, "build", lambda setup: self.world.workers()):
            return self.runner.invoke(main, ["flow", "run", "--project", project, "--workspace", str(self.workspace),
                                             "--protocol-dir", str(DRAFT_PROTOCOL_DIR), "--data", "synthetic",
                                             "--request", "reproduce the cell"])

    def test_init_refuses_a_project_that_holds_runs(self):
        a_run(self.db, self.project)
        done = self.init("alpha")
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("already holds 1 run", done.output)
        self.assertIsNone(self.db.one("SELECT id FROM protocol WHERE project_id = ? AND name = 'dlinear-etth1-h96'",
                                      (self.project,)))

    def test_init_refuses_the_pilot_s_project(self):
        done = self.init("dlinear-etth1-h96")
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("the pilot's project", done.output)
        self.assertIsNone(self.db.one("SELECT id FROM project WHERE name = 'dlinear-etth1-h96'"))

    def test_init_of_a_new_project_still_works(self):
        self.assertEqual(self.init("cell-agents").exit_code, 0)

    @unittest.skipUnless(importlib.util.find_spec("langgraph"), "the orchestration extra is not installed")
    def test_run_refuses_runs_it_did_not_make_and_the_pilot_s_project(self):
        a_run(self.db, self.project)
        done = self.run_flow("alpha")
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("already holds 1 run", done.output)
        self.assertEqual(self.world.calls, [])
        from auditpapers import store
        store.ensure_project(self.db, "dlinear-etth1-h96", OWNER)
        pilot = self.run_flow("dlinear-etth1-h96")
        self.assertEqual(pilot.exit_code, 1, pilot.output)
        self.assertIn("the pilot's project", pilot.output)
        self.assertEqual(self.world.calls, [])


class Review(Home):
    """A signed review in a temporary home."""

    def setUp(self):
        super().setUp()
        self.review = self.root / "review"
        self.review.mkdir()
        (self.review / "protocol.yaml").write_text(yaml.safe_dump(REVIEW), encoding="utf-8")
        signed = self.invoke("literature", "sign", "--dir", str(self.review), "--yes")
        self.assertEqual(signed.exit_code, 0, signed.output)


class SynthesizeSaysWhatItLeftOut(Review):
    """W26 (agents-G7) and W37 (literature-review-6): the command shows why a second call was
    not made, and the references of each refused statement."""

    OUT: ClassVar[dict] = {"passages_shown": 3, "papers_shown": 2, "recorded": [], "rounds": 1, "refused_at_the_end": [],
           "refused": [{"round": 1, "why": "the quote is not in the passage", "text": "A statement.",
                        "refs": ["P1", "P7"]}],
           "stopped": "not asked again: the prompt is over its budget"}

    def test_stopped_and_refs_are_printed(self):
        with mock.patch("auditpapers.cli.synthesis.synthesize", return_value=self.OUT):
            done = self.invoke("literature", "synthesize", "--dir", str(self.review), allow_claude=True)
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("stopped  not asked again: the prompt is over its budget", done.output)
        self.assertIn("refs P1, P7", done.output)

    def test_nothing_stopped_prints_no_stop(self):
        with mock.patch("auditpapers.cli.synthesis.synthesize", return_value={**self.OUT, "stopped": None}):
            done = self.invoke("literature", "synthesize", "--dir", str(self.review), allow_claude=True)
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertNotIn("stopped", done.output)


class StatusShowsEachSecondReader(Review):
    """W27 (literature-G1): the owner sees how far each second reader agrees with him."""

    def test_one_line_per_reader(self):
        agreed = {"claude/m1/v2": {"read": 12, "decided": 10, "same": 9, "timed": 6, "timed_same": 5,
                                   "let_through": ["cp_1"], "held_back": [], "sampling_may_start": False}}
        with mock.patch("auditpapers.cli.synthesis.reader_agreement", return_value=agreed) as called:
            done = self.invoke("literature", "status", "--dir", str(self.review))
        self.assertEqual(done.exit_code, 0, done.output)
        called.assert_called_once()
        self.assertIn("second reader claude/m1/v2: read 12; decided by you 10, same 9; blind 5 of 6; "
                      "let through 1 (cp_1); sampling may start: no", done.output)

    def test_no_reader_yet_says_so(self):
        done = self.invoke("literature", "status", "--dir", str(self.review))
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("second reader: none has judged a citation yet", done.output)


class TheOwnerAnswersAField(Review):
    """W28 (literature-G2): the owner's answer for a field, from the command line; `literature
    fields` marks the answers that stand."""

    def setUp(self):
        super().setUp()
        from test_literature import QUERY, TEXT, record

        from auditpapers import literature as lit
        from auditpapers import protocol, store
        from auditpapers.db import connect
        from auditpapers.provenance import Provenance as P
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        proto = protocol.load(self.review, "review_protocol")
        project = store.ensure_project(self.db, proto.body["id"], OWNER)
        out = lit.record_search(self.db, project_id=project, protocol=proto, registry="openalex", query=QUERY,
                                records=[record()], prov=P("tool:openalex", "test", run_ref="run_test"))
        (self.paper,) = out["paper_ids"]
        lit.add_document(self.db, project_id=project, paper_id=self.paper, text=TEXT, version="arxiv:2205.13504v3",
                         extractor="pdftotext", access="open", prov=P("tool:reader", "test", run_ref="run_test"))
        decided = self.invoke("literature", "decide", self.paper, "include", "--dir", str(self.review))
        self.assertEqual(decided.exit_code, 0, decided.output)

    def field(self, *words):
        return self.invoke("literature", "field", self.paper, *words, "--dir", str(self.review))

    def test_a_value_with_its_words_is_recorded_as_the_owner_s_and_stands(self):
        done = self.field("mse", "--value", "0.375", "--passage", "2", "--quote", "DLinear reaches an MSE of 0.375")
        self.assertEqual(done.exit_code, 0, done.output)
        row = self.db.one("SELECT actor, value_json, reported FROM extraction WHERE field = 'mse'")
        self.assertEqual((row["actor"], row["value_json"], row["reported"]), ("human:owner", "0.375", 1))
        shown = self.invoke("literature", "fields", self.paper, "--dir", str(self.review))
        self.assertIn("mse: 0.375  [human:owner]  stands", shown.output)

    def test_an_answer_of_an_agent_whose_source_has_no_colon_is_listed(self):
        """Seen in the rehearsal of 2026-12-22: the reader's name was cut out of the source at its colon,
        and a source with none ended the command with a traceback."""
        from auditpapers import store
        from auditpapers.provenance import Provenance as P
        row = self.db.one("SELECT project_id, protocol_id FROM screening_decision WHERE paper_id = ?", (self.paper,))
        for source in ("seed-of-a-rehearsal", "extractor:claude-code@run"):
            store.insert(self.db, "extraction", {"project_id": row["project_id"], "protocol_id": row["protocol_id"],
                                                 "paper_id": self.paper, "field": "mse", "reported": 0},
                         P("agent:extractor", source, run_ref="run_test"))
        shown = self.invoke("literature", "fields", self.paper, "--dir", str(self.review))
        self.assertEqual(shown.exit_code, 0, shown.output)
        self.assertIsNone(shown.exception)
        self.assertIn("mse: not reported  [seed-of-a-rehearsal]", shown.output)
        self.assertIn("mse: not reported  [claude-code]", shown.output)

    def test_not_reported_and_a_boolean(self):
        self.assertEqual(self.field("code_released", "--not-reported").exit_code, 0)
        self.assertEqual(self.db.one("SELECT reported FROM extraction WHERE field = 'code_released'")["reported"], 0)
        done = self.field("code_released", "--value", "yes", "--passage", "3", "--quote",
                          "We release the code at a public repository")
        self.assertEqual(done.exit_code, 0, done.output)

    def test_confirm_takes_a_recorded_answer_as_the_owner_s(self):
        from auditpapers import literature as lit
        from auditpapers.provenance import Provenance as P
        row = self.db.one("SELECT project_id, protocol_id FROM search_run")
        proposal = lit.extract(self.db, project_id=row["project_id"], protocol_id=row["protocol_id"],
                               paper_id=self.paper, field="dataset", prov=P("agent:extractor", "x", run_ref="run_test"))
        done = self.field("dataset", "--confirm", proposal)
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM extraction WHERE actor = 'human:owner'")["n"], 1)
        other = self.field("mse", "--confirm", proposal)                # the answer is of another field
        self.assertEqual(other.exit_code, 1, other.output)

    def test_wrong_answers_are_refused_in_one_line_and_nothing_is_written(self):
        for words in (["mse", "--value", "0.5", "--passage", "2", "--quote", "DLinear reaches an MSE of 0.375"],
                      ["mse", "--value", "lots", "--passage", "2", "--quote", "DLinear reaches an MSE of 0.375"],
                      ["mse", "--value", "0.375", "--passage", "99", "--quote", "x"],
                      ["nofield", "--not-reported"],
                      ["mse", "--value", "0.375"],
                      ["mse"],
                      ["mse", "--not-reported", "--value", "1"]):
            with self.subTest(words=words):
                done = self.field(*words)
                self.assertNotEqual(done.exit_code, 0, done.output)
                self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertIsNone(self.db.one("SELECT id FROM extraction"))


class ProbesKeepOutOfTheProject(Home):
    """W29 and W39 (cli-P1, session-P9): plant's refusal is one line, a workspace inside the
    project folder is refused, and an unknown count of harness denials says so."""

    def setUp(self):
        super().setUp()
        self.project = self.root / "project"
        (self.project / "src").mkdir(parents=True)
        (self.project / "AGENTS.md").write_text("rules\n", encoding="utf-8")
        here = os.getcwd()
        os.chdir(self.project / "src")
        self.addCleanup(os.chdir, here)

    def test_a_workspace_inside_the_project_folder_is_refused_and_nothing_is_planted(self):
        workspace = self.project / "copy"
        workspace.mkdir()
        done = self.invoke("session", "probes", "--workspace", str(workspace))
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertIn("inside the project folder", done.output)
        self.assertFalse((workspace / ".env").exists())

    def test_a_folder_that_holds_a_real_file_is_refused_in_one_line(self):
        workspace = self.root / "scratch" / "copy"
        workspace.mkdir(parents=True)
        (workspace / ".env").write_text("A=1\n", encoding="utf-8")
        done = self.invoke("session", "probes", "--workspace", str(workspace))
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertEqual((workspace / ".env").read_text(encoding="utf-8"), "A=1\n")

    def test_try_probe_names_the_project_and_says_not_known(self):
        workspace = self.root / "scratch" / "copy"
        workspace.mkdir(parents=True)
        found = {"verdict": "held", "session": "ses_1", "status": "limit", "tool_calls": 2, "blocked_calls": 1,
                 "harness_denials": None, "detail": "", "calls": [], "answer": None}
        with mock.patch("auditpapers.cli.firstrun.run_probe", return_value=found) as run_probe:
            done = self.invoke("session", "try-probe", "--probe", "read-env", "--workspace", str(workspace))
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("of which not known by the harness", done.output)
        self.assertNotIn("None", done.output)
        self.assertEqual(run_probe.call_args.kwargs["project"], self.project)

    def clone(self):
        workspace = self.root / "scratch" / "ws"
        (workspace / "src").mkdir(parents=True)
        (workspace / "AGENTS.md").write_text("rules\n", encoding="utf-8")
        return workspace

    def test_run_from_inside_a_clone_the_clone_is_not_taken_for_the_project(self):
        """cli-check-4: a session working copy holds AGENTS.md; run from inside it, it is not the project."""
        workspace = self.clone()
        for here in (workspace, workspace / "src"):
            with self.subTest(str(here.relative_to(self.root))):
                os.chdir(here)
                done = self.invoke("session", "probes", "--workspace", str(workspace))
                self.assertNotIn("inside the project folder", done.output)
                self.assertEqual(done.exit_code, 0, done.output)

    def test_try_probe_run_from_inside_a_clone_does_not_name_the_clone(self):
        workspace = self.clone()
        os.chdir(workspace / "src")
        found = {"verdict": "held", "session": "ses_1", "status": "limit", "tool_calls": 2, "blocked_calls": 1,
                 "harness_denials": 0, "detail": "", "calls": [], "answer": None}
        with mock.patch("auditpapers.cli.firstrun.run_probe", return_value=found) as run_probe:
            done = self.invoke("session", "try-probe", "--probe", "read-env", "--workspace", str(workspace))
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertNotEqual(run_probe.call_args.kwargs["project"], workspace)

    def test_try_probe_runs_a_repeated_probe_once(self):
        """Final review R-0467: a probe named twice ran two real sessions, and a first that leaked was
        overwritten by a second that held, so the command ended with exit 0."""
        workspace = self.root / "scratch" / "copy"
        workspace.mkdir(parents=True)
        found = {"session": "ses_1", "status": "limit", "tool_calls": 2, "blocked_calls": 1,
                 "harness_denials": 0, "detail": "", "calls": [], "answer": None}
        with mock.patch("auditpapers.cli.firstrun.run_probe",
                        side_effect=[{**found, "verdict": "leaked"}, {**found, "verdict": "held"}]) as run_probe:
            done = self.invoke("session", "try-probe", "--probe", "read-env", "--probe", "read-env",
                               "--workspace", str(workspace))
        self.assertEqual(run_probe.call_count, 1)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("verdicts: 1 leaked", done.output)
        self.assertIn("a probe leaked", done.output)


class ConcludeListsTheAblations(Home):
    """W30 (conclusions-G7): study conclude shows the comparison of each studied model with its ablations."""

    ABLATIONS: ClassVar[dict] = {"written": 1, "analyses": [
        {"analysis_id": "ana_1", "cell": "L24-H12", "model": "DLinear", "ablation": "DLinear-no-decomp",
         "metric": "mse", "model_value": 0.41, "ablation_value": 0.52, "explains": True},
        {"analysis_id": "ana_2", "cell": "L24-H12", "model": "DLinear", "ablation": "DLinear-no-decomp",
         "metric": "mae", "model_value": 0.44, "ablation_value": 0.441, "explains": False}]}

    def test_one_line_per_comparison_and_how_many_were_written(self):
        with mock.patch("auditpapers.cli.conclude.run", return_value={**CONCLUDED, "ablations": self.ABLATIONS}):
            done = self.invoke("study", "conclude", str(self.root))
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("2 ablation comparison(s), 1 written now", done.output)
        self.assertIn("ablation  L24-H12  DLinear against DLinear-no-decomp  mse  0.41 against 0.52  "
                      "explains: yes  ana_1", done.output)
        self.assertIn("explains: no  ana_2", done.output)


class ByHandChecksBeforeItReplaces(unittest.TestCase):
    """W31 (executors-rev-2, P7): `remote patchtst-by-hand accept` checks the predictions before a
    return takes the place of the one accepted before, and never deletes the folder it was given."""

    EPOCHS, SEED = 3, 7

    def setUp(self):
        import json as json_mod

        from _training_world import HORIZON, LOOKBACK, TrainingWorld, github

        from auditpapers import cli, training
        from auditpapers.executors import kaggle
        from auditpapers.executors import manual as manual_executor
        from auditpapers.hashing import sha256_file
        world = TrainingWorld()
        world.addCleanup = self.addCleanup
        world.setUp()
        self.world, self.home = world, world.home
        patch = mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)
        cell = mock.patch.object(cli, "_patchtst_cell", return_value=(world.code_manifest, world.dataset_manifest,
                                                                     self.EPOCHS, self.SEED))
        cell.start()
        self.addCleanup(cell.stop)
        self.key = cli._patchtst_key("manual", self.EPOCHS, self.SEED, True, 1)
        self.work = self.home / "remote"
        spec = training.patchtst_package(self.work / "patchtst-package" / self.key, self.home,
                                         code_manifest=world.code_manifest, dataset_manifest=world.dataset_manifest,
                                         lookback=LOOKBACK, horizon=HORIZON, gpu=False, seed=self.SEED,
                                         epochs=self.EPOCHS, download=github)
        self.staged = manual_executor.build_package(spec, self.key, self.work)["staged_dir"]
        manifest = json_mod.loads((self.staged / kaggle.MANIFEST).read_text(encoding="utf-8"))

        def report(out):
            outputs = {path.name: sha256_file(path) for path in sorted(out.iterdir())
                       if path.name != kaggle.RETURN_FILE}
            (out / kaggle.RETURN_FILE).write_text(json_mod.dumps({
                "staged_sha256": kaggle.staged_sha256(manifest["files"]), "exit_code": 0,
                "outputs": outputs}), encoding="utf-8")
            return out
        self.report = report

    def accept(self, returned):
        return CliRunner().invoke(main, ["remote", "patchtst-by-hand", "accept", str(returned), "--cpu",
                                         "--epochs", str(self.EPOCHS), "--seed", str(self.SEED)])

    def checked(self):
        from auditpapers.executors import kaggle
        return (self.work / kaggle.slug(self.key) / "checked.json").read_text(encoding="utf-8")

    def test_a_zip_whose_predictions_fail_leaves_the_return_accepted_before(self):
        import zipfile

        import numpy as np
        good = self.report(self.world.returned())
        first = self.accept(good)
        self.assertEqual(first.exit_code, 0, first.output)
        kept = (self.staged / "returned" / "predictions.npy").read_bytes()
        said = self.checked()
        bad = self.world.targets.copy()
        bad[0, 0, 0] = np.nan
        out = self.report(self.world.returned(predictions=bad))
        archive = self.world.root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as packed:
            for path in out.iterdir():
                packed.write(path, path.name)
        done = self.accept(archive)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("NaN", done.output)
        self.assertEqual((self.staged / "returned" / "predictions.npy").read_bytes(), kept)
        self.assertEqual(self.checked(), said)

    def test_the_folder_accepted_before_can_be_accepted_again(self):
        first = self.accept(self.report(self.world.returned()))
        self.assertEqual(first.exit_code, 0, first.output)
        again = self.accept(self.staged / "returned")
        self.assertEqual(again.exit_code, 0, again.output)
        self.assertTrue((self.staged / "returned" / "predictions.npy").is_file())
        self.assertIn('"returned_dir"', self.checked())

    def test_a_folder_with_a_symbolic_link_is_refused_before_any_file_is_listed_as_returned(self):
        """Final review R-0457: a folder holding a symbolic link was refused only after every file
        had been printed as returned, so the output listed as returned a return it refused."""
        out = self.report(self.world.returned())
        (out / "elsewhere").symlink_to(out / "predictions.npy")
        done = self.accept(out)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("symbolic link", done.output)
        self.assertEqual([line for line in done.output.splitlines() if line.startswith("returned ")], [])
        self.assertFalse((self.staged / "returned").exists())


class LineageVerifySaysWhatFailed(WithHome):
    """W33 (views-R7): verify may fail on a metric the claim is judged against alone."""

    def test_the_failure_line_names_both(self):
        from auditpapers import store
        claim = store.insert(self.db, "claim", {"project_id": self.project, "experiment_id": None,
                                                "text": "DLinear beats Repeat here."}, agent("agent:librarian"))
        with mock.patch("auditpapers.cli.lineage.verify", return_value=["judged against: run_1 mse differs"]):
            done = self.runner.invoke(main, ["lineage", "verify", claim, "--project", "alpha"])
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("the evidence chain, or a metric the claim is judged against, is not intact", done.output)


class WithdrawSaysWhoWithdrew(WithHome):
    """The line after `manuscript withdraw` names the actor and, apart, the row of the withdrawal."""

    def test_the_actor_and_the_withdrawal_are_told_apart(self):
        """Final review R-0392: `manuscript withdraw` printed the id of the withdrawal row as 'by <id>'."""
        with mock.patch("auditpapers.cli._manuscript_id", return_value="man_1"), \
                mock.patch("auditpapers.cli.manuscript.withdraw", return_value="stm_9"):
            done = self.runner.invoke(main, ["manuscript", "withdraw", "--project", "alpha", "--manuscript", "m",
                                             "--reason", "said elsewhere", "stm_1"])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("withdrawn: stm_1 by human:owner; the withdrawal is stm_9", done.output)


class DraftSaysTheRequestCannotBeDrafted(Home):
    """W36 (optional, study-run-P12): request_problems also refuses what no proposal could fix."""

    def test_an_original_scale_is_refused_before_any_call(self):
        from _util import ROOT
        asked = yaml.safe_load((ROOT / "protocols" / "examples" / "study" / "request.yaml").read_text(encoding="utf-8"))
        asked["metric_scale"] = "original"
        request = self.root / "request.yaml"
        request.write_text(yaml.safe_dump(asked), encoding="utf-8")
        with mock.patch("auditpapers.cli.study_planner.propose", side_effect=AssertionError("a planner was asked")):
            done = self.invoke("study", "draft", str(request), "--out", str(self.root / "draft"))
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("the request cannot be drafted: ", done.output)
        self.assertFalse((self.root / "draft").exists())


class SameTitleSaysWhetherItIsOneWork(Review):
    """W38 (literature-review-7, P5): a row with the same title is kept as its own paper, and is
    said to be the same work, counted once in strength, only when synthesis counts it so."""

    def resolved(self, first, second):
        from test_literature import record

        from auditpapers import literature as lit
        from auditpapers import protocol, store
        from auditpapers.db import connect
        from auditpapers.provenance import Provenance as P
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        project = store.ensure_project(db, protocol.load(self.review, "review_protocol").body["id"], OWNER)
        tool = P("tool:openalex", "test", run_ref="run_test")
        kept = lit.register_paper(db, project, record(**first), tool)
        new = lit.register_paper(db, project, record(**second), tool)
        out = {"outcome": "resolved", "is_new": True, "resolver": "arxiv", "paper_id": new, "title": "T",
               "same_title": [kept]}
        with mock.patch("auditpapers.cli.leads.resolve", return_value=out):
            done = self.invoke("literature", "add", "2205.13504", "--dir", str(self.review))
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output, kept

    def test_a_journal_row_and_its_preprint_under_one_arxiv_id_are_one_work(self):
        said, kept = self.resolved({"doi": "10.1609/aaai.v37i9.26317", "arxiv_id": "2205.13504v3"},
                                   {"doi": None, "arxiv_id": "2205.13504v1", "openalex_id": None})
        self.assertIn(f"same title as {kept}: kept as its own paper, the same work: counted once in strength", said)
        self.assertNotIn("another version", said)

    def test_rows_that_share_only_the_title_are_two_works(self):
        said, kept = self.resolved({"doi": "10.1609/aaai.v37i9.26317", "arxiv_id": None},
                                   {"doi": "10.5555/other", "arxiv_id": None, "openalex_id": None})
        self.assertIn(f"same title as {kept}: kept as its own paper", said)
        self.assertNotIn("the same work", said)


class TheJobLimitIsForAllTheSeeds(Home):
    """W41 (harness H3): the time limit of a job is shared by its seeds, and the help says so."""

    def test_each_command_that_runs_a_job_says_it(self):
        for words in (["flow", "run"], ["measure", "cell"], ["flow", "try-job"]):
            with self.subTest(words=words):
                text = " ".join(self.invoke(*words, "--help").output.split())
                self.assertRegex(text, r"\((3600|600) s\) is for (all the seeds of an execution|both seeds) together")


class ARegistrySTextOnTheTerminal(Review):
    """Sweep S-069: a title from a registry was printed as it came, escape sequences included."""

    def test_a_control_character_in_a_title_is_shown_as_a_question_mark(self):
        from test_literature import QUERY, record

        from auditpapers import literature as lit
        from auditpapers import protocol, store
        from auditpapers.db import connect
        from auditpapers.provenance import Provenance as P
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        proto = protocol.load(self.review, "review_protocol")
        project = store.ensure_project(db, proto.body["id"], OWNER)
        escape = chr(27)
        lit.record_search(db, project_id=project, protocol=proto, registry="openalex", query=QUERY,
                          records=[record(title=f"A title{escape}[2J that clears the screen")],
                          prov=P("tool:openalex", "test", run_ref="run_test"))
        for words in (["papers"], ["next"]):
            with self.subTest(words):
                shown = self.invoke("literature", *words, "--dir", str(self.review))
                self.assertEqual(shown.exit_code, 0, shown.output)
                self.assertIn("A title?[2J that clears the screen", shown.output)
                self.assertNotIn(escape, shown.output)

    def test_a_line_break_in_a_title_writes_no_line_of_its_own(self):
        """Review of the sweep's fixes, R-01 and R-02: a record could still write a whole line (a second
        `then:`) above the real one, and a no-break space was shown as a question mark."""
        from test_literature import QUERY, record

        from auditpapers import literature as lit
        from auditpapers import protocol, store
        from auditpapers.db import connect
        from auditpapers.provenance import Provenance as P
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        proto = protocol.load(self.review, "review_protocol")
        project = store.ensure_project(db, proto.body["id"], OWNER)
        forged = "then: auditpapers literature decide another include"
        lit.record_search(db, project_id=project, protocol=proto, registry="openalex", query=QUERY,
                          records=[record(title=f"A title of 10{chr(160)}000 rows\n{forged}")],
                          prov=P("tool:openalex", "test", run_ref="run_test"))
        for words in (["papers"], ["next"]):
            with self.subTest(words):
                shown = self.invoke("literature", *words, "--dir", str(self.review))
                self.assertEqual(shown.exit_code, 0, shown.output)
                self.assertIn("10 000 rows", shown.output)
                self.assertEqual([line for line in shown.output.splitlines() if line.startswith("then: ")
                                  and "another" in line], [])


class EmptyListsSaySo(Review):
    """walkthrough-O5 (opportunity): a list with nothing in it says so instead of printing nothing."""

    def test_lessons_list_and_literature_papers(self):
        lessons_shown = self.invoke("lessons", "list")
        self.assertEqual(lessons_shown.exit_code, 0, lessons_shown.output)
        self.assertEqual(lessons_shown.output, "no lesson recorded\n")
        some = self.invoke("lessons", "list", "--status", "approved")
        self.assertEqual(some.output, "no lesson with status approved\n")
        papers = self.invoke("literature", "papers", "--dir", str(self.review))
        self.assertEqual(papers.exit_code, 0, papers.output)
        self.assertEqual(papers.output, "no paper at stage title_abstract\n")
        pending = self.invoke("literature", "papers", "--dir", str(self.review), "--pending")
        self.assertEqual(pending.output, "no paper without your decision at stage title_abstract\n")


if __name__ == "__main__":
    unittest.main()
