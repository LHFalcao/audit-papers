"""Small fixes of the sweep of 2026-12-23 that have no test file of their own area.

Each test names the item of notes/SWEEP-2026-12-23.md it reproduces; each failed before its fix.
"""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from _runs import a_run
from _util import world
from test_cli_flow import WithHome

from auditpapers import agentrun, approvals, charter, codestate, hygiene, localrun
from auditpapers.cli import main
from auditpapers.data.fetch import HashMismatch
from auditpapers.executors import local_docker
from auditpapers.executors.base import ExecutorError, JobSpec
from auditpapers.provenance import Provenance, ProvenanceError
from auditpapers.providers.base import ProviderError
from auditpapers.providers.gateway import GatewayProvider
from auditpapers.security import redact


class AnActor(unittest.TestCase):
    def test_an_actor_with_a_line_break_after_it_is_not_an_actor(self):
        """S-107: `$` matches before a final line break, so the owner's name with one after it was a second owner."""
        for actor in ("human:owner", "agent:planner", "tool:pilot"):
            with self.subTest(actor), self.assertRaises(ProvenanceError):
                Provenance(actor + "\n", "tests", run_ref="run_test").validate()
        Provenance("human:owner", "tests").validate()


class AKeyOfTwoVendors(unittest.TestCase):
    def test_an_anthropic_key_is_named_as_one(self):
        """S-124: the OpenAI pattern matched it first, so the name that fired was the other vendor's."""
        text, fired = redact.redact("key sk-ant-" + "a1B2" * 8 + " and sk-" + "c3D4" * 8)
        self.assertNotIn("a1B2", text)
        self.assertNotIn("c3D4", text)
        self.assertEqual(sorted(fired), ["anthropic_key", "openai_key"])


class APersonNamedAsAnActor(unittest.TestCase):
    def test_a_name_that_begins_with_an_accented_letter_or_a_digit_is_found(self):
        """S-093: the name had to begin with an ASCII letter, so exactly these names passed the scan."""
        for name in ("\u00c9rica", "\u00c2ngelo", "2nd-reviewer"):
            with self.subTest(name):
                self.assertEqual(hygiene.actors(f"decided by 'human:{name}' on that day"), [name])
        for pattern in ("actor LIKE 'human:%'", "human:<id>", "human:{name}", "human:_"):
            with self.subTest(pattern):
                self.assertEqual(hygiene.actors(pattern), [])


class TheStateOfTheCode(unittest.TestCase):
    def test_a_status_that_could_not_be_read_is_not_a_clean_tree(self):
        """S-078: a `git status` that timed out or failed was recorded as a clean working tree."""
        def git(args, cwd):
            return "a" * 40 if args[0] == "rev-parse" else None

        with mock.patch.object(codestate, "_git", git), mock.patch.object(codestate, "sha256_tree", lambda *a, **k: "t"):
            self.assertTrue(codestate.code_state()["dirty"])

        def clean(args, cwd):
            return "a" * 40 if args[0] == "rev-parse" else ""

        with mock.patch.object(codestate, "_git", clean), mock.patch.object(codestate, "sha256_tree", lambda *a, **k: "t"):
            self.assertFalse(codestate.code_state()["dirty"])


class TheEndOfARun(unittest.TestCase):
    """S-098, S-099: the status changed in one statement and its audit entry was written in another."""

    def setUp(self):
        self.db, self.project, _ = world()
        self.run_id = a_run(self.db, self.project, status="running")

    def status(self):
        return self.db.one("SELECT status FROM run WHERE id = ?", (self.run_id,))["status"]

    def entries(self):
        return [row["action"] for row in self.db.query(
            "SELECT action FROM audit_log WHERE subject_id = ? AND action LIKE 'run:%'", (self.run_id,))]

    def test_a_status_and_its_entry_are_written_together(self):
        localrun.end_run(self.db, self.run_id, "completed", actor="tool:pilot", project_id=self.project,
                         details={"predictions_sha256": "a" * 64})
        self.assertEqual((self.status(), self.entries()[-1]), ("completed", "run:completed"))

    def test_an_entry_that_cannot_be_written_leaves_the_status_as_it_was(self):
        before = self.entries()
        with mock.patch.object(localrun.audit, "append", side_effect=RuntimeError("database is busy")):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                localrun.end_run(self.db, self.run_id, "completed", actor="tool:pilot", project_id=self.project,
                                 details={})
            self.assertEqual(self.status(), "running")
            localrun.end_failed(self.db, self.run_id, "tool:pilot", self.project, ValueError("the first error"))
        self.assertEqual((self.status(), self.entries()), ("running", before))

    def test_a_run_ends_in_one_of_two_ways(self):
        with self.assertRaises(ValueError):
            localrun.end_run(self.db, self.run_id, "running", actor="tool:pilot", project_id=self.project, details={})


class AJobThatFailsOrHangs(unittest.TestCase):
    def test_a_failure_said_before_the_harness_was_ready_is_not_the_model_s(self):
        """S-051: 'the split leaves no training window' was sent back to the programmer as the model's fault."""
        said = {"error": "JobError", "where": "agentjob.py:346", "message": "the split leaves no training window"}
        with tempfile.TemporaryDirectory() as tmp:
            before = agentrun.job_failure(Path(tmp), SimpleNamespace(failed=said, started=False))
            after = agentrun.job_failure(Path(tmp), SimpleNamespace(failed=said, started=True))
        self.assertNotIsInstance(before, agentrun.ModelFailed)
        self.assertIn("no training window", str(before))
        self.assertIsInstance(after, agentrun.ModelFailed)

    def test_at_the_limit_the_local_process_is_killed_before_docker_is_asked(self):
        """S-052: a `docker kill` that never answered left the client alive and the wait without end."""
        order = []

        asked = threading.Event()

        def stop():
            order.append(process_ended())
            asked.set()
            raise subprocess.TimeoutExpired("docker kill", 60)

        seen = {}
        real = subprocess.Popen

        def started(*args, **kwargs):
            seen["process"] = real(*args, **kwargs)
            return seen["process"]

        def process_ended():
            try:
                seen["process"].wait(timeout=10)
            except subprocess.TimeoutExpired:
                return False
            return True

        with mock.patch.object(agentrun.subprocess, "Popen", started):
            code, _, _, late = agentrun._converse(
                [sys.executable, "-c", "import time; time.sleep(60)"], lambda to_job, from_job: from_job.read(),
                limit_s=0.5, stop=stop)
        self.assertTrue(asked.wait(timeout=10))                  # the limit's own thread asks docker
        self.assertEqual((late, order), (True, [True]))
        self.assertNotEqual(code, 0)

    def test_a_docker_that_does_not_answer_is_an_error_and_not_a_wait_without_end(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("shutil.which", return_value="docker"), \
                mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("docker", 60)) as asked:
            executor = local_docker.LocalDockerExecutor(Path(tmp))
            executor._dir("job-a").mkdir(parents=True)
            with self.assertRaisesRegex(ExecutorError, "cannot establish Docker job state"):
                executor.status("job-a")
            with self.assertRaisesRegex(ExecutorError, "could not confirm Docker cancellation"):
                executor.cancel("job-a")
            executor._remove_container("job-a")                       # no answer, and no exception
        self.assertTrue(all(call.kwargs["timeout"] == local_docker.DOCKER_ASK_S for call in asked.call_args_list))

    def test_a_job_past_its_limit_whose_kill_is_not_answered_is_removed_by_force_and_said_so(self):
        """Final review R-0577: an unanswered kill was ignored and a plain `docker rm` left the container running."""
        asked = []

        def docker(argv, **kwargs):
            asked.append(argv)
            if argv[1] in ("run", "kill"):                 # the job outruns its limit; the kill gets no answer
                raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        with tempfile.TemporaryDirectory() as tmp, mock.patch("shutil.which", return_value="docker"), \
                mock.patch("subprocess.run", side_effect=docker):
            executor = local_docker.LocalDockerExecutor(Path(tmp))
            spec = JobSpec(run_id="job_1", code_dir=tmp, entrypoint="run.py", code_sha256="0" * 64, timeout_s=1)
            executor.submit(spec, "job-a")
            said = (executor._dir("job-a") / "stderr.txt").read_text(encoding="utf-8")
            self.assertEqual(executor.status("job-a").state, "failed")
        self.assertIn("[the container could not be confirmed stopped]", said)
        self.assertEqual(asked[-1], ["docker", "rm", "--force", local_docker.container_name("job-a")])


class TheGatewayAddress(unittest.TestCase):
    """S-111 to S-113: the check was a prefix of the text, so the key could go in clear to another host."""

    def ask(self, base, answer=None):
        sent = mock.MagicMock()
        sent.__enter__.return_value.read.return_value = answer or b"{}"
        gateway = GatewayProvider(model="m")
        with mock.patch.dict(os.environ, {gateway.base_url_env: base, gateway.api_key_env: "made-up"}), \
                mock.patch("auditpapers.providers.gateway.open_without_redirect", return_value=sent) as opened:
            try:
                return gateway.generate("p", {"title": "t"}, timeout_s=5), opened
            except ProviderError as error:
                return error, opened

    def test_a_name_that_only_begins_like_this_machine_is_another_host(self):
        for base in ("http://localhost.example.org", "http://127.0.0.1.example.org", "http://localhost" + "@" + "example.org",
                     "http://example.org", "ftp://localhost", "http://", "localhost:4000"):
            with self.subTest(base):
                out, opened = self.ask(base)
                self.assertIsInstance(out, ProviderError)
                opened.assert_not_called()

    def test_this_machine_and_https_are_reached_and_an_answer_that_is_none_is_said(self):
        good = json.dumps({"choices": [{"message": {"content": "{}"}}],
                           "usage": {"prompt_tokens": None, "completion_tokens": 3}}).encode()
        for base in ("http://localhost:4000", "http://127.0.0.1:4000/", "http://[::1]:4000", "https://example.org"):
            with self.subTest(base):
                (raw, usage), opened = self.ask(base, good)
                self.assertEqual((raw, usage.tokens_in, usage.tokens_out), ("{}", 0, 3))
                opened.assert_called_once()
        for answer in (b"<html>", b'{"error": "no"}', b'{"choices": []}'):
            with self.subTest(answer):
                out, _ = self.ask("https://example.org", answer)
                self.assertIsInstance(out, ProviderError)

    def test_a_token_count_the_gateway_words_otherwise_is_zero_and_the_answer_is_kept(self):
        """Final review R-0103: a count that is no whole number, or a `usage` that is no object, ended the call in a traceback."""
        for usage in ({"prompt_tokens": "1.2k", "completion_tokens": 3}, [1], "many",
                      {"prompt_tokens": True, "completion_tokens": -4}):
            with self.subTest(usage):
                answer = json.dumps({"choices": [{"message": {"content": "{}"}}], "usage": usage}).encode()
                (raw, spent), _ = self.ask("http://localhost:4000", answer)
                self.assertEqual(raw, "{}")
                self.assertEqual(spent.tokens_in, 0)
                self.assertEqual(spent.tokens_out, 3 if usage == {"prompt_tokens": "1.2k", "completion_tokens": 3} else 0)

    def test_a_gateway_that_answers_with_a_redirect_is_refused_and_its_key_goes_nowhere_else(self):
        """Final review R-0798: a redirect was followed, and the bearer key went with it to the new address."""
        asked = []

        class Redirecting(http.server.BaseHTTPRequestHandler):
            def answer(self):
                asked.append((self.command, self.path, self.headers.get("Authorization")))
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST = answer

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Redirecting)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        self.addCleanup(serving.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        gateway = GatewayProvider(model="m")
        with mock.patch.dict(os.environ, {gateway.base_url_env: f"http://127.0.0.1:{server.server_port}",
                                          gateway.api_key_env: "made-up"}), \
                self.assertRaises(ProviderError) as refused:
            gateway.generate("p", {"title": "t"}, timeout_s=5)
        self.assertIn("gateway answered 302", str(refused.exception))
        self.assertEqual([(verb, path) for verb, path, _ in asked], [("POST", "/v1/chat/completions")])


class OneLineAndNoTraceback(WithHome):
    def setUp(self):
        super().setUp()

    def refused(self, words, said):
        done = self.runner.invoke(main, words)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertIn(said, done.output)
        return done

    def test_an_outline_that_is_not_utf8_text(self):
        """S-060: UnicodeDecodeError was caught by nothing."""
        self.assertEqual(self.runner.invoke(main, ["manuscript", "create", "--project", "alpha", "article"]).exit_code, 0)
        outline = self.home / "outline.yaml"
        outline.write_bytes("sections: [{title: Introdu\u00e7\u00e3o}]".encode("latin-1"))
        self.refused(["manuscript", "outline", "--project", "alpha", "--manuscript", "article", str(outline)],
                     "the outline cannot be read")

    def test_a_charter_or_a_protocol_with_a_syntax_error(self):
        """S-063: yaml.YAMLError is not a ValueError, so three loaders let it through."""
        folder = self.home / "edited"
        folder.mkdir()
        for name in (charter.FILE_NAME, "protocol.yaml"):
            (folder / name).write_text("name: [unclosed\n\tkey: : :\n", encoding="utf-8")
        for words in (["charter", "show", "--dir", str(folder)], ["study", "check", str(folder)],
                      ["literature", "fetch-pdf", "--all", "--dir", str(folder)]):
            with self.subTest(words[:2]):
                self.refused(words, "Error")

    def test_a_review_that_screens_on_the_full_text_only_is_refused_before_any_call(self):
        """S-065: every waiting paper cost a call whose answer nothing could record."""
        proto = SimpleNamespace(body={"project": {"name": "alpha"}, "screening": {"stages": ["full_text"]},
                                      "exclusion_criteria": []})
        with mock.patch("auditpapers.cli._review", return_value=proto), \
                mock.patch("auditpapers.cli._second_family_reader", return_value=(object(), False)), \
                mock.patch("auditpapers.cli._review_ids", return_value=("prj_x", "pro_x")) as recorded, \
                mock.patch("auditpapers.cli.screening.screen_waiting") as asked:
            for words in (["screen"], ["next"], ["triage"]):
                with self.subTest(words):
                    self.refused(["literature", *words, "--dir", "anywhere"], "has no 'title_abstract' stage")
            asked.assert_not_called()
            self.assertLessEqual(recorded.call_count, 1)           # `next` reads the ids before it branches

    def test_a_stored_file_that_no_longer_matches_is_one_failed_line_and_the_batch_goes_on(self):
        """S-064: HashMismatch is a RuntimeError; `--all` stopped at the first such paper."""
        proto = SimpleNamespace(body={"project": {"name": "alpha"}})
        kept = {"new": False, "version": "v1", "bytes": 10, "sha256": "a" * 64}
        with mock.patch("auditpapers.cli._review", return_value=proto), \
                mock.patch("auditpapers.cli.store.project_name", return_value="alpha"), \
                mock.patch("auditpapers.cli.documents.waiting", return_value=["pap_1", "pap_2"]), \
                mock.patch("auditpapers.cli.time.sleep"), \
                mock.patch("auditpapers.cli.documents.fetch_pdf",
                           side_effect=[HashMismatch("pap_1: the stored file changed"), kept]) as fetch:
            done = self.runner.invoke(main, ["literature", "fetch-pdf", "--all", "--dir", "anywhere"])
            self.assertEqual(done.exit_code, 0, done.output)
            self.assertIn("failed   pap_1", done.output)
            self.assertIn("kept     pap_2", done.output)
            self.assertEqual(fetch.call_count, 2)
            fetch.side_effect = HashMismatch("pap_1: the stored file changed")
            self.refused(["literature", "fetch-pdf", "pap_1", "--dir", "anywhere"], "the stored file changed")

    def test_pinned_code_that_is_not_the_pinned_code_when_a_package_is_built(self):
        """S-072: the refusal that matters most there came as a traceback."""
        for failure in (HashMismatch("pkg/layers/block.py differs from the lock"), OSError("no network")):
            with self.subTest(type(failure).__name__), \
                    mock.patch("auditpapers.cli.training.patchtst_package", side_effect=failure):
                self.refused(["remote", "patchtst-by-hand", "package", "--place", "elsewhere"], str(failure))

    def test_a_gate_request_refused_after_the_challenge_says_what_was_recorded(self):
        """S-141: the challenge was written and the refusal of the request came as a traceback."""
        run = a_run(self.db, self.project)
        experiment = self.db.one("SELECT experiment_id FROM run WHERE id = ?", (run,))["experiment_id"]
        claim = {"assessment": "supported", "claim_id": "clm_1", "text": "a claim", "counterarguments": []}
        words = ["conclusions", "challenge", "--project", "alpha", "--experiment", experiment, "--request-gate"]
        for failure in (ValueError("claims without a counter-argument review"), approvals.ApprovalError("refused")):
            with self.subTest(type(failure).__name__), \
                    mock.patch("auditpapers.cli.conclusions.challenge", return_value=[claim]), \
                    mock.patch("auditpapers.cli.conclusions.request_gate", side_effect=failure):
                done = self.refused(words, "gate 4 was NOT asked")
                self.assertIn("the challenge above was recorded", done.output)
        with mock.patch("auditpapers.cli.conclusions.challenge", return_value=[]):
            done = self.runner.invoke(main, words)
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("no claim to send to gate 4", done.output)


if __name__ == "__main__":
    unittest.main()
