"""How a runner ends the job of an agent-written model, and what the host keeps of it.

- The host never writes through, nor reads, what the job left in its folder (security-M1, G2).
- The folders of a job are the owner's alone (security-G2).
- In the container, what the job writes stays in a folder in memory of a fixed size; the host's
  disk receives nothing from it (security-G7).
- A job killed for its memory is not said to have run out of time, and goes back to the
  programmer (executors-P8).
- A job that ends its own process before it answered every window goes back to the programmer
  too, instead of stopping the flow (executors-M2).
- The time limit of a runner is for all the seeds of an execution together, as it was when one
  job held every seed (second review, H3).

The jobs below are real child processes (`process_runner`); `docker` itself is replaced where
the container would be started.
"""

import json
import os
import signal
import subprocess
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from _util import temp_home
from test_agentjob import REPEAT
from test_agentrun import WithExecution, answering, repeat_last

from auditpapers import agentjob, agentrun, approvals
from auditpapers.data.windows import Split, prepare
from auditpapers.executors.base import JobSpec
from auditpapers.executors.local_docker import build_command

NOTE = agentjob.ERROR_FILE            # the host's note of a failed job


def planting(make: str) -> str:
    """REPEAT, whose fit() first runs ``make`` with ``out``, the job's output folder, and then
    ends its process without a word."""
    return REPEAT.replace(
        '        return {"epochs": 0,',
        "        import os\n"
        "        from pathlib import Path\n"
        "        out = Path(__file__).resolve().parent.parent / 'out'\n"
        f"        {make}\n"
        "        os._exit(1)\n"
        '        return {"epochs": 0,')


class InAProcess(WithExecution):
    def run_it(self, text):
        """Execute the model in a child process. Returns the error it ended with."""
        self.write_model(text)
        self.approval_id = self.approved()
        with self.assertRaises(agentrun.AgentRunError) as caught:
            self.execute(self.approval_id, agentrun.process_runner(timeout_s=120))
        return caught.exception

    def out(self, seed=1):
        return self.home / "agent-jobs" / self.approval_id / f"seed-{seed}" / "out"


@unittest.skipIf(os.name == "nt", "links and FIFOs as a POSIX job leaves them")
class TheHostsNote(InAProcess):
    def test_a_link_the_job_left_where_the_host_writes_is_not_written_through(self):
        error = self.run_it(planting("os.symlink('../made-by-the-host', out / 'error.json')"))
        self.assertFalse((self.out().parent / "made-by-the-host").exists())
        self.assertFalse((self.out() / NOTE).is_symlink())
        self.assertIn("exit code 1", str(error))

    def test_a_note_the_job_left_as_a_link_to_a_file_of_its_choice_is_not_read(self):
        crafted = self.home / "crafted.json"
        crafted.write_text(json.dumps({"error": "Planted", "where": "container",
                                       "message": "read through a link"}), encoding="utf-8")
        error = self.run_it(planting(f"os.symlink({str(crafted)!r}, out / 'error.json')"))
        self.assertNotIn("read through a link", str(error))
        self.assertEqual(json.loads(crafted.read_text(encoding="utf-8"))["error"], "Planted")

    def test_a_fifo_the_job_left_where_the_host_writes_does_not_hold_the_host(self):
        fifo, done = [], threading.Event()

        def release():                   # should the host wait on the FIFO, a reader comes and goes
            if done.wait(timeout=10):
                return
            for path in fifo or (self.home / "agent-jobs").rglob(NOTE):
                try:
                    reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                except OSError:
                    continue
                time.sleep(1)
                os.close(reader)

        helper = threading.Thread(target=release, daemon=True)
        helper.start()
        started = time.monotonic()
        try:
            self.run_it(planting("os.mkfifo(out / 'error.json')"))
        finally:
            done.set()
            helper.join()
        self.assertLess(time.monotonic() - started, 10, "the host waited on a FIFO the job left")


@unittest.skipIf(os.name == "nt", "POSIX modes")
class PrivateFolders(WithExecution):
    def test_the_folder_of_every_job_is_the_owner_s_alone(self):
        approval_id = self.approved()
        self.execute(approval_id)
        for seed in (1, 2):
            folder = self.home / "agent-jobs" / approval_id / f"seed-{seed}"
            self.assertEqual(folder.stat().st_mode & 0o077, 0, oct(folder.stat().st_mode))


class ItsLastWord(WithExecution):
    def test_a_last_word_whose_training_is_not_a_dict_goes_back_to_the_programmer(self):
        from test_agentrun import answering, repeat_last

        def forged(code_dir, data_dir, out_dir, talk):
            """The job's answers, and a last word the harness would not have sent."""
            real = agentjob.write_words

            def words(stream, tag, said):
                real(stream, tag, {**said, "training": "a text"})

            with mock.patch.object(agentjob, "write_words", side_effect=words):
                return answering(repeat_last)(code_dir, data_dir, out_dir, talk)

        approval_id = self.approved()
        with self.assertRaises(agentrun.ModelFailed) as caught:
            self.execute(approval_id, forged)
        self.assertIn("training", str(caught.exception))
        self.assertEqual(self.db.query("SELECT id FROM run"), [])


class EndedByItself(InAProcess):
    def test_a_model_that_ends_its_process_quietly_goes_back_to_the_programmer(self):
        error = self.run_it(REPEAT.replace('        return {"epochs": 0,',
                                           '        import os\n        os._exit(0)\n        return {"epochs": 0,'))
        self.assertIsInstance(error, agentrun.ModelFailed)
        self.assertIn("exit code 0", str(error))
        reason = approvals.get(self.db, self.approval_id)["state_reason"]
        self.assertTrue(reason.startswith("ModelFailed:"), reason)


SPEC = {"image": agentrun.JOB_IMAGE, "python_entrypoint": True, "deadline_s": 900}


def job_spec():
    return JobSpec(run_id="job_1", code_dir="/jobs/code", entrypoint="run_job.py", code_sha256="c" * 64,
                   data_dir="/jobs/data")


class TheContainer(unittest.TestCase):
    """`docker_runner` with `docker` replaced: the command it builds and what it makes of the end."""

    def run_docker(self, code=0, *, oom=False, takes=0.0, timeout_s=900, late=False, raises=None,
                   talk=lambda to_job, from_job: None):
        """The runner, on a container that ends with ``code`` after ``takes`` seconds (``late``:
        stopped by the host at its own limit; ``raises``: `docker` cannot be started at all).
        Returns whether it ended well, the command, the host's note (or None) and the output
        folder."""
        seen = {}

        def conversed(argv, talk, **options):
            seen["argv"] = argv
            if raises is not None:
                raise raises
            time.sleep(takes)
            return code, "", None, late

        def docker(argv, **options):
            seen.setdefault("docker", []).append(argv)
            said = b"true\n" if oom and argv[1] == "inspect" else b"false\n"
            return subprocess.CompletedProcess(argv, 0, said, b"")

        folder = Path(self._tmp.name)
        out = folder / "out"
        out.mkdir(exist_ok=True)
        with mock.patch("auditpapers.agentrun._converse", side_effect=conversed), \
                mock.patch("auditpapers.agentrun.subprocess.run", side_effect=docker):
            done = agentrun.docker_runner(timeout_s=timeout_s)(folder, folder, out, talk)
        note = json.loads((out / NOTE).read_text(encoding="utf-8")) if (out / NOTE).exists() else None
        return done, seen, note, out

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)

    def test_the_job_s_output_folder_is_in_memory_and_capped_and_the_host_s_is_not_given(self):
        done, seen, _, out = self.run_docker()
        self.assertTrue(done)
        argv = seen["argv"]
        mounts = [argv[i + 1] for i, word in enumerate(argv) if word == "--volume"]
        self.assertEqual(sorted(mount.rsplit(":", 2)[1:] for mount in mounts), [["/work/code", "ro"],
                                                                                 ["/work/data", "ro"]])
        memory = [argv[i + 1] for i, word in enumerate(argv) if word == "--tmpfs"]
        self.assertIn(f"/work/out:rw,noexec,nosuid,size={agentrun.JOB_OUT_MB}m,uid=65534,gid=65534,"
                      f"mode=0700", memory)
        if os.name == "posix":
            self.assertEqual(out.stat().st_mode & 0o002, 0, "the host's folder is not opened to the container")

    def test_a_job_killed_by_its_memory_limit_goes_back_to_the_programmer(self):
        done, seen, note, _ = self.run_docker(137, oom=True)
        self.assertFalse(done)
        self.assertIn("memory limit", note["message"])
        self.assertNotIn("time", note["message"])
        self.assertNotEqual(note["where"], "container")
        self.assertIn(["docker", "inspect"], [argv[:2] for argv in seen["docker"]])

    def test_a_kill_well_before_the_limit_is_not_called_the_time_limit(self):
        # Not the time limit; and the memory limit only when the container says so. Any other
        # kill (the machine's own memory, a hand) is the owner's to look at.
        done, _, note, _ = self.run_docker(137, oom=False)
        self.assertFalse(done)
        self.assertIn("killed (exit code 137)", note["message"])
        self.assertIn("before the 900 s limit", note["message"])
        self.assertNotIn("stopped inside the container after", note["message"])
        self.assertEqual(note["where"], "container")

    def test_a_kill_at_the_end_of_the_limit_s_grace_is_the_time_limit(self):
        done, _, note, _ = self.run_docker(137, oom=False, takes=1.2, timeout_s=1)
        self.assertFalse(done)
        self.assertIn("stopped inside the container after the 1 s limit", note["message"])
        self.assertEqual(note["where"], "container")


    def feed(self, started):
        """The host's side of a job's stream, after the harness said (or not) that it was loading
        the model's file."""
        feed = agentjob.Feed(np.zeros((1, 2, 1)), 1)
        feed.started = started
        return feed

    def test_the_note_names_the_end_the_host_saw_and_only_an_end_of_its_own_is_the_model_s(self):
        # study P5, RE5: `cause` in the host's note decides whose failure an end without a word is,
        # once the harness said it was loading the model's file. What the container's exit code
        # cannot show to be the model's own doing is never the model's.
        loading, silent = True, False
        ends = [    # how the container ended, what was said first, the cause noted, the model's?
            ({"code": 124}, loading, "time_limit", False),              # `timeout` in the container
            ({"code": 137, "oom": True}, loading, "memory", True),         # the container's memory limit
            ({"code": 137}, loading, "killed", False),                  # a kill well before the limit
            ({"code": 137, "takes": 1.2, "timeout_s": 1}, loading, "time_limit", False),   # after the grace
            ({"code": 137, "late": True}, loading, "time_limit", False),   # the host's own limit
            ({"code": 1, "late": True}, loading, "time_limit", False),
            ({"raises": FileNotFoundError(2, "No such file or directory", "docker")}, silent, "start", False),
            ({"code": 125}, silent, "start", False),                    # no image, no daemon
            ({"code": 126}, silent, "start", False),                    # the command cannot be run
            ({"code": 127}, silent, "start", False),                    # the command is not in the image
            ({"code": 125}, loading, "killed", False),                  # docker lost the container
            ({"code": 143}, loading, "killed", False),                  # `docker stop`: SIGTERM
            ({"code": 130}, loading, "killed", False),                  # an interrupt
            ({"code": 129}, loading, "killed", False),                  # a hangup
            ({"code": 131}, loading, "killed", False),                  # a quit
            ({"code": 143}, silent, "killed", False),
            ({"code": 3}, loading, "exit", True),                       # `os._exit(3)` in the model
            ({"code": 126}, loading, "exit", True),                     # the command did run: the model's code
            ({"code": 139}, loading, "exit", True),                     # a crash of the model's code
            ({"code": 3}, silent, "exit", False),                       # before the harness said anything
            ({"code": 2}, silent, "exit", False),
        ]
        for how, said_first, cause, the_model_s in ends:
            with self.subTest(how=how, loading=said_first):
                feed = self.feed(said_first)
                done, _, note, out = self.run_docker(**how, talk=feed)
                self.assertFalse(done)
                self.assertEqual(note["cause"], cause)
                failure = agentrun.job_failure(out, feed)
                self.assertEqual(isinstance(failure, agentrun.ModelFailed), the_model_s, str(failure))
                if cause != "memory":
                    self.assertEqual(note["where"], "container")
                os.remove(out / NOTE)

    def test_the_note_of_a_stop_says_which_signal_and_that_of_docker_s_own_error_says_so(self):
        _, _, note, _ = self.run_docker(143, talk=self.feed(True))
        self.assertIn("signal 15", note["message"])
        self.assertIn("exit code 143", note["message"])
        self.assertIn("before the 900 s limit", note["message"])
        _, _, note, _ = self.run_docker(125, talk=self.feed(False))
        self.assertIn("exit code 125", note["message"])
        self.assertIn("could not start the container", note["message"])
        _, _, note, _ = self.run_docker(125, talk=self.feed(True))
        self.assertIn("exit code 125", note["message"])
        self.assertIn("lost the container", note["message"])
        _, _, note, _ = self.run_docker(127, talk=self.feed(False))
        self.assertIn("exit code 127", note["message"])
        self.assertIn("could not be run in the container", note["message"])


SLOW = REPEAT.replace('        return {"epochs": 0,',
                      '        import time\n        time.sleep(60)\n        return {"epochs": 0,')
ENDS_ITSELF = REPEAT.replace('        return {"epochs": 0,',
                             '        import os, signal\n        os.kill(os.getpid(), signal.THE_SIGNAL)\n'
                             '        return {"epochs": 0,')


@unittest.skipIf(os.name == "nt", "a process ended by a signal")
class AProcessEndedByASignal(unittest.TestCase):
    """`process_runner`: a child process a signal ended. A signal that stops a process from outside
    is not the model's doing, as far as the host can tell (the owner's hand, the machine's memory);
    a fault of the process's own code is."""

    def job(self, model, under="job"):
        folder = Path(self._tmp.name) / under
        code, data, out = (folder / name for name in ("code", "data", "out"))
        for part in (code, data, out):
            part.mkdir(parents=True)
        (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
        (code / agentjob.MODEL_FILE).write_text(model, encoding="utf-8")
        values = np.arange(400.0).reshape(200, 2)
        split = Split((0, 120), (120, 160), (160, 200))
        agentjob.write_data(data, values, split, 24, 6, 1)
        ready = prepare(values, split, 24, 6)
        return code, data, out, agentjob.Feed(ready.inputs(ready.origins("test")), 6)

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)

    def test_a_job_killed_from_outside_while_the_model_trains_is_not_the_model_s_failure(self):
        code, data, out, feed = self.job(SLOW)
        started, real = [], subprocess.Popen

        def popen(*args, **more):
            started.append(real(*args, **more))
            return started[-1]

        def kill_from_outside():
            while not feed.started:
                time.sleep(0.05)
            time.sleep(0.3)
            os.kill(started[0].pid, signal.SIGKILL)

        with mock.patch("auditpapers.agentrun.subprocess.Popen", side_effect=popen):
            threading.Thread(target=kill_from_outside, daemon=True).start()
            self.assertFalse(agentrun.process_runner(timeout_s=120)(code, data, out, feed))
        self.assertTrue(feed.started)
        note = agentrun.host_note(out)
        self.assertEqual((note["where"], note["cause"]), ("container", "killed"))
        self.assertIn("signal 9", note["message"])
        failure = agentrun.job_failure(out, feed)
        self.assertNotIsInstance(failure, agentrun.ModelFailed)
        self.assertIn("JobFailed at container", str(failure))

    def test_a_stop_signal_is_never_the_model_s_and_a_fault_of_its_own_code_is(self):
        for name, cause, the_model_s in (("SIGTERM", "killed", False), ("SIGHUP", "killed", False),
                                         ("SIGSEGV", "exit", True), ("SIGABRT", "exit", True)):
            with self.subTest(signal=name):
                code, data, out, feed = self.job(ENDS_ITSELF.replace("THE_SIGNAL", name), under=name)
                self.assertFalse(agentrun.process_runner(timeout_s=120)(code, data, out, feed))
                self.assertTrue(feed.started)
                self.assertEqual(agentrun.host_note(out)["cause"], cause)
                self.assertEqual(isinstance(agentrun.job_failure(out, feed), agentrun.ModelFailed), the_model_s)


class TheWholeExecution(WithExecution):
    """One job per seed, and one time limit for the execution: each seed's job is given what the
    seeds before it left."""

    def test_the_seeds_of_an_execution_share_the_runner_s_time_limit(self):
        given = []

        def limited(left):
            def run(code_dir, data_dir, out_dir, talk):
                given.append(left)
                time.sleep(0.5)
                return answering(repeat_last)(code_dir, data_dir, out_dir, talk)
            run.timeout_s = left
            run.within = lambda seconds: limited(min(left, seconds))
            return run

        self.execute(self.approved(), limited(100))
        self.assertEqual(len(given), 2)
        self.assertEqual(given[0], 100)
        self.assertLessEqual(given[1], 99.5)

    def test_a_child_process_is_stopped_when_the_seeds_together_reach_the_limit(self):
        # Each seed alone fits in the limit; the two together do not.
        self.write_model(REPEAT.replace('        return {"epochs": 0,',
                                        '        import time\n        time.sleep(4)\n'
                                        '        return {"epochs": 0,'))
        approval_id = self.approved()
        with self.assertRaises(agentrun.AgentRunError) as caught:
            self.execute(approval_id, agentrun.process_runner(timeout_s=7))
        self.assertNotIsInstance(caught.exception, agentrun.ModelFailed)
        self.assertIn("7 s limit", str(caught.exception))
        self.assertEqual(self.db.query("SELECT id FROM run"), [])
        self.assertEqual(approvals.get(self.db, approval_id)["state"], "failed")

    def test_a_container_is_given_what_is_left_of_the_limit(self):
        seen = {}

        def conversed(argv, talk, **options):
            seen.update(argv=argv, **options)
            return 0, "", None, False

        folder = Path(self.home)
        out = folder / "out"
        out.mkdir()
        runner = agentrun.docker_runner(timeout_s=900)
        self.assertEqual(runner.timeout_s, 900)
        with mock.patch("auditpapers.agentrun._converse", side_effect=conversed), \
                mock.patch("auditpapers.agentrun.subprocess.run",
                           return_value=subprocess.CompletedProcess([], 0, b"", b"")):
            runner.within(300.7)(folder, folder, out, lambda to_job, from_job: None)
        argv = seen["argv"]
        self.assertEqual(argv[argv.index("--kill-after=10") + 1], "300")
        self.assertEqual(seen["limit_s"], 360)
        self.assertEqual(runner.within(5000).timeout_s, 900)


class TheCommand(unittest.TestCase):
    def test_an_output_folder_in_memory_replaces_the_host_s_and_nothing_else_changes(self):
        bound = build_command(job_spec(), "/jobs/out", "job_1", **SPEC)
        held = build_command(job_spec(), "/jobs/out", "job_1", out_tmpfs_mb=64, **SPEC)
        where = bound.index("--volume", bound.index("--volume") + 1)        # the second: /work/out
        self.assertTrue(bound[where + 1].endswith(":/work/out:rw"))
        # The folder in memory is the container user's (a folder not in the image would be
        # root's, 0755: seen with a real container on 2026-12-15).
        self.assertEqual(held, bound[:where] + [
            "--tmpfs", "/work/out:rw,noexec,nosuid,size=64m,uid=65534,gid=65534,mode=0700"]
            + bound[where + 2:])
        self.assertEqual(bound[bound.index("--user") + 1], "65534:65534")


if __name__ == "__main__":
    unittest.main()
