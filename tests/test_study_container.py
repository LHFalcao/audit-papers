"""A job whose container fails is not a failure of the model written by an agent (study-run-P5, executors-M1).

The runner of the jobs notes `where: container` (the host's own note, `agentrun`) when the
container cannot be started or is stopped from outside. Before the first job of a model written
by an agent, the grid asks the runner to start an empty job: when even that fails in its container
(no docker, no image), no attempt of a planned run is spent and nothing is recorded. When a job's
container fails later, the grid makes no second attempt in the same call, takes up no other run of
a written model, and says why: the next call, with a runner that works, takes them up under the
stopping rule the owner signed. The probe and the jobs speak on the job's stream (`agentjob`): no
file a job wrote is read. No container is started here: the runners are the project's own with
`docker` taken away, a child process that starts the same entry file, or stand-ins.
"""
import io
import json
import os
import platform
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _study
import numpy as np
from test_gridrun import Runner

from auditpapers import agentjob, agentrun, audit, gridrun
from auditpapers.hashing import sha256_bytes

FILE = "models/written.py"
SAID = "docker could not be started: [Errno 2] No such file or directory: 'docker'"


def no_docker():
    """`docker` is not on this machine: nothing of it can be started."""
    missing = FileNotFoundError(2, "No such file or directory", "docker")
    return (mock.patch.object(agentrun.subprocess, "Popen", side_effect=missing),
            mock.patch.object(agentrun.subprocess, "run", side_effect=missing))


def no_container(code, data, out, talk):
    """A runner on a machine where the container cannot be started: the container runner itself, with
    no `docker` to start. It says so in the host's note, and nothing comes on the stream."""
    starting, asking = no_docker()
    with starting, asking:
        return agentrun.docker_runner()(code, data, out, talk)


def fails_in_the_container(code, data, out, talk):
    """A runner that starts a job (the empty one runs the harness, which fails inside it), and whose
    container then fails while a model's job runs: a time limit, or the daemon stopped."""
    if not (code / agentjob.MODEL_FILE).exists():
        return agentrun.in_process(code, data, out, talk)
    return no_container(code, data, out, talk)


def saying(words, tag=agentjob.INFO, started=False):
    """The stream of a job that says one last word and ends. ``started``: the harness first says it is
    loading the model's file, so that what follows is the model's side."""
    stream = io.BytesIO()
    if started:
        agentjob.write_frame(stream, agentjob.READY)
    agentjob.write_words(stream, tag, words)
    stream.seek(0)
    return stream


def image_saying(harness=None):
    """A runner whose container runs the probe's entry as the image would: a child process started on
    the same entry file, which answers on its stream (`harness` replaces what it says of some harness
    files: an image built before they changed); the jobs run in this process."""
    def run(code, data, out, talk):
        if (code / agentjob.MODEL_FILE).exists():
            return agentrun.in_process(code, data, out, talk)

        def altered(to_job, from_job):
            _, said = agentjob.read_frame(from_job, (agentjob.INFO,))
            said["harness"].update(harness)
            talk(to_job, saying(said))

        return agentrun.process_runner(timeout_s=120)(code, data, out, altered if harness else talk)
    return run


class World(Runner):
    def written(self, on_failed_run="retry_once_then_report"):
        body = _study.body()
        body["stopping_rule"]["on_failed_run"] = on_failed_run
        code = agentjob.EXAMPLE_MODEL
        body["models"].append({"name": "Written", "role": "baseline", "tuning": {"budget_runs": 0},
                               "origin": {"kind": "agent", "file": FILE,
                                          "sha256": sha256_bytes(code.encode("utf-8")),
                                          "written_by": "agent:programmer"}})
        directory = self.study(body)
        (directory / FILE).parent.mkdir(parents=True, exist_ok=True)
        (directory / FILE).write_text(code, encoding="utf-8")
        return directory

    def written_states(self):
        return sorted(row.status for row in self.state().runs if row.model == "Written")

    def written_rows(self):
        return self.count("run", "model_id IN (SELECT id FROM model WHERE name = 'Written')")


class TheContainer(World):
    def test_a_runner_that_cannot_start_a_job_spends_no_attempt(self):
        # executors-M1: docker down, or the image never built. Before, every planned run of the model was
        # failed (one attempt per call after study-run-P5); now none is attempted and nothing is recorded.
        self.written()
        found = self.run_grid(runner=no_container)
        self.assertEqual([made for made in found["made"] if made["model"] == "Written"], [])
        self.assertEqual((found["completed"], found["failed"], found["left"]), (10, 0, 4))
        self.assertIn(SAID, found["runner"])
        self.assertIn("could not start", found["runner"])
        self.assertEqual(self.written_states(), ["missing"] * 4)
        self.assertEqual(self.written_rows(), 0)
        self.assertEqual(audit.verify(self.db), (True, None))
        self.assertFalse((self.home / "jobs" / "study" / "small-study" / gridrun.PROBE).exists())
        again = self.run_grid(runner=agentrun.in_process)
        self.assertEqual((again["completed"], again["failed"], again["runner"]), (4, 0, None))
        self.assertEqual(self.written_states(), ["completed"] * 4)

    def test_the_container_runner_on_a_machine_without_docker_spends_nothing(self):
        # The runner `study run` gives the grid, with `docker` missing: its own words reach the result.
        self.written()
        starting, asking = no_docker()
        with starting as started, asking:
            found = self.run_grid(runner=agentrun.docker_runner(), runner_name="local-docker")
        self.assertEqual(started.call_count, 1)                 # the probe, and no job after it
        self.assertEqual(started.call_args.args[0][:2], ["docker", "run"])
        self.assertEqual((found["completed"], found["failed"], found["left"]), (10, 0, 4))
        self.assertIn("docker could not be started", found["runner"])
        self.assertEqual(self.written_rows(), 0)

    def test_under_report_as_failed_nothing_is_reported_either(self):
        self.written("report_as_failed")
        found = self.run_grid(runner=no_container)
        self.assertEqual((found["failed"], found["left"]), (0, 4))
        self.assertEqual(self.written_states(), ["missing"] * 4)

    def test_a_container_that_fails_during_a_job_spends_one_attempt_and_stops_the_written_model(self):
        self.written()
        found = self.run_grid(runner=fails_in_the_container)
        written = [made for made in found["made"] if made["model"] == "Written"]
        self.assertEqual(len(written), 1)
        self.assertIn(SAID, written[0]["error"])
        self.assertEqual((found["completed"], found["failed"], found["left"]), (10, 1, 3))
        self.assertIn(SAID, found["runner"])
        self.assertEqual(self.written_states(), ["missing", "missing", "missing", "retry"])
        again = self.run_grid(runner=agentrun.in_process)
        self.assertEqual((again["completed"], again["failed"], again["runner"]), (4, 0, None))
        self.assertEqual(self.written_states(), ["completed"] * 4)

    def test_under_report_as_failed_only_the_one_attempt_is_reported(self):
        self.written("report_as_failed")
        found = self.run_grid(runner=fails_in_the_container)
        self.assertEqual((found["failed"], found["left"]), (1, 3))
        self.assertEqual(self.written_states(), ["failed", "missing", "missing", "missing"])

    def test_a_model_that_breaks_inside_its_job_is_still_tried_twice_and_the_others_go_on(self):
        self.written()

        def breaks(code, data, out, talk):
            talk(io.BytesIO(), saying({"error": "ValueError", "message": "the model broke", "where": "fit",
                                       "interface": False}, agentjob.FAILED, started=True))
            return False

        found = self.run_grid(runner=breaks)
        self.assertEqual((found["failed"], found["left"], found["runner"]), (4, 0, None))
        self.assertEqual(len([made for made in found["made"] if made["model"] == "Written"]), 8)

    def test_the_runner_is_asked_once_per_call_and_only_when_a_written_run_is_due(self):
        self.written()
        asked = []

        def counted(code, data, out, talk):
            asked.append(code.parent.name)
            return agentrun.in_process(code, data, out, talk)

        self.run_grid(runner=counted)
        self.assertEqual(asked.count(gridrun.PROBE), 1)
        self.assertEqual(len(asked), 1 + 4)
        asked.clear()
        self.assertEqual(self.run_grid(runner=counted)["made"], [])     # nothing due: the runner is not asked
        self.assertEqual(asked, [])

    def test_a_runner_that_cannot_be_asked_does_not_stop_the_grid(self):
        # A stand-in that cannot read the empty job: the attempts themselves say what happens.
        self.written()
        found = self.run_grid(runner=lambda code, data, out, talk: json.loads(
            (data / agentjob.JOB_FILE).read_text()) and agentrun.in_process(code, data, out, talk))
        self.assertEqual((found["completed"], found["failed"], found["runner"]), (14, 0, None))


class TheImage(World):
    """executors-P11: the jobs run the harness the image holds, and the host scores with its own."""

    def envs(self, name):
        return [json.loads(row["env_json"]) for row in self.db.query(
            "SELECT env_json FROM run WHERE model_id IN (SELECT id FROM model WHERE name = ?)", (name,))]

    def test_an_image_built_before_the_harness_changed_runs_no_written_model(self):
        self.written()
        found = self.run_grid(runner=image_saying({"data/windows.py": "0" * 64}))
        self.assertEqual((found["completed"], found["failed"], found["left"]), (10, 0, 4))
        self.assertIn("another harness than this code (data/windows.py differ)", found["runner"])
        self.assertIn("build the image again", found["runner"])
        self.assertEqual(self.written_rows(), 0)
        self.assertEqual(self.written_states(), ["missing"] * 4)
        self.assertFalse((self.home / "jobs" / "study" / "small-study" / gridrun.PROBE).exists())
        again = self.run_grid(runner=image_saying())
        self.assertEqual((again["completed"], again["failed"], again["runner"]), (4, 0, None))

    def test_a_fault_while_the_answer_of_the_image_is_read_is_not_taken_for_no_objection(self):
        """Final review R-0083: an error of this code while it compared the harness of the image with its
        own was answered as "no objection", so the jobs ran on an image nobody had checked."""
        self.written()
        with mock.patch.object(gridrun, "harness", side_effect=OSError("harness file unreadable")), \
                self.assertRaisesRegex(OSError, "harness file unreadable"):
            self.run_grid(runner=image_saying())
        self.assertEqual(self.written_rows(), 0)
        self.assertFalse((self.home / "jobs" / "study" / "small-study" / gridrun.PROBE).exists())

    def test_the_probe_says_what_the_image_runs(self):
        # The entry runs as a process of its own, as in the image, and answers on its stream: it writes no file.
        with tempfile.TemporaryDirectory() as folder:
            code, data, out = (Path(folder, name) for name in ("code", "data", "out"))
            for part in (code, data, out):
                part.mkdir()
            (code / "run_job.py").write_text(gridrun.PROBE_ENTRY, encoding="utf-8")
            probe = gridrun.Probe()
            self.assertTrue(agentrun.process_runner(timeout_s=120)(code, data, out, probe))
            self.assertEqual(list(out.iterdir()), [])
        self.assertEqual(probe.said, {"python": sys.version.split()[0], "numpy": np.__version__,
                                      "system": platform.system(), "machine": platform.machine(),
                                      "harness": gridrun.harness()})
        self.assertIsNone(probe.failed)
        self.assertEqual(sorted(gridrun.harness()), ["agentjob.py", "data/windows.py"])

    def test_a_written_run_records_what_the_image_runs(self):
        self.written()
        self.assertEqual(self.run_grid(runner=image_saying())["completed"], 14)
        jobs = [env["job"] for env in self.envs("Written")]
        self.assertEqual(len(jobs), 4)
        self.assertEqual({job["python"] for job in jobs}, {sys.version.split()[0]})
        self.assertEqual([job["harness"] for job in jobs], [gridrun.harness()] * 4)
        self.assertNotIn("job", self.envs("Repeat")[0])      # a model run here, by this process

    def test_a_runner_in_this_process_records_no_image(self):
        self.written()
        self.assertEqual(self.run_grid(runner=agentrun.in_process)["completed"], 14)
        self.assertEqual([env for env in self.envs("Written") if "job" in env], [])

    def test_the_id_of_the_image_is_recorded_when_the_runner_can_give_it(self):
        # executors-P11: the tag moves at every build; the id says which build ran the jobs of the call.
        self.written()
        runner = image_saying()
        runner.image_id = lambda: "sha256:" + "ab" * 32
        self.assertEqual(self.run_grid(runner=runner)["completed"], 14)
        self.assertEqual({env["job"]["image_id"] for env in self.envs("Written")}, {"sha256:" + "ab" * 32})
        self.assertEqual([env["job"]["harness"] for env in self.envs("Written")], [gridrun.harness()] * 4)

    def test_the_container_runner_asks_docker_for_the_id_and_pulls_nothing(self):
        asked = []

        def docker(argv, **options):
            asked.append(argv)
            return mock.Mock(returncode=0, stdout=b"sha256:" + b"cd" * 32 + b"\n")

        with mock.patch.object(agentrun.subprocess, "run", side_effect=docker):
            self.assertEqual(agentrun.docker_runner("some-image:1").image_id(), "sha256:" + "cd" * 32)
            self.assertEqual(agentrun.docker_runner("some-image:1").within(5).image_id(), "sha256:" + "cd" * 32)
        self.assertEqual(asked[0], ["docker", "image", "inspect", "--format", "{{.Id}}", "some-image:1"])
        for answer in (mock.Mock(returncode=1, stdout=b"Error: No such image"), mock.Mock(returncode=0, stdout=b"")):
            with mock.patch.object(agentrun.subprocess, "run", return_value=answer):
                self.assertIsNone(agentrun.image_id("some-image:1"))
        with mock.patch.object(agentrun.subprocess, "run", side_effect=FileNotFoundError(2, "no docker")):
            self.assertIsNone(agentrun.image_id("some-image:1"))


EXITS = "def make_model(lookback, horizon, channels, seed):\n    raise SystemExit(3)\n"
# What only a model the static check let through can do; a library that crashes ends its process the same way.
LEAVES = agentjob.EXAMPLE_MODEL.replace('        return {"epochs": 0}', "        import os\n        os._exit(3)")


class TheModelEndsTheProcess(World):
    """study P5-model-exit-taken-for-container: a model that ends the interpreter itself failed, not its
    container. The harness says on the stream that it is loading the model's file (`agentjob.READY`);
    a process that ends after that word, by itself and without a last one, was ended by the model's code."""

    def model(self, code):
        body = _study.body()
        body["models"].append({"name": "Written", "role": "baseline", "tuning": {"budget_runs": 0},
                               "origin": {"kind": "agent", "file": FILE, "sha256": sha256_bytes(code.encode("utf-8")),
                                          "written_by": "agent:programmer"}})
        directory = self.study(body)
        (directory / FILE).parent.mkdir(parents=True, exist_ok=True)
        (directory / FILE).write_text(code, encoding="utf-8")
        return directory

    def attempts(self, found):
        return [made for made in found["made"] if made["model"] == "Written"]

    def test_an_exit_the_model_asks_for_is_said_on_the_stream_with_its_place(self):
        self.model(EXITS)
        found = self.run_grid(runner=agentrun.in_process)
        self.assertEqual((found["failed"], found["left"], found["runner"]), (4, 0, None))
        self.assertEqual(len(self.attempts(found)), 8)                   # tried twice, like any failure
        self.assertIn("SystemExit at model.py:2", self.attempts(found)[0]["error"])

    def test_and_so_it_is_in_a_process_of_its_own(self):
        self.model(EXITS)
        found = self.run_grid(runner=agentrun.process_runner(timeout_s=120))
        self.assertEqual((found["failed"], found["left"], found["runner"]), (4, 0, None))
        self.assertIn("SystemExit at model.py:2", self.attempts(found)[0]["error"])

    @unittest.skipIf(os.name == "nt", "a process ended by `os._exit`")
    def test_a_process_the_model_ended_without_a_word_is_a_failure_of_the_model(self):
        self.model(LEAVES)
        with mock.patch("auditpapers.design.check_code", return_value=[]):
            found = self.run_grid(runner=agentrun.process_runner(timeout_s=120))
        self.assertEqual((found["completed"], found["failed"], found["left"], found["runner"]), (10, 4, 0, None))
        made = self.attempts(found)
        self.assertEqual(len(made), 8)
        for attempt in made:
            self.assertIn("EndedEarly at model", attempt["error"])
            self.assertIn("exit code 3", attempt["error"])
        self.assertEqual(self.written_states(), ["failed"] * 4)

    @unittest.skipIf(os.name == "nt", "a process ended by `os._exit`")
    def test_the_flow_sends_such_a_model_back_to_the_programmer(self):
        with tempfile.TemporaryDirectory() as folder:
            code, data, out = (Path(folder, name) for name in ("code", "data", "out"))
            for part in (code, data, out):
                part.mkdir()
            (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
            (code / agentjob.MODEL_FILE).write_text(LEAVES, encoding="utf-8")
            values = np.arange(400.0).reshape(200, 2)
            from auditpapers.data.windows import Split, prepare
            split = Split((0, 120), (120, 160), (160, 200))
            agentjob.write_data(data, values, split, 24, 6, 1)
            ready = prepare(values, split, 24, 6)
            feed = agentjob.Feed(ready.inputs(ready.origins("test")), 6)
            self.assertFalse(agentrun.process_runner(timeout_s=120)(code, data, out, feed))
            self.assertTrue(feed.started)
            self.assertIsNone(feed.failed)
            note = agentrun.host_note(out)
            self.assertEqual((note["where"], note["cause"]), ("container", "exit"))     # what the host saw
            failure = agentrun.job_failure(out, feed)
            self.assertIsInstance(failure, agentrun.ModelFailed)
            # The same end with nothing said by the harness first is not known to be the model's.
            self.assertNotIsInstance(agentrun.job_failure(out, agentjob.Feed(ready.inputs(ready.origins("test")), 6)),
                                     agentrun.ModelFailed)
            self.assertNotIsInstance(agentrun.job_failure(out), agentrun.ModelFailed)

    def test_a_process_that_ends_before_the_harness_says_anything_is_not_the_model_s_failure(self):
        # An image without this package, an entry that cannot be started: the process ends by itself too.
        self.written()

        def never_runs_the_harness(code, data, out, talk):
            if not (code / agentjob.MODEL_FILE).exists():
                return agentrun.in_process(code, data, out, talk)
            (code / "run_job.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
            return agentrun.process_runner(timeout_s=120)(code, data, out, talk)

        found = self.run_grid(runner=never_runs_the_harness)
        self.assertEqual(len(self.attempts(found)), 1)
        self.assertEqual((found["completed"], found["failed"], found["left"]), (10, 1, 3))
        self.assertIn("exit code 3", found["runner"])
        self.assertIn("failed in its container", found["runner"])

    def in_a_container_that_ends_with(self, exit_code):
        """The grid, run with the container runner, whose container says it is loading the model's file
        and then ends with ``exit_code`` and no other word (`docker` replaced)."""
        self.written()

        def conversed(argv, talk, **options):
            broken = agentrun._talk(talk, io.BytesIO(), io.BytesIO(agentjob.READY))
            return exit_code, "Terminated", broken, False

        container = agentrun.docker_runner()

        def runner(code, data, out, talk):
            if not (code / agentjob.MODEL_FILE).exists():          # the probe job: this runner can start one
                return agentrun.in_process(code, data, out, talk)
            return container(code, data, out, talk)

        with mock.patch("auditpapers.agentrun._converse", side_effect=conversed), \
                mock.patch("auditpapers.agentrun.subprocess.run",
                           return_value=mock.Mock(returncode=0, stdout=b"false\n", stderr=b"")):
            return self.run_grid(runner=runner)

    def test_a_container_stopped_from_outside_after_the_model_was_loaded_is_not_the_model_s_failure(self):
        # `docker stop`, a machine that shuts down: SIGTERM, and the client ends with 128 + 15. Before, the
        # end counted against the model: 8 attempts, 4 failed runs, and `runner` said nothing.
        found = self.in_a_container_that_ends_with(143)
        made = self.attempts(found)
        self.assertEqual(len(made), 1)                                   # one attempt, and no other job
        self.assertEqual((found["completed"], found["failed"], found["left"]), (10, 1, 3))
        self.assertIn("stopped by signal 15", found["runner"])
        self.assertIn("JobFailed at container", made[0]["error"])
        self.assertEqual(self.written_states(), ["missing", "missing", "missing", "retry"])

    def test_nor_is_an_error_of_docker_s_own_while_the_job_ran(self):
        found = self.in_a_container_that_ends_with(125)
        self.assertEqual(len(self.attempts(found)), 1)
        self.assertEqual((found["failed"], found["left"]), (1, 3))
        self.assertIn("docker lost the container", found["runner"])

    def test_a_container_that_ends_by_itself_after_the_model_was_loaded_is_the_model_s(self):
        # The other side, with the same stand-in: an exit code of the process's own (`os._exit(3)`).
        found = self.in_a_container_that_ends_with(3)
        self.assertEqual(len(self.attempts(found)), 8)
        self.assertEqual((found["failed"], found["left"], found["runner"]), (4, 0, None))
        self.assertIn("EndedEarly at model", self.attempts(found)[0]["error"])

    def test_a_limit_or_a_kill_after_the_model_was_loaded_is_still_not_the_model_s_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            started = agentjob.Feed(np.zeros((1, 2, 1)), 1)
            started.started = True
            for kind in ("time_limit", "killed", "start"):
                agentrun._ended(out, 137, "", "StreamError: the stream ended", account="the host's account", cause=kind)
                self.assertEqual(agentrun.host_note(out)["cause"], kind)
                self.assertNotIsInstance(agentrun.job_failure(out, started), agentrun.ModelFailed, kind)
