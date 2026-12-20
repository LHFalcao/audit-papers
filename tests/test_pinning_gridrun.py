"""Pinning tests (review of 2026-12-14, mut-today-P6): how a job of an agent-written model fails in the grid.

Each test names the mutant of the review it kills. The runners here take the job's stream (`talk`) as
their fourth argument, and the grid asks a probe job first: a runner tells the probe by the model file
it does not have, and lets it through.
"""
import json

from test_gridrun_agent import BREAKS, FILE, World

from auditpapers import agentjob, agentrun


def probe(code) -> bool:
    return not (code / agentjob.MODEL_FILE).exists()


def note(out, said) -> None:
    """The host's note of a failed job, as a runner writes it (`agentrun.NOTE_FILE`)."""
    (out / agentrun.NOTE_FILE).write_text(said, encoding="utf-8")


class TheJob(World):
    def errors(self, runner):
        self.written()
        found = self.run_grid(runner=runner)
        return found, [made for made in found["made"] if made["model"] == "Written"]

    def test_a_file_changed_while_the_grid_runs_is_not_run(self):  # GR08
        directory = self.written()
        calls = []

        def runner(code, data, out, talk):
            if probe(code):
                return agentrun.in_process(code, data, out, talk)
            calls.append(code)
            done = agentrun.in_process(code, data, out, talk)
            (directory / FILE).write_text(BREAKS, encoding="utf-8")    # changed after the grid checked it
            return done

        made = [made for made in self.run_grid(runner=runner)["made"] if made["model"] == "Written"]
        self.assertEqual(made[0]["status"], "completed")
        self.assertEqual(len(calls), 1)
        self.assertGreater(len(made), 1)
        for later in made[1:]:
            self.assertEqual(later["status"], "failed")
            self.assertEqual(later["error"], "GridError: written.py is not the file the protocol pins: it is not run")

    def test_the_retry_of_a_failed_job_starts_from_an_empty_folder(self):  # GR09
        calls = []

        def flaky(code, data, out, talk):
            if probe(code):
                return agentrun.in_process(code, data, out, talk)
            calls.append(code)
            if len(calls) % 2:
                note(out, json.dumps({"error": "Flaky", "where": "model", "message": "once"}))
                return False
            return agentrun.in_process(code, data, out, talk)

        found, made = self.errors(flaky)
        self.assertEqual([entry["status"] for entry in made], ["failed", "completed"] * 4)
        self.assertEqual(made[0]["error"], "GridError: Flaky at model: once")
        self.assertEqual((found["completed"], found["failed"]), (14, 0))

    def test_a_job_that_says_nothing_says_so(self):  # GR16
        found, made = self.errors(lambda code, data, out, talk: probe(code) or False)
        # Not known to be the model's failure: one attempt, and the others wait for another call.
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0]["error"],
                         "ContainerFailed: the job ended without predictions and without saying why")
        self.assertEqual((found["failed"], found["left"]), (1, 3))

    def test_a_note_that_is_not_json_is_said(self):  # GR19
        def runner(code, data, out, talk):
            if probe(code):
                return True
            note(out, "not json")
            return False

        found, made = self.errors(runner)
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0]["error"],
                         "ContainerFailed: JobFailed at container: the host's note of the failure cannot be read")
        self.assertEqual((found["failed"], found["left"]), (1, 3))

    def test_a_note_without_its_fields_is_the_model_s_failure_as_the_docstring_says(self):  # GR18
        # `agentrun.job_failure`: the model's side when `where` is not "container"; an empty note names none.
        def runner(code, data, out, talk):
            if probe(code):
                return True
            note(out, "{}")
            return False

        found, made = self.errors(runner)
        self.assertEqual([entry["error"] for entry in made], ["GridError: JobFailed at ?: "] * 8)
        self.assertEqual(found["failed"], 4)

    def test_a_job_that_says_it_ran_and_left_no_predictions_is_said(self):  # GR11
        found, made = self.errors(lambda code, data, out, talk: True)
        self.assertEqual([entry["error"] for entry in made],
                         ["GridError: the job said it ran and left no predictions"] * 8)
        self.assertEqual(found["failed"], 4)
