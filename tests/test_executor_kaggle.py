"""The Kaggle executor: what is staged, what the bootstrap does there, what is accepted back."""

import json
import os
import shutil
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path

from _util import temp_home

from auditpapers.executors import kaggle
from auditpapers.executors.base import ExecutorError, JobSpec, NotSupported
from auditpapers.hashing import sha256_file

ENTRY = (
    "import os, sys\n"
    "from pathlib import Path\n"
    "data = Path(os.environ['AP_DATA_DIR']) / 'series.txt'\n"
    "values = [float(x) for x in data.read_text().split()]\n"
    "Path('predictions.txt').write_text(' '.join(str(v * int(sys.argv[1])) for v in values))\n"
    "sys.exit(0 if 'fail' not in sys.argv else 3)\n"
)


class Staged(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "code" / "pkg").mkdir(parents=True)
        (self.root / "code" / "train.py").write_text(ENTRY, encoding="utf-8")
        (self.root / "code" / "pkg" / "helper.py").write_text("X = 1\n", encoding="utf-8")
        (self.root / "data").mkdir()
        (self.root / "data" / "series.txt").write_text("1 2 3", encoding="utf-8")
        self.work = self.root / "work"

    def spec(self, **changes):
        base = {"run_id": "run_1", "code_dir": str(self.root / "code"), "entrypoint": "train.py",
                "code_sha256": "c" * 64, "data_dir": str(self.root / "data"),
                "expected_outputs": ("predictions.txt",), "timeout_s": 600, "args": ("2",)}
        base.update(changes)
        return JobSpec(**base)

    def stage(self, key="key-1", **changes):
        return kaggle.stage(self.spec(**changes), key, "some-user", self.work)

    def run_bootstrap(self, staged, *, unpacked=False, tamper=None):
        """Run the generated kernel here, with folders standing for Kaggle's."""
        inputs, out = self.root / "kaggle-input" / "ap-in", self.root / "kaggle-working"
        for folder in (inputs, out):
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True)
        for name in ("code", "data"):
            archive = staged["dataset_dir"] / f"{name}.zip"
            if unpacked:
                with zipfile.ZipFile(archive) as packed:
                    packed.extractall(inputs / name)
            else:
                shutil.copyfile(archive, inputs / archive.name)
        if tamper == "change":
            (inputs / "code" / "train.py").write_text(ENTRY + "# changed on the way\n", encoding="utf-8")
        elif tamper == "add":
            (inputs / "code" / "extra.py").write_text("print('added on the way')\n", encoding="utf-8")
        environment = {"AP_INPUT_DIR": str(inputs.parent), "AP_OUT_DIR": str(out),
                       "AP_JOB_DIR": str(self.root / "job"), "PATH": "", "SYSTEMROOT": ""}
        environment.update({k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ})
        done = subprocess.run([sys.executable, str(staged["kernel_dir"] / "run.py")], env=environment,
                              capture_output=True, text=True, check=False)
        return done, out


class Staging(Staged):
    def test_two_folders_are_written_and_nothing_else_is_needed(self):
        staged = self.stage()
        self.assertEqual(staged["job_id"], "some-user/" + kaggle.slug("key-1"))
        self.assertRegex(kaggle.slug("key-1"), r"^ap-[0-9a-f]{24}$")
        self.assertEqual(sorted(p.name for p in staged["dataset_dir"].iterdir()),
                         ["code.zip", "data.zip", "dataset-metadata.json"])
        self.assertEqual(sorted(p.name for p in staged["kernel_dir"].iterdir()),
                         ["kernel-metadata.json", "run.py"])
        with zipfile.ZipFile(staged["dataset_dir"] / "code.zip") as packed:
            self.assertEqual(sorted(packed.namelist()), ["pkg/helper.py", "train.py"])
        kernel = json.loads((staged["kernel_dir"] / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.assertEqual((kernel["id"], kernel["title"], kernel["code_file"], kernel["kernel_type"]),
                         (staged["job_id"], kaggle.slug("key-1"), "run.py", "script"))
        self.assertEqual((kernel["is_private"], kernel["enable_internet"], kernel["enable_gpu"]),
                         (True, False, False))
        self.assertEqual(kernel["dataset_sources"], [staged["job_id"] + "-in"])
        self.assertNotIn("machine_shape", kernel)
        dataset = json.loads((staged["dataset_dir"] / "dataset-metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(dataset["id"], staged["job_id"] + "-in")

    def test_the_same_files_give_the_same_archives(self):
        first = dict(self.stage()["manifest"]["inputs"])
        again = dict(self.stage()["manifest"]["inputs"])
        self.assertEqual(first, again)
        (self.root / "code" / "pkg" / "helper.py").write_text("X = 2\n", encoding="utf-8")
        changed = self.stage()["manifest"]["inputs"]
        self.assertNotEqual(first["code.zip"], changed["code.zip"])
        self.assertEqual(first["data.zip"], changed["data.zip"])

    def test_a_gpu_job_asks_for_the_t4(self):
        kernel = json.loads((self.stage(gpu=True)["kernel_dir"] / "kernel-metadata.json").read_text("utf-8"))
        self.assertEqual((kernel["enable_gpu"], kernel["machine_shape"]), (True, "NvidiaTeslaT4"))

    def test_a_username_that_could_not_be_one_is_refused(self):
        for bad in ("Some User", "../x", "", "a"):
            with self.assertRaises(ExecutorError):
                kaggle.stage(self.spec(), "key-1", bad, self.work)

    def test_values_enter_the_bootstrap_as_data(self):
        text = kaggle.bootstrap('x.py"; import os; os.system("id")', ("a'b",), {"code": {}, "data": {}})
        compile(text, "run.py", "exec")
        self.assertIn(json.dumps('x.py"; import os; os.system("id")'), text)
        self.assertNotIn("__ENTRY__", text)


class Bootstrap(Staged):
    def test_it_runs_the_entry_point_and_records_what_it_left(self):
        staged = self.stage()
        done, out = self.run_bootstrap(staged)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((out / "predictions.txt").read_text(encoding="utf-8"), "2.0 4.0 6.0")
        report = json.loads((out / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
        self.assertEqual((report["exit_code"], report["inputs"]["code"]),
                         (0, "archive, 2 file(s), every hash checked"))
        self.assertEqual(report["outputs"], {"predictions.txt": sha256_file(out / "predictions.txt")})
        collected = kaggle.validate_return(self.work / kaggle.slug("key-1"), out)
        self.assertEqual([item.name for item in collected], ["predictions.txt"])

    def test_inputs_unpacked_by_the_platform_are_used_and_said_to_be_unchecked(self):
        done, out = self.run_bootstrap(self.stage(), unpacked=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        report = json.loads((out / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
        self.assertEqual(report["inputs"]["data"], "folder unpacked by the platform, 1 file(s), every hash checked")

    def test_a_file_changed_or_added_among_unpacked_inputs_stops_the_job(self):
        staged = self.stage()
        for tamper in ("change", "add"):
            done, out = self.run_bootstrap(staged, unpacked=True, tamper=tamper)
            self.assertEqual(done.returncode, 70, tamper)
            report = json.loads((out / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
            self.assertIn("code is not what was staged", report["error"])

    def test_an_archive_that_is_not_the_staged_one_stops_the_job(self):
        staged = self.stage()
        with zipfile.ZipFile(staged["dataset_dir"] / "code.zip", "a") as packed:
            packed.writestr("extra.py", "print('added on the way')\n")
        done, out = self.run_bootstrap(staged)
        self.assertEqual(done.returncode, 70)
        with self.assertRaisesRegex(ExecutorError, "reported a failure"):
            kaggle.validate_return(self.work / kaggle.slug("key-1"), out)

    def test_a_failing_entry_point_is_reported_as_a_failure(self):
        done, out = self.run_bootstrap(self.stage(args=("2", "fail")))
        self.assertEqual(done.returncode, 3)
        with self.assertRaisesRegex(ExecutorError, "exit code 3"):
            kaggle.validate_return(self.work / kaggle.slug("key-1"), out)


class Returned(Staged):
    def setUp(self):
        super().setUp()
        self.staged = self.stage()
        _, self.out = self.run_bootstrap(self.staged)
        self.base = self.work / kaggle.slug("key-1")

    def test_a_file_changed_on_the_way_back_is_refused(self):
        (self.out / "predictions.txt").write_text("2.0 4.0 6.1", encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "hash changed"):
            kaggle.validate_return(self.base, self.out)

    def test_a_file_that_did_not_come_back_or_a_declared_output_never_written_is_refused(self):
        (self.out / "predictions.txt").unlink()
        with self.assertRaisesRegex(ExecutorError, "did not come back"):
            kaggle.validate_return(self.base, self.out)
        other = kaggle.stage(self.spec(expected_outputs=("predictions.txt", "model.bin")), "key-2", "some-user",
                             self.work)
        _, out = self.run_bootstrap(other)
        with self.assertRaisesRegex(ExecutorError, "missing outputs: model.bin"):
            kaggle.validate_return(self.work / kaggle.slug("key-2"), out)

    def test_a_file_the_job_never_recorded_is_not_an_output(self):
        (self.out / "ap-log.txt").write_text("added by the platform", encoding="utf-8")
        self.assertEqual([item.name for item in kaggle.validate_return(self.base, self.out)], ["predictions.txt"])

    def test_no_return_file_is_no_return(self):
        (self.out / kaggle.RETURN_FILE).unlink()
        with self.assertRaisesRegex(ExecutorError, "cannot be read"):
            kaggle.validate_return(self.base, self.out)


class Program(Staged):
    """The calls to the `kaggle` program, against a stand-in that remembers them."""

    def executor(self, answers=None):
        self.calls = []
        answers = answers or {}

        def run(args):
            self.calls.append(args)
            return answers.get(tuple(args[:2]), (0, "ok"))
        return kaggle.KaggleExecutor("some-user", self.work, run=run)

    def test_submit_uploads_the_inputs_then_pushes_and_is_not_repeated(self):
        executor = self.executor()
        job = executor.submit(self.spec(), "key-1")
        self.assertEqual(job, "some-user/" + kaggle.slug("key-1"))
        self.assertEqual([call[:2] for call in self.calls], [["datasets", "create"], ["kernels", "push"]])
        self.assertEqual(self.calls[1][-2:], ["-t", "600"])
        self.assertNotIn("--accelerator", self.calls[1])
        self.assertEqual(executor.submit(self.spec(), "key-1"), job)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(executor.find("key-1"), job)
        self.assertIsNone(executor.find("another-key"))

    def test_a_gpu_job_names_the_accelerator(self):
        executor = self.executor()
        executor.submit(self.spec(gpu=True), "key-1")
        self.assertEqual(self.calls[1][-2:], ["--accelerator", "NvidiaTeslaT4"])

    def test_a_failed_upload_or_push_is_an_error_and_leaves_no_record(self):
        for failing in (("datasets", "create"), ("kernels", "push")):
            executor = self.executor({failing: (1, "401 Unauthorized")})
            with self.assertRaisesRegex(ExecutorError, "401"):
                executor.submit(self.spec(), "key-1")
            self.assertIsNone(executor.find("key-1"))

    def test_the_state_is_read_from_what_the_program_says(self):
        said = {"completed": 'has status "KernelWorkerStatus.COMPLETE"', "failed": 'has status "ERROR"',
                "running": "has status RUNNING", "queued": "has status QUEUED",
                "cancelled": "has status CANCEL_ACKNOWLEDGED"}
        for state, text in said.items():
            executor = self.executor({("kernels", "status"): (0, "some-user/x " + text)})
            self.assertEqual(executor.status("some-user/x").state, state)
        for answer in ((0, "something new"), (1, "404 Not Found: no complete record")):
            with self.assertRaises(ExecutorError):
                self.executor({("kernels", "status"): answer}).status("some-user/x")

    def test_collect_checks_what_came_back_and_cancel_is_not_offered(self):
        staged = self.stage()
        _, out = self.run_bootstrap(staged)
        executor = self.executor()
        destination = self.root / "returned"
        shutil.copytree(out, destination)
        collected = executor.collect(staged["job_id"], destination)
        self.assertEqual(self.calls[0][:3], ["kernels", "output", staged["job_id"]])
        self.assertEqual([item.name for item in collected], ["predictions.txt"])
        with self.assertRaises(NotSupported):
            executor.cancel(staged["job_id"])

    def test_a_signed_address_in_an_error_is_not_repeated(self):
        long = "3n-bDnEQStaR_2sy0ReaTKMQ4hIiWoaLHSiYwKm4aZ5YzVHk2rz0o2obevydR715ZiXAcdRKZa"
        executor = self.executor({("kernels", "output"): (1, f"GET /x/{long}/AP_RETURN.json (Caused by SSLError)")})
        with self.assertRaises(ExecutorError) as failed:
            executor.collect("some-user/x", self.root / "returned")
        self.assertNotIn(long, str(failed.exception))
        self.assertIn("SSLError", str(failed.exception))

    def test_the_program_is_started_with_a_short_list_of_variables(self):
        self.assertIn(kaggle.TOKEN_ENV, kaggle._PASSED_ON)
        for absent in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AUDITPAPERS_SESSION_TICKET", "OPENALEX_API_KEY"):
            self.assertNotIn(absent, kaggle._PASSED_ON)
        self.assertIn("NOT VERIFIED: a training job", kaggle.__doc__)


if __name__ == "__main__":
    unittest.main()
