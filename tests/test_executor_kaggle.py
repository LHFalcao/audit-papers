"""The Kaggle executor: what is staged, what the bootstrap does there, what is accepted back."""

import json
import os
import shutil
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path
from unittest import mock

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


def _link(test: unittest.TestCase, link: Path, target: Path) -> None:
    """A symbolic link, or a skip where the system lets no one make one (Windows without the right)."""
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as error:
        test.skipTest(f"no symbolic links on this system: {error}")


# What Kaggle CLI 2.2.5 prints, as read in its source (kaggle/api/kaggle_api_extended.py); never seen.
IN_USE = 'Dataset creation error: The requested slug "{}" is already in use by a dataset. Please choose another slug.'
DENIED = ("Cannot access kernel '{}' (Permission 'kernels.get' was denied). The most likely cause is a wrong "
          "kernel slug.")
# What a call of the program does instead of its usual answer: (answer, done). An answer of
# None is no answer in time; ``done`` says whether Kaggle did what was asked all the same.
NO_ANSWER, LOST = (None, False), (None, True)


class Account:
    """Stands for the `kaggle` program and the account behind it.

    It answers as Kaggle CLI 2.2.5 does, as read in its source: a `datasets create` of a
    slug the account already has is refused with exit code 0, and `kernels status` of a
    kernel it lacks answers ``missing``. ``trouble`` lists, per command (create, push,
    status), what its next calls do instead. ``marked`` says, call by call, whether
    ``record`` existed before it.
    """

    def __init__(self, record: Path, trouble=None, missing=(1, "404 Client Error: Not Found")):
        self.record, self.missing = record, missing
        self.trouble = {command: list(answers) for command, answers in (trouble or {}).items()}
        self.datasets, self.kernels, self.calls, self.marked = {}, set(), [], []

    def __call__(self, args):
        command = args[1]
        self.calls.append(command)
        self.marked.append(self.record.is_file())
        if not self.trouble.get(command):
            return self.answer(command, args)
        given, done = self.trouble[command].pop(0)
        if done:
            self.answer(command, args)
        if given is None:
            raise ExecutorError("the kaggle program did not answer within 900 s")
        return given

    def answer(self, command, args):
        if command == "status":
            return (0, f'{args[2]} has status "KernelWorkerStatus.RUNNING"') if args[2] in self.kernels else self.missing
        folder = Path(args[3])
        if command == "create":
            name = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf-8"))["id"]
            if name in self.datasets:
                return 0, IN_USE.format(name.split("/")[1])
            self.datasets[name] = {path.name: sha256_file(path) for path in sorted(folder.glob("*.zip"))}
            return 0, "Your private Dataset is being created. Please check progress at https://example.org/x"
        self.kernels.add(json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))["id"])
        return 0, "Kernel version 1 successfully pushed.  Please check progress at https://example.org/y"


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

    def test_the_archives_do_not_depend_on_the_system_that_staged_them(self):
        """Final review R-0168: an entry took the creating system of the machine, so Windows gave other bytes."""
        staged = self.stage()
        for name in ("code.zip", "data.zip"):
            with zipfile.ZipFile(staged["dataset_dir"] / name) as packed:
                for info in packed.infolist():
                    with self.subTest(name=name, entry=info.filename):
                        self.assertEqual((info.create_system, info.external_attr >> 16), (3, 0o100644))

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

    def test_inputs_that_cannot_be_unpacked_are_reported_as_a_failure_with_their_trace(self):
        """Final review R-0566: an archive that was not a zip ended the script before its report was written."""
        staged = self.stage()
        (staged["dataset_dir"] / "data.zip").write_bytes(b"damaged on the way")
        done, out = self.run_bootstrap(staged)
        self.assertEqual(done.returncode, 70)
        self.assertIn("Traceback", done.stderr)
        report = json.loads((out / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
        self.assertIn("BadZipFile", report["error"])
        with self.assertRaisesRegex(ExecutorError, "reported a failure: exit code 70.*BadZipFile"):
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

    def test_a_report_that_is_not_the_report_the_job_writes_is_refused_in_words(self):
        """Sweep S-085: a report holding a list, or outputs that are a list, ended in AttributeError."""
        path = self.out / kaggle.RETURN_FILE
        report = json.loads(path.read_text(encoding="utf-8"))
        for crafted in ([], "text", {**report, "outputs": ["predictions.txt"]}):
            with self.subTest(crafted=type(crafted).__name__):
                path.write_text(json.dumps(crafted), encoding="utf-8")
                with self.assertRaisesRegex(ExecutorError, "cannot be read"):
                    kaggle.validate_return(self.base, self.out)

    def test_a_file_the_job_never_recorded_is_not_an_output(self):
        (self.out / "ap-log.txt").write_text("added by the platform", encoding="utf-8")
        self.assertEqual([item.name for item in kaggle.validate_return(self.base, self.out)], ["predictions.txt"])

    def test_no_return_file_is_no_return(self):
        (self.out / kaggle.RETURN_FILE).unlink()
        with self.assertRaisesRegex(ExecutorError, "cannot be read"):
            kaggle.validate_return(self.base, self.out)

    def report(self, **outputs):
        """Rewrite the job's report as a crafted return would, with these outputs added."""
        path = self.out / kaggle.RETURN_FILE
        report = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**report, "outputs": {**report["outputs"], **outputs}}), encoding="utf-8")

    def test_a_name_that_leads_out_of_the_return_is_refused(self):
        outside = self.root / "elsewhere"
        outside.mkdir()
        (outside / "predictions.txt").write_text("2.0 4.0 6.0", encoding="utf-8")
        digest = sha256_file(outside / "predictions.txt")
        for name in ((outside / "predictions.txt").as_posix(), "../elsewhere/predictions.txt"):
            with self.subTest(name):
                self.report(**{name: digest})
                with self.assertRaisesRegex(ExecutorError, "outside itself"):
                    kaggle.validate_return(self.base, self.out)
                _, self.out = self.run_bootstrap(self.staged)

    def test_a_name_that_cannot_be_a_file_is_refused_and_is_no_crash(self):
        for name in ("a\x00b", "x" * 300):
            with self.subTest(name[:8]):
                _, self.out = self.run_bootstrap(self.staged)
                self.report(**{name: "0" * 64})
                with self.assertRaisesRegex(ExecutorError, "cannot be a file of the job"):
                    kaggle.validate_return(self.base, self.out)

    def test_a_link_in_the_return_is_refused_and_a_plain_sub_folder_is_not(self):
        outside = self.root / "elsewhere"
        outside.mkdir()
        (outside / "predictions.txt").write_bytes((self.out / "predictions.txt").read_bytes())
        (self.out / "logs").mkdir()
        (self.out / "logs" / "train.txt").write_text("epoch 1", encoding="utf-8")
        self.report(**{"logs/train.txt": sha256_file(self.out / "logs" / "train.txt")})
        self.assertEqual([item.name for item in kaggle.validate_return(self.base, self.out)],
                         ["logs/train.txt", "predictions.txt"])
        (self.out / "predictions.txt").unlink()
        _link(self, self.out / "predictions.txt", outside / "predictions.txt")
        with self.assertRaisesRegex(ExecutorError, "link"):
            kaggle.validate_return(self.base, self.out)
        (self.out / "predictions.txt").unlink()
        shutil.copyfile(outside / "predictions.txt", self.out / "predictions.txt")
        _link(self, self.out / "linked", outside)
        self.report(**{"linked/predictions.txt": sha256_file(outside / "predictions.txt")})
        with self.assertRaisesRegex(ExecutorError, "link"):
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

    def account(self, **kwargs) -> tuple[Account, kaggle.KaggleExecutor]:
        account = Account(kaggle.send_record(self.work, "key-1"), **kwargs)
        return account, kaggle.KaggleExecutor("some-user", self.work, run=account)

    def sent(self) -> dict | None:
        """The record of the send under key-1, or None."""
        path = kaggle.send_record(self.work, "key-1")
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def test_a_failed_upload_or_push_is_an_error_and_no_job_is_found(self):
        for failing, state in (("create", "upload refused"), ("push", "pushing")):
            with self.subTest(failing):
                shutil.rmtree(self.work, ignore_errors=True)
                _, executor = self.account(trouble={failing: [((1, "401 Client Error: Unauthorized"), False)]})
                with self.assertRaisesRegex(ExecutorError, "401"):
                    executor.submit(self.spec(), "key-1")
                self.assertIsNone(executor.find("key-1"))
                self.assertEqual(self.sent()["state"], state)

    def test_a_program_that_does_not_answer_in_time_is_an_error_not_a_traceback(self):
        with mock.patch("shutil.which", return_value="kaggle"), \
                mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(["kaggle"], 900)), \
                self.assertRaisesRegex(ExecutorError, "did not answer within 900 s"):
            kaggle.KaggleExecutor._program(["kernels", "push", "-p", "somewhere"])

    def test_a_push_that_reached_kaggle_without_an_answer_is_adopted_and_not_sent_again(self):
        job = "some-user/" + kaggle.slug("key-1")
        for trouble in (LOST, ((1, "502 Bad Gateway"), True)):
            with self.subTest(trouble):
                shutil.rmtree(self.work, ignore_errors=True)
                account, executor = self.account(trouble={"push": [trouble]})
                with self.assertRaises(ExecutorError):
                    executor.submit(self.spec(), "key-1")
                self.assertTrue(account.marked[0], "the send is recorded before the first remote call")
                self.assertEqual(executor.find("key-1"), job)
                self.assertEqual(executor.submit(self.spec(), "key-1"), job)
                self.assertEqual(account.calls, ["create", "push", "status"])

    def test_a_push_kaggle_never_got_is_sent_again_without_a_second_upload(self):
        account, executor = self.account(trouble={"push": [((1, "502 Bad Gateway"), False)]})
        with self.assertRaisesRegex(ExecutorError, "could not be pushed"):
            executor.submit(self.spec(), "key-1")
        self.assertIsNone(executor.find("key-1"))
        helper = self.root / "code" / "pkg" / "helper.py"
        helper.write_text("X = 2\n", encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "other inputs"):
            executor.submit(self.spec(), "key-1")
        helper.write_text("X = 1\n", encoding="utf-8")
        job = executor.submit(self.spec(), "key-1")
        self.assertEqual(job, "some-user/" + kaggle.slug("key-1"))
        self.assertEqual((account.calls.count("create"), account.calls.count("push")), (1, 2))
        self.assertEqual(account.kernels, {job})
        self.assertEqual(executor.find("key-1"), job)

    def test_nothing_is_sent_again_while_kaggle_does_not_say_whether_it_has_the_kernel(self):
        job = "some-user/" + kaggle.slug("key-1")
        for missing in ((1, "SSLError: certificate verify failed"), (0, "some words never seen"),
                        (1, DENIED.format(job))):
            with self.subTest(missing):
                shutil.rmtree(self.work, ignore_errors=True)
                account, executor = self.account(trouble={"push": [((1, "502 Bad Gateway"), False)]},
                                                 missing=missing)
                with self.assertRaises(ExecutorError):
                    executor.submit(self.spec(), "key-1")
                with self.assertRaisesRegex(ExecutorError, "does not say") as asked:
                    executor.find("key-1")
                for advice in ("if it has none", "another key", f"{job}-in"):
                    self.assertIn(advice, str(asked.exception))
                with self.assertRaisesRegex(ExecutorError, "does not say"):
                    executor.submit(self.spec(), "key-1")
                self.assertEqual((account.calls.count("create"), account.calls.count("push")), (1, 1))

    def test_a_404_in_the_name_of_the_kernel_is_not_kaggle_saying_it_has_none(self):
        """Final review R-0573: "404" was looked for in all that was printed, the kernel's quoted name too,
        so a denied answer about a kernel whose name held it was read as "absent" and the kernel pushed again."""
        with_404 = next(key for key in (f"key-{n}" for n in range(10_000)) if "404" in kaggle.slug(key))
        for username, key in (("some-user", with_404), ("team-404", "key-1")):
            job = f"{username}/{kaggle.slug(key)}"
            with self.subTest(job):
                shutil.rmtree(self.work, ignore_errors=True)
                account = Account(kaggle.send_record(self.work, key), missing=(1, DENIED.format(job)),
                                  trouble={"push": [((1, "502 Bad Gateway"), False)]})
                executor = kaggle.KaggleExecutor(username, self.work, run=account)
                with self.assertRaises(ExecutorError):
                    executor.submit(self.spec(), key)
                with self.assertRaisesRegex(ExecutorError, "does not say"):
                    executor.submit(self.spec(), key)
                self.assertEqual(account.calls.count("push"), 1)

    def test_an_upload_that_got_no_answer_is_asked_again_and_taken_as_up_if_it_went(self):
        for trouble in (NO_ANSWER, LOST):
            with self.subTest(trouble):
                shutil.rmtree(self.work, ignore_errors=True)
                account, executor = self.account(trouble={"create": [trouble]})
                with self.assertRaisesRegex(ExecutorError, "did not answer"):
                    executor.submit(self.spec(), "key-1")
                self.assertIsNone(executor.find("key-1"))
                self.assertEqual(self.sent()["state"], "uploading")
                job = executor.submit(self.spec(), "key-1")
                self.assertEqual(account.calls, ["create", "create", "push"])
                self.assertEqual(account.datasets[job + "-in"], self.sent()["inputs"])
                self.assertEqual(account.kernels, {job})

    def test_other_inputs_after_an_upload_that_got_no_answer_are_refused_before_any_call(self):
        account, executor = self.account(trouble={"create": [LOST]})
        with self.assertRaises(ExecutorError):
            executor.submit(self.spec(), "key-1")
        first = self.sent()
        (self.root / "code" / "pkg" / "helper.py").write_text("X = 2\n", encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "other inputs.*another key"):
            executor.submit(self.spec(), "key-1")
        self.assertEqual(account.calls, ["create"])
        self.assertEqual(self.sent(), first)
        self.assertEqual(account.datasets["some-user/" + kaggle.slug("key-1") + "-in"], first["inputs"])
        self.assertEqual(account.kernels, set())

    def test_a_refusal_printed_with_exit_code_0_is_a_failed_upload_or_push(self):
        account, executor = self.account(trouble={
            "create": [((0, "Dataset creation error: the dataset could not be created"), False)],
            "push": [((0, "Kernel push error: the notebook could not be saved"), False)]})
        with self.assertRaisesRegex(ExecutorError, "could not be uploaded: Dataset creation error"):
            executor.submit(self.spec(), "key-1")
        self.assertEqual(self.sent()["state"], "upload refused")
        with self.assertRaisesRegex(ExecutorError, "could not be pushed: Kernel push error"):
            executor.submit(self.spec(), "key-1")
        self.assertEqual(self.sent()["state"], "push refused")
        self.assertIsNone(executor.find("key-1"))
        job = executor.submit(self.spec(), "key-1")
        self.assertEqual(account.calls, ["create", "create", "push", "push"])
        self.assertEqual(account.kernels, {job})

    def test_a_dataset_kaggle_had_before_any_send_recorded_here_is_not_taken_for_these_inputs(self):
        account, executor = self.account()
        account.datasets["some-user/" + kaggle.slug("key-1") + "-in"] = {"code.zip": "0" * 64, "data.zip": "0" * 64}
        for _ in range(2):
            with self.assertRaisesRegex(ExecutorError, "already has the dataset.*another key"):
                executor.submit(self.spec(), "key-1")
            self.assertIsNone(self.sent())
        self.assertEqual(account.calls, ["create", "create"])
        self.assertEqual(account.kernels, set())

    def test_the_record_of_a_send_outlives_a_staging_that_failed(self):
        account, executor = self.account(trouble={"push": [((1, "502 Bad Gateway"), False)]})
        with self.assertRaisesRegex(ExecutorError, "could not be pushed"):
            executor.submit(self.spec(), "key-1")
        before = self.sent()
        with mock.patch.object(kaggle, "_zip_folder", side_effect=OSError(28, "No space left on device")), \
                self.assertRaisesRegex(ExecutorError, "could not be staged.*No space left"):
            executor.submit(self.spec(), "key-1")
        self.assertEqual(self.sent(), before)
        job = executor.submit(self.spec(), "key-1")
        self.assertEqual(account.calls, ["create", "push", "status", "status", "push"])
        self.assertEqual(account.kernels, {job})

    def test_an_upload_refused_twice_says_what_kaggle_said_and_keeps_the_key(self):
        account, executor = self.account(trouble={"create": [((1, "401 Client Error: Unauthorized"), False)] * 2})
        for _ in range(2):
            with self.assertRaises(ExecutorError) as refused:
                executor.submit(self.spec(), "key-1")
            self.assertEqual(str(refused.exception), "the inputs could not be uploaded: 401 Client Error: Unauthorized")
        job = executor.submit(self.spec(), "key-1")
        self.assertEqual(account.calls, ["create", "create", "create", "push"])
        self.assertEqual(account.kernels, {job})

    def test_the_state_is_read_from_what_the_program_says(self):
        said = {"completed": 'has status "KernelWorkerStatus.COMPLETE"', "failed": 'has status "ERROR"',
                "running": "has status RUNNING", "queued": "has status QUEUED",
                "cancelled": "has status CANCEL_ACKNOWLEDGED"}
        for state, text in said.items():
            executor = self.executor({("kernels", "status"): (0, "some-user/x " + text)})
            self.assertEqual(executor.status("some-user/x").state, state)
        # Sweep S-084: the state was the first known word anywhere in the text, the account's name
        # in the kernel's slug and a warning on standard error included.
        for slug in ("terror-lab/x", "complete-ts/x", "some-user/ap-error-run"):
            printed = f'{slug} has status "KernelWorkerStatus.RUNNING"\nWarning: an error of the cache was ignored'
            executor = self.executor({("kernels", "status"): (0, printed)})
            self.assertEqual(executor.status(slug).state, "running", slug)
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
