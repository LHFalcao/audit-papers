import json
import os
import shutil
import subprocess
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import PROTOCOL_DIR, ROOT, temp_home

from auditpapers import rubric
from auditpapers.data import fetch
from auditpapers.executors import apuana, kaggle, local_docker, manual
from auditpapers.executors.base import ExecutorError, JobSpec
from auditpapers.hashing import sha256_file


def _code_dir(tmp) -> Path:
    code = Path(tmp) / "code"
    code.mkdir()
    (code / "train.py").write_text("print('hello')\n", encoding="utf-8")
    return code


def _spec(code: Path, **kwargs) -> JobSpec:
    return JobSpec(run_id="run_0123456789", code_dir=str(code), entrypoint="train.py", code_sha256="c" * 64,
                   expected_outputs=("predictions.parquet",), **kwargs)


class DockerCommand(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.tmp = Path(self._tmp.name)
        self.command = local_docker.build_command(_spec(_code_dir(self.tmp), data_dir=str(self.tmp)),
                                                  self.tmp / "out", "k" * 40)

    def tearDown(self):
        self._tmp.cleanup()

    def _value(self, flag):
        return [self.command[i + 1] for i, part in enumerate(self.command) if part == flag]

    def test_a_missing_image_is_never_fetched(self):
        """Sweep S-087: with Docker's default a missing image is pulled from a registry and run."""
        self.assertEqual(self._value("--pull"), ["never"])
        self.assertLess(self.command.index("--pull"), self.command.index("--network"))

    def test_no_network_no_privileges_non_root_read_only(self):
        self.assertEqual(self._value("--network"), ["none"])
        self.assertEqual(self._value("--cap-drop"), ["ALL"])
        self.assertEqual(self._value("--security-opt"), ["no-new-privileges"])
        self.assertEqual(self._value("--user"), ["65534:65534"])
        self.assertIn("--read-only", self.command)
        self.assertNotIn("--privileged", self.command)

    def test_docker_client_can_launch_on_the_host(self):
        with mock.patch("subprocess.run") as launch:
            launch.return_value.stderr = ""
            launch.return_value.returncode = 0
            with mock.patch("shutil.which", return_value="docker"):
                executor = local_docker.LocalDockerExecutor(self.tmp)
            executor.submit(_spec(self.tmp / "code"), "launch-test")
            self.assertNotEqual(launch.call_args_list[0].kwargs.get("env"), {})

    def test_stderr_keeps_both_the_start_marker_and_the_diagnostic(self):
        with mock.patch("shutil.which", return_value="docker"), mock.patch("subprocess.run") as launch:
            launch.return_value.stderr = "started\n" + "x" * 25000 + "\nend"
            launch.return_value.returncode = 1
            executor = local_docker.LocalDockerExecutor(self.tmp)
            key = executor.submit(_spec(self.tmp / "code"), "log-test")
            log = (executor._dir(key) / "stderr.txt").read_text(encoding="utf-8")
        self.assertTrue(log.startswith("started\n"))
        self.assertTrue(log.endswith("end"))

    def test_interrupted_client_cannot_submit_a_second_job_for_the_same_key(self):
        with mock.patch("shutil.which", return_value="docker"), mock.patch("subprocess.run") as launch:
            executor = local_docker.LocalDockerExecutor(self.tmp)
            spec = _spec(self.tmp / "code")
            launch.side_effect = KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                executor.submit(spec, "original")
            self.assertEqual(executor.find("original"), "original")
            self.assertEqual(executor.submit(spec, "original"), "original")
            self.assertEqual(launch.call_count, 1)

    def test_confirmed_cancel_survives_the_submitter_recording_its_exit(self):
        with mock.patch("shutil.which", return_value="docker"):
            executor = local_docker.LocalDockerExecutor(self.tmp)
        def complete(args, **kwargs):
            if args[1] == "run":
                executor.cancel("cancel-test")
                return subprocess.CompletedProcess(args, 137, "", "")
            return subprocess.CompletedProcess(args, 0, "", "")
        with mock.patch("subprocess.run", side_effect=complete):
            key = executor.submit(_spec(self.tmp / "code"), "cancel-test")
            self.assertEqual(executor.status(key).state, "cancelled")

    def test_keys_with_the_same_prefix_have_distinct_jobs(self):
        prefix = "a" * 40
        with mock.patch("shutil.which", return_value="docker"):
            executor = local_docker.LocalDockerExecutor(self.tmp)
            self.assertNotEqual(executor._dir(prefix + "1"), executor._dir(prefix + "2"))

    @unittest.skipIf(os.name == "nt", "POSIX mount permissions")
    def test_output_allows_the_container_user_inside_a_private_job_directory(self):
        with mock.patch("shutil.which", return_value="docker"), mock.patch("subprocess.run") as launch:
            launch.return_value.stderr = ""
            launch.return_value.returncode = 0
            executor = local_docker.LocalDockerExecutor(self.tmp)
            key = executor.submit(_spec(self.tmp / "code"), "mode-test")
            job_dir = executor._dir(key)
            self.assertEqual(job_dir.stat().st_mode & 0o077, 0)
            self.assertEqual((job_dir / "out").stat().st_mode & 0o007, 0o007)

    def test_collection_refuses_a_link_before_copying_outputs(self):
        with mock.patch("shutil.which", return_value="docker"):
            executor = local_docker.LocalDockerExecutor(self.tmp)
        output = executor._dir("collection") / "out"
        output.mkdir(parents=True)
        (output / "sample.txt").write_text("fixture", encoding="utf-8")
        with mock.patch.object(Path, "is_symlink", return_value=True), self.assertRaises(ExecutorError):
            executor.collect("collection", self.tmp / "collected")
        self.assertFalse((self.tmp / "collected" / "sample.txt").exists())

    def test_resource_limits(self):
        self.assertEqual(self._value("--memory"), ["2048m"])
        self.assertEqual(self._value("--memory-swap"), ["2048m"])
        self.assertEqual(self._value("--pids-limit"), ["256"])
        self.assertEqual(self._value("--cpus"), ["1.0"])

    def test_only_the_output_directory_is_writable(self):
        volumes = self._value("--volume")
        self.assertEqual(len(volumes), 3)
        self.assertEqual([v.rsplit(":", 1)[1] for v in volumes], ["ro", "rw", "ro"])
        self.assertTrue(volumes[1].endswith(":/work/out:rw"))
        self.assertFalse(any("docker.sock" in v for v in volumes))

    def test_host_environment_is_not_forwarded(self):
        forwarded = self._value("--env")
        self.assertEqual(forwarded, ["PYTHONDONTWRITEBYTECODE=1", "HOME=/tmp"])
        self.assertNotIn("--env-file", self.command)


def _docker_ready() -> bool:
    """True when the docker CLI exists and its daemon answers (Docker Desktop may be closed)."""
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=60, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


STARTED = "sandbox-script-started"
# Printed by every script that is expected to be stopped. A run that "failed" without this line
# never started the script, so it proves nothing about the sandbox.
MARK = f"import sys\nprint({STARTED!r}, file=sys.stderr, flush=True)\n"


@unittest.skipUnless(_docker_ready(), "docker is not installed or its daemon is not running: sandbox tests not run")
class DockerSandbox(unittest.TestCase):
    """E3-05. These need a running Docker daemon; elsewhere they are skipped, never passed."""

    def setUp(self):
        self._tmp = temp_home()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, body: str, **limits) -> tuple[str, Path]:
        code = self.tmp / "code"
        code.mkdir(parents=True)
        (code / "train.py").write_text(body, encoding="utf-8")
        executor = local_docker.LocalDockerExecutor(self.tmp / "work")
        job = executor.submit(JobSpec(run_id="r", code_dir=str(code), entrypoint="train.py", code_sha256="c" * 64,
                                      **{"timeout_s": 120, **limits}),
                              "sandbox-test-" + sha256_file(code / "train.py")[:16])
        self.stderr = (executor._dir(job) / "stderr.txt")
        return executor.status(job).state, code

    def _stderr(self) -> str:
        return self.stderr.read_text(encoding="utf-8") if self.stderr.exists() else ""

    def _detail(self) -> str:
        """End of the container's stderr, so a failure in CI says why."""
        return self._stderr()[-2000:] or "(no stderr captured)"

    def _assert_stopped(self, state: str) -> None:
        self.assertEqual(state, "failed", self._detail())
        # Search the whole stderr: the marker is its first line and a traceback can be long.
        self.assertIn(STARTED, self._stderr(),
                      "the script never started: the failure is not the sandbox's doing\n" + self._detail())

    def test_network_is_unreachable(self):
        state, _ = self._run(MARK + "import urllib.request\nurllib.request.urlopen('https://example.org', timeout=5)\n")
        self._assert_stopped(state)

    def test_code_directory_is_read_only(self):
        body = MARK + "open('/work/code/train.py', 'a').write('appended by the experiment')\n"
        state, code = self._run(body)
        self._assert_stopped(state)
        # Compare with the original text: the script itself contains the string it tries to append.
        self.assertEqual((code / "train.py").read_text(encoding="utf-8"), body)

    def test_host_secrets_are_not_visible(self):
        # The image defines variables of its own (the official Python image sets GPG_KEY), so the
        # check is on names that could only come from the host.
        names = ("AUDITPAPERS_SENTINEL_TOKEN", "GITHUB_TOKEN", "KAGGLE_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
        script = f"import os, sys\nsys.exit(1 if any(n in os.environ for n in {names!r}) else 0)\n"
        with mock.patch.dict(os.environ, {"AUDITPAPERS_SENTINEL_TOKEN": "yes"}):
            state, _ = self._run(script)
        self.assertEqual(state, "completed", self._detail())

    def test_files_outside_the_mounts_cannot_be_written(self):
        state, _ = self._run(MARK + "open('/etc/planted', 'w').write('x')\n")
        self._assert_stopped(state)

    def test_runaway_time_is_interrupted(self):
        started = time.monotonic()
        state, _ = self._run(MARK + "import time\ntime.sleep(600)\n", timeout_s=5)
        self._assert_stopped(state)
        # An instant failure would mean the container never ran; an interrupted one lasts the timeout.
        self.assertGreaterEqual(time.monotonic() - started, 4.5)

    def test_runaway_memory_is_interrupted(self):
        state, _ = self._run(MARK + "blocks = []\nwhile True:\n    blocks.append(bytearray(16 * 1024 * 1024))\n",
                             memory_mb=128)
        self._assert_stopped(state)

    def test_runs_as_an_unprivileged_user(self):
        state, _ = self._run("import os, sys\nsys.exit(0 if os.getuid() != 0 else 1)\n")
        self.assertEqual(state, "completed", self._detail())


class ApuanaPackage(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.tmp = Path(self._tmp.name)
        self.package = self.tmp / "package"
        self.manifest = apuana.build_package(self.package, _spec(_code_dir(self.tmp), gpu=True, timeout_s=5400),
                                             idempotency_key="key-1", environment=["numpy==2.1.0"])

    def tearDown(self):
        self._tmp.cleanup()

    def _return(self, *, content=b"table", digest=None, manifest=None, name="predictions.parquet"):
        returned = self.tmp / "returned"
        if returned.exists():
            shutil.rmtree(returned)
        outputs = returned / "outputs"
        outputs.mkdir(parents=True)
        (outputs / name).write_bytes(content)
        echoed = manifest or {"package_sha256": self.manifest["package_sha256"], "idempotency_key": "key-1"}
        (outputs / "MANIFEST.returned.json").write_text(json.dumps(echoed), encoding="utf-8")
        (returned / "OUTPUTS.sha256").write_text(f"{digest or sha256_file(outputs / name)}  {name}\n", encoding="utf-8")
        return returned

    def test_package_is_complete_and_never_submits_by_itself(self):
        names = {p.name for p in self.package.iterdir()}
        self.assertTrue({"train.py", "submit.slurm", "MANIFEST.json", "README.txt", "ENVIRONMENT.txt",
                         "EXPECTED_OUTPUTS.json"} <= names)
        slurm = (self.package / "submit.slurm").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --time=01:30:00", slurm)
        self.assertIn("#SBATCH --gres=gpu:1", slurm)
        self.assertIn(self.manifest["package_sha256"], slurm)
        source = (ROOT / "src" / "auditpapers" / "executors" / "apuana.py").read_text(encoding="utf-8")
        for forbidden in ("import subprocess", "paramiko", "os.system", "import socket"):
            self.assertNotIn(forbidden, source)          # manual submission only: no way to reach the cluster

    def test_non_empty_destination_and_missing_entrypoint(self):
        with self.assertRaises(ExecutorError):
            apuana.build_package(self.package, _spec(self.tmp / "code"), idempotency_key="k", environment=[])
        empty = self.tmp / "empty"
        empty.mkdir()
        with self.assertRaises(ExecutorError):
            apuana.build_package(self.tmp / "p2", _spec(empty), idempotency_key="k", environment=[])

    def test_generated_shell_preserves_arguments_with_spaces(self):
        dest = self.tmp / "quoted"
        apuana.build_package(dest, _spec(self.tmp / "code", args=("two words",)),
                             idempotency_key="quoted", environment=[])
        self.assertIn("python train.py 'two words'", (dest / "submit.slurm").read_text(encoding="utf-8"))

    def test_changed_submission_script_is_refused(self):
        (self.package / "submit.slurm").write_text("# changed\n", encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "changed"):
            apuana.validate_return(self.package, self._return())

    def test_valid_return_is_accepted(self):
        accepted = apuana.validate_return(self.package, self._return())
        self.assertEqual([a["name"] for a in accepted], ["predictions.parquet"])

    def test_return_from_another_package_is_refused(self):
        returned = self._return(manifest={"package_sha256": "0" * 64, "idempotency_key": "key-1"})
        with self.assertRaisesRegex(ExecutorError, "different package"):
            apuana.validate_return(self.package, returned)

    def test_tampered_output_is_refused(self):
        with self.assertRaisesRegex(ExecutorError, "differs"):
            apuana.validate_return(self.package, self._return(digest="0" * 64))

    def test_missing_or_undeclared_output_is_refused(self):
        with self.assertRaisesRegex(ExecutorError, "missing"):
            apuana.validate_return(self.package, self._return(name="other.bin"))
        returned = self._return()
        (returned / "OUTPUTS.sha256").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "not listed"):
            apuana.validate_return(self.package, returned)

    def test_a_returned_manifest_or_a_list_of_hashes_that_is_not_one_is_refused_in_words(self):
        """Sweep S-085: a manifest holding a list, or a one-word line of hashes, ended in a Python error."""
        returned = self._return()
        (returned / "OUTPUTS.sha256").write_text("onlyoneword\n", encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "not a hash and a file name"):
            apuana.validate_return(self.package, returned)
        for text in ("[]", "{not json"):
            with self.subTest(text):
                returned = self._return()
                (returned / "outputs" / "MANIFEST.returned.json").write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ExecutorError, "MANIFEST.returned.json"):
                    apuana.validate_return(self.package, returned)

    def test_an_output_or_its_folder_that_is_a_link_is_refused(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        returned = self._return()
        shutil.copytree(returned / "outputs", outside / "outputs")
        (returned / "outputs" / "predictions.parquet").unlink()
        _link(self, returned / "outputs" / "predictions.parquet", outside / "outputs" / "predictions.parquet")
        with self.assertRaisesRegex(ExecutorError, "link"):
            apuana.validate_return(self.package, returned)
        shutil.rmtree(returned / "outputs")
        _link(self, returned / "outputs", outside / "outputs")
        with self.assertRaisesRegex(ExecutorError, "link"):
            apuana.validate_return(self.package, returned)

    def test_package_edited_after_it_was_built_is_refused(self):
        (self.package / "train.py").write_text("print('changed')\n", encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "changed since"):
            apuana.validate_return(self.package, self._return())

    def test_slurm_script_is_valid_shell(self):
        if os.name == "nt" or shutil.which("bash") is None:
            # On Windows, `bash` is usually the WSL launcher: it may have no distribution
            # installed and it does not understand Windows paths.
            self.skipTest("no native bash available")
        done = subprocess.run(["bash", "-n", str(self.package / "submit.slurm")], capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)


def _link(test: unittest.TestCase, link: Path, target: Path) -> None:
    """A symbolic link, or a skip where the system lets no one make one (Windows without the right)."""
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as error:
        test.skipTest(f"no symbolic links on this system: {error}")


class PackageContents(unittest.TestCase):
    """A package leaves this machine: it takes the job's files, never what lies beside them."""

    # A made-up tree: nothing in it is real.
    REFUSED = (".env", ".git/config", "notes/DECISIONS.md", "private/holdout.csv", "var/auditpapers.sqlite",
               "id_rsa", "deep/credentials.json", "server.pem", "sub/.cache/x.txt", "Private/x.csv")

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.count = 0

    def tree(self, extra: str | None = None) -> Path:
        self.count += 1
        code = self.tmp / f"code-{self.count}"
        (code / "pkg").mkdir(parents=True)
        (code / "train.py").write_text("print('hello')\n", encoding="utf-8")
        (code / "pkg" / "helper.py").write_text("X = 1\n", encoding="utf-8")
        (code / "pkg" / "__pycache__").mkdir()
        (code / "pkg" / "__pycache__" / "helper.cpython-312.pyc").write_bytes(b"\0")
        if extra:
            (code / extra).parent.mkdir(parents=True, exist_ok=True)
            (code / extra).write_text("a made-up file, nothing real\n", encoding="utf-8")
        return code

    def assert_refused_everywhere(self, code: Path, named: str) -> None:
        destination = self.tmp / f"package-{self.count}"
        with self.assertRaisesRegex(ExecutorError, "may not leave") as refused:
            apuana.build_package(destination, _spec(code), idempotency_key="k", environment=[])
        self.assertIn(named, str(refused.exception))
        self.assertFalse(destination.exists(), named)
        work = self.tmp / "work"
        for spec in (_spec(code), _spec(self.tree(), data_dir=str(code))):
            with self.assertRaisesRegex(ExecutorError, "may not leave"):
                kaggle.stage(spec, "key-1", "some-user", work)
            self.assertFalse((work / kaggle.slug("key-1")).exists(), named)
        with self.assertRaisesRegex(ExecutorError, "may not leave"):
            manual.build_package(_spec(code), "key-2", work)
        self.assertIsNone(manual.find("key-2", work))

    def test_secrets_protected_folders_and_dot_files_are_refused_and_nothing_is_written(self):
        for extra in self.REFUSED:
            with self.subTest(extra):
                self.assert_refused_everywhere(self.tree(extra), extra.split("/")[0])

    def test_a_link_is_refused_wherever_it_points(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        (outside / "beside.txt").write_text("a made-up file outside the folder\n", encoding="utf-8")
        for name, target in (("linked.txt", outside / "beside.txt"), ("linked-folder", outside),
                             ("pkg/inner.txt", Path("..") / "train.py")):
            with self.subTest(name):
                code = self.tree()
                _link(self, code / name, target)
                self.assert_refused_everywhere(code, name)

    def test_a_folder_of_the_job_only_is_packed_and_caches_are_left_out(self):
        manifest = apuana.build_package(self.tmp / "package", _spec(self.tree()), idempotency_key="k",
                                        environment=[])
        self.assertEqual(sorted(manifest["files"]),
                         ["ENVIRONMENT.txt", "EXPECTED_OUTPUTS.json", "pkg/helper.py", "train.py"])
        staged = kaggle.stage(_spec(self.tree()), "key-1", "some-user", self.tmp / "work")
        self.assertEqual(sorted(staged["manifest"]["files"]["code"]), ["pkg/helper.py", "train.py"])


class KaggleState(unittest.TestCase):
    def test_it_says_what_was_and_was_not_run_for_real(self):
        self.assertIn("two real jobs", kaggle.__doc__)
        self.assertIn("NOT VERIFIED", kaggle.__doc__)


class Rubric(unittest.TestCase):
    def setUp(self):
        self.rubric = rubric.load(PROTOCOL_DIR / "rubric.yaml")
        self.leaves = [leaf for section in rubric.SECTIONS for leaf in self.rubric[section]]

    def _all(self, value, **extra):
        return {leaf["id"]: {"judge_score": value, **extra} for leaf in self.leaves}

    def test_result_cells_match_the_protocol_targets(self):
        protocol = yaml.safe_load((PROTOCOL_DIR / "protocol.yaml").read_text(encoding="utf-8"))
        targets = {t["cell_id"]: bool(t.get("central")) for t in protocol["targets"]}
        cells = {leaf["id"]: bool(leaf.get("central")) for leaf in self.rubric["results"]}
        self.assertEqual(cells, targets)

    def test_everything_right_is_reproduced_but_provisional_until_a_human_reviews(self):
        out = rubric.score(self.rubric, self._all(1.0))
        self.assertEqual((out["classification"], out["provisional"]), ("reproduced", True))
        self.assertAlmostEqual(out["total"], 1.0)
        reviewed = rubric.score(self.rubric, self._all(1.0, human_score=1.0))
        self.assertFalse(reviewed["provisional"])

    def test_a_failed_central_cell_is_never_compensated(self):
        judgements = self._all(1.0)
        judgements["T2-ETTh1-96-DLinear-MSE"]["judge_score"] = 0.0
        out = rubric.score(self.rubric, judgements)
        self.assertGreater(out["total"], 0.8)                     # high total, still not a reproduction
        self.assertEqual(out["classification"], "partial")
        judgements["T2-ETTh1-96-DLinear-MAE"]["judge_score"] = 0.0
        self.assertEqual(rubric.score(self.rubric, judgements)["classification"], "not reproduced")

    def test_missing_judgement_is_inconclusive(self):
        judgements = self._all(1.0)
        judgements.pop("exec-leakage-clean")
        out = rubric.score(self.rubric, judgements)
        self.assertEqual((out["classification"], out["missing"]), ("inconclusive", ["exec-leakage-clean"]))

    def test_human_score_wins_and_the_disagreement_is_listed(self):
        judgements = self._all(1.0)
        judgements["impl-split"]["human_score"] = 0.0
        out = rubric.score(self.rubric, judgements)
        self.assertEqual(out["disagreements"], [{"id": "impl-split", "judge": 1.0, "human": 0.0}])
        self.assertLess(out["sections"]["implementation"], 1.0)

    def test_result_judgements_come_from_the_registered_tolerances(self):
        targets = [{"cell_id": "a", "within": True, "obtained": 0.37, "published": 0.375},
                   {"cell_id": "b", "within": False, "obtained": 0.5, "published": 0.375}]
        out = rubric.results_from_targets(targets)
        self.assertEqual((out["a"]["judge_score"], out["b"]["judge_score"]), (1.0, 0.0))
        self.assertEqual(out["a"]["judge"], "tool:tolerance")


class Papers(unittest.TestCase):
    def _manifest(self, tmp, **pdf):
        body = yaml.safe_load((PROTOCOL_DIR / "paper_manifest.yaml").read_text(encoding="utf-8"))
        body["pdf"].update(pdf)
        path = Path(tmp) / "paper_manifest.yaml"
        path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
        return path

    def test_paywalled_paper_is_never_downloaded_automatically(self):
        with temp_home() as tmp, self.assertRaises(fetch.NotOpenAccess):
            fetch.fetch_paper(self._manifest(tmp, open_access=False), tmp)

    def test_manual_registration_pins_the_hash_and_refuses_another_file(self):
        with temp_home() as tmp:
            manifest = self._manifest(tmp, open_access=False, sha256=None)
            first = Path(tmp) / "paper.pdf"
            first.write_bytes(b"%PDF-1.7 first")
            stored = fetch.register_manual_paper(manifest, first, tmp)
            self.assertTrue(stored.exists())
            pinned = yaml.safe_load(manifest.read_text(encoding="utf-8"))["pdf"]["sha256"]
            self.assertEqual(pinned, sha256_file(first))
            other = Path(tmp) / "other.pdf"
            other.write_bytes(b"%PDF-1.7 second")
            with self.assertRaises(fetch.HashMismatch):
                fetch.register_manual_paper(manifest, other, tmp)

    def test_pinning_a_hash_keeps_the_comments_of_the_manifest(self):
        with temp_home() as tmp:
            path = Path(tmp) / "dataset_manifest.yaml"
            path.write_text("name: x\nsha256: null   # pinned on first download\nbytes: null\nnote: keep me\n",
                            encoding="utf-8")
            manifest = {"name": "x", "sha256": "a" * 64, "bytes": 10, "note": "keep me"}
            fetch._pin(path, manifest, {"sha256": "a" * 64, "bytes": 10})
            text = path.read_text(encoding="utf-8")
            self.assertIn("# pinned on first download", text)
            self.assertEqual(yaml.safe_load(text), manifest)

    def test_pinning_falls_back_to_a_full_rewrite_when_the_field_is_not_a_plain_null(self):
        with temp_home() as tmp:
            path = Path(tmp) / "m.yaml"
            path.write_text("name: x\n", encoding="utf-8")
            manifest = {"name": "x", "sha256": "b" * 64}
            fetch._pin(path, manifest, {"sha256": "b" * 64})
            self.assertEqual(yaml.safe_load(path.read_text(encoding="utf-8")), manifest)

    def test_only_https_sources(self):
        with temp_home() as tmp, self.assertRaises(ValueError):
            fetch._download("http://example.org/ETTh1.csv", tmp, None, 5)

    def test_a_download_cut_short_too_long_or_redirected_off_https_stores_nothing(self):
        """Sweep S-081, S-142: a cut file was hashed and pinned; an endless body filled the disk."""
        import io

        class Answer(io.BytesIO):
            def __init__(self, body, length=None, arrived="https://example.org/ETTh1.csv"):
                super().__init__(body)
                self.headers = {} if length is None else {"Content-Length": str(length)}
                self._arrived = arrived

            def geturl(self):
                return self._arrived

        cases = {"ended at 4 of the 9 bytes": Answer(b"date", 9),
                 "is over 3 bytes": Answer(b"date,HUFL"),
                 "redirected off https": Answer(b"date", 4, arrived="http://example.org/ETTh1.csv")}
        for said, answer in cases.items():
            with self.subTest(said), temp_home() as tmp, \
                    mock.patch.object(fetch.urllib.request, "urlopen", return_value=answer), \
                    mock.patch.object(fetch.received, "__defaults__", (3 if "over" in said else fetch.MAX_BYTES,)):
                with self.assertRaises(ValueError) as raised:
                    fetch._download("https://example.org/ETTh1.csv", tmp, None, 5)
                self.assertIn(said, str(raised.exception))
                self.assertFalse((Path(tmp) / "bronze").exists())
        with temp_home() as tmp, mock.patch.object(fetch.urllib.request, "urlopen", return_value=Answer(b"date", 4)):
            _, _, size = fetch._download("https://example.org/ETTh1.csv", tmp, None, 5)
        self.assertEqual(size, 4)

    def test_bronze_layer_is_content_addressed_and_never_overwritten(self):
        with temp_home() as tmp:
            source = Path(tmp) / "ETTh1.csv"
            source.write_text("date,OT\n", encoding="utf-8")
            first, digest = fetch.store_bronze(tmp, source)
            second, _ = fetch.store_bronze(tmp, source)
            self.assertEqual(first, second)
            self.assertIn(digest, first.as_posix())
            first.write_text("corrupted", encoding="utf-8")
            with self.assertRaises(fetch.HashMismatch):
                fetch.store_bronze(tmp, source)

    def test_a_copy_cut_short_leaves_no_object_and_the_next_one_stores_it(self):
        """Sweep S-080: a truncated file stayed under the hash and every later store was refused."""
        with temp_home() as tmp:
            source = Path(tmp) / "ETTh1.csv"
            source.write_text("date,OT\n" * 50, encoding="utf-8")

            def cut_short(origin, target):
                Path(target).write_text("date,", encoding="utf-8")
                raise KeyboardInterrupt

            with mock.patch.object(fetch.shutil, "copyfile", cut_short), self.assertRaises(KeyboardInterrupt):
                fetch.store_bronze(tmp, source)
            self.assertEqual([path for path in (Path(tmp) / "bronze").rglob("*") if path.is_file()], [])
            stored, digest = fetch.store_bronze(tmp, source)
            self.assertEqual(sha256_file(stored), digest)


if __name__ == "__main__":
    unittest.main()
