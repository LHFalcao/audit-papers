"""`remote record` checks a return as `collect` and `accept` do before it records anything.

executors-P3 and security-P9: the command used to call deeprun.record straight away, so a
return with no report of its job, one whose job failed, or one of another package became
a completed run with metrics.
"""

import json
import os
import shutil
import unittest
from unittest import mock

from _training_world import HORIZON, LOOKBACK, TrainingWorld, github
from _util import DRAFT_PROTOCOL_DIR
from click.testing import CliRunner

from auditpapers import training
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.executors import kaggle
from auditpapers.executors import manual as manual_executor
from auditpapers.hashing import sha256_file

KEY = "job-1"


class RemoteRecord(TrainingWorld, unittest.TestCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)
        self.work = self.root / "remote"
        self.package = self.work / "patchtst-package" / KEY
        spec = training.patchtst_package(
            self.package, self.home, code_manifest=self.code_manifest, dataset_manifest=self.dataset_manifest,
            lookback=LOOKBACK, horizon=HORIZON, gpu=False, download=github)
        self.staged = manual_executor.build_package(spec, KEY, self.work)["staged_dir"]

    def report(self, out, *, exit_code=0, staged_sha256=None):
        manifest = json.loads((self.staged / kaggle.MANIFEST).read_text(encoding="utf-8"))
        outputs = {path.name: sha256_file(path) for path in sorted(out.iterdir()) if path.name != kaggle.RETURN_FILE}
        (out / kaggle.RETURN_FILE).write_text(json.dumps({
            "staged_sha256": staged_sha256 or kaggle.staged_sha256(manifest["files"]),
            "exit_code": exit_code, "outputs": outputs}), encoding="utf-8")
        return out

    def invoke(self, out, package=None):
        return CliRunner().invoke(main, [
            "remote", "record", str(out), "--package", str(package or self.package), "--protocol",
            str(DRAFT_PROTOCOL_DIR), "--executor", "manual", "--key", KEY, "--dataset-manifest",
            str(self.dataset_manifest)])

    def runs(self):
        path = self.home / "auditpapers.sqlite"
        if not path.is_file():
            return 0
        db = connect(f"sqlite:///{path.as_posix()}")
        try:
            return db.one("SELECT COUNT(*) AS n FROM run")["n"]
        finally:
            db.close()

    def refused(self, out, says, package=None):
        done = self.invoke(out, package)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn(says, done.output)
        self.assertEqual(self.runs(), 0)

    def test_a_return_that_passes_the_check_is_recorded(self):
        done = self.invoke(self.report(self.returned()))
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("completed", done.output)
        self.assertEqual(self.runs(), 1)

    def test_a_return_with_no_report_of_its_job_is_refused(self):
        self.refused(self.returned(), "this return cannot be recorded")

    def test_a_return_whose_job_failed_is_refused(self):
        self.refused(self.report(self.returned(), exit_code=1), "this return cannot be recorded")

    def test_a_return_of_another_package_is_refused(self):
        self.refused(self.report(self.returned(), staged_sha256="0" * 64), "this return cannot be recorded")

    def test_a_package_that_was_never_staged_is_refused(self):
        alone = self.root / "alone"
        shutil.copytree(self.package, alone / "patchtst-package" / KEY)
        self.refused(self.report(self.returned()), "no package was staged",
                     package=alone / "patchtst-package" / KEY)

    def test_a_return_given_with_the_package_of_another_key_is_refused(self):
        """cli-check-2: a seed-7 return with its own --key and the --package of seed 8."""
        other = self.work / "patchtst-package" / "job-2"
        spec = training.patchtst_package(
            other, self.home, code_manifest=self.code_manifest, dataset_manifest=self.dataset_manifest,
            lookback=LOOKBACK, horizon=HORIZON, gpu=False, download=github, seed=8)
        manual_executor.build_package(spec, "job-2", self.work)
        self.refused(self.report(self.returned()), "not the package staged under this key", package=other)

    def test_a_package_changed_after_it_was_staged_is_refused(self):
        job = self.package / "data" / "job.json"
        job.write_text(job.read_text(encoding="utf-8").replace("\n", "\n ", 1), encoding="utf-8")
        self.refused(self.report(self.returned()), "not the package staged under this key")


if __name__ == "__main__":
    unittest.main()
