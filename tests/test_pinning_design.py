"""Pinning tests (review of 2026-12-14, mut-today-P9): the checks of a model written by an agent that no test pinned."""
import unittest

import _study
import test_design_agent_model as agent_model
from click.testing import CliRunner
from test_design_agent_model import CODE, body, said

from auditpapers import studycheck
from auditpapers.cli import main


class TheChecks(unittest.TestCase):
    def test_a_path_with_a_colon_is_not_inside_the_folder(self):  # DS05
        for path in ("C:/models/written.py", "c:written.py", "models/a:b.py"):
            found = body()
            found["models"][-1]["origin"]["file"] = path
            self.assertIn("is a .py file inside the study's folder", said(found), path)

    def test_who_wrote_it_and_its_approval_belong_to_an_agent_model_only(self):  # DS08
        for key, value in (("written_by", "agent:programmer"), ("approval", "apr_01example"), ("file", "models/x.py")):
            found = _study.body()
            found["models"][0]["origin"][key] = value
            self.assertIn("names a file or a hash only when it was written by an agent", said(found), key)

    def test_a_search_space_with_no_budget_is_tuning_too(self):  # DS13
        found = body(tuning={"budget_runs": 0, "space": {"learning_rate": [0.01]}})
        self.assertIn("models.Written: a model written by an agent has no tuning", said(found))


class TheFileOnDisk(unittest.TestCase):
    # The module, not the class, is imported: a TestCase bound here would run its tests a second time.
    setUp, written = agent_model.TheFile.setUp, agent_model.TheFile.written

    def test_no_file_outside_the_folder_is_read(self):  # DS17
        found = self.written()
        (self.directory.parent / "outside.py").write_text(CODE + "# another file\n", encoding="utf-8")
        found["models"][-1]["origin"]["file"] = "../outside.py"    # design.problems refuses the path
        self.assertEqual(studycheck.file_problems(found, self.directory), [])

    def test_an_origin_without_its_hash_is_said_by_study_check_not_a_crash(self):  # DS20
        found = self.written()
        del found["models"][-1]["origin"]["sha256"]
        self.assertEqual(studycheck.file_problems(found, self.directory), [])
        _study.write(self.directory, found)
        out = CliRunner().invoke(main, ["study", "check", str(self.directory)])
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("models.Written: a model written by an agent names its sha256", out.output)

    def test_a_folder_where_the_file_should_be_is_not_the_file(self):  # DS23
        found = self.written(code=None)
        (self.directory / "models" / "written.py").mkdir()
        self.assertIn("models.Written: models/written.py is not in the study's folder",
                      " ".join(studycheck.file_problems(found, self.directory)))


if __name__ == "__main__":
    unittest.main()
