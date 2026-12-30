"""Pinning tests (review of 2026-12-14, mut-today-P3, P4, P5): what studydraft does that no test pinned. Each names the mutant it kills."""
import copy
import unittest
from unittest import mock

from test_studydraft import parts, said
from test_studydraft_write import CODE, Folder

from auditpapers import studycheck, studydraft


class Fit(unittest.TestCase):
    def test_a_model_the_request_names_without_executors_runs_only_locally(self):  # SD03
        request, proposal = parts()
        del request["models"][0]["executors"]          # the contract: absent, local only
        proposal["models"][0]["executor"] = "kaggle"
        self.assertIn("models.DLinear: the request allows the executor(s) local, not kaggle", said(request, proposal))

    def test_the_level_and_the_unit_of_each_test_are_the_proposals(self):  # SD12, SD13
        request, proposal = parts()
        proposal["tests"][0]["alpha"] = 0.01
        draft, problems = studydraft.assemble(request, proposal)
        self.assertEqual(problems, [])
        self.assertEqual(draft["hypotheses"][0]["test"]["alpha"], 0.01)
        request, proposal = parts()
        proposal["tests"][0]["unit_of_analysis"] = "cell"
        self.assertIn("H1 is on the unit 'cell'", said(request, proposal))

    def test_every_part_of_the_request_the_protocol_has_is_copied_as_written(self):  # SD23
        request, proposal = parts()
        request |= {"paper": "a paper of the owner's", "normalization": {"kind": "standard", "fit_on": "train"},
                    "deviations_from_paper": ["The look-back is 24, not 336."], "notes": "Written by the owner."}
        draft, problems = studydraft.assemble(request, proposal)
        self.assertEqual(problems, [])
        for key in ("paper", "normalization", "deviations_from_paper", "notes"):
            self.assertEqual(draft[key], request[key], key)

    def test_request_problems_is_the_contract_of_the_request(self):  # SD49
        request, _ = parts()
        self.assertEqual(studydraft.request_problems(request), [])
        del request["question"]
        self.assertTrue(any("question" in problem for problem in studydraft.request_problems(request)))


class Write(Folder):
    def test_a_path_that_is_a_file_is_in_use_and_left_as_it_was(self):  # SD24
        path = self.root / "drafted"
        path.write_text("mine\n", encoding="utf-8")
        self.assertTrue(studydraft.in_use(path))
        with self.assertRaises(studydraft.StudyDraftError):
            self.write()
        self.assertEqual(path.read_text(encoding="utf-8"), "mine\n")

    def refused(self, draft, said):
        with self.assertRaises(studydraft.StudyDraftError) as raised:
            studydraft.write(self.root / "drafted", draft, request=self.request, reasons=self.proposal["reasons"])
        self.assertIn(said, str(raised.exception))
        self.assertFalse((self.root / "drafted").exists())

    def test_write_checks_the_design_itself(self):  # SD28
        draft = copy.deepcopy(self.draft)
        draft["stopping_rule"]["max_runs"] = 3
        self.refused(draft, "the design plans 10 runs and stops at 3")

    def test_write_refuses_a_test_this_code_cannot_run(self):  # SD29
        draft = copy.deepcopy(self.draft)
        draft["hypotheses"][0]["test"]["statistic"] = "paired_bootstrap"
        self.refused(draft, "paired_bootstrap")

    def test_write_refuses_a_draft_that_says_it_is_signed(self):  # SD30
        self.refused({**self.draft, "status": "signed"}, "status")

    def test_a_file_beside_the_request_that_is_not_the_pinned_one_is_not_copied(self):  # SD35
        origin = studydraft.adopt(self.source(), self.root / "asked", "Written", written_by="agent:programmer")
        (self.root / "asked" / "models" / "Written.py").write_bytes(CODE + b"\n# changed after it was pinned\n")
        self.request["models"].append({"name": "Written", "origin": origin})
        self.proposal["models"].append({"name": "Written", "role": "baseline", "tuning": {"budget_runs": 0}})
        self.proposal["stopping_rule"]["max_runs"] += 10
        self.draft, problems = studydraft.assemble(self.request, self.proposal)
        self.assertEqual(problems, [])
        files = self.write(source=self.root / "asked")
        self.assertNotIn("Written.py", [path.name for path in files])
        self.assertIn("models/Written.py is not in the study's folder",
                      " ".join(studycheck.file_problems(self.draft, self.root / "drafted")))

    def source(self, text=CODE):
        path = self.root / "workspace" / "model.py"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(text)
        return path


class Adopt(Folder):
    source = Write.source

    def refused_file(self, text, said):
        with self.assertRaises(studydraft.StudyDraftError) as raised:
            studydraft.adopt(self.source(text), self.root / "study", "Written", written_by="agent:programmer")
        self.assertIn(said, str(raised.exception))
        self.assertFalse((self.root / "study" / "models" / "Written.py").exists())

    def test_only_a_make_model_with_the_arguments_of_the_harness_is_a_model(self):  # SD37, SD38, SD39
        self.refused_file(b"def build(lookback, horizon, channels, seed):\n    return None\n", "defines no make_model")
        self.refused_file(b"def make_model(a, b, c, d):\n    return None\n", "lookback, horizon, channels, seed")
        # Python keeps the last definition: that is the one the harness would call.
        self.refused_file(b"def make_model(lookback, horizon, channels, seed):\n    return None\n\n\n"
                          b"def make_model(x):\n    return None\n", "takes (x)")

    def test_the_arguments_of_make_model_are_read_as_the_harness_passes_them_by_name(self):
        """Final review R-0998: only the positional parameters were read, so a make_model the harness cannot call
        by name was adopted and one it can call was refused."""
        self.refused_file(b"def make_model(lookback, horizon, channels, seed, *, depth):\n    return None\n",
                          "takes (lookback, horizon, channels, seed, depth)")
        self.refused_file(b"def make_model(lookback, horizon, channels, seed, /):\n    return None\n",
                          "by position only")
        source = self.source(b"def make_model(*, lookback, horizon, channels, seed, depth=2):\n    return None\n")
        origin = studydraft.adopt(source, self.root / "study", "Written", written_by="agent:programmer")
        self.assertEqual(origin["file"], "models/Written.py")

    def test_a_file_that_is_not_text_is_refused_by_name(self):  # SD41
        # UnicodeDecodeError is a ValueError: dropping it from the except clause changes nothing; the message is pinned.
        self.refused_file(b"\xff\xfe\x00 not utf-8\n", "is not Python the harness can read (UnicodeDecodeError)")

    def test_a_file_nested_too_deep_to_parse_is_refused_by_name(self):
        """Final review R-0120: a file the parser gave up on for its depth ended the adoption in a traceback."""
        # The parser's refusal is stood in for: the depth it gives up at differs between Python versions.
        with mock.patch.object(studydraft.ast, "parse", side_effect=RecursionError("too deep")):
            self.refused_file(CODE, "is not Python the harness can read (RecursionError)")

    def test_a_name_never_leaves_the_models_folder(self):  # SD43
        for name in ("a/../../../Written", "models/Written", "Written/x"):
            with self.assertRaises(studydraft.StudyDraftError, msg=name):
                studydraft.adopt(self.source(), self.root / "study", name, written_by="agent:programmer")
        self.assertEqual(sorted(path.name for path in self.root.rglob("*.py")), ["model.py"])

    def test_a_source_that_is_not_a_file_is_refused_by_name(self):  # SD45
        for source in (self.root / "nowhere.py", self.root):
            with self.assertRaises(studydraft.StudyDraftError) as raised:
                studydraft.adopt(source, self.root / "study", "Written", written_by="agent:programmer")
            self.assertIn("is not a file", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
