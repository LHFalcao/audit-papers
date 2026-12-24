"""The folder of a drafted study, and the file of an agent brought into a study's folder (ADR-058, ADR-059).

A draft is written in a new folder, marked as a draft, never over an existing file, with the model's
reasons beside it. `study draft` asks the study planner (a stand-in here) and writes nothing when the
draft does not pass. `adopt` copies a file written by an agent under the study and says how to pin it.
"""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import no_real_provider
from click.testing import CliRunner
from test_agents import SUBSCRIPTION
from test_studydraft import parts

from auditpapers import agentjob, design, protocol, studydraft
from auditpapers import cli as cli_mod
from auditpapers.cli import main
from auditpapers.contracts import errors_for
from auditpapers.hashing import sha256_bytes
from auditpapers.providers.base import FakeProvider

CODE = agentjob.EXAMPLE_MODEL.encode("utf-8")


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.request, self.proposal = parts()
        self.draft, problems = studydraft.assemble(self.request, self.proposal)
        self.assertEqual(problems, [])

    def write(self, name="drafted", **more):
        return studydraft.write(self.root / name, self.draft, request=self.request,
                                reasons=self.proposal["reasons"], **more)


class Written(Folder):
    def test_the_folder_holds_the_protocol_the_request_and_the_reasons(self):
        files = self.write()
        self.assertEqual(sorted(path.name for path in files), ["PLANNER.md", "protocol.yaml", "request.yaml"])
        self.assertEqual(sorted(path.name for path in (self.root / "drafted").iterdir()),
                         ["PLANNER.md", "protocol.yaml", "request.yaml"])

    def test_the_protocol_reads_back_as_the_draft_unsigned(self):
        self.write()
        found = protocol.load(self.root / "drafted", "study_protocol")
        self.assertEqual(found.body, self.draft)
        self.assertFalse(found.signed)
        self.assertEqual(design.problems(found.body), [])

    def test_the_file_says_at_its_top_that_it_is_a_draft_a_model_proposed(self):
        self.write()
        head = (self.root / "drafted" / "protocol.yaml").read_text(encoding="utf-8").splitlines()[:6]
        self.assertTrue(all(line.startswith("#") for line in head), head)
        self.assertIn("DRAFT", head[0])
        self.assertIn("agent:study-planner", " ".join(head))
        self.assertIn("not signed", " ".join(head))

    def test_the_reasons_are_beside_the_protocol_not_inside_it(self):
        self.write()
        text = (self.root / "drafted" / "PLANNER.md").read_text(encoding="utf-8")
        for reason in self.proposal["reasons"].values():
            self.assertIn(reason, text)
            self.assertNotIn(reason, (self.root / "drafted" / "protocol.yaml").read_text(encoding="utf-8"))

    def test_the_request_is_kept_as_it_was(self):
        self.write()
        kept = yaml.safe_load((self.root / "drafted" / "request.yaml").read_text(encoding="utf-8"))
        self.assertEqual(kept, self.request)

    def test_a_folder_that_holds_anything_is_refused_and_left_as_it_was(self):
        (self.root / "drafted").mkdir()
        (self.root / "drafted" / "protocol.yaml").write_text("mine\n", encoding="utf-8")
        with self.assertRaises(studydraft.StudyDraftError):
            self.write()
        self.assertEqual((self.root / "drafted" / "protocol.yaml").read_text(encoding="utf-8"), "mine\n")
        self.assertEqual(len(list((self.root / "drafted").iterdir())), 1)

    def test_an_empty_folder_is_used(self):
        (self.root / "drafted").mkdir()
        self.assertEqual(len(self.write()), 3)

    def test_a_draft_with_problems_is_never_written(self):
        with self.assertRaises(studydraft.StudyDraftError):
            studydraft.write(self.root / "drafted", {**self.draft, "seeds": []}, request=self.request,
                             reasons=self.proposal["reasons"])
        self.assertFalse((self.root / "drafted").exists())


class Adopted(Folder):
    def source(self, text=CODE):
        path = self.root / "workspace" / "model.py"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(text)
        return path

    def test_the_file_is_copied_under_models_and_the_origin_pins_it(self):
        origin = studydraft.adopt(self.source(), self.root / "study", "Written", written_by="agent:programmer")
        self.assertEqual(origin, {"kind": "agent", "file": "models/Written.py", "sha256": sha256_bytes(CODE),
                                  "written_by": "agent:programmer"})
        self.assertEqual((self.root / "study" / "models" / "Written.py").read_bytes(), CODE)

    def test_the_origin_passes_the_checks_of_a_study(self):
        directory = self.root / "study"
        origin = studydraft.adopt(self.source(), directory, "Written", written_by="agent:programmer",
                                  approval="apr_01abc")
        self.assertEqual(origin["approval"], "apr_01abc")
        body = copy.deepcopy(self.draft)
        body["models"].append({"name": "Written", "role": "baseline", "tuning": {"budget_runs": 0},
                               "origin": origin})
        body["stopping_rule"]["max_runs"] += 10
        self.assertEqual(errors_for("study_protocol", body), [])
        self.assertEqual(design.problems(body) + design.agent_file_problems(body, directory), [])

    def test_the_same_file_twice_is_the_same_origin(self):
        first = studydraft.adopt(self.source(), self.root / "study", "Written", written_by="agent:programmer")
        again = studydraft.adopt(self.source(), self.root / "study", "Written", written_by="agent:programmer")
        self.assertEqual(first, again)

    def test_another_file_under_the_same_name_is_refused_and_the_first_is_kept(self):
        studydraft.adopt(self.source(), self.root / "study", "Written", written_by="agent:programmer")
        with self.assertRaises(studydraft.StudyDraftError) as raised:
            studydraft.adopt(self.source(CODE + b"\n# changed\n"), self.root / "study", "Written",
                             written_by="agent:programmer")
        self.assertIn("already", str(raised.exception))
        self.assertEqual((self.root / "study" / "models" / "Written.py").read_bytes(), CODE)

    def test_a_file_that_is_not_a_model_of_the_harness_is_refused_without_being_run(self):
        ran = self.root / "ran.txt"
        for text, said in ((b"x = 1\n", "make_model"),
                           (b"def make_model(lookback):\n    return None\n", "lookback, horizon, channels, seed"),
                           (b"def make_model(:\n", "not Python"),
                           (f"open({str(ran)!r}, 'w').write('x')\n".encode(), "make_model")):
            with self.assertRaises(studydraft.StudyDraftError) as raised:
                studydraft.adopt(self.source(text), self.root / "study", "Written", written_by="agent:programmer")
            self.assertIn(said, str(raised.exception))
        self.assertFalse(ran.exists())
        self.assertFalse((self.root / "study" / "models" / "Written.py").exists())

    def test_the_name_and_the_writer_are_checked(self):
        for name, writer in (("../Written", "agent:programmer"), ("Written", "human:owner"), ("Wri tten", "agent:x")):
            with self.assertRaises(studydraft.StudyDraftError):
                studydraft.adopt(self.source(), self.root / "study", name, written_by=writer)

    def test_a_draft_brings_the_file_of_an_agent_model_from_beside_the_request(self):
        origin = studydraft.adopt(self.source(), self.root / "asked", "Written", written_by="agent:programmer")
        self.request["models"].append({"name": "Written", "origin": origin})
        self.proposal["models"].append({"name": "Written", "role": "baseline", "tuning": {"budget_runs": 0}})
        self.proposal["stopping_rule"]["max_runs"] += 10
        self.draft, problems = studydraft.assemble(self.request, self.proposal)
        self.assertEqual(problems, [])
        files = self.write(source=self.root / "asked")
        self.assertIn("Written.py", [path.name for path in files])
        self.assertEqual(design.agent_file_problems(self.draft, self.root / "drafted"), [])


class TheCommands(Folder):
    def run_cli(self, *args, script=()):
        no_real_provider(self)
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[json.dumps(item) for item in script])
        with mock.patch.object(cli_mod, "ClaudeCodeProvider", lambda: provider), \
                mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.root / "home")}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            out = CliRunner().invoke(main, ["study", *args])
        return out, provider

    def asked(self):
        path = self.root / "asked" / "request.yaml"
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(self.request, sort_keys=False), encoding="utf-8")
        return str(path)

    def test_study_draft_writes_the_folder_and_says_it_is_not_signed(self):
        out, provider = self.run_cli("draft", self.asked(), "--out", str(self.root / "drafted"),
                                     script=[self.proposal])
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertEqual(len(provider.calls), 1)
        self.assertIn("not signed", out.output)
        self.assertIn("study check", out.output)
        self.assertFalse(protocol.load(self.root / "drafted", "study_protocol").signed)

    def test_study_draft_says_which_path_it_wrote_differently_for_the_new_folder(self):
        (self.root / "data").mkdir()
        (self.root / "data" / "dataset_manifest.yaml").write_text("name: synth\n", encoding="utf-8")
        self.request["datasets"][0]["manifest"] = "../data/dataset_manifest.yaml"
        out, _ = self.run_cli("draft", self.asked(), "--out", str(self.root / "deeper" / "drafted"),
                              script=[self.proposal])
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("datasets.synth.manifest: ../data/dataset_manifest.yaml in the request, "
                      "../../data/dataset_manifest.yaml in the draft", out.output)
        written = yaml.safe_load((self.root / "deeper" / "drafted" / "protocol.yaml").read_text(encoding="utf-8"))
        self.assertEqual(written["datasets"][0]["manifest"], "../../data/dataset_manifest.yaml")

    def test_study_draft_writes_nothing_when_the_draft_does_not_pass(self):
        wrong = copy.deepcopy(self.proposal)
        wrong["stopping_rule"]["max_runs"] = 3
        out, provider = self.run_cli("draft", self.asked(), "--out", str(self.root / "drafted"),
                                     script=[wrong, wrong])
        self.assertNotEqual(out.exit_code, 0)
        self.assertEqual(len(provider.calls), 2)
        self.assertIn("the design plans 10 runs and stops at 3", out.output)
        self.assertIn("no draft was written", out.output)
        self.assertFalse((self.root / "drafted").exists())

    def test_study_draft_refuses_a_folder_in_use_before_asking_any_model(self):
        (self.root / "drafted").mkdir()
        (self.root / "drafted" / "protocol.yaml").write_text("mine\n", encoding="utf-8")
        out, provider = self.run_cli("draft", self.asked(), "--out", str(self.root / "drafted"),
                                     script=[self.proposal])
        self.assertNotEqual(out.exit_code, 0)
        self.assertEqual(provider.calls, [])

    def test_study_draft_refuses_a_request_outside_its_contract_before_asking_any_model(self):
        del self.request["question"]
        out, provider = self.run_cli("draft", self.asked(), "--out", str(self.root / "drafted"),
                                     script=[self.proposal])
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("question", out.output)
        self.assertEqual(provider.calls, [])

    def test_study_adopt_copies_the_file_and_prints_the_entry_to_put_in_the_protocol(self):
        source = self.root / "model.py"
        source.write_bytes(CODE)
        out, _ = self.run_cli("adopt", str(self.root / "study"), str(source), "--name", "Written",
                              "--written-by", "agent:programmer")
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn(sha256_bytes(CODE), out.output)
        self.assertIn("models/Written.py", out.output)
        self.assertTrue((self.root / "study" / "models" / "Written.py").is_file())
