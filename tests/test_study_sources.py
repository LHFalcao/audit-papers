"""Where the runs a test reads came from (ADR-057, study-run-G3).

ADR-057: every run records its executor and machine, and a report says which runs came from
where. A run trained elsewhere says what it trained on (`trained_on` of its environment); every
test records, under `sources`, where each of its runs came from. Whether runs of one model from two
executors may be read together is the measured agreement's to say (ADR-057 records one: the A100
against the T4 for the official PatchTST, torch 2.14.1), and no code reads a recorded agreement yet:
a mix is reported, and the kind of the test is left to the other reasons (proposal study-run-G3).
"""
import json

from test_gridrun_remote import RemoteStudy

from auditpapers import hypotheses
from auditpapers.executors import kaggle
from auditpapers.hashing import sha256_file


class Sources(RemoteStudy):
    def returned_on(self, key, device):
        """The return of a package, as the job leaves it on a machine with this device."""
        out = self.returned(key, name=f"out-{key}-{device}")
        (out / "environment.json").write_text(json.dumps({"torch": "2.14.1", "cuda": True, "device": device}),
                                              encoding="utf-8")
        report = json.loads((out / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
        report["outputs"] = {path.name: sha256_file(path) for path in sorted(out.iterdir())
                             if path.name != kaggle.RETURN_FILE}
        (out / kaggle.RETURN_FILE).write_text(json.dumps(report), encoding="utf-8")
        return out

    def concluded(self, *devices):
        self.study()
        self.run_grid()
        for key, device in zip(self.keys(), devices, strict=True):
            self.assertEqual(self.record(key, self.returned_on(key, device))["status"], "completed")
        self.assertEqual(self.state().counts, {"final": {"completed": 3}})
        found = hypotheses.run(self.db, self.home, self.directory)
        self.assertEqual(len(found["tests"]), 1)
        row = self.db.one("SELECT kind, deviation, result_json FROM analysis WHERE test = ?", (hypotheses.TEST,))
        return row["kind"], row["deviation"] or "", json.loads(row["result_json"])

    def test_seeds_of_one_model_returned_from_two_devices(self):
        # The pair ADR-057 measured as agreeing: reported, and not made exploratory for the mix.
        kind, deviation, result = self.concluded("NVIDIA A100", "Tesla T4")
        self.assertEqual(sorted(result["sources"]["PatchTST"].values()),
                         ["manual (NVIDIA A100, torch 2.14.1)", "manual (Tesla T4, torch 2.14.1)"])
        self.assertEqual(list(result["sources"]["Repeat"].values()), ["local-cpu"])
        self.assertNotIn("executor", deviation)
        self.assertEqual(kind, "confirmatory")

    def test_seeds_of_one_model_returned_from_one_device(self):
        kind, deviation, result = self.concluded("NVIDIA A100", "NVIDIA A100")
        self.assertEqual((kind, deviation), ("confirmatory", ""))
        self.assertEqual(set(result["sources"]["PatchTST"].values()), {"manual (NVIDIA A100, torch 2.14.1)"})
        self.assertEqual(len(result["sources"]["PatchTST"]), 2)
