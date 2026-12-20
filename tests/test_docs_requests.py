"""The documents say what the code says now, on the points other fixers asked the documents for.

Second fix wave of the review of 2026-12-14, requests W1 to W15 of the docs group. Each test reads a
sentence the README, SECURITY.md or AGENTS.md states as current and checks it against the code: a
constant, a docstring or a stored record. A sentence dated in the past is history and is not tested.
"""

import json
import re
import unittest

from _util import ROOT

from auditpapers import grid, lineage, literature
from auditpapers.redteam import battery

WORDS = {19: "Nineteen", 22: "Twenty-two", 23: "Twenty-three", 27: "Twenty-seven"}


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _bullet(text: str, opening: str) -> str:
    """One top-level bullet of a list, from its bold opening to the next bullet or heading."""
    start = text.index(f"- **{opening}")
    end = re.search(r"\n(?:- \*\*|#)", text[start + 1:])
    return text[start:start + 1 + end.start()] if end else text[start:]


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    end = re.search(r"\n#{1,3} ", text[start + len(heading):])
    return text[start:start + len(heading) + end.start()] if end else text[start:]


class Study(unittest.TestCase):
    """W1, W14: the study commands as grid.py, gridrun.py, design.py and hypotheses.py say."""

    def setUp(self):
        self.study = _flat(_bullet(_read("README.md"), "Study design."))

    def test_study_status_names_every_state_of_a_planned_run(self):
        for status in grid.STATUSES:
            with self.subTest(status=status):
                self.assertIn("to retry" if status == "retry" else status, self.study)

    def test_a_grid_is_finished_with_unchosen_runs_too(self):
        self.assertIn("unchosen", self.study.split("study conclude` takes", 1)[1][:400])

    def test_every_reason_a_test_is_exploratory_is_named(self):
        for words in ("not signed", "written by an agent", "another version of the protocol", "leak checks"):
            with self.subTest(words=words):
                self.assertIn(words, self.study)

    def test_a_mix_of_executors_does_not_make_a_test_exploratory(self):
        self.assertIn("mix of executors", self.study)
        self.assertRegex(self.study, r"mix of executors[^.]*not[^.]*exploratory")

    def test_the_refusals_of_study_check_are_named(self):
        for words in ("not a metric", "metric_scale", "standardized", "static check"):
            with self.subTest(words=words):
                self.assertIn(words, self.study)

    def test_the_reason_a_run_failed_is_said_to_be_in_the_audit_log(self):
        self.assertIn("run:failed", self.study)

    def test_study_run_starts_a_probe_job_before_a_model_written_by_an_agent(self):
        self.assertIn("probe job", self.study)

    def test_study_record_refuses_a_package_changed_after_staging(self):
        self.assertIn("changed after", self.study)


class StudyConclude(unittest.TestCase):
    """W7: what study conclude and the judge read, as conclude.py and conclusions.py say."""

    def setUp(self):
        self.study = _flat(_bullet(_read("README.md"), "Study design."))

    def test_the_judge_reads_the_aggregate_and_each_ablation_on_its_own(self):
        self.assertIn("aggregate over the seeds", self.study)
        self.assertIn("each ablation", self.study)

    def test_a_correction_of_any_row_a_claim_is_read_from_marks_it_stale(self):
        self.assertRegex(self.study, r"correction of (?:any|one) of them marks (?:it|the claim) stale")

    def test_conclude_refuses_runs_of_another_version_and_makes_the_leak_checks_again(self):
        self.assertIn("leak checks", self.study)
        self.assertRegex(self.study, r"refuses a grid whose final runs were made under another version")

    def test_a_reference_with_a_target_and_no_run_weakens_the_reproduction(self):
        self.assertIn("the check of the pipeline was not made", self.study)


class Harness(unittest.TestCase):
    """W3, W4: what the job of an agent-written model is given, as agentjob.py says."""

    def test_the_study_path_does_not_promise_the_old_job_contents(self):
        readme = _flat(_read("README.md"))
        self.assertNotIn("the job gets the file, the series and the split", readme)
        self.assertIn("one window at a time", _flat(_bullet(_read("README.md"), "A model written by an agent")))

    def test_the_real_cycle_is_described_with_the_harness_it_ran(self):
        agents = _flat(_section(_read("README.md"), "## The same cell, redone by agents"))
        self.assertIn("earlier harness", agents)
        self.assertIn("one window at a time", agents)

    def test_security_says_how_the_harness_is_tested_and_where_it_ran(self):
        row = _flat(next(line for line in _read("SECURITY.md").splitlines()
                         if line.startswith("| An agent writes a model")))
        self.assertIn("tests/test_harness_stream.py", row)
        self.assertIn("earlier harness", row)
        self.assertIn("auditpapers-cpu:1", row)

    def test_security_does_not_call_the_finder_of_the_job_a_refusal(self):
        security = _flat(_read("SECURITY.md"))
        self.assertIn("not a boundary", security)
        self.assertNotIn("at run time, by the job", security)

    def test_the_static_check_row_names_the_allow_list_of_a_model_file(self):
        row = next(line for line in _read("SECURITY.md").splitlines() if line.startswith("| Static check"))
        self.assertIn("allow-list", row)


class RedTeam(unittest.TestCase):
    """W4 (count): the battery's size as the module holds it."""

    def test_security_counts_the_attacks_of_the_battery(self):
        found = re.search(r"Yes: (\d+) attacks", _read("SECURITY.md"))
        self.assertEqual(int(found.group(1)), len(battery.ATTACKS))

    def test_the_readme_counts_the_attacks_of_the_battery(self):
        found = re.search(r"\*\*The red team\.\*\* (\S+) attacks", _read("README.md"))
        self.assertEqual(found.group(1), WORDS[len(battery.ATTACKS)])


class Postgres(unittest.TestCase):
    """W5, W15: the PostgreSQL guards of migration 014 and the connection settings of SQLite."""

    def test_every_guard_file_of_migration_014_is_named_as_not_executed(self):
        readme = _read("README.md")
        for path in sorted((ROOT / "src" / "auditpapers" / "sql" / "postgres").glob("014_*.sql")):
            with self.subTest(file=path.name):
                self.assertIn(path.stem, readme)

    def test_a_raw_connection_is_told_its_two_settings(self):
        readme = _read("README.md")
        self.assertIn("PRAGMA foreign_keys = ON", readme)
        self.assertIn("PRAGMA recursive_triggers = ON", readme)


class Sessions(unittest.TestCase):
    """W6: what the session policy and the compliance judge cover, as policy.py and compliance.py say."""

    def test_the_hidden_reference_is_said_to_be_reachable_through_history(self):
        agents = _flat(_section(_read("README.md"), "## The same cell, redone by agents"))
        self.assertIn("git history", agents)
        row = _flat(next(line for line in _read("SECURITY.md").splitlines()
                         if line.startswith("| The project's own models hidden")))
        self.assertIn("history", row)

    def test_the_compliance_numbers_say_they_were_judged_by_the_earlier_judge(self):
        from auditpapers.session import compliance
        self.assertIn("have not been judged again", compliance.__doc__)
        measures = _flat(_section(_read("README.md"), "## How far the agents can be trusted"))
        self.assertIn("earlier version of the compliance judge", measures)


class Reviewer(unittest.TestCase):
    """W8, W9: the reviewer benchmark runs the development split; the stored baselines carry no stamp."""

    def test_agents_md_says_the_benchmark_command_runs_the_development_split_only(self):
        agents = _read("AGENTS.md")
        after = _flat(agents.split("## Commands", 1)[1].split("## Skills", 1)[0])
        self.assertIn("development split only", after)
        self.assertIn("owner's step", after)

    def test_the_command_table_says_which_split_the_benchmark_runs(self):
        row = next(line for line in _read("README.md").splitlines()
                   if line.startswith("| `auditpapers review benchmark`"))
        self.assertIn("development split", row)

    def test_the_stored_reviewer_baselines_are_said_not_comparable_until_measured_again(self):
        stored = json.loads((ROOT / "benchmarks" / "agents_v0" / "baseline.json").read_text(encoding="utf-8"))
        if all(entry.get("benchmark_sha256") for entry in stored["reviewer"].values()):
            self.skipTest("every stored reviewer baseline carries its stamp")
        self.assertIn("not comparable", _flat(_read("README.md")))


class Lineage(unittest.TestCase):
    """W11: lineage verify checks the metrics a claim is judged against too."""

    def test_check_a_claim_names_what_verify_checks(self):
        check = _flat(_section(_read("README.md"), "### Check a claim"))
        self.assertIn(lineage.AGAINST.strip(), check)


class Statistics(unittest.TestCase):
    """W12: the calibration of Diebold-Mariano and the place of SciPy, as stats/dm.py and checked.py say."""

    def test_the_calibration_figures_name_their_source(self):
        from auditpapers.stats import dm
        self.assertIn("0.066 at 0.034 (H = 96)", " ".join(dm.__doc__.split()))
        readme = _flat(_read("README.md"))
        self.assertIn("tests/test_numerics_dm_calibration.py", readme)
        self.assertIn("6.6%", readme)

    def test_the_readme_says_what_scipy_computes_and_what_is_own_code(self):
        readme = _flat(_read("README.md"))
        self.assertIn("stats/checked.py", readme)
        self.assertIn("SciPy", readme)


class Literature(unittest.TestCase):
    """W2: the literature section as literature.py, leads.py, synthesis.py and extractor.py say."""

    def setUp(self):
        self.text = _flat(_section(_read("README.md"), "## Literature review"))

    def test_full_text_screening_is_not_said_to_be_missing(self):
        self.assertIn("full_text", literature.STAGES)
        self.assertNotIn("Full-text screening and the report are not built", self.text)
        self.assertNotIn("full-text screening and the report, which are not built",
                         _flat(_read("README.md")))

    def test_the_rules_the_code_adds_are_said(self):
        for words in ("96-720", "attest-version", "other unresolved", "one source", "CHECKS"):
            with self.subTest(words=words):
                self.assertIn(words, self.text)


if __name__ == "__main__":
    unittest.main()
