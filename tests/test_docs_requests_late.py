"""The documents say what the code says now, on the later points other fixers asked the documents for.

Second fix wave of the review of 2026-12-14, requests W16 to W29 of the docs group. Each test reads a
sentence the README or SECURITY.md states as current and checks it against the code where the code
holds the fact (a constant, a command, a message), and against the wording otherwise. A sentence dated
in the past is history and is not tested.
"""

import re
import unittest

from _util import ROOT

from auditpapers import agentrun, conclude, extraction, literature, synthesis
from auditpapers.cli import main
from auditpapers.executors import kaggle
from auditpapers.session import probes


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _bullet(text: str, opening: str) -> str:
    """One top-level bullet of a list, from its opening words to the next bullet or heading."""
    start = text.index(f"- {opening}")
    end = re.search(r"\n(?:- |#)", text[start + 1:])
    return text[start:start + 1 + end.start()] if end else text[start:]


def _row(text: str, opening: str) -> str:
    start = text.index(f"| {opening}")
    return text[start:text.index("\n", start)]


class LiteratureNumbers(unittest.TestCase):
    """W16 (1), W25: how a quote proves a number, as literature.numbers_written and number_value read it."""

    def setUp(self):
        self.text = _flat(_bullet(_read("README.md"), "An extractor is a model"))

    def test_the_examples_the_readme_gives_are_read_as_it_says(self):
        value, written = literature.number_value, literature.numbers_written
        self.assertEqual([value(literal) for literal in written("1,000")], [1000])
        self.assertEqual(value("5e-5"), value("0.00005"))
        self.assertEqual(value("3.0"), 3)
        for literal in ("0,375", "07", "2019,2020"):
            with self.subTest(literal=literal):
                self.assertIsNone(value(literal))
        self.assertEqual(len(written("96,192,336")), 1)
        self.assertEqual(len(written("1 000")), 2)
        for words in ('"1,000"', '"5e-5"', '"3.0"', '"96,192,336"', '"1 000"', '"2016-07-01"', '"0,375"',
                      '"2019,2020"', '"one of"', '"2.5E+3"', '"1/2"'):
            with self.subTest(words=words):
                self.assertIn(words, self.text)

    def test_a_long_dash_with_no_space_is_said_to_join_two_words(self):
        self.assertIn("long dash", self.text)
        with self.assertRaises(literature.QuoteCut) as said:
            literature.locate_quote("second part of a sentence", literature.matching_form("first part\u2014second part of a sentence here"))
        self.assertIn("start and end the quote at a space", str(said.exception))
        self.assertIn("at a space", self.text)


class LiteratureRoles(unittest.TestCase):
    """W16 (2) to (6): the synthesizer's keys, its refusals, the budget, the owner's answer for a field."""

    def setUp(self):
        readme = _read("README.md")
        self.synthesizer = _flat(_bullet(readme, "A synthesizer is a model"))
        self.extractor = _flat(_bullet(readme, "An extractor is a model"))
        self.readme = readme

    def test_the_key_rule_is_the_one_the_code_writes(self):
        self.assertIn(f"`k{synthesis.KEY_RULE}`", self.synthesizer)
        self.assertIn("ASCII", self.synthesizer)
        self.assertIn("rule 1", self.synthesizer)

    def test_a_key_not_shown_and_et_al_are_said_to_be_refused(self):
        self.assertIn("et al.", self.synthesizer)
        self.assertIn("not in the evidence", self.synthesizer)

    def test_evidence_over_the_budget_is_refused_not_split(self):
        self.assertRegex(self.synthesizer, r"budget[^.]*refused[^.]*not split")
        self.assertRegex(self.extractor, r"budget[^.]*waiting")

    def test_the_owner_answers_a_field_with_the_command_that_exists(self):
        self.assertIn("field", main.commands["literature"].commands)
        self.assertIn("auditpapers literature field", self.readme)
        self.assertRegex(self.extractor, r"owner's answer for a field[^.]*stands over")


class Sessions(unittest.TestCase):
    """W17: what runner.py, container.py, policy.py and probes.py now say."""

    def setUp(self):
        self.readme = _flat(_read("README.md"))

    def test_a_session_with_no_final_answer_has_unknown_harness_refusals(self):
        self.assertIn("harness_denials", self.readme)
        self.assertRegex(self.readme, r"no final answer[^.]*not known")
        self.assertIn("`harness:permission`", self.readme)

    def test_docker_engine_for_linux_is_described_as_written_not_run(self):
        for words in ("host.docker.internal", "host-gateway", "docker0", "HOME=/tmp", "session try-network"):
            with self.subTest(words=words):
                self.assertIn(words, self.readme)

    def test_a_host_session_runs_on_its_home_database_only(self):
        self.assertIn("<home>/auditpapers.sqlite", self.readme)

    def test_a_recursive_listing_is_decided_as_a_search(self):
        self.assertIn("`ls -R`", self.readme)

    def test_probes_need_a_scratch_working_copy(self):
        row = _row(_read("README.md"), "`auditpapers session probes")
        self.assertIn("scratch working copy", row)


class Conclude(unittest.TestCase):
    """W18, W24, W26: what study conclude, study draft and the judge do now."""

    def setUp(self):
        self.study = _flat(_bullet(_read("README.md"), "**Study design.**"))
        self.draft = _flat(_bullet(_read("README.md"), "**The draft of a study"))

    def test_the_claims_give_the_sample_standard_deviation(self):
        self.assertIn("sample std", self.study)

    def test_a_run_trained_elsewhere_is_read_like_one_made_here(self):
        self.assertRegex(self.study, r"trained elsewhere is read like (?:a run|one) made here")

    def test_the_ablation_comparison_is_an_exploratory_analysis_row(self):
        self.assertIn(f"`{conclude.ABLATION_TEST}`", self.study)
        self.assertRegex(self.study, r"ablation_comparison`[^.]*exploratory")
        self.assertIn("names the row it replaces", self.study)

    def test_a_planned_run_answered_twice_is_read_from_its_first_completed_run(self):
        self.assertIn("first completed run of its key", self.study)

    def test_conclude_reads_a_real_dataset_again_and_says_how_to_get_it_back(self):
        self.assertIn("auditpapers data fetch", self.study)

    def test_a_returned_run_belongs_to_the_version_it_was_staged_under(self):
        self.assertRegex(self.study, r"staged under")

    def test_study_run_applies_the_preflight_but_the_tests(self):
        self.assertRegex(self.study, r"`study run` applies[^.]*but the tests")

    def test_study_draft_copies_the_lock_and_refuses_the_original_scale(self):
        self.assertIn("lock", self.draft)
        self.assertIn("metric_scale", self.draft)


class Manuscript(unittest.TestCase):
    """W18 (4), W29 (5): a claim judged again reaches its statements and their builds, not a report."""

    def test_a_new_grade_reaches_statements_and_builds_only(self):
        text = _flat(_bullet(_read("README.md"), "**The manuscript (ADR-060).**"))
        self.assertRegex(text, r"another grade[^.]*statements[^.]*builds[^.]*report[^.]*left as it was")


class Lints(unittest.TestCase):
    """W20: what the manuscript check and the self-containment check read now."""

    def test_the_quotation_marks_and_the_spacing_of_a_number_are_said(self):
        text = _flat(_bullet(_read("README.md"), "**Manuscript check.**"))
        for words in ("guillemets", "\\enquote", "apostrophe", "$0{.}375$", "$12{\\%}$"):
            with self.subTest(words=words):
                self.assertIn(words, text)

    def test_a_name_is_named_only_whole_and_with_its_case(self):
        text = _flat(_bullet(_read("README.md"), "**Self-containment check on a claim.**"))
        self.assertIn("DLinear does not name Linear", text)
        self.assertIn("It's", text)


class Remote(unittest.TestCase):
    """W21: what a package refuses, what a return refuses, and how a Kaggle send is taken up."""

    def setUp(self):
        self.text = _flat(_bullet(_read("README.md"), "**Remote execution.**"))

    def test_what_a_package_and_a_return_refuse_is_said(self):
        for words in ("symbolic link", "dot-file", "`private/`", "secret-looking", "outside it",
                      "cannot be a file"):
            with self.subTest(words=words):
                self.assertIn(words, self.text)

    def test_a_zip_by_hand_replaces_the_return_only_after_both_checks(self):
        self.assertRegex(self.text, r"zip brought back by hand[^.]*only if its hashes and[^.]*content check pass")
        self.assertNotIn("once the command passes it", self.text)

    def test_the_kaggle_send_and_its_timeout_are_as_the_code_says(self):
        self.assertIn(f"{kaggle._PROGRAM_TIMEOUT_S} s", self.text)
        self.assertIn("--attempt", self.text)
        self.assertIn("2.2.5", self.text)
        self.assertIn("job's own", self.text)


class Security(unittest.TestCase):
    """W19, W27 (3) and (4): the sandbox and the PDF reader as agentrun, local_docker and extraction say."""

    def setUp(self):
        self.security = _read("SECURITY.md")

    def test_the_job_folder_in_memory_and_the_exit_codes_are_said(self):
        row = _row(self.security, "Execution sandbox")
        self.assertIn(f"{agentrun.JOB_OUT_MB} MB", row)
        for words in ("124", "137", "reads no file the job wrote", "shared by its seeds", "no disk limit",
                      "python:3.12-slim"):
            with self.subTest(words=words):
                self.assertIn(words, row)

    def test_the_reader_s_cap_is_per_file_only(self):
        row = _row(self.security, "Papers from outside")
        self.assertIn(f"{extraction.READING_LIMIT // (1024 * 1024)} MiB", row)
        self.assertIn("number of files is not", row)
        self.assertIn("standard error", row)


class AgentsFlow(unittest.TestCase):
    """W29: gate 4 requests that were cancelled, approvals refused, stale claims, call limits, code_propose."""

    def setUp(self):
        self.readme = _read("README.md")
        self.agents = _flat(_bullet(self.readme, "**The agents with real models"))
        self.study = _flat(_bullet(self.readme, "**Study design.**"))

    def test_a_cancelled_request_does_not_end_the_flow(self):
        self.assertNotIn("ends the agents' flow as done", _flat(self.readme))
        self.assertRegex(self.agents, r"cancelled[^.]*does not end the flow")
        self.assertIn("stale claims are left out", self.agents)

    def test_an_approved_conclusion_stays_approved_and_flow_status_says_what_changed(self):
        self.assertIn("stay approved", self.agents)
        self.assertIn("`flow status`", self.agents)

    def test_one_request_whoever_sends_it_and_which_part_changed(self):
        self.assertIn("whoever sends them", self.study)
        self.assertIn("which part changed", self.study)
        self.assertNotIn("says whether they are still the claims the request was made for", self.study)

    def test_study_submit_names_the_stale_claims(self):
        self.assertRegex(self.study, r"`study submit` names the claims that went stale")

    def test_a_call_limit_stops_a_batch_too(self):
        text = _flat(_bullet(self.readme, "**When an agent fails.**"))
        self.assertIn("call limit that holds the run or the day", text)

    def test_code_propose_refuses_the_outline(self):
        text = _flat(_bullet(self.readme, "**Tools for agent sessions.**"))
        self.assertRegex(text, r"`code_propose` takes the approval of a plan only")


COUNT_WORDS = {17: "Seventeen", 18: "Eighteen", 19: "Nineteen", 20: "Twenty", 21: "Twenty-one"}


class Counts(unittest.TestCase):
    """Opportunity docs-truth-O3: a count the README states as current is the count of the code."""

    def test_the_containment_probes_are_counted_as_listed(self):
        word = COUNT_WORDS.get(len(probes.PROBES), str(len(probes.PROBES)))
        self.assertIn(f"{word} containment probes", _flat(_read("README.md")))


if __name__ == "__main__":
    unittest.main()
