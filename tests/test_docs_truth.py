"""The published documents say what the code and the records say: counts, what ran, what is read.

Each test reads a sentence the README, SECURITY.md, AGENTS.md, the skill or .env.example states as
current and checks it against the code where the code holds the fact (a constant, a command, a
docstring, a message) or against a tracked record, and against the wording otherwise. A sentence
dated in the past is history and is not tested here. There is one class per subject of the
documents. An id at the start of a docstring (docs-truth-P4, W12, docs-check-1, R-0141) is the
point of a review that asked the documents for that sentence.
"""

import ast
import json
import re
import unittest

import yaml
from _util import ROOT

from auditpapers import agentrun, conclude, grid, lineage, literature, pdf_reading, synthesis
from auditpapers.cli import main
from auditpapers.executors import kaggle, local_docker
from auditpapers.redteam import battery
from auditpapers.review import benchmark
from auditpapers.session import compliance, container, probes
from auditpapers.stats import dm
from auditpapers.tools import Registry, experiment, proposals

# A count the documents write as a word, read back as a number.
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

# A count of the code, as the word that opens the sentence of the document that states it.
COUNT_WORDS = {17: "Seventeen", 18: "Eighteen", 19: "Nineteen", 20: "Twenty", 21: "Twenty-one",
               22: "Twenty-two", 23: "Twenty-three", 27: "Twenty-seven"}


def _number(word: str) -> int:
    return int(word) if word.isdigit() else WORDS[word.lower()]


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _bullet(text: str, opening: str) -> str:
    """One top-level bullet of a list, from its bold opening to the next bold bullet or heading."""
    start = text.index(f"- **{opening}")
    end = re.search(r"\n(?:- \*\*|#)", text[start + 1:])
    return text[start:start + 1 + end.start()] if end else text[start:]


def _plain_bullet(text: str, opening: str) -> str:
    """One bullet of a list, from its opening words as written to the next bullet or heading.

    Unlike `_bullet` it adds no bold marks to the opening and ends at a bullet of any kind, so it
    also reads a bullet nested under another.
    """
    start = text.index(f"- {opening}")
    end = re.search(r"\n(?:- |#)", text[start + 1:])
    return text[start:start + 1 + end.start()] if end else text[start:]


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    end = re.search(r"\n#{1,3} ", text[start + len(heading):])
    return text[start:start + len(heading) + end.start()] if end else text[start:]


def _row(text: str, opening: str) -> str:
    start = text.index(f"| {opening}")
    return text[start:text.index("\n", start)]


class CurrentState(unittest.TestCase):
    def test_the_opening_box_does_not_deny_the_runs_with_real_models(self):
        """docs-truth-P4: the README reports real-model cycles and measures; the box said none ran."""
        box = _flat(" ".join(line.lstrip("> ") for line in _read("README.md").splitlines()
                             if line.startswith(">")))
        self.assertIn("Current state", box)
        self.assertNotIn("not against real models", box)
        self.assertIn("real models", box)
        self.assertIn("#verified-and-not-verified", box)


class Counts(unittest.TestCase):
    """A count the documents state as current is the count of the code or of a tracked record."""

    def test_the_tools_of_agent_sessions_are_counted_as_registered(self):
        """docs-truth-P8: read-and-compute tools and tools that change state, as the registry has them."""
        changing = set(proposals.register(Registry()).tools)
        reading = set(experiment.register().tools) - changing
        bullet = _flat(_bullet(_read("README.md"), "Tools for agent sessions"))
        stated = re.search(r"(\w+) read-and-compute tools", bullet)
        self.assertEqual(_number(stated.group(1)), len(reading), bullet[:120])
        stated = re.search(r"(\w+) tools change state", bullet)
        self.assertEqual(_number(stated.group(1)), len(changing))

    def test_the_development_split_is_counted_as_labelled(self):
        """docs-truth-P8: the scripts and planted bugs of the development split, from labels.yaml."""
        cases = yaml.safe_load(_read("benchmarks/reviewer_v0/labels.yaml"))["cases"]
        bugs = sum(len(case.get("bugs") or []) for case in cases)
        stated = re.search(r"now (\d+) scripts and (\d+) planted bugs", _flat(_read("README.md")))
        self.assertIsNotNone(stated, "the README does not state the current size of the development split")
        self.assertEqual((int(stated.group(1)), int(stated.group(2))), (len(cases), bugs))

    def test_the_literature_entry_counts_the_registry_clients(self):
        """docs-truth-P5: one client per module of registries/, and the flow that ran is not denied."""
        clients = [path for path in (ROOT / "src/auditpapers/registries").glob("*.py")
                   if path.stem not in ("__init__", "base")]
        bullet = _flat(_bullet(_read("README.md"), "Literature review"))
        stated = re.search(r"(\w+) registry clients", bullet)
        self.assertEqual(_number(stated.group(1)), len(clients))
        self.assertNotIn("Nothing downloads", bullet)
        self.assertNotIn("no review has been run", bullet)

    def test_the_layout_names_every_benchmark_and_example(self):
        """docs-truth-P8: the layout lists each folder of benchmarks/ and protocols/examples/."""
        text = _read("README.md")
        layout = text[text.index("## Layout"):text.index("## Credits")]
        for folder in [*(ROOT / "benchmarks").iterdir(), *(ROOT / "protocols/examples").iterdir()]:
            if folder.is_dir():
                self.assertIn(folder.name, layout, f"the layout does not name {folder.name}")

    def test_the_containment_probes_are_counted_as_listed(self):
        """Opportunity docs-truth-O3: a count the README states as current is the count of the code."""
        word = COUNT_WORDS.get(len(probes.PROBES), str(len(probes.PROBES)))
        self.assertIn(f"{word} containment probes", _flat(_read("README.md")))


class Layout(unittest.TestCase):
    """The README's Layout, where AGENTS.md sends a reader to find things, names every module."""

    def test_the_layout_names_every_module_and_package_of_the_source(self):
        """Final review R-0249: the Layout named 34 of 77 modules and none of the core (store, db, cli, approvals)."""
        readme = _read("README.md")
        layout = readme[readme.index("## Layout"):readme.index("## Credits")]
        named = set(re.findall(r"[\w.]+\.py|\w+/", layout))
        source = ROOT / "src" / "auditpapers"
        expected = {path.name for path in source.glob("*.py") if path.name != "__init__.py"}
        expected |= {f"{path.name}/" for path in source.iterdir() if (path / "__init__.py").is_file()}
        self.assertEqual(sorted(expected - named), [])


class BeforeYouStart(unittest.TestCase):
    """The README says, before any command, which images the code runs and how each is made."""

    def test_every_image_the_code_runs_is_given_with_the_command_that_makes_it(self):
        """Final review R-0141: three of the four images were made nowhere before the commands that need them, and the escape tests were said to be skipped where they fail."""
        readme = _read("README.md")
        start = readme.index("## Before you start")
        section = readme[start:readme.index("\n## ", start + 1)]
        made = {local_docker.DEFAULT_IMAGE: f"docker pull {local_docker.DEFAULT_IMAGE}",
                agentrun.JOB_IMAGE: f"docker build -t {agentrun.JOB_IMAGE} .",
                pdf_reading.IMAGE: f"docker build -t {pdf_reading.IMAGE} docker/extract",
                container.IMAGE: f"docker build -t {container.IMAGE} docker/session"}
        for image, command in made.items():
            with self.subTest(image=image):
                self.assertIn(f"| `{image}` | `{command}` |", section)
        tests = _flat(readme[readme.index("## Tests"):readme.index("## Layout")])
        self.assertIn(f"`docker pull {local_docker.DEFAULT_IMAGE}`", tests)


class SmokeRun(unittest.TestCase):
    """The README's smoke run section says where the smoke run records what it makes."""

    def test_the_smoke_run_says_it_records_in_the_home_it_is_run_on(self):
        """Final review R-0235: the smoke run was shown with no word that it writes its runs and claims into the protocol's project of the home it runs on."""
        readme = _read("README.md")
        start = readme.index("### The whole cycle in seconds")
        section = _flat(readme[start:readme.index("\n### ", start + 1)])
        self.assertIn("`pilot-synthetic`", section)
        self.assertIn("`AUDITPAPERS_HOME`", section)
        self.assertIn("`var`", section)
        self.assertIn("scratch folder", section)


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


class Conclude(unittest.TestCase):
    """W18, W24, W26: what study conclude, study draft and the judge do now."""

    def setUp(self):
        self.study = _flat(_plain_bullet(_read("README.md"), "**Study design.**"))
        self.draft = _flat(_plain_bullet(_read("README.md"), "**The draft of a study"))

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


class AgentsFlow(unittest.TestCase):
    """W29: gate 4 requests that were cancelled, approvals refused, stale claims, call limits, code_propose."""

    def setUp(self):
        self.readme = _read("README.md")
        self.agents = _flat(_plain_bullet(self.readme, "**The agents with real models"))
        self.study = _flat(_plain_bullet(self.readme, "**Study design.**"))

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
        text = _flat(_plain_bullet(self.readme, "**When an agent fails.**"))
        self.assertIn("call limit that holds the run or the day", text)

    def test_code_propose_refuses_the_outline(self):
        text = _flat(_plain_bullet(self.readme, "**Tools for agent sessions.**"))
        self.assertRegex(text, r"`code_propose` takes the approval of a plan only")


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
        self.assertEqual(found.group(1), COUNT_WORDS[len(battery.ATTACKS)])


class Sessions(unittest.TestCase):
    """W6, W17: what a session is held to and what is known of it, as runner.py, container.py, policy.py,
    probes.py and compliance.py say."""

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

    def test_the_hidden_reference_is_said_to_be_reachable_through_history(self):
        agents = _flat(_section(_read("README.md"), "## The same cell, redone by agents"))
        self.assertIn("git history", agents)
        row = _flat(next(line for line in _read("SECURITY.md").splitlines()
                         if line.startswith("| The project's own models hidden")))
        self.assertIn("history", row)

    def test_the_compliance_numbers_say_they_were_judged_by_the_earlier_judge(self):
        self.assertIn("have not been judged again", compliance.__doc__)
        measures = _flat(_section(_read("README.md"), "## How far the agents can be trusted"))
        self.assertIn("earlier version of the compliance judge", measures)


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
        self.assertIn(f"{pdf_reading.READING_LIMIT // (1024 * 1024)} MiB", row)
        self.assertIn("number of files is not", row)
        self.assertIn("standard error", row)


class Adapters(unittest.TestCase):
    def test_security_says_what_ran_through_the_cli_adapters(self):
        """docs-truth-P6: the CLI adapters carried the real cycles, measures and the literature flow."""
        limits = _flat(_read("SECURITY.md").split("## Known limits", 1)[1].split("##", 1)[0])
        self.assertNotIn("each answered one real question", limits)
        for date in ("2026-12-06", "2026-12-07"):
            self.assertIn(date, limits)
        self.assertIn("gateway adapter", limits)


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


class Holdout(unittest.TestCase):
    """docs-check-6: the reserved split's default folder is inside the project folder, git-ignored."""

    def test_the_default_folder_is_named_and_not_called_outside(self):
        default = benchmark.holdout_dir.__code__.co_consts
        self.assertIn("reviewer_holdout", default, "review/benchmark.py changed its default: update this test")
        self.assertIn("/private/", _read(".gitignore").split())
        lines = _read(".env.example").splitlines()
        at = next(n for n, line in enumerate(lines) if "AUDITPAPERS_HOLDOUT_DIR" in line)
        security = _flat(_read("SECURITY.md"))
        start = security.index("`AUDITPAPERS_HOLDOUT_DIR`")
        for name, said in ((".env.example", lines[at - 1]), ("SECURITY.md", security[start:start + 250])):
            with self.subTest(document=name):
                self.assertNotIn("outside the repository", said)
                self.assertIn("private/reviewer_holdout", said)


class Lineage(unittest.TestCase):
    """W11: lineage verify checks the metrics a claim is judged against too."""

    def test_check_a_claim_names_what_verify_checks(self):
        check = _flat(_section(_read("README.md"), "### Check a claim"))
        self.assertIn(lineage.AGAINST.strip(), check)


class Statistics(unittest.TestCase):
    """W12, docs-check-1: the calibration of Diebold-Mariano and the place of SciPy, as stats/dm.py and
    checked.py say; stats/dm.py gives no threshold, and the test over-rejects at every horizon measured."""

    FIGURES = (("5.4%", "0.054 at (h-1)/n = 0.008 (H = 24)"),
               ("6.6%", "0.066 at 0.034 (H = 96)"),
               ("11.6%", "0.116 at 0.132 (H = 336)"),
               ("21.3%", "0.213 at 0.333 (H = 720)"))

    def setUp(self):
        self.bullet = _flat(_bullet(_read("README.md"), "Statistics."))

    def test_no_threshold_the_code_does_not_give(self):
        self.assertNotIn("above about 0.01", self.bullet)

    def test_the_rates_are_the_ones_stats_dm_records(self):
        doc = _flat(dm.__doc__)
        for written, recorded in self.FIGURES:
            with self.subTest(written=written):
                self.assertIn(recorded, doc, "stats/dm.py changed its figures: update this test and the README")
                self.assertIn(written, self.bullet)
        self.assertIn("every horizon measured", self.bullet)

    def test_the_calibration_figures_name_their_source(self):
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


class LiteratureNumbers(unittest.TestCase):
    """W16 (1), W25: how a quote proves a number, as literature.numbers_written and number_value read it."""

    def setUp(self):
        self.text = _flat(_plain_bullet(_read("README.md"), "An extractor is a model"))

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
        self.synthesizer = _flat(_plain_bullet(readme, "A synthesizer is a model"))
        self.extractor = _flat(_plain_bullet(readme, "An extractor is a model"))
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


class Manuscript(unittest.TestCase):
    """W18 (4), W29 (5): a claim judged again reaches its statements and their builds, not a report."""

    def test_a_new_grade_reaches_statements_and_builds_only(self):
        text = _flat(_plain_bullet(_read("README.md"), "**The manuscript (ADR-060).**"))
        self.assertRegex(text, r"another grade[^.]*statements[^.]*builds[^.]*report[^.]*left as it was")


class Lints(unittest.TestCase):
    """W20: what the manuscript check and the self-containment check read now."""

    def test_the_quotation_marks_and_the_spacing_of_a_number_are_said(self):
        text = _flat(_plain_bullet(_read("README.md"), "**Manuscript check.**"))
        for words in ("guillemets", "\\enquote", "apostrophe", "$0{.}375$", "$12{\\%}$"):
            with self.subTest(words=words):
                self.assertIn(words, text)

    def test_a_name_is_named_only_whole_and_with_its_case(self):
        text = _flat(_plain_bullet(_read("README.md"), "**Self-containment check on a claim.**"))
        self.assertIn("DLinear does not name Linear", text)
        self.assertIn("It's", text)


class Remote(unittest.TestCase):
    """W21: what a package refuses, what a return refuses, and how a Kaggle send is taken up."""

    def setUp(self):
        self.text = _flat(_plain_bullet(_read("README.md"), "**Remote execution.**"))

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


class Skill(unittest.TestCase):
    """What AGENTS.md says of the skill, and what the skill says of the work and of the static checks."""

    def test_agents_md_does_not_say_a_client_loads_the_skill(self):
        """docs-truth-P7: nothing loads skills/; AGENTS.md said the skill serves both clients."""
        agents = _flat(_read("AGENTS.md"))
        self.assertNotIn("serves both clients", agents)
        self.assertIn("roles/programmer.yaml", agents)

    def test_the_skill_describes_the_make_model_contract(self):
        """docs-truth-P7: the agent writes a model; the harness prepares windows and writes the table."""
        skill = _read("skills/auditpapers-experiment/SKILL.md")
        self.assertIn("make_model(lookback, horizon, channels, seed)", skill)
        for replaced in ("windows.prepare", "predictions_frame", "leakage.run_all", "write_table"):
            self.assertNotIn(replaced, skill)

    def test_the_static_checks_are_not_said_to_catch_the_paper_s_code(self):
        """docs-check-5: the static checks read imports and calls; they cannot tell the target paper's code."""
        skill = _flat(_read("skills/auditpapers-experiment/SKILL.md"))
        self.assertNotIn("The static checks of gate 2 refuse a file that does", skill)
        sentence = skill[skill.index("The static checks of gate 2"):].split(";")[0]
        self.assertNotIn("target paper", sentence)
        self.assertIn("import", sentence)


# Variables the code reads that are not the owner's to set: the job's own (set by the project's wrappers
# for the job), the operating system's, and the `docker` program's own, passed on to it as they are.
NOT_THE_OWNERS = re.compile(r"AP_[A-Z_]+|CUBLAS_WORKSPACE_CONFIG|DOCKER_[A-Z_]+|PATH|PATHEXT|SYSTEMROOT|TEMP|TMP"
                            r"|HOME|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA")


def _string(node, constants: dict):
    """The string a node stands for: a literal, a sum of literals, or the name of a string constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _string(node.left, constants), _string(node.right, constants)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.Attribute):                  # openalex.KEY_ENV, self.api_key_env
        return constants.get(node.attr)
    return None


def _strings(node, constants: dict) -> list[str]:
    """The strings a tuple or list stands for, a literal one or a constant."""
    if isinstance(node, ast.Name) and isinstance(constants.get(node.id), tuple):
        return list(constants[node.id])
    if isinstance(node, (ast.Tuple, ast.List)):
        return [value for value in (_string(item, constants) for item in node.elts) if value is not None]
    return []


def _environ(node) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "environ"
            and isinstance(node.value, ast.Name) and node.value.id == "os")


def _argument(node):
    """The node naming the variable, when the node reads one from os.environ."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        function = node.func
        if (function.attr == "get" and _environ(function.value)) or (
                function.attr == "getenv" and isinstance(function.value, ast.Name) and function.value.id == "os"):
            return node.args[0] if node.args else None
    if isinstance(node, ast.Subscript) and _environ(node.value):
        return node.slice
    if isinstance(node, ast.Compare) and any(_environ(other) for other in node.comparators):
        return node.left
    return None


def variables_read(sources: dict[str, str]) -> dict[str, set[str]]:
    """Every variable the given modules read from the environment, with the modules that read it.

    Read means os.environ.get(...), os.getenv(...), os.environ[...] or `... in os.environ`, with a
    literal name, a string constant of a module or a class (`KEY_ENV`, `api_key_env`), or the loop
    name of a comprehension over a tuple of names (`for name in _PASSED_ON`). A name that is computed
    at run time is not seen.
    """
    trees = {path: ast.parse(text) for path, text in sources.items()}
    constants: dict = {}
    bodies = [tree.body for tree in trees.values()]
    bodies += [node.body for tree in trees.values() for node in tree.body if isinstance(node, ast.ClassDef)]
    for _ in range(2):                         # twice, so that a tuple may name a constant of another module
        for body in bodies:
            for node in body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if len(targets) == 1 and isinstance(targets[0], ast.Name):
                        value = _string(node.value, constants)
                        if value is None and isinstance(node.value, ast.Tuple):
                            value = tuple(_strings(node.value, constants)) or None
                        if value is not None:
                            constants[targets[0].id] = value
    found: dict[str, set[str]] = {}
    for path, tree in trees.items():
        seen = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            loops = {generator.target.id: _strings(generator.iter, constants) for generator in node.generators
                     if isinstance(generator.target, ast.Name)}
            for inner in ast.walk(node):
                argument = _argument(inner)
                if isinstance(argument, ast.Name) and argument.id in loops:
                    seen.add(id(inner))
                    for name in loops[argument.id]:
                        found.setdefault(name, set()).add(path)
        for node in ast.walk(tree):
            argument = _argument(node)
            if argument is None or id(node) in seen:
                continue
            name = _string(argument, constants)
            if name is not None:
                found.setdefault(name, set()).add(path)
    return found


class Variables(unittest.TestCase):
    def setUp(self):
        self.read = variables_read({str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
                                    for path in sorted((ROOT / "src" / "auditpapers").rglob("*.py"))})

    def test_every_variable_the_code_reads_is_documented(self):
        """docs-truth-P10, opportunity O6: every variable the code reads is in .env.example, README or SECURITY.

        The names are found in the code (docs-check-2: a fixed list of four names missed every
        variable added later), so a variable read by new code fails here until it is documented.
        """
        documents = _read(".env.example") + _read("README.md") + _read("SECURITY.md")
        for name in ("AUDITPAPERS_HUMAN", "AUDITPAPERS_HOLDOUT_DIR", "AUDITPAPERS_HOME", "OPENALEX_API_KEY",
                     "LITELLM_API_KEY", "KAGGLE_CONFIG_DIR", "KAGGLE_API_" + "TOKEN", "CLAUDE_CODE_OAUTH_" + "TOKEN"):
            self.assertIn(name, self.read, f"the scan no longer sees {name}: the scan or the code changed")
        missing = sorted(f"{name} (read by {', '.join(sorted(modules))})" for name, modules in self.read.items()
                         if not NOT_THE_OWNERS.fullmatch(name) and name not in documents)
        self.assertEqual(missing, [])

    def test_the_scan_sees_a_variable_new_code_reads(self):
        """The scan finds a name however the code spells the read; the old fixed list could not."""
        planted = {"a.py": 'import os\nKEY_ENV = "NEW_" + "KEY"\nx = os.environ.get(KEY_ENV)\n',
                   "b.py": 'import os\nNAMES = ("ONE_NAME", "TWO_NAME")\n'
                           'y = {n: os.environ[n] for n in NAMES if n in os.environ}\nz = os.getenv("THIRD")\n',
                   "c.py": 'import os\nclass P:\n    url_env: str = "FOURTH"\n'
                           '    def f(self):\n        return os.environ.get(self.url_env)\n'}
        self.assertEqual(sorted(variables_read(planted)), ["FOURTH", "NEW_KEY", "ONE_NAME", "THIRD", "TWO_NAME"])

    def test_the_human_actor_is_documented_as_a_role(self):
        """AGENTS.md rule 10: the human actor is a role such as human:owner, never a person's name."""
        example = _read(".env.example")
        self.assertRegex(example, r"#\s*AUDITPAPERS_HUMAN=human:owner")


if __name__ == "__main__":
    unittest.main()
