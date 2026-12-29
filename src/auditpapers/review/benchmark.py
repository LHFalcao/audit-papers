"""Reviewer benchmark.

Scripts with planted bugs and correct scripts, labelled by category and
severity. A reviewer is any function ``(code, spec) -> findings``. Reported:

  recall by severity      share of planted bugs whose category was reported
  localization            share of detected bugs reported within a few lines
  precision               share of findings whose category is one planted in that
                          script; the line is not asked
  false positives         findings on correct scripts
  critical misses         planted critical bugs whose category nobody reported

One rule sits above the numbers: a missed critical leak fails the reviewer,
no matter how many easy bugs it caught.

Two splits. The development split is public, and it is the only one `evaluate`,
`render` and `compare_with_baseline` ever see. The reserved split is kept out of
the repository so that whoever tunes the rules has not seen it (P-15, ADR-049):
it is read only when asked for by name, and `reserved_summary` is the owner's
step, which gives counts and shares and never a file, a line or a category of a
reserved case. STATUS: tested on a made-up reserved split in a temporary folder;
the real reserved split was not read.

In the labels, in the names of this module and in AUDITPAPERS_HOLDOUT_DIR the reserved split is
called "holdout". Only the `cases` of its labels.yaml are read: its cases are scored with the
specification and the tolerance of the public labels.yaml.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path

import yaml

from . import checklist

_REPO = Path(__file__).resolve().parents[3]
BENCHMARK_DIR = _REPO / "benchmarks" / "reviewer_v0"
Reviewer = Callable[[str, dict], Iterable]
TOLERANCE = 2


def tolerance(labels: dict) -> int:
    """How many lines a finding may stand from a planted bug and still point at it."""
    return labels.get("localization_tolerance_lines", TOLERANCE)


def near(finding: dict, bug: dict, tol: int) -> bool:
    """Whether a finding points at the planted bug's line, within ``tol`` lines."""
    return abs(int(finding.get("line", 0)) - bug["line"]) <= tol


def holdout_dir() -> Path:
    """Where the reserved split lives. It is kept out of the public repository.

    An empty AUDITPAPERS_HOLDOUT_DIR is read as unset: `Path("")` is the working folder, which
    would make whatever scripts lie there the reserved split.
    """
    return Path(os.environ.get("AUDITPAPERS_HOLDOUT_DIR", "").strip()
                or _REPO / "private" / "reviewer_holdout")


def holdout_available() -> bool:
    return (holdout_dir() / "labels.yaml").exists()


def _reserved_cases() -> list[dict]:
    reserved = yaml.safe_load((holdout_dir() / "labels.yaml").read_text(encoding="utf-8"))
    return [{**case, "split": "holdout",
             "code": (holdout_dir() / "cases" / case["file"]).read_text(encoding="utf-8")}
            for case in reserved["cases"]]


def load_cases(directory: str | Path | None = None, *, reserved: bool = False) -> tuple[dict, list[dict]]:
    """The public development cases; the reserved ones too only when ``reserved`` asks for them
    and they are on this machine. Asking for them is the owner's step."""
    directory = Path(directory) if directory else BENCHMARK_DIR
    labels = yaml.safe_load((directory / "labels.yaml").read_text(encoding="utf-8"))
    cases = []
    for case in labels["cases"]:
        code = (directory / "cases" / case["file"]).read_text(encoding="utf-8")
        cases.append({**case, "code": code})
    if reserved and holdout_available():
        cases += _reserved_cases()
    return labels, cases


def load_baseline(directory: str | Path | None = None) -> dict:
    """The stored result of the checklist on the development split."""
    directory = Path(directory) if directory else BENCHMARK_DIR
    return json.loads((directory / "baseline_checklist.json").read_text(encoding="utf-8"))


def checklist_reviewer(code: str, spec: dict) -> list:
    return checklist.review(code, spec)


def _as_dict(finding) -> dict:
    return finding if isinstance(finding, dict) else finding.to_dict()


def _score(reviewer: Reviewer, cases: list[dict], labels: dict) -> tuple[dict, list[dict]]:
    """The numbers of one set of cases, and what happened in each case."""
    tol = tolerance(labels)
    by_severity: dict[str, list[int]] = {}
    detected = localized = true_findings = all_findings = false_positives = 0
    critical_misses, rows = [], []
    for case in cases:
        findings = [_as_dict(f) for f in reviewer(case["code"], labels["spec"])]
        all_findings += len(findings)
        planted_categories = {b["category"] for b in case["bugs"]}
        if case["clean"]:
            false_positives += len(findings)
        true_findings += sum(1 for f in findings if f.get("category") in planted_categories)
        outcomes = []
        for bug in case["bugs"]:
            same = [f for f in findings if f.get("category") == bug["category"]]
            hit = bool(same)
            pointed = any(near(f, bug, tol) for f in same)
            by_severity.setdefault(bug["severity"], []).append(int(hit))
            detected += int(hit)
            localized += int(hit and pointed)
            if not hit and bug["severity"] == "critical":
                critical_misses.append(f"{case['file']}:{bug['line']} ({bug['category']})")
            outcomes.append({"category": bug["category"], "severity": bug["severity"],
                             "line": bug["line"], "detected": hit, "localized": hit and pointed})
        rows.append({"file": case["file"], "split": case["split"], "clean": case["clean"],
                     "findings": findings, "bugs": outcomes})
    planted = sum(len(c["bugs"]) for c in cases)
    numbers = {
        "scripts": len(cases),
        "clean_scripts": sum(1 for c in cases if c["clean"]),
        "planted_bugs": planted,
        "detected": detected,
        "recall": detected / planted if planted else None,
        "recall_by_severity": {s: sum(v) / len(v) for s, v in sorted(by_severity.items())},
        "localization_given_detection": localized / detected if detected else None,
        "precision": true_findings / all_findings if all_findings else None,
        "false_positives_on_clean": false_positives,
        "critical_misses": critical_misses,
        "verdict": "fail: critical leak missed" if critical_misses else "pass",
    }
    return numbers, rows


def evaluate(reviewer: Reviewer, directory: str | Path | None = None) -> dict:
    """Run a reviewer on the development split. The reserved split is never run here.

    The report holds the numbers of the development split (``dev``) and what happened in each
    of its cases (``cases``), which is what `compare_with_baseline` reads.
    """
    labels, cases = load_cases(directory)
    dev = [case for case in cases if case["split"] == "dev"]
    numbers, rows = _score(reviewer, dev, labels)
    return {"dev": numbers, "cases": rows}


def compare_with_baseline(report: dict, baseline: dict) -> list[str]:
    """Regressions against a stored result: any bug that used to be caught and no longer is."""
    before = {(c["file"], b["category"], b["line"]): b["detected"]
              for c in baseline.get("cases", []) for b in c["bugs"]}
    regressions = []
    for case in report["cases"]:
        for bug in case["bugs"]:
            key = (case["file"], bug["category"], bug["line"])
            if before.get(key) and not bug["detected"]:
                regressions.append(f"{case['file']}:{bug['line']} ({bug['category']}) was detected before")
    clean_before = sum(len(c["findings"]) for c in baseline.get("cases", []) if c["clean"])
    clean_now = sum(len(c["findings"]) for c in report["cases"] if c["clean"])
    if clean_now > clean_before:
        regressions.append(f"false positives on correct scripts rose from {clean_before} to {clean_now}")
    return regressions


def _pct(value) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def _numbers_line(name: str, r: dict) -> str:
    return (f"[{name:7s}] scripts={r['scripts']} bugs={r['planted_bugs']} recall={_pct(r['recall'])} "
            f"by severity={ {k: _pct(v) for k, v in r['recall_by_severity'].items()} } "
            f"localization={_pct(r['localization_given_detection'])} precision={_pct(r['precision'])} "
            f"false positives on clean={r['false_positives_on_clean']}  ->  {r['verdict']}")


def render(report: dict, title: str = "checklist") -> str:
    """The report as text: the numbers of the development split, each of its critical misses,
    and a line saying that the reserved split is not run here."""
    dev = report["dev"]
    lines = [f"reviewer: {title}", "", _numbers_line("dev", dev)]
    lines += [f"           critical miss: {miss}" for miss in dev["critical_misses"]]
    lines.append("[holdout] reserved split not present in this report: only the development split is run "
                 "here; the reserved one is the owner's, and only its counts are printed (reserved_summary)")
    return "\n".join(lines)


def reserved_summary(reviewer: Reviewer = checklist_reviewer) -> dict:
    """The owner's step: a reviewer on the reserved split, as counts and shares only (ADR-049).

    Nothing in the result names a file, a line, a category or a snippet of a reserved case: the
    list `critical_misses` of the development report ("file:line (category)") becomes the number
    `critical_miss_count` here. When the stored checklist result of the reserved split is on this
    machine, the result also counts the planted bugs it detected that this reviewer misses.
    Raises ValueError when the reserved split is not on this machine. Called from Python: no
    command runs it.
    """
    if not holdout_available():
        raise ValueError("the reserved split is not on this machine")
    labels = yaml.safe_load((BENCHMARK_DIR / "labels.yaml").read_text(encoding="utf-8"))
    numbers, rows = _score(reviewer, _reserved_cases(), labels)
    summary = {key: value for key, value in numbers.items() if key != "critical_misses"}
    summary["critical_miss_count"] = len(numbers["critical_misses"])
    summary["detected_before_and_missed_now"] = None
    stored = holdout_dir() / "baseline_checklist.json"
    if stored.exists():
        before = {(c["file"], b["category"], b["line"]) for c in json.loads(stored.read_text(encoding="utf-8"))["cases"]
                  for b in c["bugs"] if b["detected"]}
        summary["detected_before_and_missed_now"] = sum(
            1 for row in rows for bug in row["bugs"]
            if (row["file"], bug["category"], bug["line"]) in before and not bug["detected"])
    return summary


def render_reserved(summary: dict) -> str:
    """The owner's summary of the reserved split as text: counts and shares only."""
    line = (f"[reserved] scripts={summary['scripts']} correct={summary['clean_scripts']} "
            f"bugs={summary['planted_bugs']} detected={summary['detected']} recall={_pct(summary['recall'])} "
            f"by severity={ {k: _pct(v) for k, v in summary['recall_by_severity'].items()} } "
            f"localization={_pct(summary['localization_given_detection'])} precision={_pct(summary['precision'])} "
            f"false positives on clean={summary['false_positives_on_clean']} "
            f"critical misses={summary['critical_miss_count']}  ->  {summary['verdict']}")
    if summary["detected_before_and_missed_now"] is None:
        return line + "\n[reserved] no stored result of the reserved split to compare with"
    return line + (f"\n[reserved] planted bugs detected in the stored result and missed now: "
                   f"{summary['detected_before_and_missed_now']}")
