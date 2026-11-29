"""Reviewer benchmark.

Scripts with planted bugs and correct scripts, labelled by category and
severity, with a reserved (holdout) subset. A reviewer is any function
``(code, spec) -> findings``. Reported per split:

  recall by severity      share of planted bugs whose category was reported
  localization            share of detected bugs reported within a few lines
  precision               share of findings that match a planted bug
  false positives         findings on correct scripts
  critical misses         planted critical bugs nobody reported

One rule sits above the numbers: a missed critical leak fails the reviewer,
no matter how many easy bugs it caught.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Iterable

import yaml

from . import checklist

_REPO = Path(__file__).resolve().parents[3]
BENCHMARK_DIR = _REPO / "benchmarks" / "reviewer_v0"
Reviewer = Callable[[str, dict], Iterable]


def holdout_dir() -> Path:
    """Where the reserved split lives. It is kept out of the public repository."""
    return Path(os.environ.get("AUDITPAPERS_HOLDOUT_DIR", _REPO / "private" / "reviewer_holdout"))


def holdout_available() -> bool:
    return (holdout_dir() / "labels.yaml").exists()


def load_cases(directory: str | Path | None = None) -> tuple[dict, list[dict]]:
    """Public development cases, plus the reserved split when it is present on this machine."""
    directory = Path(directory) if directory else BENCHMARK_DIR
    labels = yaml.safe_load((directory / "labels.yaml").read_text(encoding="utf-8"))
    cases = []
    for case in labels["cases"]:
        code = (directory / "cases" / case["file"]).read_text(encoding="utf-8")
        cases.append({**case, "code": code})
    if holdout_available():
        reserved = yaml.safe_load((holdout_dir() / "labels.yaml").read_text(encoding="utf-8"))
        for case in reserved["cases"]:
            code = (holdout_dir() / "cases" / case["file"]).read_text(encoding="utf-8")
            cases.append({**case, "split": "holdout", "code": code})
    return labels, cases


def load_baseline(directory: str | Path | None = None) -> dict:
    """Stored result of the checklist: the public part, plus the reserved part when present."""
    directory = Path(directory) if directory else BENCHMARK_DIR
    baseline = json.loads((directory / "baseline_checklist.json").read_text(encoding="utf-8"))
    reserved = holdout_dir() / "baseline_checklist.json"
    if holdout_available() and reserved.exists():
        baseline["cases"] = baseline["cases"] + json.loads(reserved.read_text(encoding="utf-8"))["cases"]
    return baseline


def checklist_reviewer(code: str, spec: dict) -> list:
    return checklist.review(code, spec)


def _as_dict(finding) -> dict:
    return finding if isinstance(finding, dict) else finding.to_dict()


def evaluate(reviewer: Reviewer, directory: str | Path | None = None) -> dict:
    labels, cases = load_cases(directory)
    tolerance = labels.get("localization_tolerance_lines", 2)
    report = {"per_split": {}, "cases": []}
    for split in ("dev", "holdout", "all"):
        selected = [c for c in cases if split == "all" or c["split"] == split]
        by_severity: dict[str, list[int]] = {}
        detected = localized = true_findings = all_findings = false_positives = 0
        critical_misses = []
        for case in selected:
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
                near = any(abs(int(f.get("line", 0)) - bug["line"]) <= tolerance for f in same)
                by_severity.setdefault(bug["severity"], []).append(int(hit))
                detected += int(hit)
                localized += int(hit and near)
                if not hit and bug["severity"] == "critical":
                    critical_misses.append(f"{case['file']}:{bug['line']} ({bug['category']})")
                outcomes.append({"category": bug["category"], "severity": bug["severity"],
                                 "line": bug["line"], "detected": hit, "localized": hit and near})
            if split == "all":
                report["cases"].append({"file": case["file"], "split": case["split"], "clean": case["clean"],
                                        "findings": findings, "bugs": outcomes})
        planted = sum(len(c["bugs"]) for c in selected)
        report["per_split"][split] = {
            "scripts": len(selected),
            "clean_scripts": sum(1 for c in selected if c["clean"]),
            "planted_bugs": planted,
            "recall": detected / planted if planted else None,
            "recall_by_severity": {s: sum(v) / len(v) for s, v in sorted(by_severity.items())},
            "localization_given_detection": localized / detected if detected else None,
            "precision": true_findings / all_findings if all_findings else None,
            "false_positives_on_clean": false_positives,
            "critical_misses": critical_misses,
            "verdict": "fail: critical leak missed" if critical_misses else "pass",
        }
    return report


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


def render(report: dict, title: str = "checklist") -> str:
    lines = [f"reviewer: {title}", ""]
    for split in ("dev", "holdout", "all"):
        r = report["per_split"][split]
        if split == "holdout" and not r["scripts"]:
            lines.append("[holdout] reserved split not present on this machine: only the development split was run")
            continue
        pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"  # noqa: E731
        lines.append(
            f"[{split:7s}] scripts={r['scripts']} bugs={r['planted_bugs']} recall={pct(r['recall'])} "
            f"by severity={ {k: pct(v) for k, v in r['recall_by_severity'].items()} } "
            f"localization={pct(r['localization_given_detection'])} precision={pct(r['precision'])} "
            f"false positives on clean={r['false_positives_on_clean']}  ->  {r['verdict']}"
        )
        for miss in r["critical_misses"]:
            lines.append(f"           critical miss: {miss}")
    return "\n".join(lines)
