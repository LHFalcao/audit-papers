"""The build of a manuscript (ADR-060): a LaTeX text made from the records, checked, hashed and sent to gate 4.

    found = build(db, project_id, manuscript_id, home, owner)
    # found["tex"], found["bib"]: main.tex and references.bib under the home
    # the owner reads the text and approves found["approval"] at gate 4

What the build does, in order, inside one transaction:

0. reads the keep-out list on record (an article with none, or with a copy that cannot be read, is not built);
1. checks the whole manuscript again, over the records as they are now
   (`manuscript.problems`): an approved outline, no stale statement, every key bound to a
   record that may be bound, one meaning per key, the manuscript check on each statement;
2. fills in each value from its record, formatted by `manuscript_text.format_value` (the rule
   the binding of a record was checked with), and defines it in the preamble: the body of the
   text holds no number that code did not write;
3. writes the statement of the use of AI from who wrote each wording of each statement;
4. writes the bibliography from the records of the cited papers;
5. runs the manuscript check (`manuscript_lint`) on the whole text, and fails on any finding;
   then searches each entry of the reference list for the terms of the keep-out list;
6. writes the two files under the home, records the build, what it printed for each
   binding and that it depends on each statement, and asks for approval at gate 4. The record
   of what the build was made from (`made_from_json`) holds each statement with its bindings,
   each binding as the list [kind, record, field, printed]; it is read by
   `manuscript_review.targets`, `agents/build_content.content`, `response.compare` and the
   release.

A build that holds a statement that goes stale goes stale with it (`invalidation.propagate`),
and its approval is cancelled. No PDF is made: compiling the text is the owner's step.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from . import approvals, keepout, manuscript, manuscript_lint, store
from .db import Database
from .hashing import sha256_bytes, sha256_json
from .manuscript_text import Unprintable, format_value
from .provenance import Provenance

ACTOR = manuscript.ACTOR
GATE = 4
SUBJECT = "manuscript_build"
FOLDER = "manuscripts"
_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                  "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


class BuildError(ValueError):
    """The manuscript cannot be built as it is: nothing was written."""


# -- values ---------------------------------------------------------------------------------

def value_of(db: Database, project_id: str, binding: dict) -> str | None:
    """What a binding prints, as LaTeX; None for a binding that prints nothing (a claim, a citation).
    A count of a review prints as the whole number it is. A value that cannot be printed
    truthfully raises manuscript_text.Unprintable."""
    if binding["kind"] == "metric":
        row = db.one("SELECT value FROM metric WHERE project_id = ? AND id = ?", (project_id, binding["record"]))
        return format_value(row["value"], "metric")
    if binding["kind"] == "analysis":
        row = db.one("SELECT result_json FROM analysis WHERE project_id = ? AND id = ?",
                     (project_id, binding["record"]))
        return format_value(manuscript.analysis_value(json.loads(row["result_json"]), binding["field"]),
                            binding["field"])
    if binding["kind"] == "count":
        row = db.one("SELECT value FROM review_count WHERE project_id = ? AND id = ?", (project_id, binding["record"]))
        return format_value(row["value"], "n")
    return None


# -- the text -------------------------------------------------------------------------------

def escape(text: str) -> str:
    """Plain text as LaTeX text: each special character is written as the character."""
    return "".join(_LATEX_SPECIAL.get(char, char) for char in text)


def _authors_of_wordings(db: Database, project_id: str, statement_id: str) -> list[str]:
    """Who wrote each wording of a statement, the first wording first."""
    return [row["actor"] for row in manuscript.chain(db, project_id, statement_id)]


def ai_statement(sections: list[dict], authorship: dict[str, list[list[str]]]) -> str:
    """The statement of the use of AI, from who wrote each wording of each statement.

    ``sections``: the sections of the outline, in order. ``authorship``: for each section key,
    the actors of the wordings of each of its statements, first to last. The text holds no
    digit: the manuscript check would read one as a number written by hand.
    """
    agents = sorted({actor for chains in authorship.values() for chain in chains for actor in chain
                     if actor.startswith("agent:")})
    if not agents:
        return ("No AI tool drafted or revised any statement of this text. Every number in it was filled in by "
                "code from a record of the project.")
    names = ", ".join(rf"\texttt{{{escape(agent)}}}" for agent in agents)
    said = [(f"AI agents of this project drafted statements of this text ({names}), each from the records it "
             "was given; none decided what the text says.")]
    alone = []
    for section in sections:
        chains = authorship.get(section["key"], [])
        if not chains:
            continue
        # A chain with an agent anywhere was first drafted by one: an agent revises only an agent's wording
        # (manuscript._place), so the wordings of an agent always open a chain.
        drafted = [chain for chain in chains if any(actor.startswith("agent:") for actor in chain)]
        current = [chain for chain in drafted if chain[-1].startswith("agent:")]
        title = section["title"]
        if not drafted:
            alone.append(title)
            continue
        share = "every statement was" if len(drafted) == len(chains) else "some statements were"
        sentence = f"In the section {title}, {share} first drafted by an agent"
        if len(current) == len(drafted):
            sentence += ", and the authors kept the agent's wording"
        elif not current:
            sentence += ", and the authors reworded each of them"
        else:
            sentence += ", and the authors reworded some of them"
        said.append(sentence + ".")
    if alone:
        said.append(("The authors wrote the sections " + ", ".join(alone[:-1]) + " and " + alone[-1]
                     if len(alone) > 1 else f"The authors wrote the section {alone[0]}") + " without an agent.")
    said.append("The authors are responsible for every statement. Every number in the text was filled in by code "
                "from a record of the project.")
    return " ".join(said)


def _preamble(values: dict[str, str]) -> str:
    lines = [
        r"\documentclass{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",      # outline fonts for T1: without it the PDF holds bitmaps and copied text loses ligatures
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{amsmath}",
        r"\usepackage[round]{natbib}",
        "% The values are filled in from the records: \\res{<key>} prints the value of <key>.",
        r"\makeatletter",
        (r"\newcommand{\res}[1]{\@ifundefined{res@#1}{\PackageError{auditpapers}{no value for #1}{}}"
         r"{\csname res@#1\endcsname}}"),
        r"\makeatother",
        r"\newcommand{\aiuse}[1]{\par\noindent\textit{Use of AI.}~#1\par}",
    ]
    lines += [rf"\expandafter\def\csname res@{key}\endcsname{{\ensuremath{{{value}}}}}"
              for key, value in sorted(values.items())]
    return "\n".join(lines)


def document(sections: list[dict], statements: list[dict], values: dict[str, str], ai_use: str,
             cited: bool, heading: str) -> str:
    """The whole LaTeX text. ``statements``: the current ones, in the order of the text."""
    body = [_preamble(values), "", f"% {heading}", r"\begin{document}", "", rf"\aiuse{{{ai_use}}}"]
    for section in sections:
        # Each section has the label `sec:<its key>`: a statement may refer to a section (`\ref` is on the
        # closed list of commands), and with no label every such reference would print "??".
        body += ["", rf"\section{{{section['title']}}}", rf"\label{{sec:{section['key']}}}"]
        texts = [row["text"] for row in statements if row["section"] == section["key"]]
        if texts:
            body.append("\n".join(texts))
    if cited:
        body += ["", r"\bibliographystyle{plainnat}", r"\bibliography{references}"]
    body += ["", r"\end{document}", ""]
    return "\n".join(body)


def _bib_field(value: str) -> str:
    return "{" + escape(value) + "}"


def bibliography(entries: dict[str, dict]) -> str:
    """BibTeX entries for the cited papers, from their records. ``entries``: key -> paper row."""
    out = []
    for key in sorted(entries):
        paper = entries[key]
        authors = json.loads(paper["authors_json"]) or []
        fields = [("title", "{" + _bib_field(paper["title"]) + "}")]
        if authors:
            fields.append(("author", "{" + " and ".join(escape(str(name)) for name in authors) + "}"))
        if paper["year"]:
            fields.append(("year", "{" + str(int(paper["year"])) + "}"))
        if paper["venue"]:
            fields.append(("journal", _bib_field(paper["venue"])))
        if paper["doi"]:
            fields.append(("doi", _bib_field(paper["doi"])))
        if paper["arxiv_id"]:
            fields += [("eprint", _bib_field(paper["arxiv_id"])), ("archiveprefix", "{arXiv}")]
        kind = "article" if paper["venue"] else "misc"
        out.append(f"@{kind}{{{key},\n" + ",\n".join(f"  {name} = {value}" for name, value in fields) + "\n}\n")
    return "\n".join(out)


# -- the build ------------------------------------------------------------------------------

def _paper(db: Database, project_id: str, claim_passage_id: str) -> dict:
    return db.one("SELECT p.* FROM claim_passage cp JOIN passage s ON s.id = cp.passage_id "
                  "JOIN document d ON d.id = s.document_id JOIN paper p ON p.id = d.paper_id "
                  "WHERE cp.project_id = ? AND cp.id = ?", (project_id, claim_passage_id))


@dataclass
class _Gathered:
    """What the statements of a build give, read once from their bindings and wordings."""

    values: dict[str, str] = field(default_factory=dict)            # key -> the LaTeX of its value
    papers: dict[str, dict] = field(default_factory=dict)           # citation key -> paper row
    printed: list[tuple[str, str | None]] = field(default_factory=list)   # (binding id, what it prints)
    made_from: list[dict] = field(default_factory=list)             # one item per statement, for the record
    authorship: dict[str, list[list[str]]] = field(default_factory=dict)  # section -> actors of each wording


def _gather(db: Database, project_id: str, rows: list[dict]) -> _Gathered:
    """The values, the cited papers, what each binding prints, and who wrote each statement.

    ``rows``: the current statements, in the order of the text. A value that cannot be printed
    is a BuildError that names the statement and the key.
    """
    found = _Gathered()
    for row in rows:
        bound = manuscript.bindings(db, project_id, row["id"])
        for key, binding in sorted(bound.items()):
            try:
                value = value_of(db, project_id, binding)
            except Unprintable as error:
                raise BuildError(f"the manuscript was not built: {row['id']}, '{key}': {error}") from None
            if value is not None:
                found.values[key] = value
            if binding["kind"] == "citation":
                found.papers[key] = _paper(db, project_id, binding["record"])
            found.printed.append((binding["binding"], value))
        wordings = _authors_of_wordings(db, project_id, row["id"])
        found.authorship.setdefault(row["section"], []).append(wordings)
        # Each binding is stored as the list [kind, record, field, printed], by position; old builds hold
        # it so and their hash covers it. Read by manuscript_review.targets, the reviewer's shown,
        # response.compare and the release's made_from.json.
        found.made_from.append({"statement": row["id"], "section": row["section"], "wordings": wordings,
                                "text_sha256": sha256_bytes(row["text"].encode("utf-8")),
                                "bindings": {key: [b["kind"], b["record"], b["field"], found.values.get(key)]
                                             for key, b in sorted(bound.items())}})
    return found


@contextmanager
def _removed_on_failure() -> Iterator[list[Path]]:
    """A list for the folders a build makes: each is removed if the block fails.

    It is entered before ``db.tx()``, so it also sees an error of the commit itself, which
    ``db.tx()`` raises after the body: a failed commit leaves no folder that no row names. Inside
    an outer transaction the commit is that one's, later, and is not covered here.
    """
    made: list[Path] = []
    try:
        yield made
    except BaseException:
        for folder in made:
            shutil.rmtree(folder, ignore_errors=True)
        raise


def build(db: Database, project_id: str, manuscript_id: str, home: str | Path, prov: Provenance) -> dict:
    """Build the manuscript as its records stand, or refuse and write nothing. See the module docstring.

    The text is checked against the keep-out list on record (keepout.py), and the build records
    which list that was. An article (a project with a charter in force) with no list on record
    is not built.

    Returns the build's id, the paths of the two files, their hashes and the id of the request
    for approval at gate 4.
    """
    if prov.actor.startswith("agent:"):
        raise BuildError("a build is asked for by a person or a tool: an agent proposes statements only")
    home = Path(home)
    with _removed_on_failure() as made, db.tx():
        try:
            keep_out, listed = keepout.terms(db, project_id, home)
        except keepout.KeepOutError as error:
            raise BuildError(f"the manuscript was not built: {error}") from None
        absent = keepout.missing(db, project_id)
        if absent:
            raise BuildError(f"the manuscript was not built: {absent}")
        wrong = manuscript.problems(db, project_id, manuscript_id, keep_out=keep_out)
        if wrong:
            raise BuildError("the manuscript was not built: " + "; ".join(wrong))
        outline = manuscript.outline(db, project_id, manuscript_id)
        # Every statement is in the outline: problems() refused any whose section it no longer has.
        rows = manuscript.statements(db, project_id, manuscript_id)
        gathered = _gather(db, project_id, rows)
        values, papers = gathered.values, gathered.papers
        build_id = store.new_row_id(SUBJECT)
        ai_use = ai_statement(outline["sections"], gathered.authorship)
        tex = document(outline["sections"], rows, values, ai_use, bool(papers),
                       f"manuscript {manuscript_id}, outline version {outline['version']}")
        bib = bibliography(papers)
        findings = manuscript_lint.lint(tex, results=set(values), citations=set(papers), keep_out=keep_out,
                                        require_ai_statement=True)
        if findings:
            raise BuildError("the manuscript was not built: the manuscript check found "
                             + "; ".join(f"{f.rule} at line {f.line}: {f.message}" for f in findings))
        # The reference list is part of what is built and sent: a title, a venue or an author of a
        # cited paper may hold a term the texts must not hold. This refusal names the key of the entry and not the term,
        # unlike the finding of the manuscript check above, which names the term.
        held = sorted(key for key in papers
                      if any(manuscript_lint.term_hits(bibliography({key: papers[key]}), term) for term in keep_out))
        if held:
            raise BuildError("the manuscript was not built: the reference list holds a term of the keep-out "
                             f"list in the entry of {', '.join(held)}")
        record = {"outline": {"id": outline["id"], "version": outline["version"],
                              "body_sha256": outline["body_sha256"]},
                  "statements": gathered.made_from, "keep_out_sha256": sha256_json(sorted(keep_out)),
                  "keep_out": listed and {"record": listed["id"], "sha256": listed["sha256"]}}
        folder = home / FOLDER / manuscript_id / build_id
        folder.mkdir(parents=True, exist_ok=False)
        made.append(folder)
        tex_bytes, bib_bytes = tex.encode("utf-8"), bib.encode("utf-8")
        (folder / "main.tex").write_bytes(tex_bytes)
        (folder / "references.bib").write_bytes(bib_bytes)
        builder = Provenance(ACTOR, f"build of {manuscript_id} asked by {prov.actor}",
                             run_ref=prov.run_ref or build_id)
        relative = folder.relative_to(home).as_posix()
        store.insert(db, SUBJECT, {
            "id": build_id, "project_id": project_id, "manuscript_id": manuscript_id,
            "outline_id": outline["id"], "tex_uri": f"{relative}/main.tex",
            "tex_sha256": sha256_bytes(tex_bytes), "bib_uri": f"{relative}/references.bib",
            "bib_sha256": sha256_bytes(bib_bytes), "made_from_json": record,
            "made_from_sha256": sha256_json(record)}, builder)
        for binding_id, value in gathered.printed:
            store.insert(db, "manuscript_build_binding", {
                "project_id": project_id, "manuscript_id": manuscript_id, "build_id": build_id,
                "binding_id": binding_id, "printed": value}, builder)
        for row in rows:
            store.insert(db, "dependency", {"project_id": project_id, "dependent_type": SUBJECT,
                                            "dependent_id": build_id, "depends_on_type": "statement",
                                            "depends_on_id": row["id"]}, builder)
        approval = approvals.request(
            db, project_id=project_id, gate=GATE, action="approve_build", subject_type=SUBJECT,
            subject_id=build_id,
            bundle={"code": sha256_bytes(tex_bytes), "data": sha256_json(record),
                    "config": sha256_bytes(bib_bytes)},
            max_budget_usd=0.0, protocol_sha256=manuscript.protocol_of(db, project_id), prov=builder)
    return {"build": build_id, "tex": folder / "main.tex", "bib": folder / "references.bib",
            "tex_sha256": sha256_bytes(tex_bytes), "approval": approval, "values": values}


def newest(db: Database, project_id: str, manuscript_id: str) -> dict | None:
    """The newest build of a manuscript, with the newest request on it at gate 4: ``approval`` is the id
    of that request and ``state`` its state, both None when none was made. None when there is no build."""
    row = db.one("SELECT id, stale, stale_reason FROM manuscript_build WHERE project_id = ? AND manuscript_id = ? "
                 "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id, manuscript_id))
    if row is None:
        return None
    asked = db.one("SELECT id, state FROM approval WHERE project_id = ? AND gate = ? AND subject_type = ? "
                   "AND subject_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                   (project_id, GATE, SUBJECT, row["id"]))
    return {**row, "approval": asked and asked["id"], "state": asked and asked["state"]}


def approved(db: Database, project_id: str, build_id: str) -> bool:
    """Whether a request on this build was approved at gate 4."""
    return db.one("SELECT 1 AS yes FROM approval WHERE project_id = ? AND gate = ? AND subject_type = ? "
                  "AND subject_id = ? AND state = 'approved'", (project_id, GATE, SUBJECT, build_id)) is not None


def file_problems(row: dict, home: str | Path) -> list[str]:
    """What no longer holds of the two files of a build (``row`` of manuscript_build): the text or the
    bibliography is missing under ``home``, or is no longer the bytes the build wrote."""
    wrong = []
    for name, uri, digest in (("text", row["tex_uri"], row["tex_sha256"]),
                              ("bibliography", row["bib_uri"], row["bib_sha256"])):
        path = Path(home) / uri
        if not path.is_file():
            wrong.append(f"the {name} {uri} is missing")
        elif sha256_bytes(path.read_bytes()) != digest:
            wrong.append(f"the {name} {uri} changed after the build")
    return wrong


def record_problems(db: Database, project_id: str, row: dict) -> list[str]:
    """What no longer holds of the record of what a build was made from: the record does not match
    its hash, or a statement it names is gone from the database or went stale."""
    wrong = []
    record = json.loads(row["made_from_json"])
    if sha256_json(record) != row["made_from_sha256"]:
        wrong.append("the record of what the build was made from does not match its hash")
    for item in record.get("statements", []):
        current = db.one("SELECT stale, stale_reason FROM statement WHERE project_id = ? AND id = ?",
                         (project_id, item["statement"]))
        if current is None:
            wrong.append(f"statement {item['statement']} is not in the database")
        elif current["stale"]:
            wrong.append(f"statement {item['statement']} is stale: {current['stale_reason']}")
    return wrong


def verify(db: Database, project_id: str, build_id: str, home: str | Path) -> list[str]:
    """What no longer holds of a build, in this order: its two files (``file_problems``), the build
    itself gone stale, its record and statements (``record_problems``). Empty when all holds."""
    row = db.one("SELECT * FROM manuscript_build WHERE project_id = ? AND id = ?", (project_id, build_id))
    if row is None:
        return [f"{build_id} is not a build of this project"]
    stale = [f"the build is stale: {row['stale_reason']}"] if row["stale"] else []
    return file_problems(row, home) + stale + record_problems(db, project_id, row)


def shown_at_gate(db: Database, row: dict, home: str | Path) -> dict | None:
    """The build a request of gate 4 is about: where its two files are under ``home`` and what no
    longer holds of it (``verify``). None when the request names no build of its project."""
    stored = db.one("SELECT tex_uri, bib_uri FROM manuscript_build WHERE project_id = ? AND id = ?",
                    (row["project_id"], row["subject_id"]))
    if stored is None:
        return None
    return {"tex": Path(home) / stored["tex_uri"], "bib": Path(home) / stored["bib_uri"],
            "problems": verify(db, row["project_id"], row["subject_id"], home)}
