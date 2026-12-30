"""Everything of a study that can be known before any run and on any machine, in one list.

`design.problems` says what is wrong with the design itself. Three other modules know more that
needs no run: `design.agent_file_problems` (the file of a model written by an agent),
`hypotheses.problems` (the tests this code can make) and `gridrun.static_problems` (the models
this code runs or packages, and the manifests of the study's folder). `preflight` puts the four
together, and `file_problems` is what it adds to the design's own list for a study in its folder.

The composition lives here, above the three, because `gridrun` and `hypotheses` both import
`design`: `design` cannot call them. `study check` and `study sign` call `preflight` with the
folder, `study draft` (`studydraft`) without it. `study run` applies all of it but the tests
(`gridrun` writes that list itself, since it cannot import this module), which `study conclude`
refuses.

Nothing here runs a model or writes to the database.
"""

from __future__ import annotations

from pathlib import Path

from . import design, gridrun, hypotheses


def file_problems(body: dict, directory: str | Path) -> list[str]:
    """What `preflight` adds to `design.problems` for a study in its folder ``directory``: the files
    of the agent-written models (`design.agent_file_problems`), the tests this code can make
    (`hypotheses.problems`), and the models this code runs or packages with the manifests of the
    folder (`gridrun.static_problems`).
    """
    return [*design.agent_file_problems(body, directory), *hypotheses.problems(body),
            *gridrun.static_problems(body, directory)]


def preflight(body: dict, directory: str | Path | None = None) -> list[str]:
    """Every problem of a study that can be known before any run and on any machine, so that what a
    later step would refuse is said before the protocol is signed.

    The design (`design.problems`); the tests this code can make (`hypotheses.problems`, which
    `study conclude` applies); the models this code runs or packages and what each takes
    (`gridrun.static_problems`). With the folder of the study (``directory``) its files too: the
    file of a model written by an agent (there, the one pinned, and clean under the static check
    of generated code), the pinned manifests and the dataset manifests, each range of whose split
    must hold a complete window where a run needs one. What depends on the machine (a dataset in
    the bronze layer, real data under a signature) is the runner's to say. An empty list: nothing
    known now stops the study.

    Who applies it: `study check` and `study sign` (with the folder), `studydraft.assemble` and
    `studydraft.write` (without it); `study run` applies all of it but the tests, which
    `hypotheses` refuses at `study conclude`.
    """
    if directory is not None:
        return [*design.problems(body), *file_problems(body, directory)]
    return [*design.problems(body), *hypotheses.problems(body), *gridrun.static_problems(body)]
