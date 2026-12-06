"""An agent session inside a container that holds nothing of this project.

    run_container_session(db, home=..., project="...", role="agent:programmer",
                          prompt=..., prompt_sha256=..., workspace=..., control=..., budget=...)

The container has Claude Code, git and the session's working copy, mounted at /work. The
policy, the records and the project's tools stay on the host: this function starts the
session service (service.py) for the length of the session, and the session's settings
point at it over HTTP (files.py, `ServiceLink`). So the database, this package and the
owner's files never enter the container.

Two values enter it, both by environment variable and neither on a command line or in a
file: the session's ticket for the service, and the owner's subscription login for the
harness (`claude setup-token`, read here from the variable named by LOGIN_VARIABLE). The
`docker` program is told the names only; it takes the values from its own environment.

What is NOT done here yet: the container is on Docker's default network, so it can reach
any address. Closing the network to the model provider and the session service is the
next step, and until then this adds isolation of files and processes, not of the network.
Whatever runs inside the container can also read the two variables above: the policy
allows no command that prints them, and that is the only thing in the way.

STATUS: tested with a stand-in for `docker` that starts a stand-in harness. No real
container has been started by this code.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .. import calls
from ..db import Database
from ..hashing import sha256_text_normalized
from ..ids import new_id
from . import files, supervisor
from .runner import (
    PROVIDER,
    SessionResult,
    _count,
    _read,
    _record_harness_denials,
    session_environment,
)
from .service import Served, SessionService
from .supervisor import Budget

IMAGE = "auditpapers-session:1"
WORK, CONTROL = "/work", "/control"
LOGIN_VARIABLE = "CLAUDE_CODE_OAUTH_" + "TOKEN"
# What the `docker` program itself may need from the environment, besides the usual.
_DOCKER_VARIABLES = ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH",
                     "DOCKER_TLS_VERIFY")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


@dataclass(frozen=True)
class Container:
    docker: tuple[str, ...] = ("docker",)
    image: str = IMAGE
    service_host: str = "host.docker.internal"    # how the container names the host
    memory: str = "4g"
    cpus: str = "2"
    pids: int = 256
    network: str | None = None                    # None: Docker's default network


def run_arguments(container: Container, *, name: str, workspace: Path, control: Path,
                  pass_env: list[str], set_env: dict, command: list[str]) -> list[str]:
    """The `docker run` words for one session. Values of `pass_env` never appear here."""
    if not _NAME.match(name):
        raise ValueError("a container name is letters, digits, dot, dash and underscore")
    for folder in (workspace, control):
        if "," in str(folder):
            raise ValueError("a mounted folder cannot have a comma in its path")
    words = [*container.docker, "run", "--rm", "--interactive", "--name", name,
             "--workdir", WORK,
             "--mount", f"type=bind,src={workspace},dst={WORK}",
             "--mount", f"type=bind,src={control},dst={CONTROL},readonly",
             "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
             "--pids-limit", str(container.pids), "--memory", container.memory,
             "--cpus", container.cpus]
    if container.network:
        words += ["--network", container.network]
    for variable in pass_env:
        words += ["--env", variable]                       # the name only
    for variable, value in set_env.items():
        words += ["--env", f"{variable}={value}"]
    return [*words, container.image, *command]


def _docker_environment(extra: dict) -> dict:
    kept = {name: os.environ[name] for name in _DOCKER_VARIABLES if name in os.environ}
    return session_environment(extra={**kept, **extra})


def image_version(container: Container, extra_env: dict | None = None) -> supervisor.Outcome:
    """Ask the harness inside the image for its version."""
    return supervisor.run([*container.docker, "run", "--rm", container.image, "claude",
                           "--version"], env=_docker_environment(extra_env or {}),
                          budget=Budget(wall_s=180, silence_s=180))


def run_container_session(
    db: Database, *, home: Path, project: str, role: str, prompt: str, prompt_sha256: str,
    workspace: Path, control: Path, budget: Budget, container: Container | None = None,
    contract: str = "session", model: str | None = None, max_turns: int | None = None,
    cycle: str | None = None, attempt_no: int = 1, run_ref: str | None = None,
    extra_env: dict | None = None,
) -> SessionResult:
    """Run one Claude Code session for a role inside a container and record how it ended."""
    container = container or Container()
    row = db.one("SELECT id FROM project WHERE name = ?", (project,))
    if row is None:
        raise ValueError(f"project '{project}' not found")
    project_id = row["id"]
    session_id = new_id("ses")
    record = {"project_id": project_id, "role": role, "provider": PROVIDER,
              "model": model or "default", "contract": contract, "prompt_sha256": prompt_sha256,
              "input_sha256": sha256_text_normalized(prompt), "run_ref": run_ref or session_id,
              "session_id": session_id, "cycle": cycle, "attempt_no": attempt_no}

    def not_started(status: str, why: str) -> SessionResult:
        task_id = calls.record_task(db, status=status, error=why, attempts=0, **record)
        return SessionResult(session_id, task_id, status, None, None, 0, 0)

    login = os.environ.get(LOGIN_VARIABLE)
    if not login:
        return not_started("blocked", f"no login for the container: the variable "
                                      f"{LOGIN_VARIABLE} is not set")
    if db.url.endswith(":memory:"):
        return not_started("blocked", "the session service needs a database it can open again")
    asked = image_version(container, extra_env)
    if not asked.ok:
        why = asked.detail or asked.stderr.strip()[:200] or asked.status
        return not_started("error", f"the image '{container.image}' could not be started: {why}")
    version = asked.stdout.strip()
    if not files.version_ok(version):
        needed = ".".join(str(part) for part in files.MIN_CLAUDE_CODE)
        return not_started("blocked", f"Claude Code '{version[:40]}' in the image is older than "
                                      f"{needed}")

    workspace = Path(workspace).resolve()
    service = SessionService(db.url).start()
    ticket = service.add_session(Served(project_id, role, session_id, workspace, seen_as=WORK,
                                        run_ref=run_ref or session_id, home=Path(home)))
    try:
        port = service.url.rsplit(":", 1)[1]
        link = files.ServiceLink(f"http://{container.service_host}:{port}")
        spec = files.SessionSpec(project=project, role=role, session_id=session_id,
                                 workspace=workspace, home=Path(home), run_ref=run_ref,
                                 service=link)
        try:
            written = files.write(spec, Path(control))
            inside = files.SessionFiles(PurePosixPath(CONTROL) / written.settings.name,
                                        PurePosixPath(CONTROL) / written.mcp_config.name)
            name = "auditpapers-" + session_id
            argv = run_arguments(
                container, name=name, workspace=workspace, control=written.settings.parent,
                pass_env=[link.ticket_variable, LOGIN_VARIABLE],
                set_env={"ENABLE_TOOL_SEARCH": "false"},
                command=["claude", *files.claude_arguments(inside, model=model,
                                                           max_turns=max_turns)])
        except (ValueError, OSError) as error:
            return not_started("blocked", f"the session could not be prepared: {error}")
        environment = _docker_environment({link.ticket_variable: ticket, LOGIN_VARIABLE: login,
                                           **(extra_env or {})})
        outcome = supervisor.run(argv, budget=budget, stdin_text=prompt, env=environment,
                                 calls=lambda: _count(db, project_id, session_id))
        if outcome.status != "completed":
            # Ending the `docker` program does not end the container it started.
            supervisor.run([*container.docker, "kill", name], env=environment,
                           budget=Budget(wall_s=60, silence_s=60))
    finally:
        service.remove_session(ticket)
        service.stop()

    status, answer, usage, error = _read(outcome)
    denied = _record_harness_denials(
        db, outcome, written, project_id=project_id, session_id=session_id, role=role,
        run_ref=run_ref or session_id)
    made = _count(db, project_id, session_id)
    blocked = _count(db, project_id, session_id, "blocked")
    output = None
    if status == "ok":
        output = {"result": answer, "tool_calls": made, "blocked_calls": blocked,
                  "harness_denials": denied, "container_image": container.image}
    task_id = calls.record_task(
        db, status=status, output=output, error=error, usage=usage,
        duration_ms=int(outcome.duration_s * 1000), attempts=1, **record)
    return SessionResult(session_id, task_id, status, outcome, answer, made, blocked, denied)
