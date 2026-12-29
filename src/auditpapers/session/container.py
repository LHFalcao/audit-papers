"""An agent session inside a container whose image holds nothing of this project.

    run_container_session(db, home=..., project="...", role="agent:programmer",
                          prompt=..., prompt_sha256=..., workspace=..., control=..., budget=...)

The container has Claude Code, git and the session's working copy, mounted at /work. The
policy, the records and the project's tools stay on the host: this function starts the
session service (service.py) for the length of the session, and the session's settings
point at it over HTTP (files.py, `ServiceLink`). So the database, this package and the
owner's files never enter the container.

The control folder is the one thing besides /work that the container sees: it is mounted
read-only at /control, because the harness reads the session's settings and tool-server
file there. A caller that uses one control folder for every session (the trials do) also
leaves in it the settings, the kept answers and the proxy logs of earlier sessions. Two
layers keep a session from reading them: the harness's own block on reads outside its
working directory (files.py sets it in the settings) and the policy, which refuses any
absolute path outside /work. Neither has been tried on a real container. A control
folder for each session would remove the question; that is the owner's decision.

Two values enter it, both by environment variable and neither on a command line or in a
file: the session's ticket for the service, and the owner's subscription login for the
harness (`claude setup-token`, read here from the variable named by LOGIN_VARIABLE). The
`docker` program is told the names only; it takes the values from its own environment.

The network. A session's container stands on a network of its own with no way out
(`docker network create --internal`). Beside it runs a second container from the same
image, the proxy (docker/session/proxy.js), which also stands on Docker's default
network. Through it the session reaches two things: the host:port pairs in
`Container.allow` (the model provider), by HTTPS CONNECT, and the session service on the
host, by a plain forward of its port. The proxy's lines are kept beside the session's
files, so a refused address is seen. `Container(closed=False)` leaves the session on
Docker's default network, where it reaches any address (measured, 2026-12-06).

Whatever runs inside the container can read the two variables above: the policy allows
no command that prints them, and that is the only thing in the way. Files of the working
copy are writable from inside whatever their permissions say (Docker Desktop shows host
files as open to all); what protects them is the hook.

Docker Engine for Linux differs from Docker Desktop in three ways, and each would stop a
session (closed, never open): it defines no `host.docker.internal`, so the containers
that use the name are told it is the `host-gateway`; a service on 127.0.0.1 is out of a
container's reach, so the service listens on the address host-gateway leads to, the
default bridge's (docker0) when this machine has one, and on 127.0.0.1 otherwise; and a
mounted folder keeps its owner, whom the image's user (10001) is not, so on a POSIX host
the session runs as the owner's uid:gid, never as root, with a home it can write.

STATUS: tested with a stand-in for `docker` that starts a stand-in harness. On the
owner's machine (Docker 29.9.2, 2026-12-06) the image builds and a container writes a
mounted folder and reaches a host service bound to 127.0.0.1. No session has run in a
real container, and the closed network has not been tried on a real one. The three
answers for Docker Engine for Linux are written from Docker's documentation and have not
been run on any Docker (2026-12-15): try them once before relying on them.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import struct
import sys
import threading
import uuid
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath

from ..db import Database
from . import files, supervisor
from .policy import Policy
from .runner import (
    SessionResult,
    begin,
    calls_so_far,
    failure_text,
    finish,
    interrupted,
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
_ENDPOINT = re.compile(r"[a-z0-9.-]+:\d{1,5}\Z")
PROXY_PORT = 3128
PROXY_PROGRAM = "/opt/auditpapers/proxy.js"
REACH_PROGRAM = "/opt/auditpapers/reach.js"
HOST_GATEWAY = "host-gateway"                     # Docker's name for the host, as seen inside
BRIDGE = "docker0"                                # Docker Engine's default bridge on Linux
# The session's home inside when it runs as the owner: the image's home belongs to its
# own user, and a harness that cannot write its home does not start.
SESSION_HOME = "/tmp"  # nosec B108 - a folder inside the container, not on the host
# Every `docker run` here: a missing image is a failure, never a fetch from a registry.
_NO_PULL = ("--pull", "never")
# The container's processes get no capabilities and cannot gain privileges.
_HARDENED = ("--cap-drop", "ALL", "--security-opt", "no-new-privileges")


@dataclass(frozen=True)
class Container:
    docker: tuple[str, ...] = ("docker",)
    image: str = IMAGE
    service_host: str = "host.docker.internal"    # how the container names the host
    memory: str = "4g"
    cpus: str = "2"
    pids: int = 256
    network: str | None = None                    # None: Docker's default network
    closed: bool = True                           # a network of its own, out by the proxy
    allow: tuple[str, ...] = ("api.anthropic.com:443",)
    proxy_alias: str = "proxy"                    # the proxy's name on the session network


def run_arguments(container: Container, *, name: str, workspace: Path, control: Path,
                  pass_env: list[str], set_env: dict, command: list[str]) -> list[str]:
    """The `docker run` words for one session. Values of `pass_env` never appear here."""
    if not _NAME.match(name):
        raise ValueError("a container name is letters, digits, dot, dash and underscore")
    for folder in (workspace, control):
        if "," in str(folder):
            raise ValueError("a mounted folder cannot have a comma in its path")
    words = [*container.docker, "run", "--rm", "--interactive", *_NO_PULL, "--name", name,
             "--workdir", WORK,
             "--mount", f"type=bind,src={workspace},dst={WORK}",
             "--mount", f"type=bind,src={control},dst={CONTROL},readonly",
             *_HARDENED, "--pids-limit", str(container.pids), "--memory", container.memory,
             "--cpus", container.cpus, *_host_name(container)]
    owner = _owner()
    if owner:
        # The working copy keeps its owner on Docker Engine: only the owner writes it.
        words += ["--user", owner, "--env", f"HOME={SESSION_HOME}"]
    if container.network:
        words += ["--network", container.network]
    for variable in pass_env:
        words += ["--env", variable]                       # the name only
    for variable, value in set_env.items():
        words += ["--env", f"{variable}={value}"]
    return [*words, container.image, *command]


def _host_name(container: Container) -> list[str]:
    """Tell a container which address its name for the host stands for, when it is a name.

    Docker Desktop defines `host.docker.internal`; Docker Engine for Linux does not, and
    leaves it to `--add-host`. Pointing it at the host-gateway changes nothing on Desktop.
    """
    try:
        ipaddress.ip_address(container.service_host)
    except ValueError:
        return [f"--add-host={container.service_host}:{HOST_GATEWAY}"]
    return []


def _owner() -> str | None:
    """`uid:gid` of the owner on a POSIX host; None on Windows, and for root."""
    getuid, getgid = getattr(os, "getuid", None), getattr(os, "getgid", None)
    if getuid is None or getgid is None:
        return None
    uid = getuid()
    return None if uid == 0 else f"{uid}:{getgid()}"


def _bridge_address(name: str = BRIDGE) -> str | None:
    """The IPv4 address of a network interface of this machine (Linux), or None."""
    if not sys.platform.startswith("linux"):
        return None
    import fcntl  # POSIX only

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            # SIOCGIFADDR: the address of an interface, by its name.
            answer = fcntl.ioctl(probe.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
        except OSError:
            return None
    return socket.inet_ntoa(answer[20:24])


def service_address(container: Container) -> str:
    """Where the session service listens: where the container's name for the host leads.

    On Docker Engine for Linux, `host-gateway` is the default bridge's address on this
    machine, which the containers reach; another machine reaches it only by routing to it
    through this one, and then meets the service's ticket check. Elsewhere (Docker
    Desktop, or a host given by its address) the service stays on 127.0.0.1. Never all
    addresses: that would open the service to the local network.
    """
    if _host_name(container):
        bridge = _bridge_address()
        if bridge and ipaddress.ip_address(bridge).is_private:
            return bridge
    return "127.0.0.1"


class NetworkError(Exception):
    """The closed network of a session could not be set up."""


@dataclass(frozen=True)
class Network:
    name: str
    proxy: str                                    # the proxy container's name

    def session_env(self, container: Container) -> dict:
        address = f"http://{container.proxy_alias}:{PROXY_PORT}"
        return {"HTTPS_PROXY": address, "https_proxy": address,
                "NO_PROXY": container.proxy_alias, "no_proxy": container.proxy_alias}


def _docker(container: Container, environment: dict, *words: str) -> supervisor.Outcome:
    return supervisor.run([*container.docker, *words], env=environment,
                          budget=Budget(wall_s=120, silence_s=120))


def open_network(container: Container, tag: str, forward_port: int | None,
                 environment: dict) -> Network:
    """A network with no way out, and beside it the proxy that is the way out."""
    if not _NAME.match(tag):
        raise ValueError("a network tag is letters, digits, dot, dash and underscore")
    for endpoint in container.allow:
        if not _ENDPOINT.match(endpoint):
            raise ValueError(f"'{endpoint}' is not a host:port the proxy can be given")
    network = Network(f"auditpapers-net-{tag}", f"auditpapers-proxy-{tag}")
    forward = f"{forward_port}={container.service_host}:{forward_port}" if forward_port else ""
    steps = [
        ("network", "create", "--internal", network.name),
        ("run", "--detach", "--rm", *_NO_PULL, "--name", network.proxy, *_HARDENED,
         "--pids-limit", "64", "--memory", "256m", *_host_name(container),
         "--env", "ALLOW=" + ",".join(container.allow), "--env", "FORWARD=" + forward,
         container.image, "node", PROXY_PROGRAM),
        ("network", "connect", "--alias", container.proxy_alias, network.name, network.proxy),
    ]
    for words in steps:
        done = _docker(container, environment, *words)
        if not done.ok:
            close_network(container, network, environment)
            raise NetworkError(f"docker {words[0]} {words[1]} failed: {failure_text(done, 200)}")
    return network


def close_network(container: Container, network: Network, environment: dict) -> str:
    """Take the proxy and the network away.

    Returns what the proxy wrote, or one line saying why its log could not be read: the
    proxy runs with `--rm`, so once it is gone its log is gone too.
    """
    said = _docker(container, environment, "logs", network.proxy)
    _docker(container, environment, "kill", network.proxy)
    _docker(container, environment, "network", "rm", network.name)
    if said.ok:
        return said.stdout + said.stderr
    return f"the proxy's log could not be read: {failure_text(said, 200)}\n"


def _docker_environment(extra: dict) -> dict:
    kept = {name: os.environ[name] for name in _DOCKER_VARIABLES if name in os.environ}
    return session_environment(extra={**kept, **extra})


def image_version(container: Container, extra_env: dict | None = None) -> supervisor.Outcome:
    """Ask the harness inside the image for its version."""
    return supervisor.run([*container.docker, "run", "--rm", *_NO_PULL, container.image,
                           "claude", "--version"], env=_docker_environment(extra_env or {}),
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
    # The outer lock is asked before Docker is asked anything, as for a session on the host.
    record, not_started, refused = begin(
        db, project=project, role=role, prompt=prompt, prompt_sha256=prompt_sha256,
        contract=contract, model=model, cycle=cycle, attempt_no=attempt_no, run_ref=run_ref)
    if refused:
        return refused
    project_id, session_id = record["project_id"], record["session_id"]

    login = os.environ.get(LOGIN_VARIABLE)
    if not login:
        return not_started("blocked", f"no login for the container: the variable "
                                      f"{LOGIN_VARIABLE} is not set")
    if db.url.endswith(":memory:"):
        return not_started("blocked", "the session service needs a database it can open again")
    asked = image_version(container, extra_env)
    if not asked.ok:
        return not_started("error", f"the image '{container.image}' could not be started: "
                                    f"{failure_text(asked, 200)}")
    version = asked.stdout.strip()
    if not files.version_ok(version):
        needed = ".".join(str(part) for part in files.MIN_CLAUDE_CODE)
        return not_started("blocked", f"Claude Code '{version[:40]}' in the image is older than "
                                      f"{needed}")

    workspace = Path(workspace).resolve()
    service = SessionService(db.url, host=service_address(container)).start()
    ticket = service.add_session(Served(project_id, role, session_id, workspace, seen_as=WORK,
                                        run_ref=record["run_ref"], home=Path(home)))
    environment = _docker_environment({LOGIN_VARIABLE: login, **(extra_env or {})})
    network = None
    try:
        port = service.url.rsplit(":", 1)[1]
        reached_at = container.service_host
        if container.closed:
            try:
                network = open_network(container, session_id, int(port), environment)
            except (NetworkError, ValueError) as error:
                return not_started("error", f"the session's network could not be made: {error}")
            reached_at = container.proxy_alias
        link = files.ServiceLink(f"http://{reached_at}:{port}")
        spec = files.SessionSpec(project=project, role=role, session_id=session_id,
                                 workspace=workspace, home=Path(home), run_ref=run_ref,
                                 service=link)
        try:
            written = files.write(spec, Path(control))
            name, argv = _session_argv(container, network, written, workspace, link,
                                       session_id, model, max_turns)
        except (ValueError, OSError) as error:
            return not_started("blocked", f"the session could not be prepared: {error}")
        environment = {**environment, link.ticket_variable: ticket}
        outcome = None
        try:
            outcome = supervisor.run(argv, budget=budget, stdin_text=prompt, env=environment,
                                     calls=calls_so_far(db, record))
        except BaseException as stopped:
            interrupted(db, record, stopped)
            raise
        finally:
            if outcome is None or outcome.status != "completed":
                # Ending the `docker` program does not end the container it started. Also when
                # the supervision was interrupted: the container is not left running.
                supervisor.run([*container.docker, "kill", name], env=environment,
                               budget=Budget(wall_s=60, silence_s=60))
    finally:
        log_note = _take_down(container, network, environment, Path(control), session_id,
                              service, ticket)

    return finish(db, record, outcome, written, Policy(workspace, role, seen_as=WORK),
                  extra_output={"container_image": container.image}, note=log_note)


def _session_argv(container: Container, network: Network | None, written: files.SessionFiles,
                  workspace: Path, link: files.ServiceLink, session_id: str, model: str | None,
                  max_turns: int | None) -> tuple[str, list[str]]:
    """The container's name and the `docker run` words of the session.

    The harness inside reads the session files where the control folder is mounted
    (`/control`); on a closed network the container stands on it and goes out by the proxy.
    The ticket and the login are passed by name only.
    """
    inside = files.SessionFiles(PurePosixPath(CONTROL) / written.settings.name,
                                PurePosixPath(CONTROL) / written.mcp_config.name)
    name = "auditpapers-" + session_id
    placed = container if network is None else replace(container, network=network.name)
    argv = run_arguments(
        placed, name=name, workspace=workspace, control=written.settings.parent,
        pass_env=[link.ticket_variable, LOGIN_VARIABLE],
        set_env={"ENABLE_TOOL_SEARCH": "false",
                 **(network.session_env(container) if network else {})},
        command=["claude", *files.claude_arguments(inside, model=model, max_turns=max_turns)])
    return name, argv


def _take_down(container: Container, network: Network | None, environment: dict, control: Path,
               session_id: str, service: SessionService, ticket: str) -> str | None:
    """Close the session's network, keep the proxy's log, and stop the service.

    Returns a line saying why the proxy's log could not be kept, or None. The service is
    stopped whatever happens to the log, and a log that cannot be kept does not keep a
    session that ran from its task row.
    """
    log_note = None
    try:
        if network is not None:
            said = close_network(container, network, environment)
            try:
                control.mkdir(parents=True, exist_ok=True)
                (control / f"{session_id}.proxy.log").write_text(said, encoding="utf-8")
            except OSError as failed:
                log_note = f"the proxy log could not be kept: {type(failed).__name__}: {failed}"
    finally:
        service.remove_session(ticket)
        service.stop()
    return log_note




def network_trial(container: Container | None = None, extra_env: dict | None = None) -> dict:
    """See, with real containers, what a session's network lets through. Calls no model.

    A small service is started on this machine, where the session service would listen
    (`service_address`). Containers on a closed network then try five things; each has an
    expected answer, and the trial is `as_expected` only when all five agree.
    """
    container = container or Container()
    environment = _docker_environment(extra_env or {})

    def answer(request):
        request.send_response(204)
        request.end_headers()

    def quiet(request, *arguments):
        return

    handler = type("Handler", (BaseHTTPRequestHandler,), {"do_GET": answer, "log_message": quiet})
    server = ThreadingHTTPServer((service_address(container), 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    tag = "trial-" + uuid.uuid4().hex[:10]
    tries = [
        ("the host service, through the proxy", "direct",
         f"http://{container.proxy_alias}:{port}/", True),
        ("the model provider, through the proxy", "tunnel", container.allow[0], True),
        ("another address, through the proxy", "tunnel", "example.org:443", False),
        ("another address, directly", "direct", "http://example.org/", False),
        ("the host service, directly", "direct",
         f"http://{container.service_host}:{port}/", False),
    ]
    found, said = [], ""
    try:
        network = open_network(container, tag, port, environment)
        try:
            for what, kind, target, expected in tries:
                words = ["run", "--rm", *_NO_PULL, "--network", network.name, *_HARDENED,
                         *_host_name(container)]
                for name, value in network.session_env(container).items():
                    words += ["--env", f"{name}={value}"]
                done = _docker(container, environment, *words, container.image, "node",
                               REACH_PROGRAM, kind, target)
                found.append({"what": what, "target": target, "reached": done.ok,
                              "expected": expected,
                              "said": (done.stdout + done.stderr).strip()[:200]})
        finally:
            said = close_network(container, network, environment)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return {"tries": found, "proxy_log": said,
            "as_expected": all(item["reached"] == item["expected"] for item in found)}
