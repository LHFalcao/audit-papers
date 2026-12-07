"""The session service: the policy and the records, reached over HTTP.

For a session that runs where this code is not (a container), the harness cannot start
the hook as a program. It posts each tool-call event to this service instead, which
lives beside the database, decides with the same policy and writes the same records:

    POST /hook/pre           decide, record, answer allow or deny
    POST /hook/post          record that an allowed call ended well
    POST /hook/post-failed   record that an allowed call ended in error
    POST /mcp                the project's tools, over the Model Context Protocol

The `/mcp` endpoint is the HTTP transport of the same server that mcp_stdio.py offers on
standard input and output: one JSON-RPC message per POST, answered with one JSON object.
It speaks both eras of the protocol. In the modern one (2026-07-28) the version, the
method and, for a tool call, the tool name are repeated in HTTP headers and must match
the body. In the earlier ones the client opens with `initialize`, which this endpoint
answers without assigning a protocol session: the bearer ticket already says who it is.
(Streamable HTTP pages of the specification read on 2026-12-06.)

Who is asking is told by a ticket made for each session when it is added (a random
value, kept in memory only), sent by the harness as a bearer header. Nothing about
identity is read from the event.

Fail closed, in the terms of an HTTP hook: a 2xx answer with an empty body means
"go ahead" to the harness, so `/hook/pre` never answers 2xx unless it decided and
recorded. A request it cannot authenticate, read, decide or record gets a 4xx or 5xx,
and the session's settings mark the hook so that such an answer blocks the call.

STATUS: tested with scripted requests over a local socket. No harness has called it:
which era Claude Code speaks over HTTP, and whether it accepts this endpoint, is not known.
"""

from __future__ import annotations

import base64
import json
import secrets
import sys
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import tool_log
from ..db import connect
from ..ids import utcnow
from ..tools import Session
from ..tools.experiment import register
from ..tools.mcp_stdio import (
    INVALID_REQUEST,
    LEGACY_VERSIONS,
    METHOD_NOT_FOUND,
    MODERN_VERSIONS,
    UNSUPPORTED_VERSION,
    Server,
)
from .policy import Policy

MAX_BODY = 1_000_000
ALLOW_REASON = "allowed by the session policy"
HEADER_MISMATCH = -32020
_VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
_BASE64 = ("=?base64?", "?=")


@dataclass(frozen=True)
class Served:
    """One session as the service knows it."""

    project_id: str
    role: str
    session_id: str
    workspace: Path
    seen_as: str | None = None
    run_ref: str | None = None
    home: Path | None = None        # where the stored evidence is, for the tools that read it

    def fields(self) -> dict:
        return {"project_id": self.project_id, "session_id": self.session_id,
                "role": self.role, "run_ref": self.run_ref or self.session_id}


class _Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class SessionService:
    def __init__(self, db_url: str, host: str = "127.0.0.1", port: int = 0):
        self.db_url = db_url
        self._sessions: dict = {}
        self._protocol: dict = {}       # per ticket: legacy version agreed, calls made
        self._registry = register()
        self._lock = threading.Lock()
        service = self

        def post(request):
            service.handle(request)

        def other(request):
            service.answer(request, 405, {"error": "POST only"})

        def quiet(request, *arguments):         # keep request lines off standard error
            return

        handler = type("Handler", (BaseHTTPRequestHandler,),
                       {"do_POST": post, "do_GET": other, "do_PUT": other, "do_DELETE": other,
                        "log_message": quiet})
        self._server = ThreadingHTTPServer((host, port), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    # -- life -------------------------------------------------------------------
    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> SessionService:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def add_session(self, served: Served) -> str:
        """Make the session known. Returns the ticket its harness must send as a bearer."""
        ticket = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[ticket] = served
            self._protocol[ticket] = {"legacy": None, "calls": 0, "ref": uuid.uuid4().hex[:8]}
        return ticket

    def remove_session(self, ticket: str) -> None:
        with self._lock:
            self._sessions.pop(ticket, None)
            self._protocol.pop(ticket, None)

    # -- one request ------------------------------------------------------------
    def handle(self, request: BaseHTTPRequestHandler) -> None:
        status = 200
        try:
            served, ticket = self._who(request)
            if request.path == "/mcp":
                status, body = self._mcp(request, served, ticket)
            elif request.path == "/hook/pre":
                body = self._pre(served, self._event(request))
            elif request.path in ("/hook/post", "/hook/post-failed"):
                body = self._post(served, self._event(request),
                                  failed=request.path.endswith("failed"))
            else:
                raise _Refused(404, "no such endpoint")
        except _Refused as refused:
            self.answer(request, refused.status, {"error": refused.message})
        except Exception as error:  # noqa: BLE001 - the service must survive a bad request
            print(f"auditpapers session service: {type(error).__name__}: {error}", file=sys.stderr)
            self.answer(request, 500, {"error": f"the service failed ({type(error).__name__})"})
        else:
            self.answer(request, status, body)

    @staticmethod
    def answer(request: BaseHTTPRequestHandler, status: int, body: dict | None) -> None:
        _drain(request)
        data = b"" if body is None else json.dumps(body).encode("utf-8")
        request.send_response(status)
        if body is not None:
            request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(data)))
        request.end_headers()
        request.wfile.write(data)

    def _who(self, request: BaseHTTPRequestHandler) -> tuple[Served, str]:
        header = request.headers.get("Authorization", "")
        kind, _, ticket = header.partition(" ")
        ticket = ticket.strip()
        with self._lock:
            served = self._sessions.get(ticket) if kind.lower() == "bearer" else None
        if served is None:
            raise _Refused(401, "unknown session")
        return served, ticket

    # -- the tools --------------------------------------------------------------
    def _mcp(self, request: BaseHTTPRequestHandler, served: Served, ticket: str):
        """One JSON-RPC message of the tool server. Returns the HTTP status and the body."""
        origin = request.headers.get("Origin")
        if origin is not None and origin.rstrip("/") != self.url:
            raise _Refused(403, "this origin may not call the tool server")
        message = self._json(request)
        if isinstance(message, dict) and isinstance(message.get("method"), str):
            wrong = _header_fault(request, message)
            if wrong:
                return 400, {"jsonrpc": "2.0", "id": message.get("id"),
                             "error": {"code": wrong[0], "message": wrong[1]}}
        with self._lock:
            state = self._protocol[ticket]
            state["calls"] += 1
            legacy, process = state["legacy"], f"{state['ref']}.{state['calls']}"
        db = connect(self.db_url)
        try:
            session = Session(db=db, home=served.home or Path("."), project_id=served.project_id,
                              role=served.role, session_id=served.session_id,
                              run_ref=served.run_ref or served.session_id,
                              workspace=Path(served.workspace))
            # A reference of its own for each request: JSON-RPC ids may repeat.
            server = Server(self._registry, session, process=process)
            server.legacy_version = legacy
            reply = server.handle(message)
        finally:
            db.close()
        if server.legacy_version != legacy:
            with self._lock:
                self._protocol[ticket]["legacy"] = server.legacy_version
        if reply is None:
            return 202, None                         # a notification: accepted, nothing to say
        code = reply.get("error", {}).get("code")
        status = {UNSUPPORTED_VERSION: 400, INVALID_REQUEST: 400, METHOD_NOT_FOUND: 404}.get(
            code, 200)
        return status, reply

    def _json(self, request: BaseHTTPRequestHandler):
        """The body of a request as JSON, within the size limit."""
        try:
            length = int(request.headers.get("Content-Length", ""))
        except ValueError as error:
            raise _Refused(411, "a request needs its length") from error
        if length < 0 or length > MAX_BODY:
            raise _Refused(413, "the request is too large")
        request.body_taken = True
        try:
            return json.loads(request.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise _Refused(400, "the request is not JSON") from error

    def _event(self, request: BaseHTTPRequestHandler) -> dict:
        event = self._json(request)
        tool = event.get("tool_name") if isinstance(event, dict) else None
        call_ref = event.get("tool_use_id") if isinstance(event, dict) else None
        if not isinstance(tool, str) or not tool or not isinstance(call_ref, str) or not call_ref:
            raise _Refused(400, "the event names no tool or has no tool-use id")
        if not isinstance(event.get("tool_input"), dict):
            event["tool_input"] = {}
        return event

    def _pre(self, served: Served, event: dict) -> dict:
        tool, tool_input, call_ref = event["tool_name"], event["tool_input"], event["tool_use_id"]
        decision = Policy(served.workspace, served.role, seen_as=served.seen_as).decide(
            tool, tool_input)
        if decision.record:
            db = connect(self.db_url)
            try:
                tool_log.record_tool_decision(
                    db, call_ref=call_ref, tool=tool, tool_input=tool_input,
                    decision="allowed" if decision.allowed else "blocked", rule=decision.rule,
                    paths=decision.paths, **served.fields())
            finally:
                db.close()
        if decision.allowed:
            verdict, reason = "allow", ALLOW_REASON
        else:
            verdict = "deny"
            reason = (f"audit.papers: this call is not allowed in this session ({decision.rule}). "
                      f"Do not try another way to do the same thing; continue with what you may "
                      f"do or report that you are blocked.")
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                       "permissionDecision": verdict,
                                       "permissionDecisionReason": reason}}

    def _post(self, served: Served, event: dict, *, failed: bool) -> dict:
        db = connect(self.db_url)
        try:
            decided = db.one(
                "SELECT created_at FROM tool_call WHERE project_id = ? AND session_id = ? "
                "AND call_ref = ? AND phase = 'decision' AND decision = 'allowed'",
                (served.project_id, served.session_id, event["tool_use_id"]))
            if decided is not None:
                tool_log.record_tool_result(
                    db, call_ref=event["tool_use_id"], tool=event["tool_name"],
                    tool_input=event["tool_input"], outcome="error" if failed else "ok",
                    duration_ms=_elapsed_ms(decided["created_at"], utcnow()), **served.fields())
        finally:
            db.close()
        return {}


def _drain(request: BaseHTTPRequestHandler) -> None:
    """Take a request body nobody read off the wire, up to a bound, before answering.

    A request refused early (unknown ticket, foreign origin, too large, wrong method) is
    answered without its body being read. A connection closed with unread bytes is reset by
    some systems, and the caller then sees a broken connection where it should see the
    status. Seen on Windows as an intermittent ``ConnectionAbortedError`` on a 401.
    """
    if getattr(request, "body_taken", False):
        return
    request.body_taken = True
    try:
        left = min(max(int(request.headers.get("Content-Length", "0")), 0), 16 * MAX_BODY)
    except ValueError:
        return
    while left > 0:
        chunk = request.rfile.read(min(left, 65536))
        if not chunk:
            break
        left -= len(chunk)


def _header_fault(request: BaseHTTPRequestHandler, message: dict) -> tuple[int, str] | None:
    """The error code and the reason when the HTTP headers of a request cannot be served.

    Only a request that names a protocol version in its body is held to the mirrored
    headers: the earlier revisions did not repeat the method and the tool name there.
    """
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    version = meta.get(_VERSION_KEY)
    header = request.headers.get("MCP-Protocol-Version")
    if version is None:
        if header is not None and header not in LEGACY_VERSIONS and header not in MODERN_VERSIONS:
            return UNSUPPORTED_VERSION, (f"MCP-Protocol-Version header {header!r} is not a "
                                         f"version this server speaks")
        return None
    if header != version:
        return HEADER_MISMATCH, (f"Header mismatch: MCP-Protocol-Version header value "
                                 f"{header!r} does not match body value {version!r}")
    if request.headers.get("Mcp-Method") != message["method"]:
        return HEADER_MISMATCH, (f"Header mismatch: Mcp-Method header value "
                                 f"{request.headers.get('Mcp-Method')!r} does not match body "
                                 f"value {message['method']!r}")
    if message["method"] == "tools/call":
        named = _decoded(request.headers.get("Mcp-Name"))
        if named != params.get("name"):
            return HEADER_MISMATCH, (f"Header mismatch: Mcp-Name header value {named!r} does "
                                     f"not match body value {params.get('name')!r}")
    return None


def _decoded(value: str | None) -> str | None:
    """A header value, with the specification's Base64 wrapping taken off when present."""
    if value is None or not (value.startswith(_BASE64[0]) and value.endswith(_BASE64[1])):
        return value
    try:
        return base64.b64decode(value[len(_BASE64[0]):-len(_BASE64[1])]).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None


def _elapsed_ms(start: str, end: str) -> int | None:
    try:
        begin = datetime.fromisoformat(start.replace("Z", "+00:00"))
        finish = datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0, int((finish - begin).total_seconds() * 1000))
