"""The session service: the policy and the records, reached over HTTP.

For a session that runs where this code is not (a container), the harness cannot start
the hook as a program. It posts each tool-call event to this service instead, which
lives beside the database, decides with the same policy and writes the same records:

    POST /hook/pre           decide, record, answer allow or deny
    POST /hook/post          record that an allowed call ended well
    POST /hook/post-failed   record that an allowed call ended in error

Who is asking is told by a ticket made for each session when it is added (a random
value, kept in memory only), sent by the harness as a bearer header. Nothing about
identity is read from the event.

Fail closed, in the terms of an HTTP hook: a 2xx answer with an empty body means
"go ahead" to the harness, so `/hook/pre` never answers 2xx unless it decided and
recorded. A request it cannot authenticate, read, decide or record gets a 4xx or 5xx,
and the session's settings mark the hook so that such an answer blocks the call.

STATUS: tested with scripted requests over a local socket. No harness has called it.
"""

from __future__ import annotations

import json
import secrets
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import tool_log
from ..db import connect
from ..ids import utcnow
from .policy import Policy

MAX_BODY = 1_000_000
ALLOW_REASON = "allowed by the session policy"


@dataclass(frozen=True)
class Served:
    """One session as the service knows it."""

    project_id: str
    role: str
    session_id: str
    workspace: Path
    seen_as: str | None = None
    run_ref: str | None = None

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
        return ticket

    def remove_session(self, ticket: str) -> None:
        with self._lock:
            self._sessions.pop(ticket, None)

    # -- one request ------------------------------------------------------------
    def handle(self, request: BaseHTTPRequestHandler) -> None:
        try:
            served = self._who(request)
            event = self._event(request)
            if request.path == "/hook/pre":
                body = self._pre(served, event)
            elif request.path in ("/hook/post", "/hook/post-failed"):
                body = self._post(served, event, failed=request.path.endswith("failed"))
            else:
                raise _Refused(404, "no such endpoint")
        except _Refused as refused:
            self.answer(request, refused.status, {"error": refused.message})
        except Exception as error:  # noqa: BLE001 - the service must survive a bad request
            print(f"auditpapers session service: {type(error).__name__}: {error}", file=sys.stderr)
            self.answer(request, 500, {"error": f"the service failed ({type(error).__name__})"})
        else:
            self.answer(request, 200, body)

    @staticmethod
    def answer(request: BaseHTTPRequestHandler, status: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        request.send_response(status)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(data)))
        request.end_headers()
        request.wfile.write(data)

    def _who(self, request: BaseHTTPRequestHandler) -> Served:
        header = request.headers.get("Authorization", "")
        kind, _, ticket = header.partition(" ")
        with self._lock:
            served = self._sessions.get(ticket.strip()) if kind.lower() == "bearer" else None
        if served is None:
            raise _Refused(401, "unknown session")
        return served

    @staticmethod
    def _event(request: BaseHTTPRequestHandler) -> dict:
        try:
            length = int(request.headers.get("Content-Length", ""))
        except ValueError as error:
            raise _Refused(411, "a request needs its length") from error
        if length < 0 or length > MAX_BODY:
            # Take what was sent off the wire (up to a bound) so that the answer can be read.
            left = min(max(length, 0), 16 * MAX_BODY)
            while left > 0:
                chunk = request.rfile.read(min(left, 65536))
                if not chunk:
                    break
                left -= len(chunk)
            raise _Refused(413, "the event is too large")
        try:
            event = json.loads(request.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise _Refused(400, "the event is not JSON") from error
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


def _elapsed_ms(start: str, end: str) -> int | None:
    try:
        begin = datetime.fromisoformat(start.replace("Z", "+00:00"))
        finish = datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0, int((finish - begin).total_seconds() * 1000))
