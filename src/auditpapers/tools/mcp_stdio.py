"""The tools, served over the Model Context Protocol on standard input and output.

STATUS: written from the specification. Tested with scripted requests, in process and through
a real pipe. One real client, Claude Code, has connected to it, once; Codex has not.

Specification pages read on 2026-12-05 (modelcontextprotocol.io/specification):
  2026-07-28  server/tools, basic/versioning, basic/transports/stdio, server/discover
  2025-11-25  basic/lifecycle

One process serves one agent session: project, role and session are fixed on the
command line by the code that starts the agent, and the list of tools is the list of
that role. Nothing in a request can change them.

The protocol has two eras, and a client of one cannot talk to a server of the other,
so this server speaks both:

  modern (2026-07-28)   no handshake. Every request names its protocol version in
                        `params._meta`; an unsupported one is answered with error
                        -32022 and the supported list. `server/discover` describes
                        the server. Results carry `resultType`.
  legacy (2025-11-25    the client opens with `initialize`; the server answers with
   and earlier)         the version it will speak and its capabilities, and the
                        rest of the process follows that version.

Framing: one JSON-RPC message per line, UTF-8, no line break inside a message. Nothing
but messages is ever written to standard output; diagnostics go to standard error.

An unknown tool or a malformed request is a JSON-RPC error. A refusal by a tool is a
normal result with `isError: true`, carrying the answer contract, so that the model can
read why and what to do next.
"""

from __future__ import annotations

import json
import sys
import uuid

from .. import __version__
from . import Registry, Session, UnknownTool

MODERN_VERSIONS = ("2026-07-28",)
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_STRUCTURED_SINCE = "2025-06-18"       # tool results gained `structuredContent` then
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
_SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND = -32700, -32600, -32601
INVALID_PARAMS, INTERNAL_ERROR, UNSUPPORTED_VERSION = -32602, -32603, -32022

INSTRUCTIONS = (
    "Tools of the audit.papers project for this session. Call project_status first. "
    "Every answer has a status (ok, warning, refused), a one-line summary, the ids "
    "touched and what you can do next. A refusal says why, whether a retry can work "
    "and when to stop; when it says stop, stop. Report numbers only as a tool gave them.")


class _Reply(Exception):
    """A JSON-RPC error to send back."""

    def __init__(self, code: int, message: str, data: dict | None = None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


class Server:
    def __init__(self, registry: Registry, session: Session, *, name: str = "auditpapers",
                 process: str | None = None):
        self.registry, self.session = registry, session
        self.info = {"name": name, "version": __version__}
        self.legacy_version: str | None = None       # set by `initialize`
        # JSON-RPC ids restart when a client restarts the process; this keeps the
        # references of two processes of one session apart. A transport that builds a
        # server for each request (HTTP) names the reference itself.
        self._process = process or uuid.uuid4().hex[:8]

    # -- one message ------------------------------------------------------------
    def handle(self, message) -> dict | None:
        """Answer one decoded message. Returns None when no answer is due."""
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "a message is one JSON object")
        request_id, method = message.get("id"), message.get("method")
        if not isinstance(method, str):
            if "id" in message and ("result" in message or "error" in message):
                return None                           # a response: clients do not send them
            return _error(request_id, INVALID_REQUEST, "missing method")
        if "id" not in message:
            return None                               # a notification: nothing to answer
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        try:
            result = self._dispatch(method, params, request_id)
        except _Reply as reply:
            return _error(request_id, reply.code, reply.message, reply.data)
        except UnknownTool as error:
            return _error(request_id, INVALID_PARAMS, f"Unknown tool: {error.args[0]}")
        except Exception as error:  # noqa: BLE001 - the process must survive a bad request
            print(f"auditpapers mcp: {type(error).__name__}: {error}", file=sys.stderr)
            return _error(request_id, INTERNAL_ERROR,
                          f"internal error ({type(error).__name__}); the call was not completed")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _dispatch(self, method: str, params: dict, request_id) -> dict:
        if method == "initialize":
            return self._initialize(params)
        version = self._version_of(method, params)
        modern = version in MODERN_VERSIONS
        if method == "server/discover":
            if not modern:
                raise _Reply(METHOD_NOT_FOUND, "Method not found: server/discover")
            result = {"supportedVersions": [*MODERN_VERSIONS, *LEGACY_VERSIONS],
                      "capabilities": {"tools": {}},
                      "_meta": {_SERVER_INFO_KEY: self.info}, "instructions": INSTRUCTIONS}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": tool.name, "description": tool.description,
                                 "inputSchema": tool.input_schema}
                                for tool in self.registry.available(self.session.role)]}
        elif method == "tools/call":
            result = self._call(params, request_id, version)
        else:
            raise _Reply(METHOD_NOT_FOUND, f"Method not found: {method}")
        if modern:
            result["resultType"] = "complete"
        return result

    def _version_of(self, method: str, params: dict) -> str:
        """The protocol version a request is served under, or a refusal to serve it."""
        meta = params.get("_meta")
        requested = meta.get(VERSION_KEY) if isinstance(meta, dict) else None
        if requested is not None:
            if requested in MODERN_VERSIONS:
                return requested
            raise _Reply(UNSUPPORTED_VERSION, "Unsupported protocol version",
                         {"supported": [*MODERN_VERSIONS, *LEGACY_VERSIONS],
                          "requested": requested})
        if self.legacy_version is not None:
            return self.legacy_version
        if method == "ping":
            return LEGACY_VERSIONS[0]                 # a legacy client may ping before initialize
        raise _Reply(INVALID_REQUEST,
                     "No protocol version: name one in params._meta "
                     f"({', '.join(MODERN_VERSIONS)}) or open with initialize "
                     f"({', '.join(LEGACY_VERSIONS)}).")

    def _initialize(self, params: dict) -> dict:
        requested = params.get("protocolVersion")
        # The same version when it is one of ours; otherwise the latest legacy one, and the
        # client decides whether it can speak it.
        self.legacy_version = requested if requested in LEGACY_VERSIONS else LEGACY_VERSIONS[0]
        return {"protocolVersion": self.legacy_version, "capabilities": {"tools": {}},
                "serverInfo": self.info, "instructions": INSTRUCTIONS}

    def _call(self, params: dict, request_id, version: str) -> dict:
        name, arguments = params.get("name"), params.get("arguments")
        if not isinstance(name, str) or not name:
            raise _Reply(INVALID_PARAMS, "tools/call needs the name of a tool")
        if arguments is not None and not isinstance(arguments, dict):
            raise _Reply(INVALID_PARAMS, "the arguments of a tool are one JSON object")
        # The id is written as JSON, so that the number 1 and the text "1" name two calls.
        answer = self.registry.call(self.session, name, arguments or {},
                                    f"mcp:{self._process}:{json.dumps(request_id)}")
        result = {"content": [{"type": "text", "text": json.dumps(answer, ensure_ascii=False)}],
                  "isError": answer["status"] == "refused"}
        if version >= _STRUCTURED_SINCE:              # ISO dates compare as text
            result["structuredContent"] = answer
        return result

    # -- the stream -------------------------------------------------------------
    def handle_line(self, line: bytes | str) -> str | None:
        """One line in, one line out (without the line break), or None."""
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                return _encode(_error(None, PARSE_ERROR, "the message is not UTF-8"))
        if not line.strip():
            return None
        try:
            message = json.loads(line)
        except (json.JSONDecodeError, RecursionError):    # not JSON, or nested too deep to parse
            return _encode(_error(None, PARSE_ERROR, "the message is not JSON"))
        reply = self.handle(message)
        return None if reply is None else _encode(reply)

    def serve(self, stdin, stdout) -> None:
        """Read messages from a binary stream until it closes; answer on another."""
        for line in stdin:
            reply = self.handle_line(line)
            if reply is not None:
                stdout.write(reply.encode("utf-8") + b"\n")
                stdout.flush()


def _error(request_id, code: int, message: str, data: dict | None = None) -> dict:
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _encode(message: dict) -> str:
    # json.dumps escapes every line break inside a string, so a message is one line.
    # Plain ASCII on the wire: no reader can take a character inside a string for a break.
    return json.dumps(message, ensure_ascii=True, separators=(",", ":"))
