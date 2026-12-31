"""The Model Context Protocol over standard input and output, for a server that only offers tools.

Clients of revision 2026-07-28 and later ask `server/discover` and send their version with every request.
Older clients start with `initialize`. Both are served: https://modelcontextprotocol.io/specification/2026-07-28
"""

import contextlib
import io
import json
import logging
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock, Thread
from typing import Any, TextIO, cast

import jsonschema

from shiftlock import __version__
from shiftlock.domain import read_json
from shiftlock.errors import ShiftlockError
from shiftlock.security import clean_lines, redact

MODERN_VERSION = "2026-07-28"
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
SERVER_KEY = "io.modelcontextprotocol/serverInfo"
SERVER = {"name": "shiftlock", "title": "shiftlock", "version": __version__}
CACHE = {"ttlMs": 3_600_000, "cacheScope": "public"}

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
UNSUPPORTED_VERSION = -32022
SECONDS_TO_FINISH = 2.0

logger = logging.getLogger(__name__)
Message = dict[str, Any]
RequestId = str | int | float


@dataclass(frozen=True)
class Tool:
    """`run` gets the arguments by name and returns the text that the assistant reads.

    `on_cancel` runs when the user interrupts the assistant during a call of this tool.
    """

    name: str
    title: str
    description: str
    run: Callable[..., str]
    parameters: dict[str, Message] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    read_only: bool = True
    open_world: bool = False
    on_cancel: Callable[[], object] | None = None

    @property
    def schema(self) -> Message:
        schema: Message = {"type": "object", "properties": self.parameters, "additionalProperties": False}
        return schema | ({"required": list(self.required)} if self.required else {})

    def listing(self) -> Message:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": False,
                "openWorldHint": self.open_world,
            },
        }


class Server:
    def __init__(self, tools: list[Tool], instructions: str, on_close: Callable[[], object] | None = None):
        self.tools = {tool.name: tool for tool in tools}
        self.instructions = instructions
        self.on_close = on_close
        self.under_way: dict[RequestId, Tool] = {}
        self.cancelled: set[RequestId] = set()  # these get no reply
        self.interrupted: set[RequestId] = set()  # nor do these, and their work ends or doesn't begin
        self._writing = Lock()

    def serve(self, source: TextIO, target: TextIO) -> None:
        """Answers one message per line until the input ends. A slow tool runs beside this loop and blocks nothing."""
        calls: list[Thread] = []
        for line in source:
            if not line.strip():
                continue
            try:
                message = read_json(line)
            except ValueError:
                self._send(target, failure(None, PARSE_ERROR, "This line is not valid JSON."))
                continue
            if is_request(message) and message["method"] == "tools/call" and "id" in message:
                if tool := self._tool(message):
                    self.under_way[message["id"]] = tool
                calls.append(Thread(target=self._answer_call, args=(message, target), daemon=True))
                calls[-1].start()
            elif reply := self.answer(message):
                self._send(target, reply)
        if self.on_close:
            self.on_close()
        deadline = time.monotonic() + SECONDS_TO_FINISH
        for call in calls:
            call.join(max(0.0, deadline - time.monotonic()))

    def answer(self, message: Any) -> Message | None:
        if not is_request(message):
            return failure(None, INVALID_REQUEST, "Expected one JSON-RPC request.")
        method, params = message["method"], message.get("params")
        params = params if isinstance(params, dict) else {}
        if "id" not in message:
            if method == "notifications/cancelled":
                self._cancel(params.get("requestId"), str(params.get("reason") or ""))
            return None
        request_id = message["id"]
        meta = params.get("_meta")
        version = meta.get(VERSION_KEY, MODERN_VERSION) if isinstance(meta, dict) else MODERN_VERSION
        if version != MODERN_VERSION:
            supported = {"supported": [MODERN_VERSION], "requested": version}
            return failure(request_id, UNSUPPORTED_VERSION, "Unsupported protocol version.", supported)
        if method == "server/discover":
            return success(
                request_id,
                supportedVersions=[MODERN_VERSION],
                capabilities={"tools": {}},
                instructions=self.instructions,
                _meta={SERVER_KEY: SERVER},
                **CACHE,
            )
        if method == "initialize":
            asked = params.get("protocolVersion")
            return success(
                request_id,
                protocolVersion=asked if asked in LEGACY_VERSIONS else LEGACY_VERSIONS[0],
                capabilities={"tools": {}},
                serverInfo=SERVER,
                instructions=self.instructions,
            )
        if method == "ping":
            return success(request_id)
        if method == "tools/list":
            return success(request_id, tools=[tool.listing() for tool in self.tools.values()], **CACHE)
        if method == "tools/call":
            return self._call(request_id, params, self._tool(message))
        return failure(request_id, METHOD_NOT_FOUND, f"Unknown method: {method}")

    def _tool(self, message: Message) -> Tool | None:
        params = message.get("params")
        name = params.get("name") if isinstance(params, dict) else None
        return self.tools.get(name) if isinstance(name, str) else None

    def _cancel(self, request_id: Any, reason: str) -> None:
        """A client also cancels a call when it gave up waiting. Only a user who interrupts wants the work to end."""
        if not is_request_id(request_id):
            return
        self.cancelled.add(request_id)
        tool = self.under_way.get(request_id)
        if tool and tool.on_cancel and not re.search(r"time[d ]*[- ]?out", reason, re.IGNORECASE):
            self.interrupted.add(request_id)
            tool.on_cancel()

    def _call(self, request_id: RequestId, params: Message, tool: Tool | None) -> Message:
        if tool is None:
            return failure(request_id, INVALID_PARAMS, f"Unknown tool: {params.get('name')}")
        arguments = params.get("arguments") or {}
        text, failed = "Interrupted.", True
        try:
            jsonschema.validate(arguments, tool.schema)
            if request_id not in self.interrupted:
                text, failed = tool.run(**arguments), False
        except jsonschema.ValidationError as error:
            text = "Wrong arguments: " + ": ".join([*map(str, error.path), error.message])
        except ShiftlockError as error:
            text = str(error)
        except Exception as error:
            logger.exception("tool %s failed", tool.name)
            text = f"Unexpected error in shiftlock: {type(error).__name__}: {error}"
        return success(request_id, content=[{"type": "text", "text": clean_lines(redact(text))}], isError=failed)

    def _answer_call(self, message: Message, target: TextIO) -> None:
        reply = self.answer(message)
        self.under_way.pop(message["id"], None)
        if reply and message["id"] not in self.cancelled:
            self._send(target, reply)

    def _send(self, target: TextIO, message: Message) -> None:
        # The client may be gone by the time a slow tool answers.
        with self._writing, contextlib.suppress(OSError, ValueError):
            target.write(json.dumps(message, ensure_ascii=False) + "\n")
            target.flush()


def is_request_id(value: Any) -> bool:
    return isinstance(value, RequestId) and not isinstance(value, bool)


def is_request(message: Any) -> bool:
    """A request, or a notification: that is one without an ID."""
    if not isinstance(message, dict) or not isinstance(message.get("method"), str):
        return False
    return "id" not in message or is_request_id(message["id"])


def success(request_id: RequestId, **result: Any) -> Message:
    return {"jsonrpc": "2.0", "id": request_id, "result": {"resultType": "complete"} | result}


def failure(request_id: RequestId | None, code: int, message: str, data: Message | None = None) -> Message:
    error: Message = {"code": code, "message": message} | ({"data": data} if data else {})
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def serve_stdio(server: Server) -> None:
    source, target = cast(io.TextIOWrapper, sys.stdin), cast(io.TextIOWrapper, sys.stdout)
    source.reconfigure(encoding="utf-8", errors="replace")
    target.reconfigure(encoding="utf-8", errors="replace", newline="\n")
    # Only protocol messages may reach standard output, so a stray print goes to the log.
    with contextlib.redirect_stdout(sys.stderr):
        server.serve(source, target)
