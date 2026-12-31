import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from shiftlock.errors import ConfigError
from shiftlock.mcp import LEGACY_VERSIONS, MODERN_VERSION, Server, Tool, serve_stdio

MODERN_META = {"_meta": {"io.modelcontextprotocol/protocolVersion": MODERN_VERSION}}
COUNT = {"count": {"type": "integer", "minimum": 1, "description": "How many."}}


def echo(count: int = 1) -> str:
    return "ü" * count


def server(*tools: Tool) -> Server:
    return Server(list(tools) or [Tool("echo", "Echo", "Says it back.", echo, COUNT)], "Be brief.")


def request(method: str, params: dict[str, Any] | None = None, request_id: int | str = 1) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}


def call(name: str, request_id: int | str = 1, **arguments: object) -> dict[str, Any]:
    return request("tools/call", {"name": name, "arguments": arguments}, request_id)


def talk(to: Server, *messages: Any) -> list[dict[str, Any]]:
    source = io.StringIO("".join((m if isinstance(m, str) else json.dumps(m)) + "\n" for m in messages))
    target = io.StringIO()
    to.serve(source, target)
    return [json.loads(line) for line in target.getvalue().splitlines()]


def test_new_clients_discover_the_server() -> None:
    [reply] = talk(server(), request("server/discover", MODERN_META, "discover-1"))
    result = reply["result"]
    assert reply["id"] == "discover-1"
    assert result["supportedVersions"] == [MODERN_VERSION]
    assert result["capabilities"] == {"tools": {}}
    assert result["instructions"] == "Be brief."
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "shiftlock"
    assert (result["resultType"], result["cacheScope"]) == ("complete", "public") and result["ttlMs"] >= 0


def test_an_unknown_version_gets_the_supported_ones() -> None:
    meta = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}}
    [reply] = talk(server(), request("tools/list", meta))
    assert reply["error"]["code"] == -32022
    assert reply["error"]["data"] == {"supported": [MODERN_VERSION], "requested": "2099-01-01"}


@pytest.mark.parametrize("asked", [*LEGACY_VERSIONS, "1999-01-01"])
def test_older_clients_start_with_initialize(asked: str) -> None:
    initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    first, ping = talk(
        server(), request("initialize", {"protocolVersion": asked}), initialized, request("ping", None, 2)
    )
    assert first["result"]["protocolVersion"] == (asked if asked in LEGACY_VERSIONS else LEGACY_VERSIONS[0])
    assert first["result"]["serverInfo"]["name"] == "shiftlock"
    assert first["result"]["instructions"] == "Be brief."
    assert (ping["id"], "error" in ping) == (2, False)


def test_tools_are_listed_with_honest_hints() -> None:
    paid = Tool("pay", "Pay", "Costs money.", echo, COUNT, required=("count",), read_only=False, open_world=True)
    [reply] = talk(server(paid), request("tools/list", MODERN_META))
    [tool] = reply["result"]["tools"]
    assert tool["inputSchema"] == {
        "type": "object",
        "properties": COUNT,
        "required": ["count"],
        "additionalProperties": False,
    }
    assert tool["annotations"] == {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True}
    assert reply["result"]["resultType"] == "complete" and "ttlMs" in reply["result"]


@pytest.mark.parametrize("request_id", [0, "a", 1.0])
def test_every_kind_of_request_id_gets_its_answer(request_id: Any) -> None:
    [reply] = talk(server(), call("echo", request_id))
    assert reply["id"] == request_id and "result" in reply


def test_a_call_returns_text() -> None:
    [reply] = talk(server(), call("echo", count=3))
    assert reply["result"]["content"] == [{"type": "text", "text": "üüü"}]
    assert (reply["result"]["isError"], reply["result"]["resultType"]) == (False, "complete")


@pytest.mark.parametrize("arguments", [{"count": 0}, {"count": "three"}, {"path": "C:/"}])
def test_wrong_arguments_are_explained_to_the_assistant(arguments: dict[str, object]) -> None:
    [reply] = talk(server(), call("echo", **arguments))
    assert reply["result"]["isError"] is True
    assert reply["result"]["content"][0]["text"].startswith("Wrong arguments: ")
    assert next(iter(arguments)) in reply["result"]["content"][0]["text"]


def test_a_missing_argument_is_named_once() -> None:
    needy = Tool("needy", "", "", echo, COUNT, required=("count",))
    [reply] = talk(server(needy), call("needy"))
    assert reply["result"]["content"][0]["text"] == "Wrong arguments: 'count' is a required property"


def test_a_failing_tool_answers_with_its_error_and_hides_secrets(caplog: pytest.LogCaptureFixture) -> None:
    def expected() -> str:
        raise ConfigError("no shiftlock.yaml here")

    def crash() -> str:
        raise RuntimeError("Authorization: Bearer sk-test-DO-NOT-LEAK-123456")

    def leak() -> str:
        return "key sk-test-DO-NOT-LEAK-123456"

    tools = [Tool(tool.__name__, "", "", tool) for tool in (expected, crash, leak)]
    replies = {reply["id"]: reply["result"] for reply in talk(server(*tools), *(call(t.name, t.name) for t in tools))}
    assert replies["expected"]["isError"] and replies["expected"]["content"][0]["text"] == "no shiftlock.yaml here"
    assert replies["crash"]["isError"] and "RuntimeError" in replies["crash"]["content"][0]["text"]
    assert not replies["leak"]["isError"] and "[REDACTED]" in replies["leak"]["content"][0]["text"]
    assert "DO-NOT-LEAK" not in json.dumps(replies)


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("{broken", -32700),
        ([1], -32600),
        ({"id": 1}, -32600),
        (request("resources/list"), -32601),
        (call("nope"), -32602),
        ('{"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"count": NaN}}', -32700),
        (request("tools/call", {"name": ["echo"]}), -32602),
        ({"id": [1], "method": "ping"}, -32600),
        ({"id": {"a": 1}, "method": "tools/call", "params": {"name": "echo"}}, -32600),
    ],
)
def test_protocol_errors(message: Any, code: int) -> None:
    [reply] = talk(server(), message)
    assert reply["error"]["code"] == code


@pytest.mark.parametrize(
    "message",
    [
        {"method": "notifications/cancelled", "params": {"requestId": [1]}},
        {"method": "notifications/cancelled", "params": "x"},
        {"id": 7, "method": "ping", "params": {"_meta": "x"}},
        {"id": 7, "method": "tools/call", "params": {"name": "echo", "arguments": [1]}},
        {"id": 7, "method": "initialize", "params": {"protocolVersion": ["x"]}},
        pytest.param("[" * 100_000, id="brackets that stay open"),
        pytest.param("[" * 100_000 + "]" * 100_000, id="nested too deeply"),
    ],
)
def test_no_message_ends_the_server(message: Any) -> None:
    replies = talk(server(), message, call("echo", 9))
    assert [reply["result"]["content"][0]["text"] for reply in replies if reply["id"] == 9] == ["ü"]


def test_a_slow_tool_does_not_hold_up_the_others() -> None:
    released = Event()

    def wait() -> str:
        return "released" if released.wait(5) else "timed out"

    def release() -> str:
        released.set()
        return "ok"

    replies = talk(
        server(Tool("wait", "", "", wait), Tool("release", "", "", release)), call("wait", 1), call("release", 2)
    )
    assert {reply["id"]: reply["result"]["content"][0]["text"] for reply in replies} == {1: "released", 2: "ok"}


def test_a_cancelled_call_gets_no_answer() -> None:
    cancelled = Event()

    def wait() -> str:
        cancelled.wait(5)
        return "too late"

    def last() -> str:
        cancelled.set()
        return "ok"

    cancel = {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}
    replies = talk(
        server(Tool("wait", "", "", wait), Tool("last", "", "", last)), call("wait", 1), cancel, call("last", 2)
    )
    assert [reply["id"] for reply in replies] == [2]


def test_a_client_that_left_early_ends_the_server_quietly(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Linux that is a "broken pipe", on Windows an "invalid argument"."""
    reader, writer = os.pipe()
    os.close(reader)
    messages = "".join(
        json.dumps(message) + "\n" for message in (request("server/discover", MODERN_META), call("echo", 2))
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(messages.encode())))
    pipe = os.fdopen(writer, "w", encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", pipe)
    serve_stdio(server())
    with contextlib.suppress(OSError):  # what couldn't be sent
        pipe.close()


def test_a_stray_print_stays_out_of_the_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    def chatty() -> str:
        print("hello")
        return "ok"

    sent, received = io.BytesIO(json.dumps(call("chatty")).encode() + b"\n"), io.BytesIO()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(sent))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(received))
    serve_stdio(server(Tool("chatty", "", "", chatty)))
    assert json.loads(received.getvalue())["result"]["content"][0]["text"] == "ok"


@pytest.mark.parametrize("told_by", ["option", "Claude Code"])
def test_the_command_speaks_clean_utf8_over_real_pipes(tmp_path: Path, told_by: str) -> None:
    (tmp_path / "app-ü.py").write_text('MODEL = "gpt-4.1"\n', encoding="utf-8")
    command = [sys.executable, "-c", "from shiftlock.cli import main; main()", "mcp"]
    other = str(tmp_path.parent)
    environment = os.environ | {"CLAUDE_PROJECT_DIR": other if told_by == "option" else str(tmp_path)}
    if told_by == "option":
        command += ["--project", str(tmp_path)]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE}
    with subprocess.Popen(command, env=environment, cwd=other, **pipes) as process:  # noqa: S603
        assert process.stdin and process.stdout
        replies = []
        for message in (request("server/discover", MODERN_META), call("find_retiring_models", 2)):
            process.stdin.write(json.dumps(message).encode() + b"\n")
            process.stdin.flush()
            replies.append(process.stdout.readline())
        process.stdin.close()
        assert process.wait(30) == 0
    assert not any(b"\r" in reply for reply in replies)
    discovered, found = (json.loads(reply.decode("utf-8"))["result"] for reply in replies)
    assert discovered["supportedVersions"] == [MODERN_VERSION]
    assert "    app-ü.py:1\n" in found["content"][0]["text"]
