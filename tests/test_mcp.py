import io
import json
from pathlib import Path
from typing import Any

import pytest

from shiftlock import mcp, web


def post(message: Any) -> tuple[int, Any]:
    raw = json.dumps(message).encode()
    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/mcp",
        "QUERY_STRING": "",
        "CONTENT_LENGTH": str(len(raw)),
        "wsgi.input": io.BytesIO(raw),
    }
    seen: dict[str, str] = {}

    def start(status: str, headers: list[tuple[str, str]]) -> None:
        seen["status"] = status

    out = b"".join(web.app(environ, start))
    return int(seen["status"].split()[0]), json.loads(out) if out else None


def rpc(method: str, params: dict[str, Any] | None = None, msg_id: int = 1) -> dict[str, Any]:
    status, body = post({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}})
    assert status == 200
    assert isinstance(body, dict)
    return body


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    return rpc("tools/call", {"name": name, "arguments": arguments or {}})["result"]


@pytest.fixture(autouse=True)
def no_codebase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHIFTLOCK_CODEBASE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_initialize_echoes_version_and_lists_tools() -> None:
    result = rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t"}})[
        "result"
    ]
    assert result["protocolVersion"] == "2025-11-25"
    assert result["serverInfo"]["name"] == "shiftlock"
    assert "tools" in result["capabilities"]
    names = [tool["name"] for tool in rpc("tools/list")["result"]["tools"]]
    assert names == ["check_retiring_models", "run_migration_check"]


def test_notification_gets_202_and_get_is_405() -> None:
    status, body = post({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert (status, body) == (202, None)
    seen: dict[str, str] = {}
    environ = {"REQUEST_METHOD": "GET", "PATH_INFO": "/api/py/mcp", "wsgi.input": io.BytesIO(b"")}
    b"".join(web.app(environ, lambda status, headers: seen.update(status=status)))
    assert seen["status"].startswith("405")


def test_protocol_errors() -> None:
    assert rpc("no/such")["error"]["code"] == -32601
    assert rpc("tools/call", {"name": "nope"})["error"]["code"] == -32602
    status, body = post([{"jsonrpc": "2.0", "id": 1, "method": "ping"}])
    assert status == 200 and body["error"]["code"] == -32600


def test_check_retiring_models_on_bundled_demo_repo() -> None:
    result = call_tool("check_retiring_models", {"days": 365})
    assert result["isError"] is False
    text = result["content"][0]["text"]
    assert "gpt-4.1" in text and "gpt-6-luna" in text and "app.py:6" in text
    models = {alert["model"] for alert in result["structuredContent"]["alerts"]}
    assert "gpt-4.1" in models


def test_check_uses_local_codebase_and_skips_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "bot.py").write_text('MODEL = "gpt-4o"\n', encoding="utf-8")
    (tmp_path / ".env").write_text("OPENAI_MODEL=gpt-4.1\n", encoding="utf-8")
    monkeypatch.setenv("SHIFTLOCK_CODEBASE", str(tmp_path))
    data = call_tool("check_retiring_models", {"days": 365})["structuredContent"]
    assert [ref["path"] for ref in data["references"]] == ["bot.py"]
    assert data["codebase"] == tmp_path.name


def test_bad_days_is_a_tool_error() -> None:
    result = call_tool("check_retiring_models", {"days": 0})
    assert result["isError"] is True


def test_run_without_key_is_a_tool_error() -> None:
    result = call_tool("run_migration_check")
    assert result["isError"] is True
    assert "disabled" in result["content"][0]["text"]


def test_run_maps_verdict_causes_and_code(monkeypatch: pytest.MonkeyPatch) -> None:
    role = {"complete": 0, "calls": 0, "rejected": 0, "latency_ms_p50": 1500, "cost_usd": 0.001}
    calls = [
        {
            "role": "candidate",
            "outcome": "error",
            "case_id": "a",
            "error": "HTTP 400: Error code: 400 - no temperature",
        },
        {
            "role": "candidate",
            "outcome": "error",
            "case_id": "b",
            "error": "HTTP 400: Error code: 400 - no temperature",
        },
        {"role": "candidate", "outcome": "complete", "case_id": "c", "error": None},
    ]
    summary = {
        "run_id": "20261221-000000-abcdef",
        "created_at": "2026-12-21T00:00:00+00:00",
        "cases": 3,
        "baseline": {"provider": "openai", "model": "gpt-4.1"},
        "candidate": {"provider": "openai", "model": "gpt-6-luna"},
        "verdict": {"decision": "no-go", "reasons": ["x"]},
        "telemetry": {
            "by_role": {
                "baseline": {**role, "complete": 3, "calls": 3},
                "candidate": {**role, "complete": 1, "calls": 3, "rejected": 2},
            },
            "calls": calls,
            "failed_checks": [],
        },
    }
    monkeypatch.setattr(web, "run", lambda: {"run": summary, "cached": False, "cached_at": None})
    result = call_tool("run_migration_check")
    text = result["content"][0]["text"]
    assert text.startswith("Verdict: NO-GO for switching gpt-4.1 -> gpt-6-luna.")
    assert '2 x "no temperature" (cases: a, b)' in text
    assert "app.py:6" in text
    assert result["structuredContent"]["failures_by_cause"] == [
        {"message": "no temperature", "count": 2, "cases": ["a", "b"]}
    ]
    assert mcp.TOOLS[1]["name"] == "run_migration_check"
