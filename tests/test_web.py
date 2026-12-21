import io
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from shiftlock import checkrun, web
from tests.conftest import FakeProvider
from tests.test_cli import answer

DEMO_FILES = [
    {"path": "app.py", "content": 'MODEL = "gpt-4.1"\n'},
    {"path": ".env", "content": "OPENAI_MODEL=gpt-4o\n"},
]


def call(method: str, path: str, body: Any = None, query: str = "") -> tuple[int, Any]:
    raw = json.dumps(body).encode() if body is not None else b""
    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "QUERY_STRING": query,
        "CONTENT_LENGTH": str(len(raw)),
        "wsgi.input": io.BytesIO(raw),
    }
    seen: dict[str, str] = {}

    def start(status: str, headers: list[tuple[str, str]]) -> None:
        seen["status"] = status

    out = b"".join(web.app(environ, start))
    return int(seen["status"].split()[0]), json.loads(out)


@pytest.fixture(autouse=True)
def fresh_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHIFTLOCK_WORKDIR", str(tmp_path / "work"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(web, "_state", {**web._state, "last_run": 0.0, "cache": None, "count": 0, "workdir": False})
    yield


def test_health_reports_live_only_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    assert call("GET", "/api/py/health") == (200, {"ok": True, "live": False, "version": web.__version__})
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    assert call("GET", "/api/py/health")[1]["live"] is True


def test_scan_and_watch_use_posted_files_and_skip_env() -> None:
    status, body = call("POST", "/api/py/scan", {"files": DEMO_FILES})
    assert status == 200
    assert body["files_scanned"] == 1
    assert [hit["model"] for hit in body["hits"]] == ["gpt-4.1"]
    report = web.watch({"files": DEMO_FILES}, today=date(2026, 12, 21))
    assert [(a["model"], a["days_left"], a["replacement"]) for a in report["alerts"]] == [("gpt-4.1", 24, "gpt-6-luna")]


def test_bad_input_is_rejected() -> None:
    assert call("POST", "/api/py/scan", {"files": []})[0] == 400
    assert call("POST", "/api/py/watch", {"files": DEMO_FILES, "days": 9999})[0] == 400
    assert call("POST", "/api/py/scan", {"files": [{"path": "a.py", "content": "x" * 60_000}]})[0] == 413
    assert call("GET", "/api/py/nope")[0] == 404
    assert call("GET", "/api/py/scan")[0] == 405
    assert call("GET", "/api/py/report", query="id=../../etc")[0] == 400


def test_run_is_disabled_without_a_key() -> None:
    assert call("POST", "/api/py/run", {}) == (503, {"error": "live calls disabled"})


def test_run_uses_the_fixed_pair_then_serves_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    monkeypatch.setattr(checkrun, "create_provider", lambda name: FakeProvider(answer))  # type: ignore[arg-type]
    status, body = call("POST", "/api/py/run", {"model": "something-else"})
    assert status == 200
    assert body["cached"] is False
    run = body["run"]
    assert (run["baseline"]["model"], run["candidate"]["model"]) == ("gpt-4.1", "gpt-6-luna")
    assert run["cases"] == 20
    assert len(run["telemetry"]["calls"]) == 40
    assert "test-not-a-real-key" not in json.dumps(body)
    again = call("POST", "/api/py/run", {})
    assert again[0] == 200 and again[1]["cached"] is True
    status, html = 0, ""
    environ = {"REQUEST_METHOD": "GET", "PATH_INFO": "/api/py/report", "QUERY_STRING": f"id={run['run_id']}"}
    chunks = web.app(environ, lambda s, h: None)
    html = b"".join(chunks).decode()
    assert "<html" in html.lower()


def test_demo_suite_matches_the_example() -> None:
    example = Path(__file__).parent.parent / "examples" / "support-bot.jsonl"
    assert web.demo_suite().read_text(encoding="utf-8") == example.read_text(encoding="utf-8")


def test_header_lists_are_not_shared_between_responses() -> None:
    # wsgiref adds Content-Length to the list it is given; a shared list truncated later responses.
    environ = {"REQUEST_METHOD": "GET", "PATH_INFO": "/api/py/health", "wsgi.input": io.BytesIO(b"")}
    web.app(environ, lambda status, headers: headers.append(("Content-Length", "1")))
    assert ("Content-Length", "1") not in web.JSON_HEADERS
