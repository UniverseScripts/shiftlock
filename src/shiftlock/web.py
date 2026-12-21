"""JSON API for the hackathon web demo: the same scan, watch and check logic as the CLI.

Local: `uv run python -m shiftlock.web --port 8787`. Vercel: the WSGI `app` below.
The live check is fixed to one model pair and one suite, with a spend cap, a cooldown, a short
cache and a daily limit, so the endpoint can't be used as a general model proxy.
"""

import argparse
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from importlib.resources import files
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any
from urllib.parse import parse_qs
from wsgiref.simple_server import WSGIServer, make_server

from shiftlock import __version__, mcp
from shiftlock.checkrun import config_for, load_cases, run_check, summarize
from shiftlock.errors import ShiftlockError
from shiftlock.pricing import load_prices
from shiftlock.report import RUNS
from shiftlock.scan import scan_files
from shiftlock.security import redact
from shiftlock.watch import find_alerts

log = logging.getLogger("shiftlock.web")

DEMO_PROVIDER, DEMO_MODEL, DEMO_REPLACEMENT = "openai", "gpt-4.1", "gpt-6-luna"
MAX_COST_USD = 0.25
COOLDOWN_S = 30
CACHE_TTL_S = 120
MAX_RUNS_PER_DAY = int(os.environ.get("SHIFTLOCK_MAX_RUNS_PER_DAY", "40"))
MAX_FILES = 20
MAX_FILE_CHARS = 50_000
MAX_BODY_BYTES = MAX_FILES * MAX_FILE_CHARS * 2
RUN_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")

_lock = threading.Lock()
_state: dict[str, Any] = {"last_run": 0.0, "cache": None, "cached_at": 0.0, "day": None, "count": 0, "workdir": False}

StartResponse = Callable[[str, list[tuple[str, str]]], Any]


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra: Any):
        super().__init__(message)
        self.status = status
        self.body = {"error": message, **extra}


def demo_suite() -> Path:
    return Path(str(files("shiftlock").joinpath("data/demo-suite.jsonl")))


def _workdir() -> None:
    """Run files go to a writable temp folder (Vercel only allows /tmp)."""
    if not _state["workdir"]:
        path = Path(os.environ.get("SHIFTLOCK_WORKDIR") or Path(tempfile.gettempdir()) / "shiftlock-web")
        path.mkdir(parents=True, exist_ok=True)
        os.chdir(path)
        _state["workdir"] = True


def _files(body: dict[str, Any]) -> list[tuple[str, str]]:
    raw = body.get("files")
    if not isinstance(raw, list) or not raw or len(raw) > MAX_FILES:
        raise ApiError(400, f"send 1 to {MAX_FILES} files as [{{path, content}}]")
    out: list[tuple[str, str]] = []
    for item in raw:
        path, content = (item.get("path"), item.get("content")) if isinstance(item, dict) else (None, None)
        if not isinstance(path, str) or not isinstance(content, str) or len(path) > 200:
            raise ApiError(400, "each file needs a string path (<=200 chars) and content")
        if len(content) > MAX_FILE_CHARS:
            raise ApiError(413, f"{path} is larger than {MAX_FILE_CHARS} characters")
        out.append((path, content))
    return out


def health() -> dict[str, Any]:
    return {"ok": True, "live": bool(os.environ.get("OPENAI_API_KEY")), "version": __version__}


def scan(body: dict[str, Any]) -> dict[str, Any]:
    count, hits = scan_files(_files(body))
    return {"files_scanned": count, "hits": [hit.to_json() for hit in hits]}


def watch(body: dict[str, Any], today: date | None = None) -> dict[str, Any]:
    days = body.get("days", 60)
    if not isinstance(days, int) or not 0 <= days <= 365:
        raise ApiError(400, "days must be an integer from 0 to 365")
    today = today or date.today()
    count, hits = scan_files(_files(body))
    alerts = find_alerts(hits, today, days)
    return {
        "today": today.isoformat(),
        "days": days,
        "scan": {"root": "editor", "files_scanned": count, "hits": [hit.to_json() for hit in hits]},
        "alerts": [alert.to_json() for alert in alerts],
    }


def run() -> dict[str, Any]:
    if not os.environ.get("OPENAI_API_KEY"):
        raise ApiError(503, "live calls disabled")
    now = time.time()
    if _state["cache"] is not None and now - _state["cached_at"] < CACHE_TTL_S:
        return _cached()
    if not _lock.acquire(blocking=False):
        raise ApiError(429, "cooldown", retry_after_s=20)
    try:
        if now - _state["last_run"] < COOLDOWN_S:
            raise ApiError(429, "cooldown", retry_after_s=int(COOLDOWN_S - (now - _state["last_run"])) + 1)
        today = date.today().isoformat()
        if _state["day"] != today:
            _state["day"], _state["count"] = today, 0
        if _state["count"] >= MAX_RUNS_PER_DAY:
            raise ApiError(429, "daily limit reached", retry_after_s=3600)
        _state["last_run"] = now
        _state["count"] += 1
        _workdir()
        suite = demo_suite()
        cases = load_cases(suite)
        config = config_for(DEMO_PROVIDER, DEMO_MODEL, DEMO_REPLACEMENT, suite, len(cases), MAX_COST_USD)
        summary = summarize(run_check(config, cases, load_prices()))
        _state["cache"], _state["cached_at"] = summary, time.time()
        return {"run": summary, "cached": False, "cached_at": None}
    except ShiftlockError as error:
        raise ApiError(502, redact(str(error))[:300]) from error
    finally:
        _lock.release()


def _cached() -> dict[str, Any]:
    stamp = datetime.fromtimestamp(_state["cached_at"], UTC).isoformat(timespec="seconds")
    return {"run": _state["cache"], "cached": True, "cached_at": stamp}


def report(query: str) -> str:
    run_id = (parse_qs(query).get("id") or [""])[0]
    if not RUN_ID.match(run_id):
        raise ApiError(400, "bad run id")
    _workdir()
    path = RUNS / run_id / "report.html"
    if not path.exists():
        raise ApiError(404, "report not found on this server instance")
    return path.read_text(encoding="utf-8")


def _json(environ: dict[str, Any]) -> Any:
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        length = 0
    if length > MAX_BODY_BYTES:
        raise ApiError(413, "request too large")
    raw = environ["wsgi.input"].read(length) if length else b""
    try:
        return json.loads(raw or b"{}")
    except json.JSONDecodeError as error:
        raise ApiError(400, "body must be JSON") from error


def _body(environ: dict[str, Any]) -> dict[str, Any]:
    data = _json(environ)
    if not isinstance(data, dict):
        raise ApiError(400, "body must be a JSON object")
    return data


JSON_HEADERS = [
    ("Content-Type", "application/json"),
    ("Cache-Control", "no-store"),
    ("X-Content-Type-Options", "nosniff"),
]
REPORT_HEADERS = [
    ("Content-Type", "text/html; charset=utf-8"),
    ("Cache-Control", "no-store"),
    ("X-Content-Type-Options", "nosniff"),
    ("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; img-src data:"),
]
STATUS = {200: "200 OK", 202: "202 Accepted", 400: "400 Bad Request", 404: "404 Not Found",
          405: "405 Method Not Allowed",
          413: "413 Payload Too Large", 429: "429 Too Many Requests", 500: "500 Internal Server Error",
          502: "502 Bad Gateway", 503: "503 Service Unavailable"}  # fmt: skip


def app(environ: dict[str, Any], start_response: StartResponse) -> Iterable[bytes]:
    """WSGI entry point. Routes on the last path segment, so `/api/py/scan` and `/scan` both work."""
    method = environ.get("REQUEST_METHOD", "GET")
    route = environ.get("PATH_INFO", "").rstrip("/").rsplit("/", 1)[-1]
    try:
        if route == "mcp":
            return _mcp(environ, method, start_response)
        if route == "report" and method == "GET":
            html = report(environ.get("QUERY_STRING", "")).encode("utf-8")
            start_response(STATUS[200], list(REPORT_HEADERS))
            return [html]
        if route == "health" and method == "GET":
            payload = health()
        elif route in {"scan", "watch", "run"} and method == "POST":
            body = _body(environ)
            payload = scan(body) if route == "scan" else watch(body) if route == "watch" else run()
        else:
            raise ApiError(405 if route in {"health", "scan", "watch", "run", "report"} else 404, "not found")
        status = 200
    except ApiError as error:
        status, payload = error.status, error.body
    except Exception as error:  # never leak internals or keys
        log.error("unexpected %s: %s", type(error).__name__, redact(str(error))[:300])
        status, payload = 500, {"error": "internal error"}
    start_response(STATUS[status], list(JSON_HEADERS))
    return [json.dumps(payload).encode("utf-8")]


def _mcp(environ: dict[str, Any], method: str, start_response: StartResponse) -> Iterable[bytes]:
    """MCP over Streamable HTTP, stateless: one JSON-RPC message per POST, answered as JSON."""
    if method != "POST":
        start_response(STATUS[405], [*JSON_HEADERS, ("Allow", "POST")])
        return [json.dumps({"error": "POST JSON-RPC messages to this endpoint"}).encode("utf-8")]
    message = _json(environ)
    if isinstance(message, list):
        reply: dict[str, Any] | None = {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "batches are not supported"},
        }
    else:
        reply = mcp.handle(message)
    if reply is None:
        start_response(STATUS[202], list(JSON_HEADERS))
        return [b""]
    start_response(STATUS[200], list(JSON_HEADERS))
    return [json.dumps(reply).encode("utf-8")]


class _ThreadingServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the shiftlock demo API locally.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--codebase", help="Folder the MCP tools scan (default: the bundled demo repo).")
    args = parser.parse_args()
    if args.codebase:
        os.environ["SHIFTLOCK_CODEBASE"] = str(Path(args.codebase).resolve())  # absolute: run() changes directory
    logging.basicConfig(level=logging.INFO)
    with make_server(args.host, args.port, app, server_class=_ThreadingServer) as server:
        live = "on" if health()["live"] else "off (no OPENAI_API_KEY)"
        print(f"shiftlock demo API on http://{args.host}:{args.port}/api/py/health · live calls {live}")
        print(
            f"MCP endpoint: http://{args.host}:{args.port}/mcp · codebase: "
            f"{os.environ.get('SHIFTLOCK_CODEBASE', 'bundled demo repo')}"
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
