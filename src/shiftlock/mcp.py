"""Minimal MCP server (Streamable HTTP, stateless, JSON responses) so a ChatGPT Dot can call shiftlock.

Served by `shiftlock.web` at `/mcp`. Two tools:
- `check_retiring_models`: scan the connected codebase and list models that shut down soon (free).
- `run_migration_check`: the guarded live check from `shiftlock.web.run` (fixed pair, capped, cached).

The codebase is fixed when the server starts (`SHIFTLOCK_CODEBASE`, an absolute folder path).
Callers can never pass a path. Without it, the bundled [ILLUSTRATIVE] demo repo is scanned.
Only the basic tools flow of MCP is used (initialize, ping, tools/list, tools/call).
"""

import json
import os
import re
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from importlib.resources import files
from pathlib import Path
from typing import Any

from shiftlock import __version__
from shiftlock.scan import Hit, scan_files, scan_path
from shiftlock.watch import find_alerts

DEFAULT_PROTOCOL = "2025-06-18"
SITE_URL = os.environ.get("SHIFTLOCK_SITE_URL", "https://shiftlock-hackathon-web.vercel.app")
INSTRUCTIONS = (
    "shiftlock checks whether an app still works when an AI model it uses is retired. "
    "Call check_retiring_models first to find hardcoded model IDs that shut down soon. "
    "Then call run_migration_check to replay the test suite on the replacement model and get a "
    "go/no-go verdict. Report the verdict first, then the failures by cause, then the affected files."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "check_retiring_models",
        "title": "Check for retiring models",
        "description": (
            "Scan the connected codebase for hardcoded AI model IDs and list the ones whose provider "
            "shuts them down within the window: shutdown date, days left, official replacement, source "
            "and every file:line that uses them. Free: makes no model calls."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 365,
                    "default": 60,
                    "description": "Look-ahead window in days.",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "run_migration_check",
        "title": "Test the replacement model",
        "description": (
            "Replay the codebase's test suite on the retiring model (gpt-4.1) and its replacement "
            "(gpt-6-luna). Returns a go/no-go verdict, failures grouped by cause with the provider's "
            "error text, cost and timing, and the code locations the switch affects. Makes real API "
            "calls, capped at $0.25 per run; a result is reused for 2 minutes."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
]


class ToolError(Exception):
    """A tool failure the caller should see (returned as isError, not a protocol error)."""


def codebase() -> tuple[str, int, list[Hit]]:
    """Scan the configured codebase, or the bundled demo repo. Returns (name, files scanned, hits)."""
    root = os.environ.get("SHIFTLOCK_CODEBASE")
    if root:
        path = Path(root)
        if not path.is_absolute() or not path.is_dir():
            raise ToolError("SHIFTLOCK_CODEBASE must be an absolute path to a folder")
        count, hits = scan_path(path)
        return path.name, count, hits
    bundled = json.loads(files("shiftlock").joinpath("data/demo-repo.json").read_text(encoding="utf-8"))
    count, hits = scan_files((item["path"], item["content"]) for item in bundled["files"])
    return "demo-repo ([ILLUSTRATIVE] bundled sample)", count, hits


def check_retiring_models(arguments: dict[str, Any], today: date | None = None) -> tuple[str, dict[str, Any]]:
    days = arguments.get("days", 60)
    if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 365:
        raise ToolError("days must be an integer from 1 to 365")
    today = today or date.today()
    name, count, hits = codebase()
    alerts = find_alerts(hits, today, days)
    lines = [f"shiftlock scanned {name}: {count} file(s), {len(hits)} model reference(s), on {today.isoformat()}."]
    if not alerts:
        lines.append(f"No model in this codebase shuts down within {days} days.")
    else:
        lines.append(f"{len(alerts)} model(s) shut down within {days} days:")
        for alert in alerts:
            replacement = alert.replacement or "no replacement listed"
            lines.append(
                f"- {alert.model} ({alert.provider}) shuts down {alert.shutdown_date} "
                f"({alert.days_left} days left) -> replacement {replacement}. "
                f"Used at {', '.join(alert.locations)}. Source: {alert.source} (checked {alert.checked})."
            )
        lines.append("Next: run_migration_check tests the replacement on the codebase's test suite.")
    data = {
        "codebase": name,
        "today": today.isoformat(),
        "days": days,
        "files_scanned": count,
        "references": [hit.to_json() for hit in hits],
        "alerts": [alert.to_json() for alert in alerts],
    }
    return "\n".join(lines), data


def _cause(error: str) -> str:
    """Strip the SDK's prefix so the same provider error groups together."""
    return re.sub(r"^HTTP \d+: (Error code: \d+ - )?", "", error).strip()


def run_migration_check(_arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    from shiftlock import web  # the guarded run lives in web; imported late to avoid a cycle

    try:
        result = web.run()
    except web.ApiError as error:
        message = str(error.body.get("error", "run failed"))
        if error.status == 503:
            raise ToolError("Live calls are disabled on this server (no OpenAI key configured).") from error
        if error.status == 429:
            wait = error.body.get("retry_after_s", 30)
            raise ToolError(
                f"A check is already running or ran moments ago ({message}). Try again in {wait} s."
            ) from error
        raise ToolError(f"The check failed: {message}") from error

    run = result["run"]
    verdict = run["verdict"]
    by_role = run["telemetry"]["by_role"]
    base, cand = by_role["baseline"], by_role["candidate"]
    baseline_model, candidate_model = run["baseline"]["model"], run["candidate"]["model"]

    causes: dict[str, list[str]] = defaultdict(list)
    for call in run["telemetry"]["calls"]:
        if call["role"] == "candidate" and call["outcome"] != "complete":
            causes[_cause(call.get("error") or call["outcome"])].append(call["case_id"])
    grouped = sorted(causes.items(), key=lambda item: -len(item[1]))
    failed_checks = run["telemetry"]["failed_checks"]

    _, _, hits = codebase()
    locations = [f"{hit.path}:{hit.line}" for hit in hits if hit.model == baseline_model]
    cost = base["cost_usd"] + cand["cost_usd"]
    when = f"cached result from {result['cached_at']}" if result["cached"] else "fresh live run"

    lines = [
        f"Verdict: {verdict['decision'].upper()} for switching {baseline_model} -> {candidate_model}.",
        f"Run {run['run_id']} ({when}, {run['created_at']}): {run['cases']} test cases, total cost ${cost:.4f}.",
        f"- {baseline_model}: {base['complete']}/{base['calls']} answered, {base['rejected']} rejected, "
        f"median latency {base['latency_ms_p50'] / 1000:.2f} s.",
        f"- {candidate_model}: {cand['complete']}/{cand['calls']} answered, {cand['rejected']} rejected, "
        f"median latency {cand['latency_ms_p50'] / 1000:.2f} s.",
    ]
    if grouped:
        lines.append(f"Failures on {candidate_model}, by cause:")
        for message, cases in grouped:
            lines.append(f'- {len(cases)} x "{message}" (cases: {", ".join(cases)})')
    if failed_checks:
        lines.append(f"{len(failed_checks)} answered case(s) failed a check.")
    elif cand["complete"]:
        lines.append(f"The {cand['complete']} case(s) {candidate_model} answered passed every check.")
    if locations:
        lines.append(f"Code that uses {baseline_model} and would be affected: {', '.join(locations)}.")
    lines.append(f"Full story and recorded run: {SITE_URL}/story")

    data = {
        "verdict": verdict,
        "run_id": run["run_id"],
        "created_at": run["created_at"],
        "cached": result["cached"],
        "baseline": base,
        "candidate": cand,
        "failures_by_cause": [{"message": message, "count": len(cases), "cases": cases} for message, cases in grouped],
        "failed_checks": failed_checks,
        "affected_locations": locations,
        "total_cost_usd": round(cost, 6),
    }
    return "\n".join(lines), data


ToolHandler = Callable[[dict[str, Any]], tuple[str, dict[str, Any]]]
HANDLERS: dict[str, ToolHandler] = {
    "check_retiring_models": check_retiring_models,
    "run_migration_check": run_migration_check,
}


def _call_tool(params: dict[str, Any]) -> dict[str, Any]:
    name, arguments = params.get("name"), params.get("arguments") or {}
    handler = HANDLERS.get(name) if isinstance(name, str) else None
    if handler is None or not isinstance(arguments, dict):
        raise ValueError(f"unknown tool: {name}")
    try:
        text, data = handler(arguments)
    except ToolError as error:
        return {"content": [{"type": "text", "text": str(error)}], "isError": True}
    return {"content": [{"type": "text", "text": text}], "structuredContent": data, "isError": False}


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle(message: Any) -> dict[str, Any] | None:
    """Handle one JSON-RPC message. Returns None for notifications (the caller answers 202)."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return _error(message.get("id") if isinstance(message, dict) else None, -32600, "invalid request")
    if "id" not in message:
        return None
    msg_id, method = message["id"], message["method"]
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return _error(msg_id, -32602, "params must be an object")
    if method == "initialize":
        requested = params.get("protocolVersion")
        # Echo a well-formed client version: this server uses only the stable tools flow.
        version = (
            requested
            if isinstance(requested, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", requested)
            else DEFAULT_PROTOCOL
        )
        result: dict[str, Any] = {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "shiftlock", "title": "shiftlock", "version": __version__},
            "instructions": INSTRUCTIONS,
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            result = _call_tool(params)
        except ValueError as error:
            return _error(msg_id, -32602, str(error))
    elif method in {"resources/list", "resources/templates/list", "prompts/list"}:
        key = {
            "resources/list": "resources",
            "resources/templates/list": "resourceTemplates",
            "prompts/list": "prompts",
        }
        result = {key[method]: []}
    else:
        return _error(msg_id, -32601, f"method not found: {method}")
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}
