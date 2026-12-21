# Codex hackathon build: contract between the CLI and the web app

Built 2026-12-21, from 14:30 to the 17:00 freeze. This is a branch-out; the shiftlock product
plan is unchanged.

## Layout
- `src/shiftlock/`: CLI (Claude). New `scan.py`, `watch.py`, `checkrun.py`, `web.py`, and
  `data/retirements.yaml` + `data/replacements.yaml`.
- `demo-repo/`: [ILLUSTRATIVE] app that hardcodes `gpt-4.1` (plus one `gpt-4o-mini`).
- `examples/support-bot.jsonl`: 20 [ILLUSTRATIVE] cases, used for the demo run.
- `web/`: Next.js app (helper agent). `web/api/` and `web/requirements.txt` belong to Claude
  (the Python function).

## CLI
```
shiftlock scan PATH [--json]
shiftlock watch PATH [--days 60] [--run] [--model ID] [--suite FILE] [--json]
```
`watch --json` prints one `WatchReport` (below).
`web/src/data/recording.json` = `shiftlock watch demo-repo --run --model gpt-4.1 --suite examples/support-bot.jsonl --json`
from a real run.

## Web API (Python, same logic as the CLI)
Dev: `uv run python -m shiftlock.web --port 8787`; Next.js rewrites `/api/py/:path*` there in
development.

| Method and path | Body | Returns |
|---|---|---|
| `GET /api/py/health` | none | `{ "ok": true, "live": bool, "version": str }`. `live` is false when no `OPENAI_API_KEY` is set on the server. |
| `POST /api/py/scan` | `{ "files": [{ "path": str, "content": str }] }` (up to 20 files, 50 KB each) | `{ "files_scanned": int, "hits": Hit[] }` |
| `POST /api/py/watch` | `{ "files": [...], "days"?: int }` | `{ "today": date, "days": int, "scan": {...}, "alerts": Alert[] }` |
| `POST /api/py/run` | `{}` | `{ "run": RunSummary, "cached": bool, "cached_at": iso or null }`. The pair is fixed (`gpt-4.1` → `gpt-6-luna`) and so is the suite. Errors: `429` `{ "error": "cooldown", "retry_after_s": int }`, `503` `{ "error": "live calls disabled" }` |

Errors are always `{ "error": str }` with a 4xx or 5xx status.

## Types (JSON)
```
WatchReport = { shiftlock_version, generated_at (ISO), today ("YYYY-MM-DD"), days,
                scan: { root, files_scanned, hits: Hit[] }, alerts: Alert[], runs: RunSummary[] }
Hit     = { path, line, model, provider: "openai"|"anthropic"|"google"|"unknown", text }   // text = the source line, trimmed, <=160 chars
Alert   = { model, provider, shutdown_date, days_left, replacement (string|null), source (URL), checked (date), locations: ["path:line"] }
RunSummary = { run_id, created_at, report (path), baseline: {provider, model}, candidate: {provider, model},
               cases, cost_cap_reached, verdict: Verdict, telemetry: Telemetry }
Verdict = { decision: "go"|"conditional"|"no-go"|"inconclusive", reasons: string[], usable_cases, total_cases,
            regressions: string[], advisory_regressions: string[], baseline_pass_rate (0..1|null),
            candidate_pass_rate (0..1|null), error_rate (0..1), cost_change (ratio|null), latency_change (ratio|null), rule_version }
Telemetry = { by_role: { baseline: RoleStats, candidate: RoleStats }, calls: Call[], failed_checks: FailedCheck[] }
RoleStats = { model, calls, complete, errors, rejected, latency_ms_p50, latency_ms_p95, latency_ms_mean,
              input_tokens, output_tokens, cost_usd }
Call    = { case_id, sample, role: "baseline"|"candidate", model, outcome: "complete"|"truncated"|"refused"|"error",
            status_code (int|null), latency_ms, input_tokens (int|null), output_tokens (int|null), cost_usd (number|null), error (string|null, <=300 chars) }
FailedCheck = { case_id, role, check, blocking, detail }
```
`cost_change` and `latency_change` are fractions: 0.2 means +20%.

## Honesty rules for the UI
- The terminal prints only real output, recorded or live. Replay mode is labelled "replay" and
  shows the recording date.
- While `recording.json` holds `"placeholder": true`, the UI shows a visible
  "PLACEHOLDER DATA" banner. Claude replaces the file with a real recording before the
  showcase.
- The Dot (ChatGPT assistant) message is labelled "Concept: not a live integration". The
  verdict inside it comes from real data.
- Market numbers come only from `planning/research-2026-12/05-handoff-market-research.md`
  (N1–N16, without N9), with their source.
