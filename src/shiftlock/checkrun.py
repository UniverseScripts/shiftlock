"""One old-vs-new check: replay the suite on both models, score it and summarise the run."""

import asyncio
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shiftlock.checks import evaluate_all
from shiftlock.config import Config
from shiftlock.domain import CaseResult, CheckResult, Outcome, Role, TestCase, Verdict
from shiftlock.pricing import PriceTable
from shiftlock.providers import create_provider
from shiftlock.providers.base import Provider
from shiftlock.report import new_run_id, write_run
from shiftlock.runner import run_suite
from shiftlock.security import redact, write_private_file
from shiftlock.verdict import decide

REJECTED_STATUS = {400, 422}
MAX_ERROR = 300


@dataclass
class CheckRun:
    run_id: str
    created_at: str
    directory: Path
    config: Config
    cases: int
    verdict: Verdict
    results: list[CaseResult]
    check_results: list[CheckResult]
    cost_cap_reached: bool


def run_check(config: Config, cases: list[TestCase], prices: PriceTable) -> CheckRun:
    providers: dict[str, Provider] = {}
    for target in (config.baseline, config.candidate):
        providers.setdefault(target.provider, create_provider(target.provider))
    by_role = {Role.BASELINE: providers[config.baseline.provider], Role.CANDIDATE: providers[config.candidate.provider]}

    outcome = asyncio.run(run_suite(cases, config, by_role, prices))
    check_results = evaluate_all(cases, outcome.results, config.checks)
    verdict = decide(cases, outcome.results, check_results, config.thresholds, config.samples_per_case)
    run_id = new_run_id()
    directory = write_run(run_id, config, outcome.results, check_results, verdict, outcome.cost_cap_reached)
    created_at = json.loads((directory / "decision.json").read_text(encoding="utf-8"))["created_at"]
    run = CheckRun(
        run_id,
        created_at,
        directory,
        config,
        len(cases),
        verdict,
        outcome.results,
        check_results,
        outcome.cost_cap_reached,
    )
    write_private_file(directory / "telemetry.json", json.dumps(summarize(run)["telemetry"], indent=2) + "\n")
    return run


def _call(result: CaseResult) -> dict[str, Any]:
    completion = result.completion
    return {
        "case_id": result.case_id,
        "sample": result.sample,
        "role": result.role.value,
        "model": result.model,
        "outcome": completion.outcome.value,
        "status_code": completion.status_code,
        "latency_ms": completion.latency_ms,
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "cost_usd": result.cost_usd,
        "error": redact(completion.error)[:MAX_ERROR] if completion.error else None,
    }


def _percentile(values: list[int], share: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def _role_stats(model: str, results: list[CaseResult]) -> dict[str, Any]:
    latencies = [result.completion.latency_ms for result in results if result.completion.outcome is not Outcome.ERROR]
    costs = [result.cost_usd for result in results if result.cost_usd is not None]
    errors = [result for result in results if result.completion.outcome is Outcome.ERROR]
    return {
        "model": model,
        "calls": len(results),
        "complete": sum(result.completion.outcome is Outcome.COMPLETE for result in results),
        "errors": len(errors),
        "rejected": sum(result.completion.status_code in REJECTED_STATUS for result in errors),
        "latency_ms_p50": round(statistics.median(latencies)) if latencies else None,
        "latency_ms_p95": _percentile(latencies, 0.95),
        "latency_ms_mean": round(statistics.fmean(latencies)) if latencies else None,
        "input_tokens": sum(result.completion.input_tokens or 0 for result in results),
        "output_tokens": sum(result.completion.output_tokens or 0 for result in results),
        "cost_usd": round(sum(costs), 6) if costs else None,
    }


def summarize(run: CheckRun) -> dict[str, Any]:
    """The `RunSummary` JSON (types in web/src/lib/contract.ts): verdict plus per-call run data (telemetry)."""
    by_role = {
        role.value: _role_stats(target.model, [result for result in run.results if result.role is role])
        for role, target in ((Role.BASELINE, run.config.baseline), (Role.CANDIDATE, run.config.candidate))
    }
    return {
        "run_id": run.run_id,
        "created_at": run.created_at,
        "report": (run.directory / "report.html").as_posix(),
        "baseline": run.config.baseline.model_dump(),
        "candidate": run.config.candidate.model_dump(),
        "cases": run.cases,
        "cost_cap_reached": run.cost_cap_reached,
        "verdict": run.verdict.model_dump(mode="json"),
        "telemetry": {
            "by_role": by_role,
            "calls": [_call(result) for result in run.results],
            "failed_checks": [
                {
                    "case_id": check.case_id,
                    "role": check.role.value,
                    "check": check.check,
                    "blocking": check.blocking,
                    "detail": redact(check.detail)[:MAX_ERROR],
                }
                for check in run.check_results
                if not check.passed
            ],
        },
    }


def load_cases(path: Path) -> list[TestCase]:
    """A saved shiftlock suite, or an OpenAI chat-completions JSONL file (Batch or fine-tune shape)."""
    from shiftlock.errors import SuiteImportError
    from shiftlock.importers.openai_jsonl import import_openai_jsonl
    from shiftlock.suite import load_suite

    first = next((line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()), "")
    if first and "id" in json.loads(first):
        return load_suite(path)
    result = import_openai_jsonl(path)
    if not result.cases:
        raise SuiteImportError(f"no valid cases in {path}")
    return result.cases


def config_for(
    provider: str, model: str, replacement: str, suite: Path, case_count: int, max_cost_usd: float
) -> Config:
    """The config `watch --run` uses: the retiring model as baseline, its replacement as candidate."""
    from shiftlock.config import ModelTarget, Thresholds

    return Config.model_validate(
        {
            "version": 1,
            "suite": suite,
            "baseline": ModelTarget.model_validate({"provider": provider, "model": model}),
            "candidate": ModelTarget.model_validate({"provider": provider, "model": replacement}),
            "thresholds": Thresholds(min_cases=min(20, case_count)),
            "concurrency": 8,
            "max_tokens": 400,
            "max_cost_usd": max_cost_usd,
        }
    )
