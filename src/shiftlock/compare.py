"""One comparison: both models answer the suite, the rules judge the answers, and a report is written."""

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from shiftlock.checks import evaluate_all
from shiftlock.config import Config
from shiftlock.domain import CaseResult, CheckResult, Decision, Role, TestCase, Verdict
from shiftlock.errors import ConfigError, RunStoppedError
from shiftlock.estimate import Estimate, estimate_run
from shiftlock.fix import apply_fix_to_suite, suggest_fix
from shiftlock.pricing import PriceTable, load_prices
from shiftlock.providers import create_provider
from shiftlock.providers.base import Provider
from shiftlock.report import new_run_id, write_run
from shiftlock.runner import Progress, run_suite
from shiftlock.suite import load_suite, untested_settings
from shiftlock.verdict import decide, rejection_errors


@dataclass(frozen=True)
class Plan:
    config: Config
    cases: list[TestCase]
    fixed_cases: list[TestCase]
    prices: PriceTable
    estimate: Estimate

    def require_prices(self) -> None:
        """A cost cap only holds when every model has a price."""
        if self.config.max_cost_usd is not None and self.estimate.unpriced_models:
            unpriced = ", ".join(self.estimate.unpriced_models)
            raise ConfigError(
                f"max_cost_usd needs a price for {unpriced}. Add it to a YAML file with the same fields as shiftlock's "
                "own data/prices.yaml, and name that file under `prices:` in shiftlock.yaml."
            )


@dataclass(frozen=True)
class Comparison:
    run_id: str
    report: Path
    decision: Decision
    cost_cap_reached: bool


def make_plan(config: Config) -> Plan:
    cases = load_suite(config.suite)
    fixed_cases = apply_fix_to_suite(cases, config.fix) if config.fix else []
    prices = load_prices(config.prices)
    return Plan(config, cases, fixed_cases, prices, estimate_run(cases, config, prices))


def compare(plan: Plan, progress: Progress | None = None) -> Comparison:
    progress = progress or Progress()
    config, cases, fixed_cases = plan.config, plan.cases, plan.fixed_cases
    providers: dict[str, Provider] = {}
    for target in (config.baseline, config.candidate):
        providers.setdefault(target.provider, create_provider(target.provider))
    by_role = {Role.BASELINE: providers[config.baseline.provider], Role.CANDIDATE: providers[config.candidate.provider]}
    if config.fix:
        candidate = by_role[Role.CANDIDATE_WITH_FIX] = by_role[Role.CANDIDATE]
        unsent = {name for case in fixed_cases for name in candidate.unsent_settings(case)} & config.fix.set.keys()
        if unsent:
            raise ConfigError(f"fix: shiftlock can't send {', '.join(sorted(unsent))} to {config.candidate.provider}")

    outcome = asyncio.run(run_suite(cases, config, by_role, plan.prices, progress=progress))
    if progress.cut_short:
        calls = f"{progress.done} of {plan.estimate.calls} calls"
        cost = "" if outcome.spent_usd is None else f" Cost: at most ${outcome.spent_usd:.4f}."
        raise RunStoppedError(f"Stopped after {calls}, so there is no verdict.{cost}")
    as_sent = [result for result in outcome.results if result.role is not Role.CANDIDATE_WITH_FIX]
    check_results, verdict = judge(cases, as_sent, config, providers.values())
    checks_with_fix, verdict_with_fix = None, None
    if config.fix:
        checks_with_fix, verdict_with_fix = judge(
            fixed_cases, with_fix_as_candidate(outcome.results), config, providers.values()
        )
        checks_with_fix = [
            check.model_copy(update={"role": Role.CANDIDATE_WITH_FIX}) if check.role is Role.CANDIDATE else check
            for check in checks_with_fix
        ]
        errors = rejection_errors(with_fix_as_candidate(outcome.results))
        if suggestion := suggest_fix(config.candidate.model, errors, fixed_cases, config.fix):
            verdict_with_fix.reasons.append(str(suggestion))
    elif suggestion := suggest_fix(config.candidate.model, rejection_errors(as_sent), cases):
        verdict.reasons.append(str(suggestion))
    directory = write_run(new_run_id(), config, outcome, check_results, verdict, checks_with_fix, verdict_with_fix)
    return Comparison(directory.name, directory / "report.html", verdict.decision, outcome.cost_cap_reached)


def judge(
    cases: list[TestCase], results: list[CaseResult], config: Config, providers: Iterable[Provider]
) -> tuple[list[CheckResult], Verdict]:
    check_results = evaluate_all(cases, results, config.checks)
    verdict = decide(cases, results, check_results, config.thresholds, config.samples_per_case)
    verdict.reasons.extend(untested_settings(cases, providers))
    return check_results, verdict


def with_fix_as_candidate(results: list[CaseResult]) -> list[CaseResult]:
    """The old model's answers next to the retested ones, so the same rules judge both rounds."""
    return [
        result.model_copy(update={"role": Role.CANDIDATE}) if result.role is Role.CANDIDATE_WITH_FIX else result
        for result in results
        if result.role is not Role.CANDIDATE
    ]
