"""One comparison: both models answer the suite, the rules judge the answers, and a report is written."""

import asyncio
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from shiftlock.answers import (
    ANSWERS,
    came_from,
    fingerprint,
    is_the_logged_model,
    load_answers,
    logged_answer,
    save_answer,
    stand_ins,
)
from shiftlock.checks import SCHEMA_READABLE, accept_usual_cut_offs, check_name, evaluate_all, unread_answers
from shiftlock.config import Config
from shiftlock.domain import (
    CaseResult,
    CheckResult,
    Completion,
    Decision,
    Outcome,
    Role,
    Source,
    TestCase,
    Verdict,
    is_rejection,
)
from shiftlock.errors import ConfigError
from shiftlock.estimate import UNKNOWN_COST, Call, Estimate, estimate_run, planned_calls
from shiftlock.fix import apply_fix_to_suite, suggest_fix
from shiftlock.pricing import PriceTable, find_price, load_prices
from shiftlock.providers import create_provider, unsendable, unsent_settings
from shiftlock.report import new_run_id, write_answers, write_run
from shiftlock.retirements import has_ended
from shiftlock.runner import Progress, RunOutcome, case_result, run_suite
from shiftlock.suite import load_suite, untested_settings
from shiftlock.verdict import candidate_errors, cut_off_by_candidate, decide, name_some
from shiftlock.words import part

NO_ANSWER = Completion(api="none", latency_ms=0, outcome=Outcome.MISSING)
NOT_SENT = "not sent: "


@dataclass(frozen=True)
class Plan:
    config: Config
    cases: list[TestCase]
    fixed_cases: list[TestCase]
    prices: PriceTable
    calls: list[Call]
    known: list[CaseResult]  # what needs no call: saved and logged answers, and those that nobody can give
    estimate: Estimate
    old_is_gone: bool = False

    @property
    def saved_answers(self) -> int:
        return sum(result.source is Source.SAVED for result in self.known)

    @property
    def not_sent(self) -> dict[str, dict[str, str]]:
        """The requests that a model can't get, and why, by model."""
        reasons: dict[str, dict[str, str]] = {}
        for result in self.known:
            if result.completion.outcome is Outcome.MISSING and result.completion.error:
                reason = result.completion.error.removeprefix(NOT_SENT)
                reasons.setdefault(result.model, {})[result.case_id] = reason
        return reasons

    def require_prices(self) -> None:
        """A cost limit only holds when the cost of every call is known."""
        if self.config.max_cost_usd is None:
            return
        if self.estimate.unknown_requests:
            raise ConfigError(
                f"max_cost_usd can't hold: nobody can tell beforehand what a request with {UNKNOWN_COST} costs "
                f"({name_some(self.estimate.unknown_requests)}). Remove these requests from the suite, or remove "
                "max_cost_usd from shiftlock.yaml."
            )
        if self.estimate.unpriced_models:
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


def make_plan(config: Config, old_is_gone: bool = False) -> Plan:
    """`old_is_gone`: the provider has just said so. Otherwise our list of shutdown dates decides."""
    cases = load_suite(config.suite)
    fixed_cases = apply_fix_to_suite(cases, config.fix) if config.fix else []
    prices = load_prices(config.prices)
    old, new = config.baseline, config.candidate
    answers = load_answers(old)
    if old.model != new.model:
        # An answer that a gateway took from the new model would be compared with itself for good.
        answers = {
            request: [one for one in given if not came_from(one, new.model)] for request, given in answers.items()
        }
    # A cost limit needs a price for every call, and nobody publishes one for a model that has ended.
    old_is_gone = old_is_gone or (has_ended(old.model) and find_price(prices, old.provider, old.model) is None)
    calls: list[Call] = []
    known: list[CaseResult] = []
    for call in planned_calls(cases, fixed_cases, config.samples_per_case):
        saved = answers.get(fingerprint(call.case), []) if call.role is Role.BASELINE else []
        answer = saved[call.sample] if call.sample < len(saved) else None
        # As long as the old model runs, it is asked again for what it refused: that can have been the account's fault.
        if answer and (old_is_gone or not is_rejection(answer)):
            known.append(case_result(call, answer, config, prices, Source.SAVED))
        elif call.role is Role.BASELINE and old_is_gone:
            known.append(without_asking(call, config, prices))
        elif problem := unsendable(config.target(call.role).provider, call.case):
            known.append(without_asking(call, config, prices, NOT_SENT + problem))
        else:
            calls.append(call)
    return Plan(config, cases, fixed_cases, prices, calls, known, estimate_run(calls, config, prices), old_is_gone)


def plan_to_save(config: Config) -> Plan:
    """Only the calls to the old model, for answers that aren't saved yet."""
    plan = make_plan(config.model_copy(update={"fix": None}))
    calls = [call for call in plan.calls if call.role is Role.BASELINE]
    known = [result for result in plan.known if result.role is Role.BASELINE]
    return replace(plan, calls=calls, known=known, estimate=estimate_run(calls, config, plan.prices))


def ask(plan: Plan, progress: Progress | None = None) -> RunOutcome:
    """Make the planned calls, and save each answer of the old model at once: a stopped run keeps what it paid for.

    Without a limit of the user's own, the worst case that they saw before is the limit.
    """
    limit = plan.config.max_cost_usd
    config = plan.config.model_copy(update={"max_cost_usd": plan.estimate.max_cost_usd if limit is None else limit})
    names = {role: plan.config.target(role).provider for role in {call.role for call in plan.calls}}
    providers = {name: create_provider(name) for name in set(names.values())}
    by_role = {role: providers[name] for role, name in names.items()}
    save = partial(save_answer, ANSWERS / f"{new_run_id()}.jsonl")

    async def run() -> RunOutcome:
        try:
            return await run_suite(plan.calls, config, by_role, plan.prices, progress=progress, keep=save)
        finally:
            for provider in providers.values():
                await provider.close()

    return asyncio.run(run())


def compare(plan: Plan, progress: Progress | None = None) -> Comparison:
    """A run that ends early is judged too: the verdict names what wasn't tested."""
    config, cases, fixed_cases = plan.config, plan.cases, plan.fixed_cases
    if config.fix:
        provider = config.candidate.provider
        unsent = {name for case in fixed_cases for name in unsent_settings(provider, case)} & config.fix.set.keys()
        if unsent:
            raise ConfigError(f"fix: shiftlock can't send {', '.join(sorted(unsent))} to {provider}")

    outcome = ask(plan, progress)
    results = plan.known + outcome.results
    if outcome.shut_down:
        answered = {(result.case_id, result.sample) for result in results if result.role is Role.BASELINE}
        results += [
            result
            for result in make_plan(config, old_is_gone=True).known
            if result.role is Role.BASELINE and (result.case_id, result.sample) not in answered
        ]
    results.sort(key=lambda result: (result.case_id, result.sample, result.role.value))
    run_id = new_run_id()
    write_answers(run_id, results)
    results = accept_usual_cut_offs(cases, results)
    outcome = replace(outcome, results=results)

    as_sent = [result for result in results if result.role is not Role.CANDIDATE_WITH_FIX]
    check_results, verdict = judge(cases, as_sent, config)
    checks_with_fix, verdict_with_fix = None, None
    if config.fix:
        checks_with_fix, verdict_with_fix = judge(fixed_cases, with_fix_as_candidate(results), config)
        checks_with_fix = [
            check.model_copy(update={"role": Role.CANDIDATE_WITH_FIX}) if check.role is Role.CANDIDATE else check
            for check in checks_with_fix
        ]
        verdict_with_fix.reasons += suggested(config, fixed_cases, with_fix_as_candidate(results))
    else:
        verdict.reasons += suggested(config, cases, as_sent)
    directory = write_run(run_id, config, outcome, check_results, verdict, checks_with_fix, verdict_with_fix)
    return Comparison(directory.name, directory / "report.html", verdict.decision, outcome.cost_cap_reached)


def suggested(config: Config, cases: list[TestCase], results: list[CaseResult]) -> list[str]:
    """What to change in the requests so that the new model answers them, in the words of a verdict."""
    errors, cut_off = candidate_errors(results), cut_off_by_candidate(cases, results)
    suggestion = suggest_fix(config.candidate.model, errors, cases, config.fix, cut_off, config.max_tokens)
    return suggestion.lines if suggestion else []


def without_asking(call: Call, config: Config, prices: PriceTable, reason: str | None = None) -> CaseResult:
    """Nobody can ask this model, so the old one's answer comes from the user's log. Any other stays missing."""
    is_logged = call.role is Role.BASELINE and is_the_logged_model(call.case, config.baseline.model)
    logged = logged_answer(call.case) if is_logged else None
    missing = NO_ANSWER.model_copy(update={"error": reason})
    return case_result(call, logged or missing, config, prices, Source.LOG if logged else None)


def judge(cases: list[TestCase], results: list[CaseResult], config: Config) -> tuple[list[CheckResult], Verdict]:
    check_results = evaluate_all(cases, results, config.checks)
    verdict = decide(cases, results, check_results, config.thresholds, config.samples_per_case)
    verdict.reasons += left_out(cases, results, check_results, config)
    return check_results, verdict


def left_out(
    cases: list[TestCase], results: list[CaseResult], check_results: list[CheckResult], config: Config
) -> list[str]:
    """What the verdict doesn't cover, whatever it says."""
    notes: list[str] = []
    others = [case for case in cases if not is_the_logged_model(case, config.baseline.model)]
    if others:
        names = ", ".join(sorted({case.logged_models[0] for case in others}))
        notes.append(
            f"{part(len(others), len(cases), 'request')} went to another model in your log: {names}, not "
            f"{config.baseline.model}"
        )
    if unread := unread_answers(results, check_results, Role.CANDIDATE):
        notes.append(
            f"not compared: the wording of {part(len(unread), len(cases), 'answer')}. "
            "Read them in the report, or add a rule for them"
        )
    if unreadable := {check.case_id: check.detail for check in check_results if check.check == SCHEMA_READABLE}:
        names, example = name_some(sorted(unreadable)), next(iter(unreadable.values()))
        notes.append(
            f"not tested: the JSON schema of {part(len(unreadable), len(cases), 'request')} ({names}), because "
            f"shiftlock can't read it: {example}"
        )
    no_answer = (Outcome.ERROR, Outcome.MISSING)
    answers = [one for one in results if one.role is Role.CANDIDATE and one.completion.outcome not in no_answer]
    unknown = sum(answer.cost_usd is None for answer in answers)
    for rule in config.checks:
        if rule.kind == "max_cost_usd" and unknown:
            name = check_name(rule)
            notes.append(
                f"not tested: your rule {name} for {unknown} of {len(answers)} answers, because their cost is unknown"
            )
    notes += stand_ins(results)
    return notes + untested_settings(cases, {config.baseline.provider, config.candidate.provider})


def with_fix_as_candidate(results: list[CaseResult]) -> list[CaseResult]:
    """The old model's answers next to the retested ones, so the same rules judge both rounds."""
    return [
        result.model_copy(update={"role": Role.CANDIDATE}) if result.role is Role.CANDIDATE_WITH_FIX else result
        for result in results
        if result.role is not Role.CANDIDATE
    ]
