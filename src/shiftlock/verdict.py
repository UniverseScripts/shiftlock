"""Verdict rules v1 (strict). Order matters: no-go beats inconclusive beats conditional beats go."""

from collections import defaultdict
from collections.abc import Callable
from statistics import median

from shiftlock.checks import SILENT_ON_CONTENT, UNSCORED_OUTCOMES, kind_of
from shiftlock.config import Thresholds
from shiftlock.domain import (
    REJECTED_REQUEST_CODES,
    CaseResult,
    CheckResult,
    Decision,
    Outcome,
    Role,
    Source,
    TestCase,
    Verdict,
)

MAX_NAMED_FAILURES = 3
UNUSABLE_OUTCOMES = UNSCORED_OUTCOMES - {Outcome.MISSING}
Measure = Callable[[list[CaseResult]], float | None]


def decide(
    cases: list[TestCase],
    results: list[CaseResult],
    check_results: list[CheckResult],
    thresholds: Thresholds,
    samples_per_case: int,
) -> Verdict:
    results_by_case: dict[str, list[CaseResult]] = defaultdict(list)
    for result in results:
        results_by_case[result.case_id].append(result)
    usable = {
        case.id
        for case in cases
        if len(results_by_case[case.id]) == 2 * samples_per_case
        and all(result.completion.outcome not in UNUSABLE_OUTCOMES for result in results_by_case[case.id])
    }
    incomplete = {result.case_id for result in results if result.completion.outcome is Outcome.MISSING}
    unanswered = {
        case_id
        for case_id in incomplete
        if all(
            result.completion.outcome is Outcome.MISSING
            for result in results_by_case[case_id]
            if result.role is Role.BASELINE
        )
    }

    outcomes: dict[tuple[str, str, Role], list[bool]] = defaultdict(list)
    blocking: dict[str, bool] = {}
    for check in check_results:
        if check.case_id in usable:
            outcomes[(check.case_id, check.check, check.role)].append(check.passed)
            blocking[check.check] = check.blocking

    compared = any(kind_of(check) not in SILENT_ON_CONTENT for check in check_results if check.case_id in usable)

    rejected = rejected_by_candidate(results_by_case)
    regressions = sorted(f"{case_id}: request_rejected" for case_id in rejected)
    advisory_regressions: list[str] = []
    failed_checks: list[str] = []
    failed_alone: list[str] = []
    for case_id, check_name, role in sorted(outcomes):
        if role is not Role.CANDIDATE:
            continue
        baseline_passed = all(outcomes.get((case_id, check_name, Role.BASELINE), [True]))
        if baseline_passed and not all(outcomes[(case_id, check_name, role)]):
            (regressions if blocking[check_name] else advisory_regressions).append(f"{case_id}: {check_name}")
            if blocking[check_name]:
                tries = outcomes[(case_id, check_name, role)]
                failed = f"failed {tries.count(False)} of {len(tries)} tries " if len(tries) > 1 else ""
                (failed_alone if case_id in unanswered else failed_checks).append(f"{case_id} {failed}({check_name})")

    comparable = [result for result in results if result.case_id in usable - incomplete]
    error_rate = (
        sum(result.completion.outcome is Outcome.ERROR for result in results) / len(results) if results else 1.0
    )
    cost_change = relative_change(comparable, total_cost)
    latency_change = relative_change(comparable, median_latency)

    reasons: list[str] = []
    if rejected:
        example = next(
            result.completion.error
            for case_id in sorted(rejected)
            for result in results_by_case[case_id]
            if result.role is Role.CANDIDATE and result.completion.error
        )
        accepted = "" if rejected & unanswered else " the baseline accepted"
        reasons.append(f"candidate rejected {len(rejected)} of {len(cases)} request(s){accepted}, e.g. {example}")
    if failed_checks:
        reasons.append(
            f"{len(failed_checks)} blocking check(s) passed on the baseline but failed on the candidate: "
            + name_some(failed_checks)
        )
    if failed_alone:
        reasons.append(
            f"{len(failed_alone)} blocking check(s) failed on the candidate, with no old answer to compare: "
            + name_some(failed_alone)
        )
    if unanswered:
        reasons.append(
            f"{len(unanswered)} of {len(cases)} request(s) have no answer from the old model, so only the format and "
            "your own rules were checked for them"
        )
    if len(usable) < thresholds.min_cases:
        reasons.append(f"only {len(usable)} usable case(s); at least {thresholds.min_cases} are needed")
    if usable and not compared:
        reasons.append(
            "nothing was compared: no request has a format, tools or a rule of yours, and no answer is a label"
        )
    if error_rate > thresholds.max_error_rate:
        example = next(result.completion.error for result in results if result.completion.error)
        reasons.append(f"{error_rate:.0%} of calls failed (limit {thresholds.max_error_rate:.0%}), e.g. {example}")
    if advisory_regressions:
        reasons.append(f"{len(advisory_regressions)} advisory check(s) regressed: {name_some(advisory_regressions)}")
    if cost_change is not None and cost_change > thresholds.max_cost_increase:
        reasons.append(f"cost up {cost_change:.0%} (limit {thresholds.max_cost_increase:.0%})")
    if latency_change is not None and latency_change > thresholds.max_latency_increase:
        reasons.append(f"median latency up {latency_change:.0%} (limit {thresholds.max_latency_increase:.0%})")

    if regressions:
        decision = Decision.NO_GO
    elif len(usable) < thresholds.min_cases or error_rate > thresholds.max_error_rate or not compared:
        decision = Decision.INCONCLUSIVE
    elif reasons:
        decision = Decision.CONDITIONAL
    else:
        decision = Decision.GO
        changes = {"cost": cost_change, "latency": latency_change}
        known = [name for name, change in changes.items() if change is not None]
        within = f", and {' and '.join(known)} {'are' if len(known) > 1 else 'is'} within limits" if known else ""
        reasons.append(f"no regressions{within}")

    return Verdict(
        decision=decision,
        reasons=reasons,
        usable_cases=len(usable),
        total_cases=len(cases),
        regressions=regressions,
        advisory_regressions=advisory_regressions,
        baseline_pass_rate=pass_rate(check_results, usable, Role.BASELINE),
        candidate_pass_rate=pass_rate(check_results, usable, Role.CANDIDATE),
        error_rate=error_rate,
        cost_change=cost_change,
        latency_change=latency_change,
    )


def name_some(failures: list[str]) -> str:
    more = len(failures) - MAX_NAMED_FAILURES
    return ", ".join(failures[:MAX_NAMED_FAILURES]) + (f" and {more} more" if more > 0 else "")


def rejected_by_candidate(results_by_case: dict[str, list[CaseResult]]) -> set[str]:
    """Cases the baseline answered but the candidate refused as an invalid request, e.g. a removed parameter."""
    rejected = set()
    for case_id, case_results in results_by_case.items():
        baseline_ok = all(
            result.completion.outcome is not Outcome.ERROR for result in case_results if result.role is Role.BASELINE
        )
        candidate_rejected = any(
            result.completion.status_code in REJECTED_REQUEST_CODES
            for result in case_results
            if result.role is Role.CANDIDATE
        )
        if baseline_ok and candidate_rejected:
            rejected.add(case_id)
    return rejected


def total_cost(results: list[CaseResult]) -> float | None:
    costs = [result.cost_usd for result in results]
    if not costs or any(cost is None for cost in costs):
        return None
    return sum(cost for cost in costs if cost is not None)


def median_latency(results: list[CaseResult]) -> float | None:
    measured = [result.completion.latency_ms for result in results if result.source is not Source.LOG]
    return median(measured) if measured else None


def relative_change(results: list[CaseResult], measure: Measure) -> float | None:
    baseline = measure([result for result in results if result.role is Role.BASELINE])
    candidate = measure([result for result in results if result.role is Role.CANDIDATE])
    if baseline is None or candidate is None or baseline == 0:
        return None
    return candidate / baseline - 1


def pass_rate(check_results: list[CheckResult], usable: set[str], role: Role) -> float | None:
    relevant = [check.passed for check in check_results if check.role is role and check.case_id in usable]
    return sum(relevant) / len(relevant) if relevant else None


def rejection_errors(results: list[CaseResult]) -> list[str]:
    return [
        result.completion.error
        for result in results
        if result.role is Role.CANDIDATE
        and result.completion.status_code in REJECTED_REQUEST_CODES
        and result.completion.error
    ]
