"""Verdict rules v1 (strict). Order matters: no-go beats inconclusive beats conditional beats go."""

from collections import defaultdict
from collections.abc import Callable
from statistics import median

from shiftlock.checks import (
    LOGPROBS,
    SCHEMA_READABLE,
    SILENT_ON_CONTENT,
    STOP_WORDS,
    WHOLE_ANSWERS,
    hit_our_limit,
    kind_of,
)
from shiftlock.config import Thresholds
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
from shiftlock.words import count, part

MAX_NAMED_FAILURES = 3
ANOTHER_ANSWER = {"same_label_as_before", "same_tools_as_before", "same_values_as_before"}
FOR_YOUR_CODE = {
    STOP_WORDS: "got an answer that goes on after one of your stop words, because the new model doesn't get them: {}. "
    "Cut the text there in your code",
    LOGPROBS: "asked for logprobs, and the new model gives none: {}. Does your code read them?",
}
Measure = Callable[[list[CaseResult]], float | None]


def decide(
    cases: list[TestCase],
    results: list[CaseResult],
    check_results: list[CheckResult],
    thresholds: Thresholds,
    samples_per_case: int,
) -> Verdict:
    """No request may disappear: "go" needs each of them to be compared, or to be one that never worked anyway."""
    check_results = [check for check in check_results if check.check != SCHEMA_READABLE]
    results_by_case: dict[str, list[CaseResult]] = defaultdict(list)
    for result in results:
        results_by_case[result.case_id].append(result)
    by_id = {case.id: case for case in cases}
    evidence = [result for result in results if not hit_our_limit(by_id[result.case_id], result.completion)]
    old, new = answers_by_case(evidence, Role.BASELINE), answers_by_case(evidence, Role.CANDIDATE)
    names = [case.id for case in cases]
    never_worked = {name for name in names if not any(map(is_reply, old[name])) and any(map(is_rejection, old[name]))}
    unanswered = {name for name in names if not any(map(is_reply, old[name]))} - never_worked
    rejected = {name for name in names if any(map(is_rejection, new[name]))} - never_worked
    cut_off_by_us = {
        result.case_id for result in results if hit_our_limit(by_id[result.case_id], result.completion)
    } - (never_worked | rejected)
    untested = {name for name in names if not any(map(is_reply, new[name]))} - never_worked - rejected
    usable = {
        name
        for name in names
        if any(map(is_reply, new[name]))
        and (name in unanswered or any(answer.outcome in WHOLE_ANSWERS for answer in old[name]))
    }
    by_one_model = {name: model for name in names if (model := model_behind_both(results_by_case[name]))}
    usable -= by_one_model.keys()

    outcomes: dict[tuple[str, str, Role], list[bool]] = defaultdict(list)
    blocking: dict[tuple[str, str], bool] = {}
    for check in check_results:
        if check.case_id in usable:
            outcomes[check.case_id, check.check, check.role].append(check.passed)
            blocking[check.case_id, check.check] = check.blocking

    compared = any(kind_of(check) not in SILENT_ON_CONTENT for check in check_results if check.case_id in usable)

    regressions = sorted(f"{case_id}: request_rejected" for case_id in rejected)
    advisory_regressions: list[str] = []
    failed_checks: list[str] = []
    failed_alone: list[str] = []
    for case_id, check_name, role in sorted(outcomes):
        if role is not Role.CANDIDATE:
            continue
        tries = outcomes[case_id, check_name, role]
        old_tries = outcomes.get((case_id, check_name, Role.BASELINE), [True])
        if share_passed(tries) >= share_passed(old_tries):
            continue
        if blocking[case_id, check_name]:
            regressions.append(f"{case_id}: {check_name}")
            failure = f"{case_id} {describe_tries(tries, old_tries)}({check_name})"
            (failed_alone if case_id in unanswered else failed_checks).append(failure)
        else:
            advisory_regressions.append(f"{case_id}: {check_name}")

    # Cost and time compare the same number of calls on both sides.
    comparable = [
        result
        for name, in_case in results_by_case.items()
        if name not in by_one_model
        and len(in_case) == 2 * samples_per_case
        and all(one.completion.outcome in WHOLE_ANSWERS for one in in_case)
        for result in in_case
    ]
    error_rate, worst = max((error_rate_of(results, role), role) for role in (Role.BASELINE, Role.CANDIDATE))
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
        answered = {one.case_id for one in results if one.role is Role.BASELINE and is_reply(one.completion)}
        accepted = " that the old model answered" if rejected <= answered else ""
        refused = part(len(rejected), len(cases), "request")
        reasons.append(f"the new model refused {refused}{accepted}, e.g. {example}")
    if failed_checks:
        worse = count(len(failed_checks), "blocking check")
        reasons.append(
            f"{worse} failed more often with the new model than with the old one: {name_some(failed_checks)}"
        )
    if failed_alone:
        wrong = count(len(failed_alone), "blocking check")
        reasons.append(f"{wrong} failed with the new model, with no old answer to compare: {name_some(failed_alone)}")
    if by_one_model:
        reasons.append(
            f"one and the same model answered {part(len(by_one_model), len(cases), 'request')} for both names "
            f"({', '.join(sorted(set(by_one_model.values())))}), so nothing was compared there"
        )
    if cut_off_by_us:
        reasons.append(
            f"{part(len(cut_off_by_us), len(cases), 'request')} had no token limit and hit the one that shiftlock uses "
            f"({name_some(sorted(cut_off_by_us))}). Raise `max_tokens` in shiftlock.yaml to compare them"
        )
    if lost := sorted(untested - cut_off_by_us):
        reasons.append(
            f"{part(len(lost), len(cases), 'request')} got no answer from the new model {name_lost(lost, new)}"
        )
    if alone := sorted(unanswered - cut_off_by_us - rejected):
        reasons.append(
            f"{part(len(alone), len(cases), 'request')} got no answer from the old model {name_lost(alone, old)}. "
            "Only the format and your own rules were checked for them"
        )
    if len(usable) < thresholds.min_cases:
        compared_now = count(len(usable), "request")
        reasons.append(f"only {compared_now} can be compared, and a verdict needs at least {thresholds.min_cases}")
    if usable and not compared:
        reasons.append(
            "nothing was compared: no request has a format, tools or a rule on what its answer must hold, "
            "and no answer is JSON or a label"
        )
    if error_rate > thresholds.max_error_rate:
        lost_call = next(one for one in results if one.role is worst and is_passing_error(one.completion))
        reasons.append(
            f"{error_rate:.0%} of calls to the {'old' if worst is Role.BASELINE else 'new'} model failed "
            f"(limit {thresholds.max_error_rate:.0%}), "
            f"e.g. {lost_call.completion.error}"
        )
    concerned: dict[str, list[str]] = defaultdict(list)
    for failure in advisory_regressions:
        case_id, _, check_name = failure.rpartition(": ")
        concerned[check_name].append(case_id)
    if changed := sorted({case_id for check_name in ANOTHER_ANSWER for case_id in concerned[check_name]}):
        reasons.append(
            f"{part(len(changed), len(cases), 'request')} got another value, label or tool call: {name_some(changed)}. "
            "The report shows the old and the new ones"
        )
    for check_name, told in FOR_YOUR_CODE.items():
        if names_of := concerned[check_name]:
            reasons.append(f"{part(len(names_of), len(cases), 'request')} {told.format(name_some(names_of))}")
    told_already = ANOTHER_ANSWER | FOR_YOUR_CODE.keys()
    if others := [failure for failure in advisory_regressions if failure.rpartition(": ")[2] not in told_already]:
        reasons.append(f"{count(len(others), 'advisory check')} failed more often: {name_some(others)}")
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
        reasons.append(f"nothing got worse{within}")
    asked = [result for result in results if result.role is Role.CANDIDATE]
    failed_calls = [
        result for result in asked if is_passing_error(result.completion) and result.case_id not in untested
    ]
    if failed_calls and error_rate <= thresholds.max_error_rate:
        error = failed_calls[0].completion.error
        reasons.append(f"{part(len(failed_calls), len(asked), 'call')} to the new model failed, e.g. {error}")
    if nothing_to_lose := sorted(set(names) - usable - rejected - untested - by_one_model.keys()):
        reasons.append(
            f"not compared: {part(len(nothing_to_lose), len(cases), 'request')} that the old model refused or cut off "
            f"({name_some(nothing_to_lose)})"
        )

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


def model_behind_both(results: list[CaseResult]) -> str | None:
    """The one model that answered on both sides, although two different names were asked."""
    asked = {result.role: (result.provider, result.model) for result in results}
    if len(set(asked.values())) < 2:
        return None
    old, new = (
        {result.completion.answered_by for result in results if result.role is role and result.completion.answered_by}
        for role in (Role.BASELINE, Role.CANDIDATE)
    )
    return min(old & new, default=None)


def answers_by_case(results: list[CaseResult], role: Role) -> dict[str, list[Completion]]:
    answers: dict[str, list[Completion]] = defaultdict(list)
    for result in results:
        if result.role is role:
            answers[result.case_id].append(result.completion)
    return answers


def is_reply(answer: Completion) -> bool:
    """The model said something, even if it was cut off or a refusal. A passing error says nothing about the model."""
    return answer.outcome in WHOLE_ANSWERS or answer.outcome is Outcome.TRUNCATED


def is_passing_error(answer: Completion) -> bool:
    """A server error, a rate limit or a lost connection: the same call may work a minute later."""
    return answer.outcome is Outcome.ERROR and not is_rejection(answer)


def error_rate_of(results: list[CaseResult], role: Role) -> float:
    answers = [result.completion for result in results if result.role is role]
    return sum(map(is_passing_error, answers)) / len(answers) if answers else 0.0


def name_lost(names: list[str], answers: dict[str, list[Completion]]) -> str:
    """The requests without an answer, and the first reason that is known."""
    errors = (answer.error for name in names for answer in answers[name] if answer.error)
    return f"({name_some(names)})" + (f", e.g. {error}" if (error := next(errors, None)) else "")


def share_passed(tries: list[bool]) -> float:
    return sum(tries) / len(tries)


def describe_tries(new: list[bool], old: list[bool]) -> str:
    """Such as "failed 3 of 3 tries, the old model 1 of 3 ", or nothing if there was one try and the old one passed."""
    if len(new) == 1 and all(old):
        return ""
    before = "" if all(old) else f", the old model {old.count(False)} of {len(old)}"
    return f"failed {new.count(False)} of {len(new)} tries{before} "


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


def candidate_errors(results: list[CaseResult]) -> list[str]:
    return [result.completion.error for result in results if result.role is Role.CANDIDATE and result.completion.error]


def cut_off_by_candidate(cases: list[TestCase], results: list[CaseResult]) -> set[str]:
    """The requests whose new answer hit the app's token limit, although the old one never did."""
    without_limit = {case.id for case in cases if case.max_tokens is None}
    cut_off: dict[Role, set[str]] = defaultdict(set)
    for result in results:
        if result.completion.outcome is Outcome.TRUNCATED:
            cut_off[result.role].add(result.case_id)
    return cut_off[Role.CANDIDATE] - cut_off[Role.BASELINE] - without_limit
