import json
import re
from collections import defaultdict
from collections.abc import Collection
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry

from shiftlock.config import CheckConfig
from shiftlock.domain import (
    CaseResult,
    CheckResult,
    Completion,
    Outcome,
    Role,
    TestCase,
    UnreadableError,
    read_json,
)
from shiftlock.providers import unsent_settings
from shiftlock.structure import Structure, structures
from shiftlock.values import (
    CODE_FENCE,
    Label,
    compare_values,
    content_of,
    is_prose,
    places_of_whole_numbers,
    repeated_labels,
    shown,
    with_decimals,
)

WHOLE_ANSWERS = {Outcome.COMPLETE, Outcome.REFUSED}
SILENT_ON_CONTENT = {"answered", "not_contains", "max_latency_ms", "max_cost_usd"}
SCHEMA_READABLE = "schema_readable"
STRUCTURE = "same_structure_as_baseline"
STOP_WORDS = "stop_words_as_baseline"
LOGPROBS = "logprobs_as_baseline"
MAX_SLIPS = 0.10  # of the answers in a step: how many more of the new than of the old ones may be built in another way
RULES_ON_TEXT = {"contains", "regex"}
READS_THE_TEXT = {"json_valid", "same_label_as_baseline"} | RULES_ON_TEXT
MAX_LABEL_LENGTH = 40
MAX_NAMED_CHANGES = 5

OLD_AND_NEW = (Role.BASELINE, Role.CANDIDATE)

Check = tuple[str, bool, bool, str]


def evaluate_all(cases: list[TestCase], results: list[CaseResult], checks: list[CheckConfig]) -> list[CheckResult]:
    cases_by_id = {case.id: case for case in cases}
    old_answers = whole_answers(results, Role.BASELINE)
    labels = repeated_labels(old_answers.values())
    whole = places_of_whole_numbers(old_answers.values())
    built = structures(cases, old_answers, whole_answers(results, Role.CANDIDATE))
    scored: list[CheckResult] = []
    for result in results:
        case = cases_by_id[result.case_id]
        if result.completion.outcome in (Outcome.ERROR, Outcome.MISSING) or hit_our_limit(case, result.completion):
            continue
        found = evaluate(case, result, old_answers[case.id], checks, labels, whole, built.get(case.id))
        for name, blocking, passed, detail in found:
            scored.append(
                CheckResult(
                    case_id=result.case_id,
                    sample=result.sample,
                    role=result.role,
                    check=name,
                    blocking=blocking,
                    passed=passed,
                    detail=detail,
                )
            )
    return with_slips_as_advice(scored, built)


def with_slips_as_advice(checks: list[CheckResult], built: dict[str, Structure]) -> list[CheckResult]:
    """One answer that is built in another way can be a slip, which the old model has as well.

    It blocks if that happens often in a step, or if the code finds nothing in any of several tries of one request.
    """
    tries: dict[tuple[str, Role], list[CheckResult]] = defaultdict(list)
    for check in checks:
        if check.check == STRUCTURE:
            tries[check.case_id, check.role].append(check)
    blocked = {
        name
        for (name, _), found in tries.items()
        if len(found) > 1 and all(one.blocking and not one.passed for one in found)
    }
    for step in {structure.requests for structure in built.values()}:
        rises = {name: rise_in(*([one.passed for one in tries[name, role]] for role in OLD_AND_NEW)) for name in step}
        old, new = ([one.passed for name in step for one in tries[name, role]] for role in OLD_AND_NEW)
        if sum(rise > 0 for rise in rises.values()) > 1 and rise_in(old, new) > MAX_SLIPS:
            blocked |= step
    return [
        check.model_copy(update={"blocking": check.case_id in blocked}) if check.check == STRUCTURE else check
        for check in checks
    ]


def rise_in(old: list[bool], new: list[bool]) -> float:
    return share_failed(new) - share_failed(old)


def share_failed(passed: list[bool]) -> float:
    return passed.count(False) / len(passed) if passed else 0.0


def whole_answers(results: list[CaseResult], role: Role) -> dict[str, list[Completion]]:
    answers: dict[str, list[Completion]] = defaultdict(list)
    for result in results:
        if result.role is role and result.completion.outcome in WHOLE_ANSWERS:
            answers[result.case_id].append(result.completion)
    return answers


def wants_json(case: TestCase) -> bool:
    return case.output_schema is not None or (case.response_format or {}).get("type") == "json_object"


def accept_usual_cut_offs(cases: list[TestCase], results: list[CaseResult]) -> list[CaseResult]:
    """An app with a small token limit, such as 1 for "yes" or "no", lives with answers that are cut off.

    If that happened to every answer of the old model to a request, and all had text, the new model's text counts too.
    """

    def is_text(answer: Completion) -> bool:
        return answer.outcome is Outcome.TRUNCATED and bool((answer.text or "").strip()) and not answer.tool_calls

    old: dict[str, list[bool]] = defaultdict(list)
    for result in results:
        if result.role is Role.BASELINE:
            old[result.case_id].append(is_text(result.completion))
    usual = {
        case.id
        for case in cases
        if case.max_tokens is not None and not wants_json(case) and all(old[case.id] or [False])
    }
    return [
        result.model_copy(update={"completion": result.completion.model_copy(update={"outcome": Outcome.COMPLETE})})
        if result.case_id in usual and is_text(result.completion)
        else result
        for result in results
    ]


def hit_our_limit(case: TestCase, answer: Completion) -> bool:
    """The app sends no token limit, so only shiftlock cut this answer off. It says nothing about a model."""
    return case.max_tokens is None and answer.outcome is Outcome.TRUNCATED


def evaluate(
    case: TestCase,
    result: CaseResult,
    old_answers: list[Completion],
    checks: list[CheckConfig],
    long_labels: Collection[Label] = (),
    whole_numbers: Collection[str] = (),
    structure: Structure | None = None,
) -> list[Check]:
    """Every check that fits this answer. `old_answers` are all whole answers of the old model to the same request.

    The last three come from its answers to all requests: `repeated_labels`, `places_of_whole_numbers`, `structures`.
    """
    completion = result.completion
    outcomes: list[Check] = []
    if completion.outcome is Outcome.TRUNCATED:
        name = "json_valid" if wants_json(case) else "answered"
        return [(name, True, False, "the answer was cut off at the token limit")]
    old_contents = [content for answer in old_answers if (content := content_of(answer))]
    content = content_of(completion)
    if wants_json(case) and not completion.tool_calls:
        parsed, error = parse_json(completion.text)
        outcomes.append(("json_valid", True, error is None, error or ""))
        content = content if error else ("json", parsed)
        has_values = error is None
        if case.output_schema is not None:
            matches, detail = (False, "no JSON to validate") if error else schema_match(parsed, case.output_schema)
            unreadable = matches is None
            name = SCHEMA_READABLE if unreadable else "schema_match"
            outcomes.append((name, not unreadable, bool(matches), detail))
            has_values = matches is not False
    else:
        text = (completion.text or "").strip()
        answered = completion.outcome is not Outcome.REFUSED and bool(text or completion.tool_calls)
        refused = "the model refused, or its provider broke the answer off"
        problem = refused if completion.outcome is Outcome.REFUSED else "the answer is empty"
        outcomes.append(("answered", True, answered, "" if answered else problem))
        has_values = answered and not completion.tool_calls
        if answered and not completion.tool_calls:
            if any(kind == "json" for kind, _ in old_contents):
                parsed, error = parse_json(completion.text)
                outcomes.append(("json_valid", False, error is None, error or ""))
                content = content if error else ("json", parsed)
            elif result.role is Role.CANDIDATE and (labels := labels_in(old_answers, long_labels)):
                changed = "" if text in labels else f"{shown((old_answers[0].text or '').strip())} -> {shown(text)}"
                outcomes.append(("same_label_as_baseline", False, not changed, changed))
    if structure and has_values:
        fault = structure.fault_in(completion)
        outcomes.append((STRUCTURE, not fault or fault.total, not fault, fault.problem if fault else ""))
    if case.offered_tools:
        outcomes += tool_checks(case, completion)
        if case.expected_tool_calls is None and old_answers and result.role is Role.CANDIDATE:
            outcomes.append(("same_tools_as_baseline", False, *same_tools(completion, old_answers)))
    if case.expected_tool_calls is not None:
        outcomes.append(("tool_call_match", True, *tool_call_match(case, result)))
    elif content and result.role is Role.CANDIDATE:
        comparable = [values for kind, values in old_contents if kind == content[0]]
        if comparable:
            outcomes.append(("same_values_as_baseline", False, *same_values(content[1], comparable, long_labels)))
            if content[0] == "json" and (changed_fence := other_fence(completion, old_answers)):
                outcomes.append(("code_fence_as_baseline", False, False, changed_fence))
        if changed_numbers := with_decimals(completion, whole_numbers):
            named = ", ".join(f"{place or 'the list'}: {number}" for place, number in changed_numbers.items())
            told = f"{named}, and the old model only wrote whole numbers there"
            outcomes.append(("whole_numbers_as_baseline", False, False, told))
    if result.role is Role.CANDIDATE:
        outcomes += without_its_settings(case, result)
    for check in checks:
        if check.kind != "max_cost_usd" or result.cost_usd is not None:
            outcomes.append((check_name(check), check.blocking, *configured_check(check, result)))
    return outcomes


def without_its_settings(case: TestCase, result: CaseResult) -> list[Check]:
    """A fix can take a setting away, or the provider has none like it. Then the app's code has to make up for it."""
    failed: list[Check] = []
    stop, text = case.taken_away.get("stop") or [], result.completion.text or ""
    stop_words = [stop] if isinstance(stop, str) else stop
    if passed_over := next((word for word in stop_words if word in (text if word.strip() else text.strip())), None):
        failed.append((STOP_WORDS, False, False, f"it goes on after {shown(passed_over)}, where your app stops"))
    unsent = case.settings if "logprobs" in unsent_settings(result.provider, case) else {}
    if case.taken_away.get("logprobs") or unsent.get("logprobs"):
        failed.append((LOGPROBS, False, False, "your app asks for logprobs, and the new model gives none"))
    return failed


def parse_json(text: str | None) -> tuple[Any, str | None]:
    try:
        return read_json(text or ""), None
    except json.JSONDecodeError as error:
        problem = f"not JSON: {error.msg} at character {error.pos}"
    except UnreadableError as error:
        return None, f"not JSON that can be read: {error}"
    fenced = CODE_FENCE.fullmatch(text or "")
    if not fenced:
        return None, problem
    _, inside = parse_json(fenced["inside"])
    return None, inside or "not JSON as it stands: a code fence (```) is wrapped around it"


def fence_of(answer: Completion) -> str | None:
    """How the code fence around the whole answer begins, such as "```json", or None without one."""
    fenced = CODE_FENCE.fullmatch(answer.text or "")
    return fenced["start"] if fenced else None


def is_fenced(answer: Completion) -> bool:
    return fence_of(answer) is not None


def other_fence(answer: Completion, old_answers: list[Completion]) -> str:
    """Code that cuts the JSON out of its code fence looks for the way in which it always began."""
    new, usual = fence_of(answer), {fence_of(old) for old in old_answers}
    known = sorted(start for start in usual if start)
    if new in usual or len(known) < len(usual):
        return ""
    if new is None:
        return "the old model put its JSON into a code fence (```), this one doesn't"
    return f"the old model began its code fence with {' or '.join(known)}, this one with {new}"


def schema_match(parsed: Any, schema: dict[str, Any]) -> tuple[bool | None, str]:
    """None if the schema itself can't be used here. The empty registry keeps a `$ref` from downloading anything."""
    try:
        error = next(iter(Draft202012Validator(schema, registry=Registry()).iter_errors(parsed)), None)
    except Exception as problem:
        return None, (str(problem).splitlines() or [type(problem).__name__])[0][:120]
    if error is None:
        return True, ""
    path = "/".join(str(part) for part in error.absolute_path) or "(root)"
    return False, f"{path}: {error.message[:200]}"


def has_to_call(wanted: str | dict[str, Any] | None) -> bool:
    if isinstance(wanted, dict) and wanted.get("type") == "allowed_tools":
        return bool(wanted["allowed_tools"]["mode"] == "required")
    return wanted == "required" or isinstance(wanted, dict)


def tool_checks(case: TestCase, answer: Completion) -> list[Check]:
    schemas = {tool["function"]["name"]: tool["function"].get("parameters") for tool in case.offered_tools}
    missing = has_to_call(case.wanted_tool) and not answer.tool_calls
    problems = ["a tool call was required but none was made"] if missing else []
    unreadable: list[str] = []
    for call in answer.tool_calls:
        if call.name not in schemas:
            problems.append(f"called unknown tool {call.name!r}")
        elif call.arguments is None:
            problems.append(f"{call.name}: arguments are not a JSON object")
        elif schema := schemas[call.name]:
            matches, detail = schema_match(call.arguments, schema)
            if not matches:
                (unreadable if matches is None else problems).append(f"{call.name}: {detail}")
    checks: list[Check] = [("tool_calls_valid", True, not problems, problems[0] if problems else "")]
    return checks + [(SCHEMA_READABLE, False, False, detail) for detail in unreadable[:1]]


def tool_call_match(case: TestCase, result: CaseResult) -> tuple[bool, str]:
    expected = [(call.name, call.arguments) for call in case.expected_tool_calls or []]
    actual = [(call.name, call.arguments) for call in result.completion.tool_calls]
    if [name for name, _ in expected] != [name for name, _ in actual]:
        return False, f"expected tools {[name for name, _ in expected]}, got {[name for name, _ in actual]}"
    for (name, expected_arguments), (_, actual_arguments) in zip(expected, actual, strict=True):
        if expected_arguments != actual_arguments:
            return False, f"{name}: arguments differ from the expected call"
    return True, ""


def same_tools(answer: Completion, old_answers: list[Completion]) -> tuple[bool, str]:
    known, called = [tools_called(old) for old in old_answers], tools_called(answer)
    return called in known, "" if called in known else f"baseline called {known[0]}, candidate called {called}"


def tools_called(answer: Completion) -> list[str]:
    return sorted(call.name for call in answer.tool_calls)


def same_values(new: Any, old_answers: list[Any], long_labels: Collection[Label]) -> tuple[bool, str]:
    changed, _ = compare_values(new, old_answers, long_labels)
    more = [f"and {len(changed) - MAX_NAMED_CHANGES} more"] if len(changed) > MAX_NAMED_CHANGES else []
    return not changed, "; ".join(changed[:MAX_NAMED_CHANGES] + more)


def labels_in(answers: list[Completion], long_labels: Collection[Label]) -> set[str]:
    """The old model's answers to one request if all are labels: short like "not spam", or one of the longer ones."""
    labels = {(answer.text or "").strip() for answer in answers}
    known = all(
        ("", label) in long_labels or (0 < len(label) <= MAX_LABEL_LENGTH and not is_prose(label)) for label in labels
    )
    return labels if known and not any(answer.tool_calls for answer in answers) else set()


def kind_of(check: CheckResult) -> str:
    return check.check.partition(":")[0]


def unread_answers(results: list[CaseResult], check_results: list[CheckResult], role: Role) -> list[CaseResult]:
    """One answer per case with a longer text that no check reads, so a person has to.

    A text beside a tool call counts as well, and so does one that the old model wrote there and the new one doesn't.
    """
    old_answers = whole_answers(results, Role.BASELINE)
    labels = repeated_labels(old_answers.values())
    kinds: dict[tuple[str, int], set[str]] = defaultdict(set)
    for check in check_results:
        if check.role is role:
            kinds[check.case_id, check.sample].add(kind_of(check))
    unread: dict[str, CaseResult] = {}
    for result in results:
        answer = result.completion
        if result.role is not role or answer.outcome is not Outcome.COMPLETE:
            continue
        read_by = kinds[result.case_id, result.sample]
        beside = {(old.text or "").strip() for old in old_answers[result.case_id] if old.tool_calls}
        if content := content_of(answer):
            known = [
                old[1] for given in old_answers[result.case_id] if (old := content_of(given)) and old[0] == content[0]
            ]
            is_unread = compare_values(content[1], known, labels)[1] and not read_by & RULES_ON_TEXT
        else:
            is_unread = bool((answer.text or "").strip()) and not answer.tool_calls and not read_by & READS_THE_TEXT
        if answer.tool_calls and beside and (answer.text or "").strip() not in beside:
            is_unread = not read_by & RULES_ON_TEXT
        if is_unread:
            unread.setdefault(result.case_id, result)
    return list(unread.values())


def check_name(check: CheckConfig) -> str:
    value = f"{check.value:g}" if isinstance(check.value, float) else check.value
    return f"{check.kind}:{value}"


def configured_check(check: CheckConfig, result: CaseResult) -> tuple[bool, str]:
    text = result.completion.text or ""
    match check.kind:
        case "contains":
            passed = str(check.value) in text
            return passed, "" if passed else "text not found"
        case "not_contains":
            passed = str(check.value) not in text
            return passed, "" if passed else "forbidden text found"
        case "regex":
            passed = re.search(str(check.value), text) is not None
            return passed, "" if passed else "pattern did not match"
        case "max_latency_ms":
            passed = result.completion.latency_ms <= float(check.value)
            return passed, f"{result.completion.latency_ms} ms"
        case "max_cost_usd":
            cost = result.cost_usd or 0.0
            return cost <= float(check.value), f"${cost:.6f}"
    raise AssertionError(f"unhandled check kind {check.kind}")
