import json

import pytest

from shiftlock.checks import evaluate, evaluate_all
from shiftlock.config import CheckConfig
from shiftlock.domain import CaseResult, Completion, Outcome, Role, TestCase
from tests.conftest import SCHEMA, completion, schema_case, tool_call, tool_case


def result(completion_value: Completion, role: Role = Role.CANDIDATE, cost: float | None = None) -> CaseResult:
    return CaseResult(
        case_id="c", sample=0, role=role, provider="fake", model="m", completion=completion_value, cost_usd=cost
    )


def outcomes(checks: list[tuple[str, bool, bool, str]]) -> dict[str, bool]:
    return {name: passed for name, _, passed, _ in checks}


def test_schema_checks() -> None:
    case = schema_case()
    assert outcomes(evaluate(case, result(completion('{"intent": "refund"}')), [], [])) == {
        "json_valid": True,
        "schema_match": True,
    }
    assert outcomes(evaluate(case, result(completion('{"intent": "angry"}')), [], [])) == {
        "json_valid": True,
        "schema_match": False,
    }
    assert outcomes(evaluate(case, result(completion("Sure! refund")), [], [])) == {
        "json_valid": False,
        "schema_match": False,
    }


def test_json_of_an_answer_that_was_broken_off_does_not_count() -> None:
    """It can look whole. The app still has to throw it away."""
    broken_off = result(completion('{"intent": "refund"}', outcome=Outcome.REFUSED))
    (name, is_blocking, passed, problem), *_ = evaluate(schema_case(), broken_off, [], [])
    assert (name, is_blocking, passed) == ("json_valid", True, False)
    assert problem == "the model refused, or its provider broke the answer off"


def test_tool_calls_validated_against_tool_schema() -> None:
    case = tool_case()
    good = result(completion(tool_calls=[tool_call("lookup_order", order_id="A-100")]))
    missing_argument = result(completion(tool_calls=[tool_call("lookup_order")]))
    unknown_tool = result(completion(tool_calls=[tool_call("delete_order", order_id="A-100")]))
    assert outcomes(evaluate(case, good, [], []))["tool_calls_valid"]
    assert not outcomes(evaluate(case, missing_argument, [], []))["tool_calls_valid"]
    assert not outcomes(evaluate(case, unknown_tool, [], []))["tool_calls_valid"]


def test_required_tool_call_must_happen() -> None:
    case = tool_case().model_copy(update={"tool_choice": "required"})
    assert not outcomes(evaluate(case, result(completion("I can't look that up")), [], []))["tool_calls_valid"]


def test_expected_tool_call_match() -> None:
    case = tool_case(expected=[tool_call("lookup_order", order_id="A-100")])
    assert outcomes(
        evaluate(case, result(completion(tool_calls=[tool_call("lookup_order", order_id="A-100")])), [], [])
    )["tool_call_match"]
    assert not outcomes(
        evaluate(case, result(completion(tool_calls=[tool_call("lookup_order", order_id="B-200")])), [], [])
    )["tool_call_match"]


def test_a_tool_call_is_not_read_as_json() -> None:
    call = tool_call("lookup_order", order_id="A")
    for wants_json in ({"output_schema": SCHEMA}, {"response_format": {"type": "json_object"}}):
        case = tool_case().model_copy(update=wants_json)
        for answer in (completion(tool_calls=[call]), completion("Let me look that up.", tool_calls=[call])):
            checks = evaluate(case, result(answer), [completion('{"intent": "refund"}')], [])
            assert outcomes(checks) == {"answered": True, "tool_calls_valid": True, "same_tools_as_baseline": False}
        assert not outcomes(evaluate(case, result(completion("Let me look that up.")), [], []))["json_valid"]
    assert "json_valid" not in outcomes(evaluate(tool_case(), result(completion("It arrives today.")), [], []))


def test_json_in_a_code_fence_is_named() -> None:
    def detail(text: str) -> str:
        name, _, passed, problem = evaluate(schema_case(), result(completion(text)), [], [])[0]
        assert name == "json_valid" and not passed
        return problem

    for fenced in ('```json\n{"intent": "refund"}\n```', '\n```\n{\n  "intent": "refund"\n}\n```\n'):
        assert "code fence" in detail(fenced)
    for broken in ('```json\n{"intent": "ref\n```', 'Here you go:\n```json\n{"intent": "refund"}\n```', ""):
        assert "code fence" not in detail(broken)


def test_candidate_compared_to_baseline_tools_is_advisory() -> None:
    case = tool_case()
    old = completion(tool_calls=[tool_call("lookup_order", order_id="A")])
    checks = evaluate(case, result(completion("no tool")), [old], [])
    advisory = [check for check in checks if check[0] == "same_tools_as_baseline"]
    assert advisory == [
        ("same_tools_as_baseline", False, False, "baseline called ['lookup_order'], candidate called []")
    ]


def test_configured_checks() -> None:
    case = schema_case()
    checks = [
        CheckConfig(kind="contains", value="refund"),
        CheckConfig(kind="not_contains", value="sorry"),
        CheckConfig(kind="regex", value=r'"intent":\s*"\w+"'),
        CheckConfig(kind="max_latency_ms", value=400),
        CheckConfig(kind="max_cost_usd", value=0.01),
    ]
    found = outcomes(evaluate(case, result(completion('{"intent": "refund"}'), cost=0.02), [], checks))
    assert found["contains:refund"] and found["not_contains:sorry"] and found['regex:"intent":\\s*"\\w+"']
    assert not found["max_latency_ms:400"]
    assert not found["max_cost_usd:0.01"]
    without_cost = outcomes(evaluate(case, result(completion('{"intent": "refund"}')), [], checks))
    assert without_cost == {name: passed for name, passed in found.items() if name != "max_cost_usd:0.01"}


def advisory(case: TestCase, new: Completion, old: list[Completion], role: Role = Role.CANDIDATE) -> dict[str, str]:
    """The advisory checks that fail, each with what it says."""
    checks = evaluate(case, result(new, role=role), old, [])
    return {name: detail for name, blocking, passed, detail in checks if not blocking and not passed}


def test_a_provider_without_logprobs_gives_none() -> None:
    def from_claude(role: Role, **settings: object) -> list[str]:
        case = TestCase(id="c", messages=[{"role": "user", "content": "Spam?"}], settings=settings)
        answer = result(completion("spam"), role=role).model_copy(update={"provider": "anthropic"})
        return [name for name, _, passed, _ in evaluate(case, answer, [completion("spam")], []) if not passed]

    assert from_claude(Role.CANDIDATE, logprobs=True) == ["logprobs_as_baseline"]
    assert from_claude(Role.CANDIDATE, logprobs=False) == from_claude(Role.CANDIDATE, seed=7) == []
    assert from_claude(Role.BASELINE, logprobs=True) == [], "that app never got any"


def test_every_new_answer_is_compared_with_all_old_ones() -> None:
    refund, status = tool_call("refund", amount=20), tool_call("status")
    old = [completion(tool_calls=[refund, status]), completion("Which order?")]
    for fine in (completion(tool_calls=[refund, status]), completion(tool_calls=[status, refund]), completion("Hm?")):
        assert advisory(tool_case(), fine, old) == {}
    assert advisory(tool_case(), completion(tool_calls=[status]), old) == {
        "same_tools_as_baseline": "baseline called ['refund', 'status'], candidate called ['status']"
    }


def test_the_order_of_parallel_calls_hides_no_change() -> None:
    def calls(*amounts: int) -> Completion:
        return completion(tool_calls=[*(tool_call("refund", amount=amount) for amount in amounts), tool_call("status")])

    swapped = completion(tool_calls=list(reversed(calls(20, 5).tool_calls)))
    assert advisory(tool_case(), swapped, [calls(20, 5)]) == {}
    changed = completion(tool_calls=list(reversed(calls(20, 6).tool_calls)))
    assert advisory(tool_case(), changed, [calls(20, 5)]) == {"same_values_as_baseline": "refund[1].amount: 5 -> 6"}


def test_an_old_answer_that_was_cut_off_is_not_compared() -> None:
    case = tool_case("c").model_copy(update={"tools": [], "max_tokens": 5})
    cut_off = completion("Posit", outcome=Outcome.TRUNCATED)
    results = [
        result(completion("Positive"), role=Role.BASELINE),
        result(cut_off, role=Role.BASELINE),
        result(completion("Posit")),
    ]
    labels = [check for check in evaluate_all([case], results, []) if check.check == "same_label_as_baseline"]
    assert [label.passed for label in labels] == [False]


def test_values_in_json_and_tool_calls_are_compared() -> None:
    old = [completion('{"intent": "refund"}'), completion('{"intent": "complaint"}')]
    assert advisory(schema_case(), completion('{ "intent":"complaint" }'), old) == {}
    changed = {"same_values_as_baseline": 'intent: "refund" -> "other"'}
    assert advisory(schema_case(), completion('{"intent": "other"}'), old) == changed
    assert advisory(schema_case(), completion('{"intent": "other"}'), old, Role.BASELINE) == {}
    assert advisory(schema_case(), completion('{"intent": "other"}'), []) == {}

    called = [completion(tool_calls=[tool_call("lookup_order", order_id="A")])]
    other = completion(tool_calls=[tool_call("lookup_order", order_id="B")])
    assert advisory(tool_case(), other, called) == {"same_values_as_baseline": 'lookup_order.order_id: "A" -> "B"'}
    expected = tool_case(expected=[tool_call("lookup_order", order_id="B")])
    assert advisory(expected, other, called) == {}, "the user said what the right call is"


def test_json_that_only_the_prompt_asks_for_is_compared_as_well() -> None:
    case = tool_case().model_copy(update={"tools": []})
    old = [completion('{"intent": "refund"}')]
    assert advisory(case, completion('{"intent": "other"}'), old) == {
        "same_values_as_baseline": 'intent: "refund" -> "other"'
    }
    fenced = completion('```json\n{"intent": "refund"}\n```')
    [(name, problem)] = advisory(case, fenced, old).items()
    assert name == "json_valid" and "code fence" in problem
    assert advisory(case, fenced, [fenced]).keys() == {"json_valid"}, "the old model does it too: see the verdict"
    assert advisory(case, completion("Sorry?"), old).keys() == {"json_valid"}
    assert advisory(case, completion("12"), old) == {"same_values_as_baseline": 'answer: {"intent": "refund"} -> 12'}
    assert not outcomes(evaluate(case, result(completion("")), old, []))["answered"]
    assert "json_valid" not in outcomes(evaluate(case, result(completion("Sorry?")), [completion("Yes")], []))


def test_a_changed_label_shows_both_words() -> None:
    case = tool_case().model_copy(update={"tools": []})
    old = [completion("Positive"), completion("Mixed")]
    assert advisory(case, completion("positive"), old) == {"same_label_as_baseline": '"Positive" -> "positive"'}
    assert advisory(case, completion(" Positive\n"), old) == {}


@pytest.mark.parametrize("asked", [{"type": "json_object"}, None])
def test_a_bare_value_in_place_of_an_object_is_a_change(asked: dict[str, str] | None) -> None:
    case = tool_case().model_copy(update={"tools": [], "response_format": asked})
    old = [completion('{"total": 12}')]
    assert advisory(case, completion("12"), old) == {"same_values_as_baseline": 'answer: {"total": 12} -> 12'}


UNREADABLE = {
    r"^\\p{L}+$": {"pattern": r"^\p{L}+$"},
    "components": {"$ref": "#/components/schemas/Name"},
    "127.0.0.1": {"$ref": "http://127.0.0.1:9/name.json"},
    "win.ini": {"$ref": "file:///C:/Windows/win.ini"},
    "any": {"type": "any"},
}


@pytest.mark.parametrize("rule", UNREADABLE.values(), ids=UNREADABLE)
def test_a_schema_that_cannot_be_read_costs_one_check_and_not_the_run(rule: dict[str, str]) -> None:
    schema = {"type": "object", "properties": {"who": rule}}
    asked = schema_case().model_copy(update={"output_schema": schema})
    checks = evaluate(asked, result(completion('{"who": "Ana"}')), [], [])
    assert outcomes(checks) == {"json_valid": True, "schema_readable": False}
    case = tool_case()
    case.tools[0]["function"]["parameters"] = schema
    called = completion(tool_calls=[tool_call("lookup_order", who="Ana")])
    assert outcomes(evaluate(case, result(called), [], [])) == {
        "answered": True,
        "tool_calls_valid": True,
        "schema_readable": False,
    }
    unknown = completion(tool_calls=[tool_call("lookup_order", who="Ana"), tool_call("made_up")])
    assert outcomes(evaluate(case, result(unknown), [], []))["tool_calls_valid"] is False
    assert [blocking for name, blocking, _, _ in checks if name == "schema_readable"] == [False]


def test_a_schema_never_makes_shiftlock_download_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[object] = []
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **_: fetched.append(args))
    schema = {"type": "object", "properties": {"a": {"$ref": "http://example.test/a.json"}, "b": {"$ref": "file:///b"}}}
    case = schema_case().model_copy(update={"output_schema": schema})
    evaluate(case, result(completion('{"a": 1}')), [], [])
    evaluate(case, result(completion('{"b": 1}')), [], [])
    assert not fetched


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "lookup_order"}}])
def test_a_required_tool_call_must_be_made(choice: object) -> None:
    case = tool_case().model_copy(update={"tool_choice": choice})
    called = completion(tool_calls=[tool_call("lookup_order", order_id="A7")])
    assert outcomes(evaluate(case, result(called), [], []))["tool_calls_valid"] is True
    assert outcomes(evaluate(case, result(completion("Which order?")), [], []))["tool_calls_valid"] is False


def test_many_changes_are_cut_short() -> None:
    old, new = ({name: number for name in "abcdefgh"} for number in (1, 2))
    case = tool_case().model_copy(update={"tools": []})
    [detail] = advisory(case, completion(json.dumps(new)), [completion(json.dumps(old))]).values()
    assert detail == "a: 1 -> 2; b: 1 -> 2; c: 1 -> 2; d: 1 -> 2; e: 1 -> 2; and 3 more"


@pytest.mark.parametrize("asked", [{"type": "json_object"}, None])
def test_a_code_fence_that_is_gone_is_named(asked: dict[str, str] | None) -> None:
    """Code that cuts the JSON out of its fence finds nothing any more."""
    case = tool_case().model_copy(update={"tools": [], "response_format": asked})
    bare, fenced = completion('{"intent": "refund"}'), completion('```json\n{"intent": "refund"}\n```')
    [(name, detail)] = advisory(case, bare, [fenced] * 3).items()
    assert name == "code_fence_as_baseline" and "code fence" in detail
    for known in ([fenced, bare], [bare], [completion("Sorry?")], []):
        assert "code_fence_as_baseline" not in advisory(case, bare, known)
    assert "code_fence_as_baseline" not in advisory(case, fenced, [fenced])
    assert "code_fence_as_baseline" not in advisory(case, bare, [fenced], Role.BASELINE)
    call = tool_call("lookup_order", order_id="A-1")
    beside = completion(fenced.text, tool_calls=[call])
    assert advisory(tool_case(), completion(tool_calls=[call]), [beside]) == {}, "the app reads the call"


def test_a_code_fence_that_begins_in_another_way_is_named() -> None:
    """`text.split("```json")[1]` finds nothing after a bare fence, and `text.split("```")[1]` begins with "json"."""
    case = tool_case().model_copy(update={"tools": []})
    bare, named = (completion(start + '\n{"intent": "refund"}\n```') for start in ("```", "```json"))
    problems = [
        advisory(case, new, old).get("code_fence_as_baseline")
        for new, old in ((bare, [named, named]), (named, [bare]), (bare, [named, bare]), (named, [named]))
    ]
    told = "the old model began its code fence with {}, this one with {}"
    assert problems == [told.format("```json", "```"), told.format("```", "```json"), None, None]


BRACKETS = "[" * 100_000 + "]" * 100_000
STUCK = {
    "digits": '{"total": ' + "1" * 5000 + "}",
    "brackets": BRACKETS,
    "brackets in a code fence": f"```json\n{BRACKETS}\n```",
}


@pytest.mark.parametrize("asked", [None, {"type": "json_object"}])
@pytest.mark.parametrize("text", STUCK.values(), ids=STUCK)
def test_a_model_that_repeats_itself_fails_a_check_and_not_the_run(text: str, asked: dict[str, str] | None) -> None:
    case = TestCase(id="c", messages=[], response_format=asked)
    found = evaluate(case, result(completion(text)), [completion('{"total": 12}')], [])
    checks = {name: (passed, detail) for name, _, passed, detail in found}
    problem = "nested too deeply" if "[" in text else "a number with too many digits"
    assert checks["json_valid"] == (False, f"not JSON that can be read: {problem}")


def test_brackets_that_a_model_never_closes_fail_the_check_too() -> None:
    """Python 3.14 reads them to the end, older versions give up before."""
    found = evaluate(schema_case(), result(completion("[" * 100_000)), [], [])
    [(passed, detail)] = [(passed, detail) for name, _, passed, detail in found if name == "json_valid"]
    assert not passed and detail.startswith("not JSON")


def test_null_is_an_answer_that_a_schema_can_allow() -> None:
    allowed, other = {"type": ["object", "null"]}, {"type": "object"}
    for schema, passed in ((allowed, True), (other, False)):
        case = TestCase(id="c", messages=[], output_schema=schema)
        assert outcomes(evaluate(case, result(completion("null")), [], []))["schema_match"] is passed
    case = TestCase(id="c", messages=[], output_schema=allowed)
    assert not outcomes(evaluate(case, result(completion("none")), [], []))["schema_match"], "no JSON at all"


def whole_numbers(old: list[Completion], new: list[Completion]) -> dict[str, str]:
    """What the check says for each request, `a`, `b` and so on. It passes in silence."""
    names = "abc"[: len(old)]
    cases = [schema_case(name).model_copy(update={"output_schema": None, "response_format": None}) for name in names]
    sides = [(old, Role.BASELINE), (new, Role.CANDIDATE)]
    results = [
        result(answer, role).model_copy(update={"case_id": name})
        for answers, role in sides
        for name, answer in zip(names, answers, strict=True)
    ]
    checks = [check for check in evaluate_all(cases, results, []) if check.check == "whole_numbers_as_baseline"]
    assert not any(check.passed or check.blocking for check in checks)
    return {check.case_id: check.detail for check in checks}


def says(**values: object) -> Completion:
    return completion(json.dumps(values))


def test_a_whole_number_that_gets_decimals_is_named() -> None:
    """JavaScript doesn't mind. In Python, 2.0 is no place in a list, and a typed program can refuse the answer."""
    told = whole_numbers([says(price=48), says(price=12)], [says(price=48.0), says(price=12)])
    assert told == {"a": "price: 48.0, and the old model only wrote whole numbers there"}
    items = whole_numbers([says(items=[{"count": 2}, {"count": 3}])], [says(items=[{"count": 2.0}, {"count": 3.0}])])
    assert items == {"a": "items.count: 2.0, and the old model only wrote whole numbers there"}
    told = whole_numbers([completion("[1, 2]")], [completion("[1.0, 2.0]")])
    assert told == {"a": "the list: 1.0, and the old model only wrote whole numbers there"}


def test_each_tool_has_its_own_numbers() -> None:
    def calls(**numbers: float) -> Completion:
        return completion(tool_calls=[tool_call(name, amount=number) for name, number in numbers.items()])

    told = whole_numbers([calls(refund=7, charge=2.5)], [calls(refund=7.0, charge=2.0)])
    assert told == {"a": "refund.amount: 7.0, and the old model only wrote whole numbers there"}


def test_decimals_are_no_news_where_the_old_model_wrote_them_too() -> None:
    assert whole_numbers([says(price=48), says(price=12.5)], [says(price=48.0), says(price=12.5)]) == {}
    assert whole_numbers([says(price=48.0)], [says(price=48)]) == {}
    assert whole_numbers([says(is_new=True, name="A")], [says(is_new=True, name="A", price=5.0)]) == {}
    assert whole_numbers([says(price=48)], [says(price=48.5)]) == {}, "another value, so another check names it"
