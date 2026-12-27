"""What a model writes must never break the program that reads it."""

import json

import pytest

from shiftlock.checks import evaluate_all
from shiftlock.domain import MOST_LEVELS, CaseResult, Completion, Role, TestCase, ToolCall, UnreadableError, read_json
from tests.conftest import completion

LISTS, OBJECTS = ("[", "]"), ('{"a": ', "}")


def nested(levels: int, kind: tuple[str, str] = OBJECTS, value: int = 1) -> str:
    return kind[0] * levels + str(value) + kind[1] * levels


@pytest.mark.parametrize("kind", [LISTS, OBJECTS])
def test_json_that_nobody_could_compare_is_not_read(kind: tuple[str, str]) -> None:
    assert read_json(nested(MOST_LEVELS, kind)) == json.loads(nested(MOST_LEVELS, kind))
    for levels in (MOST_LEVELS + 1, 700, 100_000):
        with pytest.raises(UnreadableError, match=r"^nested too deeply$"):
            read_json(nested(levels, kind))


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("[1, NaN]", "NaN is not JSON"),
        ("-Infinity", "-Infinity is not JSON"),
        ("1" * 5000, "a number with too many digits"),
    ],
)
def test_other_text_that_only_some_programs_can_read(text: str, why: str) -> None:
    with pytest.raises(UnreadableError, match=f"^{why}$"):
        read_json(text)


def test_what_is_no_json_at_all_is_told_with_its_place() -> None:
    with pytest.raises(json.JSONDecodeError, match="char 4"):
        read_json("[1, ")
    assert read_json("[1, 2]".encode("utf-16")) == [1, 2]


@pytest.mark.parametrize("levels", [600, 2000])
def test_a_model_that_opens_and_closes_hundreds_of_brackets_does_not_end_the_run(levels: int) -> None:
    def answers(role: Role, answer: Completion) -> CaseResult:
        return CaseResult(case_id="c", sample=0, role=role, provider="openai", model=role, completion=answer)

    case = TestCase(id="c", messages=[], response_format={"type": "json_object"})
    for old in ('{"a": 1}', nested(levels, value=2)):
        results = [answers(Role.BASELINE, completion(old)), answers(Role.CANDIDATE, completion(nested(levels)))]
        [json_valid] = [
            check
            for check in evaluate_all([case], results, [])
            if check.check == "json_valid" and check.role is Role.CANDIDATE
        ]
        assert not json_valid.passed and json_valid.detail == "not JSON that can be read: nested too deeply"


def test_arguments_that_are_nested_too_deeply_are_no_arguments() -> None:
    for text, arguments in (
        ('{"order": 1}', {"order": 1}),
        ("", {}),
        (nested(MOST_LEVELS), json.loads(nested(MOST_LEVELS))),
        (nested(MOST_LEVELS + 1), None),
        ("[1]", None),
        ("{", None),
    ):
        call = ToolCall.read("refund", text)
        assert (call.name, call.arguments, call.raw_arguments) == ("refund", arguments, text)
