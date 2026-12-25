import pytest

from shiftlock.domain import Completion, ToolCall
from shiftlock.values import compare_values, content_of, same
from tests.conftest import completion, tool_call

LONG = "The customer wants the money back because the parcel came late."
OTHER = "A late parcel; asks for a refund."


@pytest.mark.parametrize(
    ("old", "new", "changed"),
    [
        ([{"a": "refund"}], {"a": "refund"}, []),
        ([{"a": "refund"}], {"a": "other"}, ['a: "refund" -> "other"']),
        ([{"a": "Positive"}], {"a": "positive"}, ['a: "Positive" -> "positive"']),
        ([{"a": 480}], {"a": 480.0}, []),
        ([{"a": 480}], {"a": "480"}, ['a: 480 -> "480"']),
        ([{"a": 1}], {"a": True}, ["a: 1 -> true"]),
        ([{"a": False}], {"a": 0}, ["a: false -> 0"]),
        ([{"a": {"b": 1}}], {"a": {"b": 2}}, ["a.b: 1 -> 2"]),
        ([{"a": 1}], {}, ["a: 1 -> (left out)"]),
        ([{}], {"a": None}, ["a: (left out) -> null"]),
        ([{"a": 1}, {"a": 2}], {"a": 2}, []),
        ([{"a": 1}, {"a": 2}], {"a": 3}, ["a: 1 -> 3"]),
        ([{"a": ["x", "y"]}], {"a": ["x", "y"]}, []),
        ([{"a": ["x", "y"]}], {"a": ["y", "x"]}, ['a: ["x", "y"] -> ["y", "x"]']),
        ([{"a": ["x", "y"]}], {"a": ["x"]}, ['a: ["x", "y"] -> ["x"]']),
        ([{"a": ["x", "y"]}], {"a": []}, ['a: ["x", "y"] -> []']),
        ([{"a": []}, {"a": ["x"]}], {}, ["a: [] -> (left out)"]),
        ([{}, {"a": 1}], {"a": 2}, ["a: 1 -> 2"]),
        ([{"a": {}}], {"a": {"b": 1}}, ["a.b: (left out) -> 1"]),
        ([{"a": {"b": 1}}], {"a": []}, ['a: {"b": 1} -> []']),
        ([[{"n": 1}, {"n": 2}]], [{"n": 1}, {"n": 3}], ["[1].n: 2 -> 3"]),
        ([[{"n": 1}, {"n": 2}]], [{"n": 1}], ['answer: [{"n": 1}, {"n": 2}] -> [{"n": 1}]']),
        ([{"a": [{"n": 1}]}, {"a": []}], {"a": [{"n": 2}]}, ["a[0].n: 1 -> 2"]),
        (["yes"], "no", ['answer: "yes" -> "no"']),
    ],
)
def test_short_values_are_compared_with_every_old_answer(old: list[object], new: object, changed: list[str]) -> None:
    assert compare_values(new, old) == (changed, False)


@pytest.mark.parametrize(
    ("old", "new", "changed", "other_wording"),
    [
        ({"why": LONG}, {"why": LONG}, [], False),
        ({"why": LONG}, {"why": OTHER}, [], True),
        ({"why": LONG}, {"why": "Refund"}, [], True),
        ({"why": "Refund"}, {"why": LONG}, [], True),
        ({"why": LONG, "a": 1}, {"why": OTHER, "a": 2}, ["a: 1 -> 2"], True),
        ({"why": "客户说包裹来晚了所以要求退款"}, {"why": "包裹迟到了客户希望把钱退回来"}, [], True),
        ({"label": "退款"}, {"label": "投诉"}, ['label: "退款" -> "投诉"'], False),
        ({"why": [LONG, "Late."]}, {"why": [OTHER]}, [], True),
        ({"why": [LONG]}, {"why": [OTHER, ""]}, [f'why: ["{LONG[:35]}... -> ["{OTHER}",...'], False),
        ({"why": LONG}, {"why": 5}, [f'why: "{LONG[:36]}... -> 5'], False),
    ],
)
def test_longer_texts_are_left_to_the_reader(old: object, new: object, changed: list[str], other_wording: bool) -> None:
    assert compare_values(new, [old]) == (changed, other_wording)


@pytest.mark.parametrize("nothing", [None, "", [], {}])
def test_a_text_that_went_empty_is_a_changed_value(nothing: object) -> None:
    changed, other_wording = compare_values({"why": nothing}, [{"why": LONG}])
    assert len(changed) == 1 and "why" in changed[0] and not other_wording


def test_a_long_value_is_cut_in_the_message() -> None:
    [line], _ = compare_values({"id": None}, [{"id": "x" * 500}])
    assert len(line) < 120 and "..." in line


def test_equal_means_equal_in_json() -> None:
    assert same({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]})
    assert not same([1], [1, 1])
    assert not same({"a": 1}, {"b": 1})
    assert not same(None, "")


def test_what_an_answer_holds() -> None:
    call = tool_call("lookup", order_id="A")
    later = tool_call("lookup", order_id="B")
    broken = ToolCall(name="lookup", arguments=None, raw_arguments="{")
    answers: list[tuple[Completion, object]] = [
        (completion('{"a": 1}'), ("json", {"a": 1})),
        (completion(" [1, 2]\n"), ("json", [1, 2])),
        (completion('```json\n{"a": 1}\n```'), ("json", {"a": 1})),
        (completion("Positive"), None),
        (completion("12"), None),
        (completion(""), None),
        (completion("Let me look.", tool_calls=[call]), (("lookup",), {"lookup": {"order_id": "A"}})),
        (
            completion(tool_calls=[later, call]),
            (("lookup", "lookup"), {"lookup": [{"order_id": "A"}, {"order_id": "B"}]}),
        ),
        (completion(tool_calls=[broken]), None),
    ]
    for answer, expected in answers:
        assert content_of(answer) == expected


def test_half_an_emoji_can_be_shown_and_saved() -> None:
    [line], _ = compare_values({"a": "\ud83d"}, [{"a": "x"}])
    assert line.encode()
