import json

import pytest

from shiftlock.domain import Completion, ToolCall
from shiftlock.values import compare_values, content_of, repeated_labels, same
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
        ({"why": None}, {"why": LONG}, [], True),
        ({}, {"why": LONG}, [], True),
        ({"why": 5}, {"why": LONG}, [f'why: 5 -> "{LONG[:36]}...'], False),
        ({"why": {"a": 1}}, {"why": LONG}, [f'why: {{"a": 1}} -> "{LONG[:36]}...'], False),
        ({"why": [{"a": 1}]}, {"why": [LONG]}, [f'why: [{{"a": 1}}] -> ["{LONG[:35]}...'], False),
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


def test_json_that_is_packed_into_a_text_is_a_change() -> None:
    old = {"label": "spam", "why": LONG}
    [change], other_wording = compare_values(json.dumps(old), [old])
    assert change.startswith("answer: {") and not other_wording
    assert compare_values(json.dumps(old), [old, LONG]) == ([], True), "the old model gave a text once, too"


BILLING, REFUNDS = "Billing and payment problems", "Refunds and returned goods"


def test_a_long_label_is_a_value_and_no_wording() -> None:
    old, new = {"tags": [BILLING], "why": LONG}, {"tags": [REFUNDS], "why": OTHER}
    assert compare_values(new, [old]) == ([], True)
    assert compare_values(new, [old], {("tags", BILLING)}) == ([f'tags: ["{BILLING}"] -> ["{REFUNDS}"]'], True)
    for elsewhere in (("why", BILLING), ("tags", OTHER)):
        assert compare_values(new, [old], {elsewhere}) == ([], True), "another place, another text"
    known = [f'tags: ["{BILLING}"] -> ["{REFUNDS}"]']
    assert compare_values(new, [old], {("tags", REFUNDS)}) == (known, True), "the old model gave it to other requests"
    listed = [{"topic": BILLING, "n": 1}], [{"topic": REFUNDS, "n": 1}]
    assert compare_values(listed[1], [listed[0]], {("topic", BILLING)})[0] == [f'[0].topic: "{BILLING}" -> "{REFUNDS}"']


def test_a_label_is_a_text_that_several_requests_got() -> None:
    def labels(*requests: list[Completion]) -> set[tuple[str, str]]:
        return repeated_labels(requests)

    topic = [completion(json.dumps({"mail": {"topic": BILLING}}))]
    call = [completion(tool_calls=[tool_call("open", about=BILLING)])]
    assert labels(topic, topic) == {("mail.topic", BILLING)}
    listed = [completion(json.dumps({"tags": ["new", BILLING]}))]
    assert labels(listed, listed) == {("tags", "new"), ("tags", BILLING)}
    assert labels(call, call) == {("open.about", BILLING)}
    assert labels([completion(BILLING)], [completion(f" {BILLING}\n")]) == {("", BILLING)}
    assert labels([completion(json.dumps([{"topic": BILLING}, {"topic": BILLING}]))]) == set(), "one request"
    assert labels(topic * 3, call) == set(), "one request, and another place"
    for sentence in (
        "Hello! How can I help you today?",
        "I am sorry, I can not help.",
        "a b c d\ne",
        "很抱歉。",
        "word " * 13,
    ):
        assert labels([completion(sentence)], [completion(sentence)]) == set(), sentence
