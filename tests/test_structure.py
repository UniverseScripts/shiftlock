"""JSON answers that are built in another way: the app looks for its data where the old model always put it."""

import html
import json
from collections.abc import Callable
from typing import Any

import pytest

from shiftlock.checks import evaluate_all
from shiftlock.config import Thresholds
from shiftlock.domain import CaseResult, CheckResult, Completion, Decision, Role, TestCase, Verdict
from shiftlock.structure import json_inside, layout_of, names_in
from shiftlock.verdict import decide
from tests.conftest import completion, tool_call

STRUCTURE = "same_structure_as_before"
JSON_MODE = {"type": "json_object"}
Answer = Any  # one try: an object or a list, or a text as it stands


def text(answer: Answer) -> str:
    return answer if isinstance(answer, str) else json.dumps(answer)


def compared(
    old: list[list[Answer]],
    new: list[list[Answer]],
    mode: dict[str, str] | None = JSON_MODE,
    prompt: str | list[str] = "Look at this.",
    schema: dict[str, Any] | None = None,
    user: str | list[str] = "No. {}",
) -> tuple[list[CheckResult], Verdict]:
    """`old` and `new` hold the tries of each request. `prompt`, `user`: of all requests, or one for each of them."""
    prompts, users = ([one] * len(old) if isinstance(one, str) else one for one in (prompt, user))
    cases = [
        TestCase(
            id=f"r{number}",
            messages=[
                {"role": "system", "content": prompts[number]},
                {"role": "user", "content": users[number].format(number)},
            ],
            response_format=mode,
            output_schema=schema,
        )
        for number in range(len(old))
    ]
    results = [
        CaseResult(case_id=case.id, sample=place, role=role, provider="fake", model=role.value, completion=answer)
        for role, requests in ((Role.BASELINE, old), (Role.CANDIDATE, new))
        for case, tries in zip(cases, requests, strict=True)
        for place, answer in enumerate(one if isinstance(one, Completion) else completion(text(one)) for one in tries)
    ]
    checks = evaluate_all(cases, results, [])
    return checks, decide(cases, results, checks, Thresholds(min_cases=2), samples_per_case=len(old[0]))


def faults(old: list[list[Answer]], new: list[list[Answer]], **more: Any) -> dict[str, str]:
    """What is wrong with the new answers, by request."""
    return {
        one.case_id: one.detail
        for one in compared(old, new, **more)[0]
        if one.check == STRUCTURE and one.role is Role.CANDIDATE and not one.passed
    }


def paper(number: int, **more: object) -> dict[str, object]:
    return {"id": number, "type": "article", "venue": None, "tags": ["chemistry"], "score": 85, **more}


OLD = [[{"papers": [paper(number), paper(number + 1)]}] * 3 for number in range(4)]
GOOD = [[{"label": "spam", "why": "It sells pills."}] * 3 for _ in range(20)]
SLIP = {"kind": "spam"}
PAPERS = {"papers": [paper(1)]}
SORRY = {"error": "I can't tell."}


def test_an_answer_that_holds_none_of_the_apps_data_is_a_no_go() -> None:
    """Seen live: in JSON mode, gpt-6-luna answered a prompt that asks for a JSON array like this in 61 of 66 tries."""
    sorry = {"error": "I can't provide the requested JSON array because the output must be a JSON object."}
    checks, verdict = compared(OLD, [[sorry] * 3] * 4)
    assert verdict.decision is Decision.NO_GO
    assert f"r0 failed 3 of 3 tries ({STRUCTURE})" in " ".join(verdict.reasons)
    assert {one.detail for one in checks if one.check == STRUCTURE and not one.passed} == {"papers is missing"}


@pytest.mark.parametrize(
    ("changed", "problem"),
    [
        ({"papers": [{"id": 1, "type": "article", "venue": None, "tags": ["x"]}]}, "papers.score is missing"),
        ({"papers": [paper(1), {"id": 2}]}, "papers.type, papers.tags, papers.score are missing"),
        ({"papers": [{"paper": 1}]}, "papers.id, papers.type, papers.tags, papers.score are missing"),
        ({"papers": [{"id": 1, "type": "article", "tags": None}, {"paper": 1}]}, "papers.id, papers.type, papers.tags"),
        ({"papers": paper(1)}, "papers is an object instead of a list"),
        ({"papers": "none"}, "papers is a text instead of a list"),
        ({"papers": None}, "papers is null instead of a list"),
        ({"papers": []}, "there is nothing in the answer"),
        ({"papers": [paper(1, tags="chemistry")]}, "papers.tags is a text instead of a list"),
        ({"papers": [paper(1, tags=None)]}, "papers.tags is null instead of a list"),
        ({"papers": [paper(1, type=["article"])]}, "papers.type is a list instead of a text"),
        ({"papers": [paper(1, score={"value": 85})]}, "papers.score is an object instead of a number"),
        ({"papers": ["Paper 1"]}, "papers holds a text instead of an object"),
        ([paper(1)], "the answer is a list instead of an object"),
        ({"result": {"papers": [paper(1)]}}, "papers is missing"),
        ({}, "papers is missing"),
    ],
)
def test_what_the_code_cannot_find_is_named(changed: Answer, problem: str) -> None:
    [(request, told)] = faults(OLD, [[changed] * 3, *OLD[1:]]).items()
    assert request == "r0" and told.startswith(problem)


@pytest.mark.parametrize(
    "changed",
    [
        {"papers": [paper(9, type="review", tags=["biology", "physics"], score=12)]},
        {"papers": [{"id": 1, "type": "article", "tags": ["x"], "score": 85}]},  # the old model left the venue empty
        {"papers": [paper(1, more="news")], "count": 1},
        {"papers": [paper(1, tags=[])]},  # another value: maybe there is nothing to find
        {"papers": [paper(1, score="85", type=None)]},
        {"papers": [paper(1, venue=["Nature"])]},  # the old model never said what stands there
        '```json\n{"papers": [{"id": 1, "type": "a", "venue": null, "tags": ["x"], "score": 85}]}\n```',
    ],
)
def test_other_values_are_no_other_structure(changed: Answer) -> None:
    assert faults(OLD, [[changed] * 3, *OLD[1:]]) == {}


def test_a_field_counts_only_if_the_old_model_never_left_it_out() -> None:
    old = [[{"name": "Ann", "phone": "123"}, {"name": "Ann", "phone": "123"}, {"name": "Ann"}]] + [
        [{"name": "Ben", "phone": "456"}] * 3 for _ in range(4)
    ]
    assert faults(old, [[{"name": "Ann"}] * 3] * 5) == {}
    assert faults(old, [[{"phone": "123"}] * 3] * 5) == {f"r{number}": "name is missing" for number in range(5)}


def test_one_slip_of_the_old_model_hides_no_field() -> None:
    old = [[GOOD[0][0], GOOD[0][0], {"label": "spam"}], *GOOD[:9]]  # 1 of 30
    assert faults(old, [[{"label": "spam"}] * 3] * 10) == {f"r{number}": "why is missing" for number in range(10)}


def test_a_field_that_is_hardly_ever_filled_does_not_save_an_answer() -> None:
    old = [[{"label": "spam", "note": note} for note in ("", "", "Sold twice.")] for _ in range(20)]
    assert compared(old, [[{"note": "Hm."}] * 3, *old[1:]])[1].decision is Decision.NO_GO


def test_a_field_that_was_empty_in_this_request_loses_nothing() -> None:
    old = [[{"name": "Ann", "phone": "123"}] * 3 for _ in range(3)] + [[{"name": "Ben", "phone": ""}] * 3]
    assert faults(old, [[{"name": "Ann"}] * 3] * 4) == {f"r{number}": "phone is missing" for number in range(3)}
    nothing = [[{"tags": ["a"]}] * 3 for _ in range(3)] + [[{"tags": []}] * 3]
    checks, verdict = compared(nothing, [[{"tags": []}] * 3] * 4)
    assert [name for name in verdict.regressions if STRUCTURE in name] == [f"r{n}: {STRUCTURE}" for n in range(3)]
    assert [one.role for one in checks if one.case_id == "r3" and not one.passed] == [Role.BASELINE] * 3 + [
        Role.CANDIDATE
    ] * 3


def test_a_field_that_was_empty_in_most_tries_loses_nothing() -> None:
    old = [[{"name": "Ann", "phone": phone} for phone in ("", "", "123")]]
    old += [[{"name": "Ben", "phone": phone} for phone in ("", "456", "456")]]
    old += [[{"name": "Cid", "phone": "789"}] * 3 for _ in range(4)]
    assert faults(old, [[{"name": "Ann"}] * 3] * 2 + old[2:]) == {"r1": "phone is missing"}


def test_null_instead_of_an_empty_list() -> None:
    """`for tag in answer["tags"]` copes with an empty list, but not with null."""
    old, new = ([[{"title": "News", "tags": ["a"] if n % 2 else no}] for n in range(20)] for no in ([], None))
    told = {f"r{n}": "tags is null instead of a list" for n in range(0, 20, 2)}
    assert faults(old, new) == told
    assert faults(old, new, prompt='Return {"title": null, "tags": ["one"]}.') == told
    for shown in (
        '["one"] or null',
        "null | string[]",
        '["one", "two"]  // null if there are none',
        '"a list or null"',
    ):
        assert faults(old, new, prompt=f'Return {{"title": "text", "tags": {shown}\n}}.') == {}
    for shown in (
        '["one"] (not null)',
        "string[], never null",
        "string[], no null",
        '["one"], "text": null',
        '["one"]}. Use null if there is no title.',
        '["one"]\nUse null if there is no title.',
    ):
        assert faults(old, new, prompt=f'Return {{"title": "text", "tags": {shown}\n}}.') == told
    left_out = [[{"title": "News"} | ({"tags": ["a"]} if n % 2 else {})] for n in range(20)]
    assert faults(left_out, new) == {}, "the code has to look whether it is there"


def test_null_as_an_example_allows_no_text() -> None:
    old, new = ([[{"title": "News", "tags": tags}]] * 5 for tags in (["a"], "a"))
    assert len(faults(old, new, prompt='Return {"title": "text", "tags": null}.')) == 5


def test_both_forms_that_the_old_model_used_are_fine() -> None:
    old = [[["a"], {"tags": ["a"]}, ["a"]]] + [[["b"]] * 3 for _ in range(4)]
    assert faults(old, [[{"tags": ["a"]}] * 3, *old[1:]], mode=None) == {}
    old = [[{"summary": "One."}] * 3] * 2 + [[{"summary": ["One.", "Two."]}] * 3] * 2
    assert faults(old, [[{"summary": ["One."]}] * 3] * 2 + [[{"summary": "One."}] * 3] * 2) == {}


def test_a_form_that_the_old_model_used_once_in_a_hundred_answers_is_not_known() -> None:
    slip = {"error": "Please try again."}
    old = [[{"label": "spam"}, {"label": "spam"}, slip]] + [[{"label": "spam"}] * 3 for _ in range(32)]
    new = [[slip] * 3 for _ in range(33)]
    assert faults(old, new) == {f"r{number}": "label is missing" for number in range(33)}
    old = [[{"tags": ["a"]}, {"tags": ["a"]}, {"tags": "a"}]] + [[{"tags": ["a"]}] * 3 for _ in range(32)]
    told = "tags is a text instead of a list"
    assert faults(old, [[{"tags": "a"}] * 3] * 33) == {f"r{number}": told for number in range(33)}


def test_one_answer_in_words_is_a_slip() -> None:
    label = {"label": "spam"}
    old = [[label, label, "I can't tell."], *[[label] * 3 for _ in range(29)]]
    assert len(faults(old, [["I can't tell."] * 3] * 30, mode=None)) == 30


@pytest.mark.parametrize("said", ["Yes.", ["Yes.", "Or no."]])
def test_nothing_of_what_the_request_got_is_left(said: Answer) -> None:
    """Other answers lack its fields too, but here the app found something in them."""
    answer, question = {"answer": said}, {"question": "Which one?"}
    others = [*[[question] * 3] * 8, *[[answer | question] * 3] * 8]
    told = {f"r{number}": "answer is missing" for number in range(8)}
    for tries in ([answer, answer, answer], [answer, answer, SORRY]):
        assert faults([*[tries] * 8, *others], [*[[question] * 3] * 8, *others]) == told


def test_a_part_that_only_two_requests_have() -> None:
    """Nobody can say then which of its fields are always there."""
    mail = {"label": "spam", "why": "It sells pills.", "topic": "health"}
    old = [*[[mail]] * 20, *[[{**mail, "order": {"id": 5}}]] * 2]
    assert faults(old, [*[[mail]] * 20, *[[{**mail, "order": {"number": 5}}]] * 2]) == {}


def test_other_names_where_the_old_list_was_empty() -> None:
    """None of the fields is always there, but the code finds nothing if all of them are gone."""
    papers = [*[{"title": "A", "doi": "1"}] * 14, *[{"title": "A"}] * 3, *[{"doi": "1"}] * 2]
    old = [[{"papers": [one]}] for one in papers]
    new = [*old, [{"papers": [{"name": "A"}]}]]
    assert faults([*old, [{"papers": []}]], new) == {"r19": "papers.title, papers.doi are missing"}


def test_an_app_that_never_gets_anything_misses_nothing() -> None:
    assert faults([[{"papers": []}]] * 5, [[{"papers": []}]] * 5) == {}


def test_the_fields_of_a_request_are_those_in_most_of_its_answers() -> None:
    answers = ({"a": 1, "b": 2}, {"a": 1}, {"a": 1, "c": 3})
    assert names_in([layout_of(one) for one in answers]) == {"a"}


def test_each_step_of_the_app_has_its_own_fields() -> None:
    """Two steps can share a field. Requests belong together if at least half of all their fields stand in both."""
    summaries = [[{"summary": "A long text about it.", "tags": ["a"], "language": "en"}] * 3 for _ in range(3)]
    scores = [[{"summary": "A long text about it.", "score": 5, "reason": "It fits well."}] * 3 for _ in range(3)]
    new = [[{"summary": "A long text about it.", "language": "en"}] * 3] * 3 + scores
    assert faults(summaries + scores, new) == {f"r{number}": "tags is missing" for number in range(3)}


# Requests that the old model answered in another form than the others


ANSWERS, QUESTIONS = ([[{name: "It says so."}] for _ in range(20)] for name in ("answer", "question"))
NAMES = [f"{first}{last}" for first in ("Ann", "Bo", "Cy", "Dee", "Eva", "Flo") for last in "abcdefghij"]
CUSTOMERS = [f"You help {name} to find papers about any topic. List them, the best ones first." for name in NAMES]
FOUND = [[PAPERS] for _ in range(60)]


@pytest.mark.parametrize("prompt", ["List the papers.", CUSTOMERS])
@pytest.mark.parametrize("count", [1, 2, 5, 15])
@pytest.mark.parametrize(
    "slip",
    [
        SORRY,
        {"status": "failed", "papers": []},
        {"papers": []},
        {"papers": "none"},
        {"papers": {"none": True}},
        "It is too long for me.",
    ],
)
def test_an_answer_where_the_old_model_had_none(slip: Answer, count: int, prompt: str | list[str]) -> None:
    """That is what the app waited for, and no field of the old answer is missed."""
    old = [*[[slip]] * count, *FOUND[count:]]
    mode = None if isinstance(slip, str) else JSON_MODE
    checks, verdict = compared(old, FOUND, prompt=prompt, mode=mode)
    assert not [one.detail for one in checks if one.check == STRUCTURE and one.role is Role.CANDIDATE and one.detail]
    assert verdict.decision is not Decision.NO_GO
    failed = {one.case_id for one in checks if one.check == STRUCTURE and not one.passed}
    assert failed == {f"r{number}" for number in range(count)}, "and it makes up for an answer that is worse"


@pytest.mark.parametrize("count", [1, 2, 5, 15])
@pytest.mark.parametrize("tries", [1, 3])
@pytest.mark.parametrize(
    "slip",
    [
        {"status": "failed", "label": None, "summary": None, "tags": None},
        {"error": "I can't tell.", "reason": "It is too short.", "label": "", "summary": "", "tags": []},
        {"label": None, "summary": None, "tags": None},
    ],
)
def test_all_fields_were_there_but_the_old_model_left_them_empty(slip: Answer, tries: int, count: int) -> None:
    whole = {"label": "spam", "summary": "A long text about it.", "tags": ["a"]}
    old = [*[[slip] * tries] * count, *[[whole] * tries] * (60 - count)]
    checks, verdict = compared(old, [[whole] * tries] * 60)
    assert not [one.detail for one in checks if one.check == STRUCTURE and one.role is Role.CANDIDATE and one.detail]
    assert verdict.decision is not Decision.NO_GO
    failed = {one.case_id for one in checks if one.check == STRUCTURE and not one.passed}
    assert failed == {f"r{number}" for number in range(count)}


@pytest.mark.parametrize(
    ("whole", "slip"),
    [
        ({"result": {"label": "spam", "why": "It sells pills."}}, {"result": {"error": "I can't tell."}}),
        (PAPERS, {"papers": [{"error": "I can't tell."}]}),
        (["chemistry", "physics"], SORRY),
        ({"scores": [[1, 2], [3, 4]]}, SORRY),
    ],
)
def test_an_excuse_deeper_in_the_answer_and_answers_without_fields(whole: Answer, slip: Answer) -> None:
    old = [*[[slip]] * 5, *[[whole]] * 55]
    checks, verdict = compared(old, [[whole]] * 60, mode=None)
    assert not [one.detail for one in checks if one.check == STRUCTURE and one.role is Role.CANDIDATE and one.detail]
    assert verdict.decision is not Decision.NO_GO


def test_what_makes_up_for_nothing() -> None:
    """Answers that got better count only in their step, and only if the old ones were none."""
    before = [*ANSWERS, *ANSWERS[:10]]
    lost = [*[[SORRY]] * 4, *before[4:]]
    both = [[{**question, **answer}] for [question], [answer] in zip(QUESTIONS, ANSWERS, strict=True)]
    assert compared([*before, *QUESTIONS], [*lost, *both])[1].decision is Decision.NO_GO, "4 of 30, not of 50"
    words, prompts = [["I need the whole mail."]] * 20, ["Answer it."] * 30 + ["Say in a few words what is new."] * 20
    old, new = [*before, *words], [*lost, *ANSWERS]
    assert compared(old, new, mode=None, prompt=prompts)[1].decision is Decision.NO_GO, "another step"


def test_one_empty_try_does_not_change_what_a_request_is_about() -> None:
    [[question], *_], [[answer], *_] = QUESTIONS, ANSWERS
    old = [[answer, answer, {"answer": ""}], *[[answer] * 3] * 9, *[[question] * 3] * 5]
    assert faults(old, [[question] * 3, *old[1:]]) == {"r0": "answer is missing"}


def test_an_incomplete_answer_is_not_what_the_others_got() -> None:
    """The app may know the excuse and leave the request out. With half an answer, it goes on and fails."""
    [whole, *_] = GOOD[0]
    old, new = ([*[[one]] * 5, *[[whole]] * 55] for one in (SORRY, {"label": "spam"}))
    assert len(faults(old, new)) == 5
    assert compared(old, new)[1].decision is Decision.NO_GO


def test_one_good_try_is_better_than_none() -> None:
    never, once, always = ([tries] * 5 for tries in ([SORRY] * 3, [PAPERS, SORRY, SORRY], [PAPERS] * 3))
    checks, verdict = compared([*never, *always * 11], [*once, *always * 11])
    assert not [name for name in verdict.regressions + verdict.advisory_regressions if STRUCTURE in name]
    failed = [one.role for one in checks if one.check == STRUCTURE and not one.passed]
    assert (failed.count(Role.BASELINE), failed.count(Role.CANDIDATE)) == (15, 10)


def test_a_field_that_only_some_requests_have_is_missed_if_nothing_else_came() -> None:
    whole = {"answer": "It is on its way.", "refund": None}
    refund = {"answer": None, "refund": {"order": "A-1", "amount": 5}}
    old = [*[[refund]] * 10, *[[whole]] * 50]
    told = faults(old, [*[[{"answer": None, "refund": None}]] * 10, *[[whole]] * 50])
    assert len(told) == 10


@pytest.mark.parametrize("slip", [SORRY, {"status": "failed", "papers": []}, {"papers": "none"}])
@pytest.mark.parametrize("once", [0, 10])
def test_two_slips_in_three_tries_are_no_other_kind_of_answer(slip: Answer, once: int) -> None:
    whole = [[PAPERS] * 3 for _ in range(60)]
    old = [*[[slip, PAPERS, slip]] * 4, *[[PAPERS, slip, PAPERS]] * once, *whole[4 + once :]]
    checks, verdict = compared(old, whole)
    assert not [one.detail for one in checks if one.check == STRUCTURE and one.role is Role.CANDIDATE and one.detail]
    assert verdict.decision is not Decision.NO_GO


def test_an_answer_of_a_rarer_kind_is_no_excuse() -> None:
    """The app may know it. But now it finds its papers in 6 of 60 requests."""
    old = [*[[SORRY]] * 6, *FOUND[6:]]
    checks, verdict = compared(old, [[SORRY]] * 60)
    assert verdict.decision is Decision.NO_GO
    assert {one.detail for one in checks if one.check == STRUCTURE and not one.passed} == {"papers is missing"}


def test_two_kinds_of_answers_that_take_turns() -> None:
    old = [*ANSWERS, *QUESTIONS[:10]]
    told = faults(old, [[SORRY]] * 30)
    assert (told["r0"], told["r29"]) == ("answer is missing", "question is missing")
    five_questions = [*QUESTIONS[:5], *ANSWERS[:15]]
    assert compared(old, [*five_questions, *QUESTIONS[:10]])[1].decision is Decision.NO_GO
    even = [*five_questions, *ANSWERS[:3], *QUESTIONS[:7]]
    assert compared(old, even)[1].decision is Decision.CONDITIONAL, "5 of 23 instead of 3"
    half = [*ANSWERS[:10], *QUESTIONS[:10]]
    turned = [*QUESTIONS[:2], *ANSWERS[:10], *QUESTIONS[:8]]
    assert compared(half, turned)[1].decision is Decision.CONDITIONAL, "2 in each direction"
    assert len(faults(half, turned)) == 2, "one direction is worse, the other one is better"


def test_a_form_that_belongs_to_other_instructions() -> None:
    old, new = [*ANSWERS, *QUESTIONS], [*QUESTIONS, *ANSWERS]
    assert len(faults(old, new, prompt=["Answer it."] * 20 + ["Ask back."] * 20)) == 40
    users = [f"{task} what the customer wants to know from us in this mail: {{}}" for task in ("Answer", "Ask back")]
    assert len(faults(old, new, user=[users[0]] * 20 + [users[1]] * 20)) == 40
    tasks = ["Tell {} in one short answer what is right."] * 30 + ["If the question of {} isn't clear, ask back."] * 20
    prompts = [task.format(name) for task, name in zip(tasks, NAMES, strict=False)]
    old, new = [*ANSWERS, *ANSWERS[:10], *QUESTIONS], [*ANSWERS, *ANSWERS, *QUESTIONS[:10]]
    assert faults(old, new, prompt=prompts) == {f"r{number}": "question is missing" for number in range(30, 40)}


def test_a_form_with_fewer_fields_is_no_excuse() -> None:
    more = [[{"summary": "A long text.", "tags": ["a"], "language": "en"}] for _ in range(10)]
    old = [*more, *[[{"summary": "A long text."}] for _ in range(20)]]
    told = faults(old, [*[[{"summary": "A long text."}]] * 10, *old[10:]])
    assert told == {f"r{number}": "tags, language are missing" for number in range(10)}


def test_answers_with_nothing_in_them_even_out() -> None:
    found, nothing = [PAPERS], [{"papers": []}]
    for most, least in ((50, 10), (20, 40)):
        old = [*[found] * most, *[nothing] * least]
        one_in_ten = most // 10
        worse = [*[nothing] * one_in_ten, *[found] * (most - one_in_ten), *[nothing] * least]
        assert compared(old, worse)[1].decision is Decision.CONDITIONAL
        worse[one_in_ten] = nothing
        assert compared(old, worse)[1].decision is Decision.NO_GO
        worse[most] = found
        assert compared(old, worse)[1].decision is Decision.CONDITIONAL, "one more and one less"


@pytest.mark.parametrize("more", [{}, {"status": "failed"}, {"error": "I can't tell.", "note": None}])
def test_a_reason_next_to_nothing_is_nothing(more: dict[str, Any]) -> None:
    nothing = {"papers": [], **more}
    checks, verdict = compared(FOUND, [[nothing]] * 60)
    assert verdict.decision is Decision.NO_GO
    assert {one.detail for one in checks if one.check == STRUCTURE and not one.passed} == {
        "there is nothing in the answer"
    }
    old = [*[[nothing]] * 10, *FOUND[10:]]
    assert compared(old, [[nothing]] * 60)[1].decision is Decision.NO_GO, "the app knows it, but not from all"
    assert compared(old, [*[[nothing]] * 13, *FOUND[13:]])[1].decision is Decision.CONDITIONAL


def test_a_reason_in_a_field_that_was_always_empty_is_nothing() -> None:
    old, new = (
        [[{"papers": papers, "error": no}]] * 60 for papers, no in ((PAPERS["papers"], None), ([], "Too long."))
    )
    assert compared(old, new)[1].decision is Decision.NO_GO


def test_what_the_app_reads_is_not_nothing() -> None:
    """Not everything has to be there, and a status that always stands there is something that the app reads."""
    contact = {"name": "Ann", "email": "ann@shop.example", "phone": None}
    old = [[{**contact, "phone": "5"} if number % 3 == 0 else contact] for number in range(60)]
    only_phone = {"name": None, "email": None, "phone": "5"}
    assert not faults(old, [[only_phone]] * 60)
    status = [[{"status": "ok", **PAPERS}] for _ in range(60)]
    assert not faults(status, [[{"status": "none fits", "papers": []}]] * 60)


def test_a_step_that_answers_in_words_is_another_step() -> None:
    """Old and new answers without JSON say nothing about the requests in which there always was some."""
    label, words = [{"label": "spam"}], ["I need the whole mail."]
    old = [*[label] * 20, *[words] * 20]
    told = faults(old, [*[words] * 3, *[label] * 17, *[words] * 20], mode=None)
    assert told == {f"r{number}": "no JSON in the answer" for number in range(3)}
    checks, verdict = compared(old, [*[words] * 3, *[label] * 17, *[words] * 20], mode=None)
    assert verdict.decision is Decision.NO_GO
    assert {one.case_id for one in checks if one.check == STRUCTURE} == {f"r{number}" for number in range(20)}


def test_only_requests_that_got_worse_make_it_often() -> None:
    old = [[SLIP], *[[GOOD[0][0]] for _ in range(5)]]
    one_more = [[SLIP], [SLIP], *old[2:]]
    assert compared(old, one_more)[1].decision is Decision.CONDITIONAL


def test_names_that_differ_from_request_to_request_are_data() -> None:
    old = [[{f"a{number}": "yes", f"b{number}": "no"}] * 3 for number in range(6)]
    assert faults(old, [[{f"a{number}": "yes"}] * 3 for number in range(6)]) == {}
    assert faults(old, [[{"other": "yes"}] * 3 for number in range(6)]) == {}
    old = [[{"language": "en", "words": {f"word{number}": ["a"]}}] * 3 for number in range(6)]
    assert faults(old, [[{"language": "en", "words": {"other": ["a"]}}] * 3] * 6) == {}
    assert faults(old, [[{"language": "en", "words": {f"word{number}": "a"}}] * 3 for number in range(6)]) == {}


def test_parts_of_different_kinds_in_one_list() -> None:
    """Only what all of them have counts, and the code has to live with parts that hold something else."""
    picture, words = {"kind": "picture", "url": "a.png"}, {"kind": "text", "text": "Hello"}
    old = [[[words, picture]] * 3, *[[[words]] * 3 for _ in range(4)]]
    assert faults(old, [[[picture, words]] * 3, *old[1:]], mode=None) == {}
    assert faults(old, [old[0], [[{"kind": "text"}]] * 3, *old[2:]], mode=None) == {}
    assert faults(old, [old[0], [[{"sort": "text"}]] * 3, *old[2:]], mode=None) == {"r1": "kind, text are missing"}


def test_two_requests_are_too_few_to_know_the_structure() -> None:
    assert faults(OLD[:2], [[{"error": "no"}] * 3] * 2) == {}
    assert len(faults(OLD[:3], [[{"error": "no"}] * 3] * 3)) == 3


def test_a_single_slip_is_told_but_does_not_block() -> None:
    """The old model slips now and then as well, and the app lives with that."""
    once = [GOOD[0][0], GOOD[0][0], SLIP]
    _, verdict = compared(GOOD, [once, *GOOD[1:]])
    assert verdict.decision is Decision.CONDITIONAL
    assert f"1 advisory check failed more often: r0: {STRUCTURE}" in verdict.reasons
    assert compared(GOOD, [[SLIP] * 3, *GOOD[1:]])[1].decision is Decision.NO_GO, "all tries of a request"
    assert compared(GOOD, [*[once] * 6, *GOOD[6:]])[1].decision is Decision.CONDITIONAL, "one in ten"
    assert compared(GOOD, [*[once] * 7, *GOOD[7:]])[1].decision is Decision.NO_GO


@pytest.mark.parametrize("without", [{"label": "spam"}, {"label": "", "why": None}])
def test_a_field_that_is_gone_blocks_only_if_that_happens_often(without: dict[str, object]) -> None:
    """In one request there may have been nothing to say, or the old model made it up."""
    two, three = ([*[[without] * 3] * count, *GOOD[count:]] for count in (2, 3))
    _, verdict = compared(GOOD, two)
    assert verdict.decision is Decision.CONDITIONAL
    assert f"2 advisory checks failed more often: r0: {STRUCTURE}, r1: {STRUCTURE}" in verdict.reasons
    assert compared(GOOD, three)[1].decision is Decision.NO_GO, "more than one in ten"


def test_what_happens_in_one_request_only_is_not_often() -> None:
    few = GOOD[:4]
    assert compared(few, [[{"label": "spam"}] * 3, *few[1:]])[1].decision is Decision.CONDITIONAL
    assert compared(few, [*[[{"label": "spam"}] * 3] * 2, *few[2:]])[1].decision is Decision.NO_GO
    once = [GOOD[0][0], GOOD[0][0], {"label": "spam"}]
    assert compared(GOOD[:6], [once, once, *GOOD[2:6]])[1].decision is Decision.NO_GO, "2 of 18 tries, in 2 requests"
    single = [[{"label": "spam"}] for _ in range(5)]
    assert compared(single, [[SLIP], *single[1:]])[1].decision is Decision.CONDITIONAL
    assert compared(single, [[SLIP], [SLIP], *single[2:]])[1].decision is Decision.NO_GO


def test_the_slips_of_the_old_model_are_taken_off() -> None:
    once = [GOOD[0][0], GOOD[0][0], SLIP]
    old = [*[once] * 3, *GOOD[3:]]  # 3 of 60, and that is still one in twenty
    new = [*GOOD[:3], *[once] * 9, *GOOD[12:]]  # 9 of 60
    assert compared(old, new)[1].decision is Decision.CONDITIONAL
    assert compared(old, [*GOOD[:3], *[once] * 10, *GOOD[13:]])[1].decision is Decision.NO_GO


@pytest.mark.parametrize(
    ("whole", "slip", "prompt"),
    [
        (GOOD[0][0], {"label": "spam"}, "Look at this."),
        (GOOD[0][0], SLIP, "Look at this."),
        ({"label": "spam", "tags": ["a"]}, {"label": "spam", "tags": None}, "Look at this."),
        (PAPERS, {"papers": []}, "Look at this."),
        (PAPERS, SORRY, "Look at this."),
        (PAPERS, SORRY, 'If you can\'t, return {"error": "why"}.'),
    ],
)
def test_the_slips_of_two_equal_models_even_out(whole: Answer, slip: Answer, prompt: str) -> None:
    """With one try for each request, nothing in the old answer to the same request says what is missing there."""

    def slips(*numbers: int) -> list[list[Answer]]:
        return [[slip if number in numbers else whole] for number in range(60)]

    old = slips(0, 1, 2)
    assert compared(old, slips(*range(10, 19)), prompt=prompt)[1].decision is Decision.CONDITIONAL, "15 less 5 in 100"
    assert compared(old, slips(*range(10, 20)), prompt=prompt)[1].decision is Decision.NO_GO
    same = compared(old, slips(0, 1, 2), prompt=prompt)[1]
    assert not [name for name in same.regressions + same.advisory_regressions if STRUCTURE in name]


def test_an_old_answer_that_slipped_the_same_way_is_no_regression() -> None:
    once = [GOOD[0][0], GOOD[0][0], SLIP]
    checks, verdict = compared([once, *GOOD[1:]], [once, *GOOD[1:]])
    assert [one.role for one in checks if one.check == STRUCTURE and not one.passed] == [Role.BASELINE, Role.CANDIDATE]
    assert not [name for name in verdict.regressions + verdict.advisory_regressions if STRUCTURE in name]


def test_a_text_without_any_json_is_a_no_go_if_the_old_model_always_gave_some() -> None:
    checks, verdict = compared(GOOD, [["I can't tell from this text."] * 3] * 20, mode=None)
    assert verdict.decision is Decision.NO_GO
    assert {one.detail for one in checks if one.check == STRUCTURE and not one.passed} == {"no JSON in the answer"}
    one_request = [["I can't tell from this text."] * 3, *GOOD[1:]]
    assert compared(GOOD, one_request, mode=None)[1].decision is Decision.NO_GO


def test_a_number_in_brackets_is_no_json() -> None:
    assert faults([["Read more in [1]."] * 3] * 4, [["Read more in the paper."] * 3] * 4, mode=None) == {}


@pytest.mark.parametrize("words", ["Here you go: {}", "```json\n{}\n```\nAnything else?", "{} [1]"])
def test_json_between_other_words_is_looked_at_as_well(words: str) -> None:
    """Some code cuts the JSON out of the answer, so only "json_valid" warns. What is inside has to fit all the same."""
    old = [[{"label": "spam"}] * 3 for _ in range(4)]
    good, bad = (words.replace("{}", json.dumps(value)) for value in ({"label": "spam"}, SLIP))
    assert faults(old, [[good] * 3] * 4, mode=None) == {}
    assert compared(old, [[good] * 3] * 4, mode=None)[1].decision is Decision.CONDITIONAL
    assert faults(old, [[bad] * 3] * 4, mode=None) == {f"r{number}": "label is missing" for number in range(4)}


def test_a_step_that_also_answers_in_words_may_do_so() -> None:
    old = [[{"label": "spam"}, "I need the whole mail.", {"label": "spam"}] for _ in range(4)]
    assert faults(old, [["Send me the whole mail, please."] * 3] * 4, mode=None) == {}


def test_a_tool_call_has_a_check_of_its_own() -> None:
    call = completion(tool_calls=[tool_call("set_label", label="spam")])
    assert faults(GOOD, [[call] * 3] * 20, mode=None) == {}
    old = [[{"label": "spam"}, call, {"label": "spam"}] for _ in range(4)]
    told = {f"r{number}": "no JSON in the answer" for number in range(4)}
    assert faults(old, [["It is spam."] * 3] * 4, mode=None) == told, "apart from the calls, it always was JSON"
    old = [*[[call]] * 5, *[[GOOD[0][0]]] * 15]
    assert faults(old, [*[[{"label": "spam"}]] * 5, *old[5:]], mode=None) == {}, "there was no answer to compare"
    new = [*old[5:10], *[[SLIP]] * 2, *old[7:]]
    assert compared(old, new, mode=None)[1].decision is Decision.NO_GO, "2 of 15, not of 20"


# What the request itself says


def test_a_field_that_nobody_asked_for_may_go() -> None:
    old = [[{"title": "News", "text": "It rains.", "language": "en"}] * 3 for _ in range(4)]
    asked = "Translate it. Return JSON with title and text."
    assert faults(old, [[{"title": "News", "text": "It rains."}] * 3] * 4, prompt=asked) == {}
    assert faults(old, [[{"title": "News"}] * 3] * 4, prompt=asked)["r0"] == "text is missing"
    learned = faults(old, [[{"title": "News", "text": "It rains."}] * 3] * 4, prompt="Translate it.")
    assert learned["r0"] == "language is missing", "a fine-tuned model knows its fields without being told"
    old, new = ([[{"title": "News", **more}]] * 4 for more in ({"id": 5}, {}))
    assert faults(old, new, prompt="Give the title of the article.") == {}
    assert faults(old, new, prompt="Give the Title, and consider the idea.") == {}, "that names no id"
    assert len(faults(old, new, prompt="Give the title and the ID.")) == 4


WRITTEN: list[Callable[[str], str]] = [
    lambda task: json.dumps({"task": task}),
    lambda task: json.dumps({"payload": json.dumps({"task": task})}),
    lambda task: json.dumps({"task": task}, ensure_ascii=False).replace("/", "\\/"),
    lambda task: html.escape(task).encode("ascii", "xmlcharrefreplace").decode(),
]


@pytest.mark.parametrize("written", WRITTEN)
def test_a_prompt_with_codes_in_it_asks_for_the_same_fields(written: Callable[[str], str]) -> None:
    """In JSON a new line is the code \\n: "...\\nsummary" doesn't ask for a "nsummary"."""
    whole = {"title": "News", "summary": "It rains.", "\u00fcberblick": "Rain", "in/out": "in"}
    task = 'Return JSON with title.\nsummary: "one sentence"\n\u00fcberblick: one word\nin/out: "in" or "out"'
    for name in ("summary", "\u00fcberblick", "in/out"):
        without = {field: value for field, value in whole.items() if field != name}
        found = faults([[whole] * 3] * 4, [[without] * 3] * 4, prompt=written(task))
        assert found.get("r0") == f"{name} is missing", name


ARTICLE = 'Return STRICT JSON: {"summary": "3 bullet summary", "skills": ["skill1", "skill2"]}'


def test_the_form_that_the_request_shows_is_no_fault() -> None:
    """Seen live: gpt-4o-mini wrote such a summary as a list in 67 of 72 tries, gpt-6-luna as the text that it shows."""
    old = [[{"summary": ["One.", "Two."], "skills": ["math"]}] * 3 for _ in range(4)]
    asked, other = {"summary": "One. Two.", "skills": ["math"]}, {"summary": ["One."], "skills": "math"}
    assert faults(old, [[asked] * 3] * 4, prompt=ARTICLE) == {}
    assert compared(old, [[asked] * 3] * 4, prompt=ARTICLE)[1].decision is Decision.CONDITIONAL
    assert faults(old, [[other] * 3] * 4, prompt=ARTICLE)["r0"] == "skills is a text instead of a list"
    assert faults(old, [[asked] * 3] * 4)["r0"] == "summary is a text instead of a list"
    for written in WRITTEN:
        assert faults(old, [[asked] * 3] * 4, prompt=written(ARTICLE)) == {}


@pytest.mark.parametrize(
    ("shown", "a_text_is_fine"),
    [
        ('"tags": "comma separated"', True),
        ('"tags": "<the tags>"', True),
        ('"tags": "list of tags"', False),
        ('"tags": "Array<string>"', False),
        ('"tags": string[]', False),
        ('"tags": [...]', False),
        ('"tags": []', False),
        ('"tags":', False),
        ('"tags": "a, b" and later "tags": ["a", "b"]', False),  # the first can be the data that the app sends
        ('"other tags": "a, b"', False),
    ],
)
def test_how_a_request_shows_the_form(shown: str, a_text_is_fine: bool) -> None:
    old = [[{"tags": ["a", "b"], "id": 1}] * 3 for _ in range(4)]
    assert (faults(old, [[{"tags": "a, b", "id": 1}] * 3] * 4, prompt=shown) == {}) is a_text_is_fine


@pytest.mark.parametrize(
    ("shown", "fine"),
    [('{"parts": [{"id": 1}]}', True), ('{"parts": ["one"]}', False), ('{"parts": [{"id": 1}], "x": 1}', True)],
)
def test_what_a_list_holds_can_be_shown_too(shown: str, fine: bool) -> None:
    old = [[{"parts": ["one", "two"]}] * 3 for _ in range(4)]
    found = faults(old, [[{"parts": [{"id": 1}]}] * 3] * 4, prompt=shown)
    assert found == ({} if fine else {f"r{number}": "parts holds an object instead of a text" for number in range(4)})


@pytest.mark.parametrize(
    ("asked", "fine"),
    [
        ("Return a JSON array.", True),
        ("Return an array of objects.", True),
        ("Return a JSON object.", False),
        ("Here is a list of mails. Return JSON.", False),
        ("Return a JSON array in a JSON object.", False),
    ],
)
def test_the_whole_answer_can_be_shown_as_well(asked: str, fine: bool) -> None:
    found = faults(OLD, [[[paper(1)]] * 3] * 4, mode=None, prompt=asked)
    assert found == ({} if fine else {f"r{number}": "the answer is a list instead of an object" for number in range(4)})


def test_a_schema_says_itself_what_may_be_missing() -> None:
    texts = {name: {"type": "string"} for name in ("name", "phone", "error")}
    schema = {"type": "object", "properties": texts}
    old = [[{"name": "Ann", "phone": "123"}] * 3 for _ in range(4)]
    assert faults(old, [[{"name": "Ann"}] * 3] * 4, mode=None, schema=schema) == {}
    for nothing in ({"error": "I can't."}, {}):
        found = faults(old, [[nothing] * 3] * 4, mode=None, schema=schema)
        assert found == {f"r{number}": "name, phone are missing" for number in range(4)}
    either = {"type": "object", "properties": {"name": {"type": ["array", "string"]}}}
    assert faults([[{"name": ["Ann"]}] * 3] * 4, [[{"name": "Ann"}] * 3] * 4, mode=None, schema=either) == {}
    strict = {**schema, "required": ["name", "phone"]}
    checks, _ = compared(old, [[{"error": "I can't."}] * 3] * 4, mode=None, schema=strict)
    assert {one.check for one in checks if not one.passed} == {"schema_match", "same_values_as_before"}, "told once"


@pytest.mark.parametrize(
    ("words", "value"),
    [
        ('Sure: {"a": [1, 2]} Done.', {"a": [1, 2]}),
        ('As in [1]: {"a": {"b": 1}}', {"a": {"b": 1}}),
        ("Nothing {at all} here [see above]", None),
        ('{"a": 1', None),
        ('{"a": NaN}', None),
        ("", None),
        pytest.param("[ " * 99 + '{"a": 1}', {"a": 1}, id="after 99 brackets"),
        pytest.param("[ " * 100 + '{"a": 1}', None, id="after 100 brackets"),  # each try takes time
        pytest.param("[" * 200_000, None, id="many ["),
        pytest.param("{" * 200_000, None, id="many {"),
    ],
)
def test_the_longest_json_in_a_text(words: str, value: object) -> None:
    assert json_inside(words) == value
