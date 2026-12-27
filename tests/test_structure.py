"""JSON answers that are built in another way: the app looks for its data where the old model always put it."""

import json
from typing import Any

import pytest

from shiftlock.checks import evaluate_all
from shiftlock.config import Thresholds
from shiftlock.domain import CaseResult, CheckResult, Completion, Decision, Role, TestCase, Verdict
from shiftlock.structure import json_inside
from shiftlock.verdict import decide
from tests.conftest import completion, tool_call

STRUCTURE = "same_structure_as_baseline"
JSON_MODE = {"type": "json_object"}
Answer = Any  # one try: an object or a list, or a text as it stands


def text(answer: Answer) -> str:
    return answer if isinstance(answer, str) else json.dumps(answer)


def compared(
    old: list[list[Answer]],
    new: list[list[Answer]],
    mode: dict[str, str] | None = JSON_MODE,
    prompt: str = "Look at this.",
    schema: dict[str, Any] | None = None,
) -> tuple[list[CheckResult], Verdict]:
    """`old` and `new` hold the tries of each request."""
    cases = [
        TestCase(
            id=f"r{number}",
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": f"No. {number}"}],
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
    assert faults(nothing, [[{"tags": []}] * 3] * 4).keys() == {"r0", "r1", "r2"}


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


def test_each_step_of_the_app_has_its_own_fields() -> None:
    """Two steps can share a field. Requests belong together if at least half of all their fields stand in both."""
    summaries = [[{"summary": "A long text about it.", "tags": ["a"], "language": "en"}] * 3 for _ in range(3)]
    scores = [[{"summary": "A long text about it.", "score": 5, "reason": "It fits well."}] * 3 for _ in range(3)]
    new = [[{"summary": "A long text about it.", "language": "en"}] * 3] * 3 + scores
    assert faults(summaries + scores, new) == {f"r{number}": "tags is missing" for number in range(3)}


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


GOOD = [[{"label": "spam", "why": "It sells pills."}] * 3 for _ in range(20)]
SLIP = {"kind": "spam"}


def test_a_single_slip_is_told_but_does_not_block() -> None:
    """The old model slips now and then as well, and the app lives with that."""
    once = [GOOD[0][0], GOOD[0][0], SLIP]
    _, verdict = compared(GOOD, [once, *GOOD[1:]])
    assert verdict.decision is Decision.CONDITIONAL
    assert f"1 advisory check(s) regressed: r0: {STRUCTURE}" in verdict.reasons
    assert compared(GOOD, [[SLIP] * 3, *GOOD[1:]])[1].decision is Decision.NO_GO, "all tries of a request"
    assert compared(GOOD, [*[once] * 6, *GOOD[6:]])[1].decision is Decision.CONDITIONAL, "one in ten"
    assert compared(GOOD, [*[once] * 7, *GOOD[7:]])[1].decision is Decision.NO_GO


@pytest.mark.parametrize("without", [{"label": "spam"}, {"label": "", "why": None}])
def test_a_field_that_is_gone_blocks_only_if_that_happens_often(without: dict[str, object]) -> None:
    """In one request there may have been nothing to say, or the old model made it up."""
    two, three = ([*[[without] * 3] * count, *GOOD[count:]] for count in (2, 3))
    _, verdict = compared(GOOD, two)
    assert verdict.decision is Decision.CONDITIONAL
    assert f"2 advisory check(s) regressed: r0: {STRUCTURE}, r1: {STRUCTURE}" in verdict.reasons
    assert compared(GOOD, three)[1].decision is Decision.NO_GO, "more than one in ten"


def test_what_happens_in_one_request_only_is_not_often() -> None:
    few = GOOD[:4]
    assert compared(few, [[{"label": "spam"}] * 3, *few[1:]])[1].decision is Decision.CONDITIONAL
    assert compared(few, [*[[{"label": "spam"}] * 3] * 2, *few[2:]])[1].decision is Decision.NO_GO
    single = [[{"label": "spam"}] for _ in range(5)]
    assert compared(single, [[SLIP], *single[1:]])[1].decision is Decision.CONDITIONAL
    assert compared(single, [[SLIP], [SLIP], *single[2:]])[1].decision is Decision.NO_GO


def test_the_slips_of_the_old_model_are_taken_off() -> None:
    once = [GOOD[0][0], GOOD[0][0], SLIP]
    old = [*[once] * 3, *GOOD[3:]]  # 3 of 60, and that is still one in twenty
    new = [*GOOD[:3], *[once] * 9, *GOOD[12:]]  # 9 of 60
    assert compared(old, new)[1].decision is Decision.CONDITIONAL
    assert compared(old, [*GOOD[:3], *[once] * 10, *GOOD[13:]])[1].decision is Decision.NO_GO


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


# What the request itself says


def test_a_field_that_nobody_asked_for_may_go() -> None:
    old = [[{"title": "News", "text": "It rains.", "language": "en"}] * 3 for _ in range(4)]
    asked = "Translate it. Return JSON with title and text."
    assert faults(old, [[{"title": "News", "text": "It rains."}] * 3] * 4, prompt=asked) == {}
    assert faults(old, [[{"title": "News"}] * 3] * 4, prompt=asked)["r0"] == "text is missing"
    learned = faults(old, [[{"title": "News", "text": "It rains."}] * 3] * 4, prompt="Translate it.")
    assert learned["r0"] == "language is missing", "a fine-tuned model knows its fields without being told"


ARTICLE = 'Return STRICT JSON: {"summary": "3 bullet summary", "skills": ["skill1", "skill2"]}'


def test_the_form_that_the_request_shows_is_no_fault() -> None:
    """Seen live: gpt-4o-mini wrote such a summary as a list in 67 of 72 tries, gpt-6-luna as the text that it shows."""
    old = [[{"summary": ["One.", "Two."], "skills": ["math"]}] * 3 for _ in range(4)]
    asked, other = {"summary": "One. Two.", "skills": ["math"]}, {"summary": ["One."], "skills": "math"}
    assert faults(old, [[asked] * 3] * 4, prompt=ARTICLE) == {}
    assert compared(old, [[asked] * 3] * 4, prompt=ARTICLE)[1].decision is Decision.CONDITIONAL
    assert faults(old, [[other] * 3] * 4, prompt=ARTICLE)["r0"] == "skills is a text instead of a list"
    assert faults(old, [[asked] * 3] * 4)["r0"] == "summary is a text instead of a list"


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
    assert {one.check for one in checks if not one.passed} == {"schema_match", "same_values_as_baseline"}, "told once"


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
