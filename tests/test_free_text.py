"""Answers without a format: a program can't judge the wording, but it must not call that a go."""

import html
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from shiftlock import compare
from shiftlock.checks import accept_usual_cut_offs
from shiftlock.domain import CaseResult, Completion, Outcome, Role, TestCase, ToolCall
from shiftlock.errors import ExitCode
from shiftlock.suite import save_suite
from tests.conftest import LOOKUP_TOOL, FakeProvider, completion, tool_call
from tests.test_answers import CONFIG, PRICES, invoke, request

LETTER = "Dear Ana, here is your refund."
Run = Callable[..., Result]


def text(case_id: str, **fields: object) -> TestCase:
    return request(case_id, response_format=None, output_schema=None, **fields)


@pytest.fixture
def run(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    """Compare with fixed answers. A dict gives each case its own answer, and a list one answer per try."""

    def run(cases: list[TestCase], old: object, new: object, rules: str = "") -> Result:
        Path("shiftlock.yaml").write_text(CONFIG + rules, encoding="utf-8")
        Path("prices.yaml").write_text(PRICES, encoding="utf-8")
        save_suite(cases, "default")
        tries: dict[tuple[str, str], int] = {}

        def reply(case: TestCase, model: str) -> Completion:
            answer = new if model == "new-model" else old
            answer = answer[case.id] if isinstance(answer, dict) else answer
            if isinstance(answer, list):
                number = tries[case.id, model] = tries.get((case.id, model), -1) + 1
                answer = answer[number]
            answer = answer if isinstance(answer, Completion) else completion(str(answer))
            if answer.output_tokens:  # never more than the smallest limit in these tests
                answer = answer.model_copy(update={"input_tokens": 10, "output_tokens": 1})
            return answer

        monkeypatch.setattr(compare, "create_provider", lambda name: FakeProvider(reply))
        return invoke("run", "--yes")

    return run


def report() -> str:
    return max(Path(".shiftlock/runs").glob("*/report.html")).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "nothing", [completion("I can't help with that.", outcome=Outcome.REFUSED), completion(""), completion(" \n")]
)
@pytest.mark.parametrize("fields", [{}, {"tools": [LOOKUP_TOOL]}])
def test_a_new_model_that_does_not_answer_is_no_go(run: Run, nothing: Completion, fields: dict[str, object]) -> None:
    result = run([text("a", **fields), text("b", **fields)], LETTER, nothing)
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "a failed 2 of 2 tries (answered)" in result.output


def test_a_request_that_the_old_model_refused_too_is_no_regression(run: Run) -> None:
    refused = completion("", outcome=Outcome.REFUSED)
    result = run(
        [request("a"), text("b")],
        {"a": '{"intent": "other"}', "b": refused},
        {"a": '{"intent": "other"}', "b": refused},
    )
    assert result.exit_code == ExitCode.GO, result.output


def test_a_changed_label_is_named_but_not_quoted(run: Run) -> None:
    result = run([text("a"), text("b")], "Positive", {"a": "Positive", "b": "positive"})
    assert result.exit_code == ExitCode.CONDITIONAL, result.output
    assert "1 of 2 request(s) got another value, label or tool call: b. The report shows" in result.output
    assert "ositive" not in result.output  # assistants see this text, and they don't get the models' answers
    assert "Positive" in report() and "positive" in report()


def test_a_label_that_the_old_model_gave_as_well_is_fine(run: Run) -> None:
    result = run(
        [text("a"), text("b")],
        {"a": ["Mixed", "Negative"], "b": "Mixed"},
        {"a": ["Negative", "Negative"], "b": "Mixed"},
    )
    assert result.exit_code == ExitCode.GO, result.output


def test_a_changed_value_in_json_is_named_but_not_quoted(run: Run) -> None:
    cases = [request("a"), text("b"), text("c", tools=[LOOKUP_TOOL])]
    old = {
        "a": '{"intent": "refund"}',
        "b": '{"total": 480}',
        "c": completion(tool_calls=[tool_call("lookup_order", order_id="A7")]),
    }
    new = {
        "a": '{"intent": "other"}',
        "b": '{"total": 576}',
        "c": completion(tool_calls=[tool_call("lookup_order", order_id="B8")]),
    }
    result = run(cases, old, new)
    assert result.exit_code == ExitCode.CONDITIONAL, result.output
    assert "3 of 3 request(s) got another value, label or tool call: a, b, c." in result.output
    assert "not compared" not in result.output
    page = html.unescape(report())
    for change in ('intent: "refund" -> "other"', "total: 480 -> 576", 'lookup_order.order_id: "A7" -> "B8"'):
        assert change in page and change not in result.output
    assert run(cases, old, old).exit_code == ExitCode.GO


@pytest.mark.parametrize(("why", "unread"), [(LETTER, False), ("Ana gets her money back, so write to her.", True)])
def test_longer_texts_inside_json_are_left_to_the_reader(run: Run, why: str, unread: bool) -> None:
    old, new = (json.dumps({"intent": "refund", "why": text}) for text in (LETTER, why))
    result = run([text("a"), text("b")], old, new)
    assert result.exit_code == ExitCode.GO, result.output
    assert ("not compared: the wording of 2 of 2 answer(s)" in result.output) is unread
    assert (why in html.unescape(report())) is unread
    ruled = run([text("a"), text("b")], old, new, 'checks: [{kind: contains, value: "refund"}]\n')
    assert "not compared" not in ruled.output


def test_an_advisory_rule_of_the_user_is_named_apart(run: Run) -> None:
    rule = 'checks: [{kind: contains, value: "Ana"}]\n'
    result = run(
        [text("a"), text("b")], {"a": LETTER, "b": "Yes"}, {"a": "Here is your refund, dear.", "b": "No"}, rule
    )
    assert result.exit_code == ExitCode.CONDITIONAL, result.output
    assert "1 advisory check(s) regressed: a: contains:Ana\n" in result.output
    assert "1 of 2 request(s) got another value, label or tool call: b." in result.output


def test_shiftlocks_own_token_limit_is_no_advice_for_the_app(run: Run) -> None:
    cut_off = completion("Dear", outcome=Outcome.TRUNCATED)
    result = run([text("a", max_tokens=None), text("b", max_tokens=None)], LETTER, {"a": LETTER, "b": cut_off})
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "1 of 2 request(s) set no token limit and hit the one that shiftlock uses (b)" in result.output
    assert "fix to try" not in result.output
    limited = run([text("a"), text("b", max_tokens=5)], LETTER, {"a": LETTER, "b": cut_off})
    assert limited.exit_code == ExitCode.NO_GO and "set no token limit" not in limited.output
    assert "fix to try" in limited.output


def test_a_schema_that_cannot_be_read_is_named_as_not_tested(run: Run) -> None:
    parameters = {"type": "object", "properties": {"order_id": {"type": "string", "pattern": r"^\p{L}+$"}}}
    odd = {"type": "function", "function": {"name": "lookup_order", "parameters": parameters}}
    call = completion(tool_calls=[tool_call("lookup_order", order_id="A7")])
    result = run([text("a", tools=[odd]), text("b", tools=[LOOKUP_TOOL])], call, call)
    assert result.exit_code == ExitCode.GO, result.output
    assert "not tested: the JSON schema of 1 of 2 request(s) (a), because shiftlock can't read it: " in result.output
    assert "bad escape" in result.output and "regressed" not in result.output
    new = completion(tool_calls=[tool_call("lookup_order", order_id="A8")])
    changed = run([text("a", tools=[odd]), text("b", tools=[LOOKUP_TOOL])], call, {"a": new, "b": call})
    assert changed.exit_code == ExitCode.CONDITIONAL, "the values are compared all the same"
    called = run([text("c", tools=[odd]), text("d", tools=[LOOKUP_TOOL])], {"c": "Which order?", "d": call}, call)
    assert "(c), because shiftlock can't read it" in called.output and "regressed" not in called.output


def test_the_answers_are_on_disk_before_they_are_judged(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*_: object) -> None:
        raise RuntimeError("a mistake in shiftlock")

    monkeypatch.setattr(compare, "judge", crash)
    assert isinstance(run([text("a"), text("b")], LETTER, "Something new").exception, RuntimeError)
    [raw] = Path(".shiftlock/runs").glob("*/raw.jsonl")
    assert raw.read_text(encoding="utf-8").count("Something new") == 2 * 2


def cut(text: str) -> Completion:
    return completion(text, outcome=Outcome.TRUNCATED)


@pytest.mark.parametrize(
    ("old", "new", "expected", "reason"),
    [
        ("Yes", "", ExitCode.NO_GO, "a failed 2 of 2 tries (answered)"),
        ("Yes", "No", ExitCode.CONDITIONAL, "2 of 2 request(s) got another value, label or tool call: a, b."),
        ("Yes", "Yes", ExitCode.GO, "no regressions"),
        (LETTER[:20], "Hello Ana, your mon", ExitCode.INCONCLUSIVE, "the wording of 2 of 2 answer(s)"),
    ],
)
def test_an_app_that_lives_with_cut_off_answers(run: Run, old: str, new: str, expected: int, reason: str) -> None:
    """With `max_tokens: 1` every answer is cut off, and "Yes" is still all that the app needs."""
    before = {"a": cut(old), "b": cut(old.replace("Ana", "Bob"))}
    result = run([text("a", max_tokens=1), text("b", max_tokens=1)], before, cut(new))
    assert result.exit_code == expected, result.output
    assert reason in result.output and "cut off (" not in result.output
    assert ("fix to try" in result.output) is (not new), "a higher limit may give the new model room to answer"


def test_cut_off_json_was_never_of_use(run: Run) -> None:
    half = cut('{"intent": "ref')
    result = run([request("a", max_tokens=5), text("b"), text("c")], {"a": half, "b": "Yes", "c": "No"}, "Yes")
    assert "not compared: 1 of 3 request(s) that the old model rejected or cut off (a)" in result.output


def test_a_limit_that_cut_off_only_some_old_answers(run: Run) -> None:
    case = text("a", max_tokens=5)
    result = run(
        [case, text("b")], {"a": [cut("Dear"), completion(LETTER)], "b": "Yes"}, {"a": cut("Dear"), "b": "Yes"}
    )
    assert result.exit_code == ExitCode.NO_GO, "the old model could finish its answer, and the new one can't"


def test_a_tool_call_that_was_cut_off_was_never_of_use(run: Run) -> None:
    half = cut("Let me check.").model_copy(
        update={"tool_calls": [ToolCall(name="lookup_order", arguments=None, raw_arguments='{"or')]}
    )
    case = text("a", max_tokens=5, tools=[LOOKUP_TOOL])
    result = run([case, text("b")], {"a": half, "b": "Yes"}, {"a": half, "b": "Yes"})
    assert "not compared: 1 of 2 request(s) that the old model rejected or cut off (a)" in result.output


def test_answers_that_only_shiftlock_cut_off_are_never_compared(run: Run) -> None:
    result = run([text("a", max_tokens=None), text("b")], {"a": cut("Yes"), "b": "Yes"}, {"a": cut("No"), "b": "Yes"})
    assert "1 of 2 request(s) set no token limit and hit the one that shiftlock uses (a)" in result.output
    assert "another value" not in result.output


def test_without_an_old_answer_a_cut_off_answer_stays_cut_off() -> None:
    case = text("a", max_tokens=5)
    new = CaseResult(
        case_id="a", sample=0, role=Role.CANDIDATE, provider="openai", model="m", completion=cut("Yes"), cost_usd=None
    )
    assert accept_usual_cut_offs([case], [new]) == [new]


@pytest.mark.parametrize("kind", ["contains", "regex"])
def test_a_rule_on_what_an_answer_must_hold_is_a_comparison(run: Run, kind: str) -> None:
    rule = f"checks: [{{kind: {kind}, value: refund}}]\n"
    result = run([text("a"), text("b")], LETTER, "You will get a refund, dear Ana.", rule)
    assert result.exit_code == ExitCode.GO, result.output
    assert "not compared" not in result.output


def test_a_forbidden_word_is_no_comparison(run: Run) -> None:
    rule = 'checks: [{kind: not_contains, value: "As an AI", blocking: true}]\n'
    result = run([text("a"), text("b")], LETTER, "lorem ipsum dolor sit amet", rule)
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert (
        "nothing was compared: no request has a format, tools or a rule on what its answer must hold" in result.output
    )
    assert "not compared: the wording of 2 of 2 answer(s)" in result.output and LETTER in html.unescape(report())
    assert run([text("a"), text("b")], LETTER, "As an AI, I can't.", rule).exit_code == ExitCode.NO_GO


def test_a_cost_rule_without_a_known_cost_is_named(run: Run) -> None:
    rule = "checks: [{kind: max_cost_usd, value: 0.01, blocking: true}]\n"
    uncounted = completion("Yes").model_copy(update={"input_tokens": None, "output_tokens": None})
    result = run([text("a"), text("b")], "Yes", uncounted, rule)
    assert result.exit_code == ExitCode.GO, result.output
    note = "not tested: your rule max_cost_usd:0.01 for 4 of 4 answers, because their cost is unknown"
    assert note in result.output and "unknown (no price or no token counts)" in report()
    assert "not tested" not in run([text("a"), text("b")], "Yes", "Yes", rule).output
    failed = Completion(api="fake", latency_ms=1, outcome=Outcome.ERROR, error="HTTP 500", status_code=500)
    tries = {"a": ["Yes", failed], "b": "Yes"}
    assert "not tested" not in run([text("a"), text("b")], "Yes", tries, rule).output, "a failed call costs nothing"
    other = "checks: [{kind: max_latency_ms, value: 9000}]\n"
    assert "not tested" not in run([text("a"), text("b")], "Yes", uncounted, other).output


def test_text_that_nobody_compared_is_named_and_shown(run: Run) -> None:
    result = run(
        [request("a"), text("b")],
        {"a": '{"intent": "other"}', "b": LETTER},
        {"a": '{"intent": "other"}', "b": "LOL no."},
    )
    assert result.exit_code == ExitCode.GO, result.output
    assert "not compared: the wording of 1 of 2 answer(s)" in result.output
    assert LETTER in report() and "LOL no." in report()


def test_a_suite_that_nothing_checks_is_no_go_ahead(run: Run) -> None:
    result = run([text("a"), text("b")], LETTER, "LOL no.")
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "nothing was compared" in result.output


def test_a_limit_on_speed_says_nothing_about_the_answers(run: Run) -> None:
    result = run([text("a"), text("b")], LETTER, "LOL no.", "checks: [{kind: max_latency_ms, value: 9000}]\n")
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output


def test_your_own_rule_counts_as_a_comparison(run: Run) -> None:
    result = run(
        [text("a"), text("b")], LETTER, "Your refund is on its way.", "checks: [{kind: contains, value: refund}]\n"
    )
    assert result.exit_code == ExitCode.GO, result.output
    assert "not compared" not in result.output


def test_an_answer_can_not_put_code_into_the_report(run: Run) -> None:
    run([text("a"), text("b")], LETTER, "<script>alert(1)</script>")
    assert "Answers to read yourself" in report()
    assert "<script>" not in report() and "&lt;script&gt;" in report()


def test_a_tool_call_without_a_text_is_an_answer(run: Run) -> None:
    call = completion(tool_calls=[tool_call("lookup_order", order_id="A-1")])
    result = run([text("a", tools=[LOOKUP_TOOL]), text("b", tools=[LOOKUP_TOOL])], LETTER, call)
    assert result.exit_code == ExitCode.CONDITIONAL, result.output  # another way to answer, but not a missing answer
    assert "not compared" not in result.output


@pytest.mark.parametrize(
    ("old", "new", "unread"),
    [(None, LETTER, True), (LETTER, None, True), (LETTER, "LOL no.", True), (LETTER, f" {LETTER}\n", False)],
)
def test_the_text_beside_a_tool_call_is_not_passed_over(
    run: Run, old: str | None, new: str | None, unread: bool
) -> None:
    """The app may show it to its user, so nobody may read "go" and never hear of it."""
    call = tool_call("lookup_order", order_id="A-1")
    cases = [text("a", tools=[LOOKUP_TOOL]), text("b", tools=[LOOKUP_TOOL])]
    result = run(cases, completion(old, tool_calls=[call]), completion(new, tool_calls=[call]))
    assert result.exit_code == ExitCode.GO, result.output
    assert ("not compared: the wording of 2 of 2 answer(s)" in result.output) is unread
    assert (LETTER in report()) is unread
    rule = 'checks: [{kind: regex, value: ".*"}]\n'
    assert "not compared" not in run(cases, "", completion(new, tool_calls=[call]), rule).output, "your rule reads it"


def test_a_code_fence_that_is_gone_is_no_go(run: Run) -> None:
    bare = '{"intent": "refund"}'
    result = run([text("a"), text("b")], f"```json\n{bare}\n```", bare)
    assert result.exit_code == ExitCode.CONDITIONAL, result.output
    assert "2 advisory check(s) regressed: a: code_fence_as_baseline, b: code_fence_as_baseline" in result.output
    assert "code fence" in report()


GOES_ON = "request(s) got an answer that goes on after one of your stop words, because the new model doesn't get them: "


@pytest.mark.parametrize("stop", ["Customer:", ["Customer:"], ["###", "\n\nCustomer:"]])
def test_an_answer_that_goes_on_after_a_removed_stop_word_is_named(run: Run, stop: object) -> None:
    """The new model refuses `stop`. Nothing cuts its text off any more, so the app would send an invented reply."""
    invented = f"{LETTER}\n\nCustomer: And my other order?"
    cases = [text("a", settings={"stop": stop}), text("b", settings={"stop": stop}), request("c")]
    old = {"a": LETTER, "b": LETTER, "c": '{"intent": "refund"}'}
    result = run(cases, old, old | {"a": [LETTER, invented, LETTER, invented]}, "fix: {remove: [stop]}\n")
    as_sent, with_fix = result.output.split("With your fix (remove stop): ")
    assert with_fix.startswith("CONDITIONAL") and f"1 of 3 {GOES_ON}a. Cut the text there in your code" in with_fix
    assert "stop word" not in as_sent and "Customer" not in result.output
    assert "advisory" not in with_fix, "it is told once"
    assert "it goes on after" in report()


@pytest.mark.parametrize("stop", ["\n", ["\n", "END"]])
def test_an_answer_that_ends_where_the_stop_word_would_be_is_fine(run: Run, stop: object) -> None:
    cases, rule = [text("a", settings={"stop": stop}), text("b", settings={"stop": stop})], "fix: {remove: [stop]}\n"
    assert run(cases, "spam", "spam\n", rule).output.split("With your fix (remove stop): ")[1].startswith("GO")
    assert GOES_ON in run(cases, "spam", "spam\nIt offers money.", rule).output
    marked = [text(name, settings={"stop": "END\n"}) for name in ("a", "b")]
    assert GOES_ON in run(marked, "spam ", "spam END\n", rule).output, "the app would show that word"


def test_an_app_that_asks_for_logprobs_has_to_do_without_them(run: Run) -> None:
    settings = {"logprobs": True, "top_logprobs": 3}
    cases = [text("a", settings=settings), text("b", settings=settings), text("c", settings={"logprobs": False})]
    result = run(cases, "spam", "spam", "fix: {remove: [logprobs, top_logprobs]}\n")
    as_sent, with_fix = result.output.split("With your fix (remove logprobs, remove top_logprobs): ")
    assert with_fix.startswith("CONDITIONAL"), result.output
    told = "2 of 3 request(s) ask for logprobs, and the new model gives none: a, b. Does your code read them?"
    assert told in with_fix
    assert "logprobs" not in as_sent


BILLING, REFUNDS = "Billing and payment problems", "Refunds and returned goods"


@pytest.mark.parametrize("shape", ["{}", '{{"topic": "{}"}}'])
def test_a_long_label_is_compared_like_a_short_one(run: Run, shape: str) -> None:
    """Both requests got it from the old model, so it is no free text. Code may look it up in a list."""
    old, new = shape.format(BILLING), shape.format(REFUNDS)
    result = run([text("a"), text("b")], old, new)
    assert result.exit_code == ExitCode.CONDITIONAL, result.output
    assert "2 of 2 request(s) got another value, label or tool call: a, b." in result.output
    assert "not compared" not in result.output
    assert run([text("a"), text("b")], old, old).exit_code == ExitCode.GO
    once = run([text("c"), text("d")], {"c": old, "d": shape.format("Delivery to another address")}, new)
    assert "not compared: the wording of 2 of 2 answer(s)" in once.output


def test_a_sentence_that_comes_again_is_no_label(run: Run) -> None:
    result = run([text("a"), text("b"), request("c")], {"a": LETTER, "b": LETTER, "c": '{"intent": "other"}'},
                 {"a": "Hello Ana, the money is on its way.", "b": LETTER, "c": '{"intent": "other"}'})  # fmt: skip
    assert result.exit_code == ExitCode.GO, result.output
    assert "not compared: the wording of 2 of 3 answer(s)" in result.output
