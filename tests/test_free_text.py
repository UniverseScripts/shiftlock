"""Answers without a format: a program can't judge the wording, but it must not call that a go."""

from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from shiftlock import compare
from shiftlock.domain import Completion, Outcome, TestCase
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
            return answer if isinstance(answer, Completion) else completion(str(answer))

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
    assert "1 advisory check(s) regressed: b: same_label_as_baseline" in result.output
    assert "ositive" not in result.output  # assistants see this text, and they don't get the models' answers
    assert "Positive" in report() and "positive" in report()


def test_a_label_that_the_old_model_gave_as_well_is_fine(run: Run) -> None:
    result = run(
        [text("a"), text("b")],
        {"a": ["Mixed", "Negative"], "b": "Mixed"},
        {"a": ["Negative", "Negative"], "b": "Mixed"},
    )
    assert result.exit_code == ExitCode.GO, result.output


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
