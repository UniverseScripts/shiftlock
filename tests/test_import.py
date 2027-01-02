"""The import command, and what a run does with an imported log."""

import json
from pathlib import Path

import pytest

from shiftlock import retirements
from shiftlock.answers import is_the_logged_model
from shiftlock.domain import Completion, TestCase, ToolCall
from shiftlock.errors import ConfigError, ProviderError, SuiteImportError
from shiftlock.suite import SUITES, load_suite, save_suite
from tests.conftest import LOOKUP_TOOL, completion, tool_call
from tests.test_answers import Models, invoke, models, refusal, report, request  # noqa: F401

FUNCTIONS = {"functions": [LOOKUP_TOOL["function"]], "function_call": "auto"}


def allowed(mode: str) -> dict[str, object]:
    names = [{"type": "function", "function": {"name": "lookup_order"}}]
    return {"type": "allowed_tools", "allowed_tools": {"mode": mode, "tools": names}}


def write_log(records: list[dict[str, object]], name: str = "log.jsonl") -> None:
    Path(name).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def line(case_id: str, text: str = "Where is A-1?", response: object = None, **body: object) -> dict[str, object]:
    record = {"custom_id": case_id, "body": {"messages": [{"role": "user", "content": text}], **body}}
    return record if response is None else record | {"response": response}


@pytest.mark.parametrize(("instead", "exit_code"), [("", 1), ("Hi there", 2)])
@pytest.mark.parametrize("notation", [FUNCTIONS, {"tools": [LOOKUP_TOOL]}], ids=["functions", "tools"])
def test_a_lost_call_counts_the_same_in_both_notations(
    models: Models,  # noqa: F811
    notation: dict[str, object],
    instead: str,
    exit_code: int,
) -> None:
    write_log([line("chat"), line("order", **notation)])
    assert invoke("import", "log.jsonl").exit_code == 0

    def reply(case: TestCase, model: str) -> Completion:
        if case.id == "chat":
            return completion("Hi there")
        if model == "base-model":
            return completion(None, [tool_call("lookup_order", order_id="A-1")])
        return completion(instead)

    models.responder = reply
    result = invoke("run", "--yes")
    assert result.exit_code == exit_code
    assert "order" in result.output and "called" in (report(result).read_text(encoding="utf-8"))


def test_the_suggested_fix_knows_old_style_functions(models: Models) -> None:  # noqa: F811
    config = Path("shiftlock.yaml").read_text(encoding="utf-8").replace("model: new-model", "model: gpt-6-luna")
    Path("shiftlock.yaml").write_text(config, encoding="utf-8")
    prices = Path("prices.yaml").read_text(encoding="utf-8").replace("openai/new-model", "openai/gpt-6-luna")
    Path("prices.yaml").write_text(prices, encoding="utf-8")
    talk = [{"role": "user", "content": "Where?"}, {"role": "function", "name": "lookup_order", "content": "Hanoi"}]
    write_log([line("ask", **FUNCTIONS), {"custom_id": "talk", "body": {"messages": talk, **FUNCTIONS}}])
    assert invoke("import", "log.jsonl").exit_code == 0

    def reply(case: TestCase, model: str) -> Completion | ProviderError:
        if model == "base-model":
            return completion("Hi there")
        if case.id == "talk":
            return refusal("HTTP 400: 'messages[1].role' does not support 'function' with this model.", 400)
        return refusal("HTTP 400: function tools conflict with the default 'reasoning_effort'", 400)

    models.responder = reply
    output = invoke("run", "--yes").output
    assert "reasoning_effort: none" in output
    assert "`tools` and the role `tool`" in output


def test_the_models_in_the_log_are_named(workspace: Path) -> None:
    reply = {"model": "gpt-4o-2024-08-06", "choices": [{"message": {"content": "ok"}}]}
    write_log([line("a", model="gpt-4o", response=reply), line("b", model="gpt-4o-mini"), line("c", model="gpt-4o")])
    output = invoke("import", "log.jsonl").output
    assert "gpt-4o (2), gpt-4o-mini (1)" in output


@pytest.mark.parametrize(
    ("asked", "answered", "is_the_old_model"),
    [
        ("base-model", "base-model-2024-08-06", True),
        ("openai/base-model", None, True),
        ("my-azure-deployment", "base-model-2024-08-06", True),
        (None, None, True),
        ("other-model", "other-model-2024-07-18", False),
        ("base-model-mini", None, False),
    ],
)
def test_answers_of_another_model_do_not_count_as_the_old_models(
    models: Models,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    asked: str | None,
    answered: str | None,
    is_the_old_model: bool,
) -> None:
    ended = retirements.Retirement.model_validate(
        {"model": "base-model", "provider": "openai", "source": "x", "checked": "2026-12-25", "date": "2026-01-01"}
    )
    monkeypatch.setattr("shiftlock.retirements.find_retirement", lambda model: ended if model == "base-model" else None)
    Path("prices.yaml").write_text(
        "openai/new-model: {input_per_million: 1, output_per_million: 4, source: t, as_of: 2026-12-25}"
    )
    reply = {"model": answered, "choices": [{"message": {"content": "ok"}}]}
    write_log([line("a", model=asked, response=reply)])
    assert invoke("import", "log.jsonl").exit_code == 0
    output = invoke("run", "--yes").output
    assert ("from your log" in output) is is_the_old_model
    assert ("other-model" in output or "base-model-mini" in output) is not is_the_old_model


def test_dropped_requests_are_counted_and_named(workspace: Path) -> None:
    write_log([line("ana", "Write to ana@example.com"), line("plain"), line("today", "Today is 2026-12-25 10:30.")])
    result = invoke("import", "log.jsonl", "--personal-data", "drop")
    assert result.exit_code == 0
    assert "Imported 2 requests" in result.output and "1 left out" in result.output
    asked = invoke("import", "log.jsonl")
    assert "1 request" in asked.output and "ana" in asked.output


def test_a_suite_is_not_replaced_by_an_empty_one(workspace: Path) -> None:
    save_suite([request("old")], "default")
    write_log([line("ana", "Write to ana@example.com")])
    result = invoke("import", "log.jsonl", "--personal-data", "drop")
    assert isinstance(result.exception, SuiteImportError)
    assert [case.id for case in load_suite(SUITES / "default.jsonl")] == ["old"]


@pytest.mark.parametrize("content", [b"", b"\n", b'{"id": "caf\xe9"}\n'])
def test_an_empty_or_odd_suite_is_named(workspace: Path, content: bytes) -> None:
    save_suite([request("a")], "default")
    (SUITES / "default.jsonl").write_bytes(content)
    with pytest.raises(ConfigError, match=r"default\.jsonl"):
        load_suite(SUITES / "default.jsonl")


def test_answers_that_cannot_be_read_are_counted(workspace: Path) -> None:
    failed = {"status_code": 500, "body": {"error": {"message": "x"}}}
    write_log([line("a", response="ok"), line("b", response=[1]), line("c", response=[2]), line("d", response=failed)])
    output = invoke("import", "log.jsonl").output
    assert "Answers in the file: 1." in output
    assert "2 answers couldn't be read" in output and "line 2" in output


@pytest.mark.parametrize(
    ("offered", "call", "exit_code"),
    [
        (FUNCTIONS, tool_call("lookup_order", order_id="A-1"), 0),
        (FUNCTIONS, tool_call("lookup_order", order_id=5), 1),
        (FUNCTIONS, tool_call("delete_order", order_id="A-1"), 1),
        ({"functions": FUNCTIONS["functions"], "function_call": {"name": "lookup_order"}}, None, 1),
        ({"tools": [LOOKUP_TOOL], "tool_choice": allowed("required")}, None, 1),
        ({"tools": [LOOKUP_TOOL], "tool_choice": allowed("auto")}, None, 2),
    ],
)
def test_the_new_models_calls_are_checked_in_both_notations(
    models: Models,  # noqa: F811
    offered: dict[str, object],
    call: ToolCall | None,
    exit_code: int,
) -> None:
    write_log([line("order", **offered)])
    assert invoke("import", "log.jsonl").exit_code == 0
    good = completion(None, [tool_call("lookup_order", order_id="A-1")])
    new = completion(None, [call]) if call else completion("Hi there")
    models.responder = lambda case, model: good if model == "base-model" else new
    assert invoke("run", "--yes").exit_code == exit_code


@pytest.mark.parametrize(
    ("logged", "model", "is_the_same"),
    [
        (["gpt-4o"], "gpt-4o-2024-08-06", True),
        (["gpt-4o-2024-05-13"], "gpt-4o-2024-08-06", False),
        (["claude-opus-4-5"], "claude-opus-4-5-20251101", True),
        (["gpt-4-0613"], "gpt-4", True),
        (["gpt-4o-mini"], "gpt-4o", False),
    ],
)
def test_a_date_does_not_make_another_model(logged: list[str], model: str, is_the_same: bool) -> None:
    assert is_the_logged_model(request("a", logged_models=logged), model) is is_the_same


def test_answers_that_belong_to_no_request_are_counted(workspace: Path) -> None:
    write_log([line("a")])
    write_log([{"custom_id": name, "response": {"body": {"choices": []}}} for name in "ab"], "results.jsonl")
    output = invoke("import", "log.jsonl", "--answers", "results.jsonl").output
    assert "1 of 2 answers in results.jsonl belong to no request" in output


def test_a_copy_of_a_request_counts_once(workspace: Path) -> None:
    """Three requests that stand in the log eight times each prove no more than three."""
    write_log([line(f"{number}-{copy}", f"Order {number}?") for copy in range(8) for number in range(3)])
    output = invoke("import", "log.jsonl").output
    assert "Imported 3 requests" in output and "21 copies" in output
    assert [case.id for case in load_suite(SUITES / "default.jsonl")] == ["0-0", "1-0", "2-0"]


def test_what_differs_is_no_copy(workspace: Path) -> None:
    same = "Where is A-1?"
    write_log(
        [
            line("first", same, model="gpt-4o"),
            line("copy", same, model="gpt-4o"),
            line("other model", same, model="gpt-4o-mini"),
            line("other setting", same, model="gpt-4o", temperature=0.5),
            line("other text", "Where is B-2?", model="gpt-4o"),
        ]
    )
    output = invoke("import", "log.jsonl").output
    kept = [case.id for case in load_suite(SUITES / "default.jsonl")]
    assert kept == ["first", "other model", "other setting", "other text"]
    assert "1 copy" in output
    assert "gpt-4o (4), gpt-4o-mini (1)" in output, "the file is described as it is"


@pytest.mark.parametrize("name", ["user", "safety_identifier", "prompt_cache_key"])
def test_the_same_question_from_somebody_else_is_a_copy(name: str, workspace: Path) -> None:
    """Many apps name the sender in every request. It changes nothing in the answer."""
    write_log([line(f"r{number}", "Where is my order?", **{name: f"customer-{number}"}) for number in range(3)])
    output = invoke("import", "log.jsonl").output
    assert "Imported 1 request" in output and "2 copies" in output
    [kept] = load_suite(SUITES / "default.jsonl")
    assert kept.settings == {name: "customer-0"}, "the request is still sent as it was logged"


def test_of_copies_the_one_with_an_answer_stays(workspace: Path) -> None:
    """The app asked again because its first call had failed. Once the old model is gone, that answer is all we have."""
    message = {"message": {"role": "assistant", "content": "Tomorrow."}, "finish_reason": "stop"}
    reply = {"model": "gpt-4o-2024-08-06", "choices": [message]}
    answered = [line(name, model="gpt-4o", response=reply) for name in ("again", "and again")]
    write_log([line("failed", model="gpt-4o"), *answered])
    invoke("import", "log.jsonl")
    [kept] = load_suite(SUITES / "default.jsonl")
    assert (kept.id, kept.logged and kept.logged.text) == ("again", "Tomorrow.")


def test_an_import_without_copies_does_not_mention_them(workspace: Path) -> None:
    write_log([line("a", "Order 1?"), line("b", "Order 2?")])
    assert "cop" not in invoke("import", "log.jsonl").output


def test_copies_with_another_expected_call_stay(workspace: Path) -> None:
    question = {"role": "user", "content": "Where is my order?"}
    calls = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": one}}],
        }
        for one in ('{"id": 1}', '{"id": 2}', '{"id": 1}')
    ]
    write_log([{"messages": [question, call], "tools": [LOOKUP_TOOL]} for call in calls])
    assert "Imported 2 requests" in invoke("import", "log.jsonl").output


def test_import_says_what_to_do_next(workspace: Path) -> None:
    write_log([line("a", "Order 1?"), line("b", "Order 1?"), line("c", "Order 2?")])
    assert "Next:" not in invoke("import", "log.jsonl").output, "there is no shiftlock.yaml yet, so a run can't work"
    invoke("init")
    assert invoke("import", "log.jsonl").output.endswith("Next: shiftlock run\n")
    assert "Next:" not in invoke("import", "log.jsonl", "--name", "other").output, "a run reads the default suite"
