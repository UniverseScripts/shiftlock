"""A gateway or provider can send a name to another model. It compares nothing if one model answered for both."""

import asyncio
from pathlib import Path

import pytest

from shiftlock.domain import Completion, TestCase
from shiftlock.errors import ExitCode
from shiftlock.importers.openai_jsonl import to_completion
from shiftlock.report import load_decision
from shiftlock.suite import save_suite
from tests.conftest import FakeProvider, claude_with_fake_api, completion, openai_with_fake_api
from tests.test_answers import GOOD, invoke, models, request  # noqa: F401


class Gateway(FakeProvider):
    """Answers in the name of the model that `sends` gives for a request."""

    def __init__(self, **sends: str) -> None:
        super().__init__(self.reply)
        self.sends = {"base-model": "base-model-2025-08-06", "new-model": "new-model"} | {
            name.replace("_", "-"): model for name, model in sends.items()
        }
        self.only_for: str | None = None

    def reply(self, case: TestCase, model: str) -> Completion:
        redirected = self.only_for is None or case.id == self.only_for
        return completion(GOOD, answered_by=self.sends[model] if redirected else model)


@pytest.fixture
def through(models: object, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]  # noqa: F811
    def use(gateway: Gateway) -> Gateway:
        monkeypatch.setattr("shiftlock.compare.create_provider", lambda name: gateway)
        return gateway

    return use


def test_both_adapters_pass_on_the_name_in_the_reply() -> None:
    case = request("a", response_format=None, output_schema=None)
    openai, (claude, _) = openai_with_fake_api(lambda body: None), claude_with_fake_api()
    assert asyncio.run(openai.complete(case, "gpt-4o", 100)).answered_by == "gpt-4o"
    assert asyncio.run(claude.complete(case, "claude-haiku-5-5", 100)).answered_by == "claude-haiku-5-5"


def test_a_reply_without_a_proper_name_is_still_an_answer() -> None:
    for name in ({}, {"model": None}, {"model": 5}):
        answer = to_completion(name | {"choices": [{"message": {"content": "ok"}}]}, 0)
        assert (answer.text, answer.answered_by) == ("ok", None)


def test_one_model_behind_both_names_is_no_comparison(through) -> None:  # type: ignore[no-untyped-def]
    through(Gateway(base_model="new-model"))
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "2 of 2 request(s) were answered by one and the same model for both names (new-model)" in result.output
    assert "rejected or cut off" not in result.output
    assert load_decision(None)[1]["verdict"]["cost_change"] is None  # by whose price?


def test_a_few_redirected_requests_are_named(through) -> None:  # type: ignore[no-untyped-def]
    through(Gateway(base_model="new-model")).only_for = "a"
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.CONDITIONAL and "1 of 2 request(s)" in result.output, result.output


@pytest.mark.parametrize("name", ["new-model", "new-model-2026-10-01", "openai/new-model"])
def test_an_answer_of_the_new_model_is_not_kept_as_an_old_one(name: str, through) -> None:  # type: ignore[no-untyped-def]
    through(Gateway(base_model=name, new_model=name))
    assert invoke("run", "--yes").exit_code == ExitCode.INCONCLUSIVE
    repaired = through(Gateway())
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.GO, result.output
    assert [model for _, model in repaired.calls].count("base-model") == 4


def test_a_third_model_is_named_without_changing_the_verdict(through) -> None:  # type: ignore[no-untyped-def]
    """An Azure deployment has a name of its own, so another name alone proves nothing."""
    through(Gateway(base_model="base-mini-2025-07-18", new_model="new-model-2026-10-01"))
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.GO, result.output
    assert "base-mini-2025-07-18 answered 4 of 4 calls to base-model" in result.output
    assert "new-model-2026-10-01" not in result.output


def test_save_names_the_model_that_really_answered(through) -> None:  # type: ignore[no-untyped-def]
    through(Gateway(base_model="base-mini"))
    result = invoke("save", "--yes")
    assert "base-mini answered 4 of 4 calls to base-model" in result.output, result.output


def test_the_same_name_on_both_sides_is_meant_that_way(through) -> None:  # type: ignore[no-untyped-def]
    """To try a fix on the model that is already in use."""
    config = Path("shiftlock.yaml")
    config.write_text(
        config.read_text(encoding="utf-8").replace("model: new-model", "model: base-model"), encoding="utf-8"
    )
    save_suite([request("a"), request("b")], "default")
    gateway = through(Gateway())
    assert invoke("run", "--yes").exit_code == ExitCode.GO
    gateway.calls.clear()
    assert invoke("run", "--yes").exit_code == ExitCode.GO
    assert len(gateway.calls) == 4, "the saved answers should be used again"
