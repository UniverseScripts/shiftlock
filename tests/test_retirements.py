"""When a model has ended. The day itself still belongs to the model."""

import datetime as dt
from types import SimpleNamespace

import pytest

from shiftlock import retirements
from shiftlock.answers import is_shut_down
from shiftlock.domain import CaseResult, Completion, Outcome, Role
from shiftlock.retirements import days_left, find_retirement, has_ended

LAST_DAY = dt.date(2027, 1, 14)  # of gpt-4o


@pytest.fixture
def today(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    class Today(dt.date):
        @classmethod
        def today(cls) -> dt.date:
            return LAST_DAY + dt.timedelta(days=request.param)

    monkeypatch.setattr(retirements, "dt", SimpleNamespace(date=Today))


@pytest.mark.parametrize(("today", "left", "ended"), [(-1, 1, False), (0, 0, False), (1, -1, True)], indirect=["today"])
def test_a_model_has_ended_once_its_last_day_is_over(today: None, left: int, ended: bool) -> None:
    assert (days_left("gpt-4o"), has_ended("gpt-4o")) == (left, ended)


def test_a_model_without_a_date_has_not_ended() -> None:
    assert days_left("gpt-6-luna") is None and not has_ended("gpt-6-luna")
    assert days_left("gemini-3.5-flash") is None and not has_ended("gemini-3.5-flash")  # rerouted, without a date


def test_a_fine_tuned_model_ends_with_its_base_model() -> None:
    """https://developers.openai.com/api/docs/deprecations.md: "For a fine-tuned model, use its base model ID"."""
    ends = find_retirement("ft:gpt-4o-mini-2024-07-18:acme::abc123")
    assert ends and ends == find_retirement("gpt-4o-mini-2024-07-18")
    assert find_retirement("ft:gpt-6-luna:acme::abc123") is None and find_retirement("ft:") is None


def test_names_the_page_that_a_date_is_from() -> None:
    on_the_page, in_the_library = find_retirement("claude-opus-4-1-20250805"), find_retirement("claude-1.3-100k")
    assert on_the_page and on_the_page.source.startswith("https://platform.claude.com/")
    assert in_the_library and in_the_library.source.startswith("https://github.com/anthropics/")


@pytest.mark.parametrize(("today", "gone"), [(-1, False), (0, True), (1, True)], indirect=["today"])
def test_a_refusal_on_the_last_day_is_the_shutdown(today: None, gone: bool) -> None:
    completion = Completion(
        api="chat", outcome=Outcome.ERROR, status_code=404, error="HTTP 404: not found", latency_ms=1
    )
    result = CaseResult(
        case_id="a", sample=0, role=Role.BASELINE, provider="openai", model="gpt-4o", completion=completion
    )
    assert is_shut_down(result) is gone
