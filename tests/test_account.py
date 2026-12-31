"""A key that doesn't work, credit that is used up, no network: that says nothing about either model."""

import asyncio
import itertools
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner, Result

from shiftlock import cli, compare
from shiftlock.domain import Completion, Role, TestCase
from shiftlock.errors import ExitCode, ProviderError
from shiftlock.estimate import Call, planned_calls
from shiftlock.providers.anthropic_messages import AnthropicMessages
from shiftlock.providers.openai_chat import OpenAIChat
from shiftlock.runner import RunOutcome, run_suite
from shiftlock.suite import save_suite
from tests.conftest import FakeProvider, completion, make_config, schema_case

GOOD = completion('{"intent": "refund"}')
USED_UP = "Your credit balance is too low to access the Anthropic API."
CONFIG = """
version: 1
suite: .shiftlock/suites/default.jsonl
baseline: {provider: openai, model: base-model}
candidate: {provider: openai, model: new-model}
concurrency: 1
thresholds: {min_cases: 1}
"""


def no_account() -> ProviderError:
    return ProviderError(f"HTTP 400: {USED_UP}", status_code=400, retryable=False, account=True)


def no_network() -> ProviderError:
    return ProviderError("Connection error.", status_code=None, retryable=True)


def refused() -> ProviderError:
    return ProviderError("HTTP 400: Unsupported parameter", status_code=400, retryable=False)


def from_openai(message: str, code: str | None = None, kind: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def from_claude(message: str, kind: str = "invalid_request_error", **details: object) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message, "details": details or None}}


def error_of(
    adapter: OpenAIChat | AnthropicMessages, status: int, body: object, headers: dict[str, str] | None = None
) -> ProviderError:
    return error_with(adapter, lambda request: httpx2.Response(status, json=body, headers=headers))


def error_with(
    adapter: OpenAIChat | AnthropicMessages, api: Callable[[httpx2.Request], httpx2.Response]
) -> ProviderError:
    """What shiftlock makes of a reply, with the provider's own library over an in-memory API."""
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(api))
    adapter._client = adapter._client.with_options(http_client=client)  # type: ignore[assignment]
    with pytest.raises(ProviderError) as raised:
        asyncio.run(adapter.complete(schema_case(), "some-model", 10))
    return raised.value


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, from_openai("Incorrect API key provided", "invalid_api_key")),
        (403, from_openai("Country, region, or territory not supported", "unsupported_country_region_territory")),
        (429, from_openai("You exceeded your current quota", "insufficient_quota", "insufficient_quota")),
        (429, from_openai("Your balance is depleted", "credit_balance_exhausted")),
        (429, from_openai("Limit reached", "organization_spend_limit_exceeded")),
        (429, from_openai("Limit reached", "project_spend_limit_exceeded")),
        (429, from_openai("Limit reached", "api_key_spend_limit_exceeded")),
        (429, from_openai("Limit reached", "organization_usage_limit_exceeded")),
        (402, from_openai("Insufficient credits")),
    ],
)
def test_account_problems_at_openai(status: int, body: dict[str, Any]) -> None:
    error = error_of(OpenAIChat(SecretStr("test")), status, body)
    assert error.concerns_the_account and not error.retryable


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, from_claude(f"{USED_UP} Please go to Plans & Billing to upgrade or purchase credits.")),
        (400, from_claude("You have reached your specified API usage limits. You will regain access on 2027-01-01.")),
        (400, from_claude("You have reached your specified workspace API usage limits. You will regain access soon.")),
        (400, from_claude("This API key is not scoped to a workspace. Requests must include a header.")),
        (402, from_claude("There's an issue with your billing", "billing_error")),
        (403, from_claude("Your API key does not have permission", "permission_error")),
        (
            429,
            from_claude("Your cap is reached", "rate_limit_error", error_code="enforced_spend_limit_reached"),
        ),
    ],
)
def test_account_problems_at_anthropic(status: int, body: dict[str, Any]) -> None:
    error = error_of(AnthropicMessages(SecretStr("test")), status, body)
    assert error.concerns_the_account and not error.retryable


@pytest.mark.parametrize(
    ("status", "message", "retryable"),
    [
        (400, "Unsupported value: 'temperature' does not support 0 with this model.", False),
        (400, "In order to access this model, your organization or workspace must have data retention enabled.", False),
        (404, "The model `some-model` does not exist or you do not have access to it.", False),
        (429, "Rate limit reached for requests", True),
        (500, "The server had an error", True),
    ],
)
def test_other_errors_concern_the_request_or_pass(status: int, message: str, retryable: bool) -> None:
    for error in (
        error_of(OpenAIChat(SecretStr("test")), status, from_openai(message, "some_code")),
        error_of(AnthropicMessages(SecretStr("test")), status, from_claude(message)),
    ):
        assert not error.concerns_the_account and error.retryable is retryable
        assert str(error) == f"HTTP {status}: {message}"  # the provider's sentence, not its whole reply


@pytest.mark.parametrize("body", [["odd"], {"error": "odd"}, {"error": {"message": None}}, {"message": 5}, "odd", {}])
def test_an_error_of_an_odd_form_is_still_an_error(body: object) -> None:
    for adapter in (OpenAIChat(SecretStr("test")), AnthropicMessages(SecretStr("test"))):
        error = error_of(adapter, 502, body)
        assert error.status_code == 502 and error.retryable and str(error).startswith("HTTP 502: ")


@pytest.mark.parametrize(("header", "waits"), [("7", 7.0), ("Fri, 25 Dec 2026 12:00:00 GMT", None), ("", None)])
def test_how_long_to_wait_is_up_to_the_provider(header: str, waits: float | None) -> None:
    for adapter in (OpenAIChat(SecretStr("test")), AnthropicMessages(SecretStr("test"))):
        assert error_of(adapter, 429, from_openai("Slow down"), {"retry-after": header}).retry_after == waits


@pytest.mark.parametrize(
    ("raised", "reason"),
    [
        (httpx2.ConnectError("[Errno 11001] getaddrinfo failed"), r"\[Errno 11001\] getaddrinfo failed"),
        (httpx2.ReadTimeout(""), "Request (to .+ )?timed out"),  # newer libraries name the host too
    ],
)
def test_a_missing_answer_names_the_host_and_the_reason(raised: httpx2.TransportError, reason: str) -> None:
    def fail(request: httpx2.Request) -> httpx2.Response:
        raise raised

    for adapter, host in (
        (OpenAIChat(SecretStr("test")), "api.openai.com"),
        (AnthropicMessages(SecretStr("test")), "api.anthropic.com"),
    ):
        error = error_with(adapter, fail)
        assert re.match(f"no answer from {host}: {reason}", str(error))
        assert error.retryable and error.status_code is None


def models_that(respond: Callable[[int, str], Completion | ProviderError]) -> FakeProvider:
    """`respond` gets the number of the call, counted from 1, and the name of the model."""
    numbers = itertools.count(1)
    return FakeProvider(lambda case, model: respond(next(numbers), model))


def run(provider: FakeProvider, roles: tuple[Role, ...] = (Role.BASELINE, Role.CANDIDATE)) -> RunOutcome:
    """Five requests, one call after the other."""
    calls = planned_calls([schema_case(f"c{number}") for number in range(5)], [], 1)

    async def no_sleep(_: float) -> None:
        return None

    calls = [call for call in calls if call.role in roles]
    return asyncio.run(run_suite(calls, make_config(concurrency=1), {role: provider for role in Role}, {}, no_sleep))


def test_a_problem_at_the_first_call_ends_the_run() -> None:
    provider = models_that(lambda number, model: no_account())
    with pytest.raises(ProviderError, match="credit balance is too low"):
        run(provider)
    assert len(provider.calls) == 1


def test_a_problem_later_keeps_what_was_answered() -> None:
    provider = models_that(lambda number, model: GOOD if number <= 4 else no_account())
    outcome = run(provider)
    assert len(outcome.results) == 4 and len(provider.calls) == 5
    assert outcome.stopped == f"the provider turned your account away (HTTP 400: {USED_UP}) after 4 of 10 calls"


def test_old_answers_alone_are_nothing_to_judge() -> None:
    """They are saved anyway, so an error loses nothing and says more than a verdict."""
    provider = models_that(lambda number, model: GOOD if model == "base-model" else no_account())
    with pytest.raises(ProviderError):
        run(provider)
    assert [model for _, model in provider.calls] == ["base-model", "new-model"]


def test_saving_keeps_the_old_answers_until_then() -> None:
    outcome = run(models_that(lambda number, model: GOOD if number <= 2 else no_account()), (Role.BASELINE,))
    assert len(outcome.results) == 2 and outcome.stopped and "after 2 of 5 calls" in outcome.stopped


def test_the_new_models_answers_are_not_lost() -> None:
    provider = models_that(lambda number, model: GOOD if number in {2, 3} else no_account())
    calls = [Role.CANDIDATE, Role.BASELINE]  # the new model answers first, then the old one's account fails
    outcome = asyncio.run(
        run_suite(
            [Call(schema_case(f"c{number}"), 0, role) for number, role in enumerate(calls)],
            make_config(concurrency=1),
            {Role.CANDIDATE: FakeProvider(lambda case, model: GOOD), Role.BASELINE: provider},
            {},
        )
    )
    assert [result.role for result in outcome.results] == [Role.CANDIDATE] and outcome.stopped


def test_without_a_network_a_run_ends_after_one_call() -> None:
    provider = models_that(lambda number, model: no_network())
    with pytest.raises(ProviderError, match="Connection error"):
        run(provider)
    assert len(provider.calls) == 4  # the four tries of one call


def test_a_connection_that_breaks_later_costs_one_answer() -> None:
    outcome = run(models_that(lambda number, model: no_network() if 3 <= number <= 6 else GOOD))
    assert len(outcome.results) == 10 and outcome.stopped is None
    assert [result.completion.error for result in outcome.results].count("Connection error.") == 1


@pytest.fixture
def models(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Completion | ProviderError]:
    """What each model says, by its name. The dictionary can be changed between two commands."""
    Path("shiftlock.yaml").write_text(CONFIG, encoding="utf-8")
    save_suite([text_case("a"), text_case("b")], "default")
    says: dict[str, Completion | ProviderError] = {"base-model": GOOD, "new-model": GOOD}
    monkeypatch.setattr(compare, "create_provider", lambda name: FakeProvider(lambda case, model: says[model]))
    return says


def text_case(case_id: str) -> TestCase:
    return schema_case(case_id).model_copy(update={"messages": [{"role": "user", "content": f"Message {case_id}"}]})


def invoke(*arguments: str) -> Result:
    return CliRunner().invoke(cli.app, [*arguments, "--yes"])


def test_an_account_problem_is_never_saved_as_an_answer(models: dict[str, Completion | ProviderError]) -> None:
    models["base-model"] = no_account()
    assert USED_UP in str(invoke("save").exception)
    models["base-model"] = GOOD
    assert "Saved 2 answer(s)" in invoke("save").output
    assert invoke("run").exit_code == ExitCode.GO


def test_the_new_models_account_problem_is_no_verdict(models: dict[str, Completion | ProviderError]) -> None:
    models["new-model"] = no_account()
    result = invoke("run")
    assert USED_UP in str(result.exception) and not Path(".shiftlock/runs").exists()


def test_a_refusal_is_asked_again_as_long_as_the_old_model_runs(models: dict[str, Completion | ProviderError]) -> None:
    """It can be an account problem that shiftlock doesn't know, and after the shutdown it is too late to ask."""
    models["base-model"] = refused()
    first = invoke("save")
    assert "Saved 0 answer(s)" in first.output and "HTTP 400: Unsupported parameter" in first.output
    assert first.exit_code == ExitCode.INCONCLUSIVE
    models["base-model"] = GOOD
    assert "Saved 2 answer(s)" in invoke("save").output
    models["base-model"] = ProviderError("HTTP 404: base-model was retired", status_code=404, retryable=False)
    assert invoke("run").exit_code == ExitCode.GO  # the answers count, not the refusals from before
