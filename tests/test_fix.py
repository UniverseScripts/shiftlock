import asyncio
import json
from typing import Any

import pytest
from pydantic import ValidationError

from shiftlock.config import FixConfig
from shiftlock.domain import Role, TestCase
from shiftlock.errors import ConfigError, ProviderError
from shiftlock.estimate import estimate_run, planned_calls
from shiftlock.fix import apply_fix, apply_fix_to_suite, describe, suggest_fix
from tests.conftest import (
    LOOKUP_TOOL,
    FakeProvider,
    completion,
    make_config,
    openai_with_fake_api,
    schema_case,
)
from tests.test_runner import run

LUNA_TOOLS_ERROR = (
    "HTTP 400: On this model, function tools conflict with the default 'reasoning_effort' in "
    "Chat Completions. To disable reasoning in Chat, set 'reasoning_effort' to 'none'."
)
LUNA_TEMPERATURE_ERROR = (
    "HTTP 400: Unsupported value: 'temperature' does not support 0.0 with this model. "
    "Only the default (1) value is supported."
)
LUNA_MAX_TOKENS_ERROR = (
    "HTTP 400: Unsupported parameter: 'max_tokens' is not supported with this model. "
    "Use 'max_completion_tokens' instead."
)
CLAUDE_TEMPERATURE_ERROR = "HTTP 400: `temperature` is deprecated for this model."
SOL_TOOLS_ERROR = (
    "HTTP 400: On this model, function tools conflict with the default 'reasoning_effort' in "
    "Chat Completions. For reasoning across tool turns, check whether /v1/responses supports your model and settings."
)
SERVER_ERROR = "HTTP 500: The server had an error while processing your request. Sorry about that!"

CAN_STOP_REASONING = ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-luna", "gpt-6-sol", "gpt-6.1-terra"]
ALWAYS_REASON = ["gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"]
DONT_REASON_BY_DEFAULT = ["gpt-5.4-mini", "gpt-5.4-nano"]


def refusal(model: str, body: dict[str, Any]) -> str | None:
    """What the real API answered on 2026-12-25. Like the real one, it reports a single problem per request."""
    for name in ("max_tokens", "stop", "logit_bias"):
        if name in body:
            return f"Unsupported parameter: '{name}' is not supported with this model."
    effort = body.get("reasoning_effort")
    if effort == "none" and model in ALWAYS_REASON:
        return "Unsupported value: 'reasoning_effort' does not support 'none' with this model."
    if "top_logprobs" in body and not body.get("logprobs"):
        return "'top_logprobs' is only allowed when 'logprobs' is enabled."
    if effort == "none" or model in DONT_REASON_BY_DEFAULT:
        return None
    if body.get("tools"):
        return "On this model, function tools conflict with the default 'reasoning_effort' in Chat Completions."
    if body.get("temperature", 1) != 1:
        return "Unsupported value: 'temperature' does not support 0 with this model."
    for name, harmless in {"top_p": 1, "logprobs": False, "presence_penalty": 0, "frequency_penalty": 0}.items():
        if body.get(name, harmless) != harmless:
            default = json.dumps({name: harmless})
            return f"With this reasoning effort, omit the listed fields to keep the model's defaults or use {default}."
    return None


def error_for(model: str, case: TestCase) -> str | None:
    """The refusal as shiftlock records it, through the real adapter and SDK."""
    provider = openai_with_fake_api(lambda body: refusal(model, body))
    try:
        asyncio.run(provider.complete(case, model, 100))
    except ProviderError as error:
        return str(error)
    return None


def old_requests() -> list[TestCase]:
    """One request for each setting that a newer model refuses, as an app written for gpt-4o sends it."""
    settings: list[dict[str, object]] = [
        {"stop": ["END"]},
        {"logit_bias": {"1734": -1}},
        {"top_p": 0.8},
        {"logprobs": True, "top_logprobs": 3},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.5},
        {"reasoning_effort": "none"},
    ]
    return [
        logged_case(id="limit", max_tokens=300, max_tokens_field="max_tokens"),
        logged_case(id="temperature", temperature=0),
        logged_case(id="tools", tools=[LOOKUP_TOOL]),
        *(logged_case(id=next(iter(values)), settings=values) for values in settings),
    ]


def logged_case(**fields: object) -> TestCase:
    return schema_case().model_copy(update=fields)


def fix(**fields: object) -> FixConfig:
    return FixConfig.model_validate(fields)


def test_fix_sets_and_removes_settings_without_touching_the_logged_case() -> None:
    logged = logged_case(settings={"stop": ["END"], "seed": 7})
    fixed = apply_fix(logged, fix(set={"reasoning_effort": "none"}, remove=["stop"]))
    assert fixed.settings == {"seed": 7, "reasoning_effort": "none"}
    assert fixed.taken_away == {"stop": ["END"]}
    assert logged.settings == {"stop": ["END"], "seed": 7}


def test_fix_changes_temperature() -> None:
    assert apply_fix(logged_case(temperature=0.2), fix(set={"temperature": 1})).temperature == 1
    assert apply_fix(logged_case(temperature=0.2), fix(remove=["temperature"])).temperature is None


def test_removing_max_tokens_keeps_the_limit_under_the_new_name() -> None:
    fixed = apply_fix(logged_case(max_tokens=300, max_tokens_field="max_tokens"), fix(remove=["max_tokens"]))
    assert (fixed.max_tokens_field, fixed.max_tokens) == ("max_completion_tokens", 300)


def test_a_token_limit_under_a_new_name_is_described_as_one() -> None:
    """With "remove max_tokens" the user's code would have no limit, and that isn't what was tested."""
    renamed = fix(set={"reasoning_effort": "none"}, remove=["max_tokens"])
    assert describe(renamed) == "set reasoning_effort=none, rename max_tokens to max_completion_tokens"
    raised = fix(set={"max_completion_tokens": 900}, remove=["max_tokens", "temperature"])
    assert describe(raised) == (
        "set max_completion_tokens=900 in requests that have a limit, remove max_tokens, remove temperature"
    )


def test_setting_a_token_limit_replaces_the_logged_one() -> None:
    logged = logged_case(max_tokens=300, max_tokens_field="max_tokens")
    fixed = apply_fix(logged, fix(set={"max_completion_tokens": 900}))
    assert (fixed.max_tokens_field, fixed.max_tokens) == ("max_completion_tokens", 900)


@pytest.mark.parametrize("removed", [[], ["max_tokens"]])
def test_a_request_without_a_token_limit_never_gets_one(removed: list[str]) -> None:
    """The app lets this answer run as long as it likes. A new limit would cut off what works today."""
    logged = logged_case(max_tokens=None)
    fixed = apply_fix(logged, fix(set={"max_completion_tokens": 900, "seed": 1}, remove=removed))
    assert (fixed.max_tokens, fixed.settings["seed"]) == (None, 1)
    with pytest.raises(ConfigError, match="changes nothing"):
        apply_fix_to_suite([logged], fix(set={"max_tokens": 900}))


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"set": {"model": "other"}},
        {"remove": ["functions"]},
        {"set": {"function_call": "none"}},
        {"set": {"tools": []}},
        {"remove": ["messages"]},
        {"set": {"stream": True}},
        {"set": {"seed": None}},
        {"set": {"stop": ["X"]}, "remove": ["stop"]},
        {"remove": ["max_completion_tokens"]},
        {"set": {"max_completion_tokens": 0}},
        {"set": {"temperature": "hot"}},
    ],
)
def test_invalid_fixes_are_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        fix(**fields)


def test_fix_that_changes_no_request_is_an_error() -> None:
    with pytest.raises(ConfigError, match="changes nothing"):
        apply_fix_to_suite([logged_case()], fix(remove=["stopp"]))


def test_only_the_candidate_is_retested_with_the_fix() -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def responder(case: TestCase, model: str) -> object:
        seen.append((model, case.settings))
        return completion("{}")

    outcome = run(FakeProvider(responder), [logged_case()], fix={"set": {"seed": 1}})  # type: ignore[arg-type]
    assert [result.role for result in outcome.results] == [Role.BASELINE, Role.CANDIDATE, Role.CANDIDATE_WITH_FIX]
    assert sorted(seen, key=str) == [("base-model", {}), ("new-model", {"seed": 1}), ("new-model", {})]


def test_estimate_counts_the_third_set_of_calls() -> None:
    case = logged_case()
    assert estimate_run(planned_calls([case], [], 1), make_config(), {}).calls == 2
    assert estimate_run(planned_calls([case], [case], 1), make_config(), {}).calls == 3


@pytest.mark.parametrize("model", [*CAN_STOP_REASONING, *ALWAYS_REASON, *DONT_REASON_BY_DEFAULT])
def test_one_suggestion_cures_everything_that_a_setting_can_cure(model: str) -> None:
    """The first error is enough: the API reports one problem per request, so the others stay hidden."""
    requests = old_requests()
    first = error_for(model, requests[0])
    assert first is not None
    suggestion = suggest_fix(model, [first], requests)
    assert suggestion is not None
    assert suggestion.fix is not None
    still_refused = {case.id for case in requests if error_for(model, apply_fix(case, suggestion.fix))}
    assert still_refused == ({"tools"} if model in ALWAYS_REASON else set())
    assert len(suggestion.lines) == 1 + len(still_refused), "what no setting can cure is said too"


@pytest.mark.parametrize(
    ("model", "error", "sent", "expected"),
    [
        ("gpt-6-luna", LUNA_TOOLS_ERROR, {"tools": [LOOKUP_TOOL]}, {"set": {"reasoning_effort": "none"}, "remove": []}),
        ("gpt-6-luna", LUNA_TEMPERATURE_ERROR, {"temperature": 0}, {"set": {"reasoning_effort": "none"}, "remove": []}),
        (
            "gpt-6-luna",
            LUNA_MAX_TOKENS_ERROR,
            {"max_tokens": 9, "max_tokens_field": "max_tokens"},
            {"set": {}, "remove": ["max_tokens"]},
        ),
        ("gpt-6.2-sol", LUNA_TEMPERATURE_ERROR, {"temperature": 0}, {"set": {}, "remove": ["temperature"]}),
        ("claude-haiku-5-5", CLAUDE_TEMPERATURE_ERROR, {"temperature": 0}, {"set": {}, "remove": ["temperature"]}),
        (
            "claude-sonnet-5-6",
            CLAUDE_TEMPERATURE_ERROR.replace("temperature", "top_p"),
            {"settings": {"top_p": 0.8}},
            {"set": {}, "remove": ["top_p"]},
        ),
    ],
)
def test_known_rejections_get_the_documented_fix(
    model: str, error: str, sent: dict[str, object], expected: dict[str, object]
) -> None:
    suggestion = suggest_fix(model, [error], [logged_case(**sent)])
    assert suggestion is not None
    assert suggestion.fix is not None
    assert suggestion.fix.model_dump() == expected
    [line] = suggestion.lines
    assert line.startswith("fix to try: add `fix: ")
    assert "Documented here: https://" in line


def test_the_fix_names_every_setting_that_it_covers() -> None:
    """An API names one problem per request, so the others would come as a surprise."""
    logged = logged_case(temperature=0, max_tokens=300, max_tokens_field="max_tokens", tools=[LOOKUP_TOOL])
    suggestion = suggest_fix("gpt-6-luna", [LUNA_MAX_TOKENS_ERROR], [logged])
    assert suggestion is not None
    [line] = suggestion.lines
    assert "run again. It covers max_tokens, tools and temperature. Documented here: https://" in line


def test_harmless_values_stay() -> None:
    """OpenAI's Playground writes all of these into the code that it exports."""
    exported = {"top_p": 1, "frequency_penalty": 0, "presence_penalty": 0, "logprobs": False}
    logged = logged_case(temperature=1, max_tokens=256, max_tokens_field="max_tokens", settings=exported)
    suggestion = suggest_fix("gpt-6.2-sol", [LUNA_MAX_TOKENS_ERROR], [logged])
    assert suggestion is not None
    assert suggestion.fix == fix(remove=["max_tokens"])


def test_a_reasoning_effort_that_works_stays() -> None:
    logged = logged_case(temperature=0, settings={"reasoning_effort": "low"})
    suggestion = suggest_fix("gpt-6.2-sol", [LUNA_TEMPERATURE_ERROR], [logged])
    assert suggestion is not None
    assert suggestion.fix == fix(remove=["temperature"])


def test_says_when_no_setting_helps() -> None:
    suggestion = suggest_fix("gpt-6.2-sol", [SOL_TOOLS_ERROR], [logged_case(tools=[LOOKUP_TOOL])])
    assert suggestion is not None
    assert suggestion.fix is None
    [line] = suggestion.lines
    assert "no setting" in line
    assert "gpt-6.2-sol" in line
    assert "function tools" in line
    assert "Responses API" in line
    assert "https://" in line


def test_a_complete_fix_is_not_suggested_again() -> None:
    planned = fix(remove=["max_tokens", "temperature"])
    suggestion = suggest_fix("gpt-6.2-sol", [SOL_TOOLS_ERROR], [logged_case(tools=[LOOKUP_TOOL])], planned)
    assert suggestion is not None
    assert suggestion.fix is None
    planned = fix(set={"reasoning_effort": "none"})
    assert suggest_fix("gpt-6-luna", [LUNA_TEMPERATURE_ERROR], [logged_case(temperature=0)], planned) is None


def test_lunas_fix_does_not_suit_a_model_that_always_reasons() -> None:
    planned = fix(set={"reasoning_effort": "none"}, remove=["max_tokens"])
    error = "HTTP 400: Unsupported value: 'reasoning_effort' does not support 'none' with this model."
    logged = logged_case(temperature=0, settings={"reasoning_effort": "none"})
    suggestion = suggest_fix("gpt-6.2-sol", [error], [logged], planned)
    assert suggestion is not None
    assert suggestion.fix == fix(remove=["max_tokens", "reasoning_effort", "temperature"])


def test_luna_fails_on_a_penalty_even_with_the_documented_change() -> None:
    """With reasoning off, it answers HTTP 500, which looks like an outage (8 of 8 calls on 2026-12-25)."""
    logged = logged_case(temperature=0, settings={"presence_penalty": 0.5, "frequency_penalty": 0})
    suggestion = suggest_fix("gpt-6-luna", [LUNA_TEMPERATURE_ERROR], [logged])
    assert suggestion is not None
    assert suggestion.fix == fix(set={"reasoning_effort": "none"}, remove=["presence_penalty"])
    assert "It covers temperature and presence_penalty. " in suggestion.lines[0]
    assert "Not documented, seen in our own test: presence_penalty. " in suggestion.lines[0]


def test_a_penalty_is_told_apart_from_an_outage() -> None:
    planned = fix(set={"reasoning_effort": "none"})
    penalty = logged_case(settings={"presence_penalty": 0.5, "reasoning_effort": "none"})
    suggestion = suggest_fix("gpt-6-luna", [SERVER_ERROR], [penalty], planned)
    assert suggestion is not None
    assert suggestion.fix == fix(set={"reasoning_effort": "none"}, remove=["presence_penalty"])
    assert suggest_fix("gpt-6-luna", [SERVER_ERROR], [logged_case()], planned) is None


def test_completes_a_fix_that_is_not_enough() -> None:
    planned = fix(set={"reasoning_effort": "none", "verbosity": "low"}, remove=["stop"])
    logged = logged_case(max_tokens=300, max_tokens_field="max_tokens")
    suggestion = suggest_fix("gpt-6-luna", [LUNA_MAX_TOKENS_ERROR], [logged], planned)
    assert suggestion is not None
    assert suggestion.fix is not None
    assert suggestion.fix.set == planned.set
    assert suggestion.fix.remove == ["stop", "max_tokens"]
    assert "change it to `fix: " in suggestion.lines[0]


def test_unknown_rejections_get_no_suggestion() -> None:
    logged = logged_case(tools=[LOOKUP_TOOL], temperature=0)
    assert suggest_fix("gpt-6-luna", ["HTTP 400: something else"], [logged]) is None
    assert suggest_fix("some-other-model", [LUNA_TOOLS_ERROR], [logged]) is None


@pytest.mark.parametrize(
    ("model", "limits", "expected"),
    [
        ("claude-haiku-5-5", {"label": 5, "summary": 300}, {"max_tokens": 1024}),
        ("claude-haiku-5-5", {"label": 2000}, {"max_tokens": 4000}),
        ("claude-haiku-5-5", {"label": 5, "summary": 8000}, {"max_tokens": 8000}),  # no other request loses room
        ("claude-haiku-5-5", {"label": 5, "letter": None}, {"max_tokens": 1024}),
        ("gpt-6-luna", {"label": 5}, {"max_completion_tokens": 1024}),
        ("gpt-4.1", {"label": 5}, {"max_tokens": 1024}),
    ],
)
def test_a_limit_that_cut_answers_off_is_raised(
    model: str, limits: dict[str, int | None], expected: dict[str, int]
) -> None:
    cases = [logged_case(id=name, max_tokens=limit, max_tokens_field="max_tokens") for name, limit in limits.items()]
    suggestion = suggest_fix(model, [], cases, cut_off={"label"}, default_limit=1024)
    assert suggestion is not None
    assert suggestion.fix == fix(set=expected)
    [line] = suggestion.lines
    assert line.startswith("fix to try: add `fix: {set: ")
    assert line.endswith("run again. Your token limit cut off 1 answer of the new model, so this raises it")


def test_no_limit_is_raised_for_requests_that_have_none() -> None:
    assert suggest_fix("claude-haiku-5-5", [], [logged_case(id="a", max_tokens=None)], cut_off={"a"}) is None


def test_the_new_limit_has_the_name_of_the_one_that_was_too_low() -> None:
    label = logged_case(id="label", max_tokens=5, max_tokens_field="max_tokens")
    cases = [logged_case(id="letter", max_tokens=None), label]
    suggestion = suggest_fix("gpt-4.1", [], cases, cut_off={"letter", "label"})
    assert suggestion is not None and suggestion.fix == fix(set={"max_tokens": 2048})


def test_a_higher_limit_joins_the_other_changes() -> None:
    cases = [logged_case(id="a", temperature=0), logged_case(id="b", max_tokens=5, max_tokens_field="max_tokens")]
    suggestion = suggest_fix("claude-haiku-5-5", [CLAUDE_TEMPERATURE_ERROR], cases, cut_off={"b"}, default_limit=1024)
    assert suggestion is not None
    assert suggestion.fix == fix(set={"max_tokens": 1024}, remove=["temperature"])
    [line] = suggestion.lines
    assert "https://platform.claude.com" in line
    assert "It covers temperature. Your token limit cut off 1 answer" in line


@pytest.mark.parametrize(
    ("model", "planned", "expected"),
    [
        ("gpt-6-luna", {"remove": ["max_tokens"]}, {"set": {"max_completion_tokens": 1024}, "remove": ["max_tokens"]}),
        ("claude-haiku-5-5", {"remove": ["max_tokens"]}, {"set": {"max_tokens": 1024}, "remove": []}),
        ("claude-haiku-5-5", {"set": {"max_completion_tokens": 9}}, {"set": {"max_tokens": 1024}, "remove": []}),
    ],
)
def test_a_higher_limit_replaces_the_planned_one(
    model: str, planned: dict[str, Any], expected: dict[str, object]
) -> None:
    cases = [apply_fix(logged_case(id="a", max_tokens=5, max_tokens_field="max_tokens"), fix(**planned))]
    suggestion = suggest_fix(model, [], cases, fix(**planned), cut_off={"a"}, default_limit=1024)
    assert suggestion is not None
    assert suggestion.fix is not None
    assert suggestion.fix.model_dump() == expected
