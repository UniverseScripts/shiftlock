import pytest
from pydantic import ValidationError

from shiftlock.config import FixConfig
from shiftlock.domain import Role, TestCase
from shiftlock.errors import ConfigError
from shiftlock.estimate import estimate_run, planned_calls
from shiftlock.fix import apply_fix, apply_fix_to_suite, suggest_fix
from tests.conftest import FakeProvider, completion, make_config, schema_case
from tests.test_runner import run

LUNA_TOOLS_ERROR = (
    "HTTP 400: Error code: 400 - On this model, function tools conflict with the default 'reasoning_effort' in "
    "Chat Completions. To disable reasoning in Chat, set 'reasoning_effort' to 'none'."
)
LUNA_TEMPERATURE_ERROR = (
    "HTTP 400: Error code: 400 - Unsupported value: 'temperature' does not support 0.0 with this model. "
    "Only the default (1) value is supported."
)
LUNA_MAX_TOKENS_ERROR = (
    "HTTP 400: Error code: 400 - Unsupported parameter: 'max_tokens' is not supported with this model. "
    "Use 'max_completion_tokens' instead."
)
CLAUDE_TEMPERATURE_ERROR = "HTTP 400: Error code: 400 - `temperature` is deprecated for this model."


def logged_case(**fields: object) -> TestCase:
    return schema_case().model_copy(update=fields)


def fix(**fields: object) -> FixConfig:
    return FixConfig.model_validate(fields)


def test_fix_sets_and_removes_settings_without_touching_the_logged_case() -> None:
    logged = logged_case(settings={"stop": ["END"], "seed": 7})
    fixed = apply_fix(logged, fix(set={"reasoning_effort": "none"}, remove=["stop"]))
    assert fixed.settings == {"seed": 7, "reasoning_effort": "none"}
    assert logged.settings == {"stop": ["END"], "seed": 7}


def test_fix_changes_temperature() -> None:
    assert apply_fix(logged_case(temperature=0.2), fix(set={"temperature": 1})).temperature == 1
    assert apply_fix(logged_case(temperature=0.2), fix(remove=["temperature"])).temperature is None


def test_removing_max_tokens_keeps_the_limit_under_the_new_name() -> None:
    fixed = apply_fix(logged_case(max_tokens=300, max_tokens_field="max_tokens"), fix(remove=["max_tokens"]))
    assert (fixed.max_tokens_field, fixed.max_tokens) == ("max_completion_tokens", 300)


def test_setting_a_token_limit_replaces_the_logged_one() -> None:
    logged = logged_case(max_tokens=300, max_tokens_field="max_tokens")
    fixed = apply_fix(logged, fix(set={"max_completion_tokens": 900}))
    assert (fixed.max_tokens_field, fixed.max_tokens) == ("max_completion_tokens", 900)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"set": {"model": "other"}},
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


@pytest.mark.parametrize(
    ("model", "error", "expected"),
    [
        ("gpt-6-luna", LUNA_TOOLS_ERROR, {"set": {"reasoning_effort": "none"}, "remove": []}),
        ("gpt-6-luna", LUNA_TEMPERATURE_ERROR, {"set": {"reasoning_effort": "none"}, "remove": []}),
        ("gpt-6-luna", LUNA_MAX_TOKENS_ERROR, {"set": {}, "remove": ["max_tokens"]}),
        ("claude-haiku-5-5", CLAUDE_TEMPERATURE_ERROR, {"set": {}, "remove": ["temperature"]}),
    ],
)
def test_known_rejections_get_the_documented_fix(model: str, error: str, expected: dict[str, object]) -> None:
    suggestion = suggest_fix(model, [error], [logged_case()])
    assert suggestion is not None
    assert suggestion.fix.model_dump() == expected
    assert "https://" in str(suggestion)


def test_suggests_everything_the_new_model_will_refuse_at_once() -> None:
    """The API reports one problem per request, so max_tokens stays hidden behind the temperature error."""
    logged = logged_case(temperature=0, max_tokens=300, max_tokens_field="max_tokens")
    suggestion = suggest_fix("gpt-6-luna", [LUNA_TEMPERATURE_ERROR], [logged])
    assert "`fix: {remove: [max_tokens], set: {reasoning_effort: none}}`" in str(suggestion)


def test_completes_a_fix_that_is_not_enough() -> None:
    planned = fix(set={"reasoning_effort": "none", "verbosity": "low"}, remove=["stop"])
    suggestion = suggest_fix("gpt-6-luna", [LUNA_MAX_TOKENS_ERROR], [logged_case()], planned)
    assert suggestion is not None
    assert suggestion.fix.set == planned.set
    assert suggestion.fix.remove == ["stop", "max_tokens"]


def test_unknown_rejections_get_no_suggestion() -> None:
    assert suggest_fix("gpt-6-luna", ["HTTP 400: something else"], [logged_case()]) is None
    assert suggest_fix("some-other-model", [LUNA_TOOLS_ERROR], [logged_case()]) is None
