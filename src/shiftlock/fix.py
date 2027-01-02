"""The user's planned change to their requests, and the documented changes shiftlock can suggest."""

import json
import re
from collections.abc import Collection
from dataclasses import dataclass

import yaml

from shiftlock.checks import has_to_call
from shiftlock.config import TOKEN_LIMITS, FixConfig
from shiftlock.domain import TestCase
from shiftlock.errors import ConfigError
from shiftlock.words import count, listed

GPT_6_GUIDE = "https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra"
REASONING_GUIDE = "https://developers.openai.com/api/docs/guides/reasoning"
RESPONSES_GUIDE = "https://developers.openai.com/api/docs/guides/migrate-to-responses"
CHAT_REFERENCE = "https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create"
CLAUDE_NOTES = "https://platform.claude.com/docs/en/release-notes/overview"
CLAUDE_ERRORS = "https://platform.claude.com/docs/en/api/errors"


@dataclass(frozen=True)
class KnownRefusal:
    """A setting that these models refuse, and the change that helps. `fix` is None if no setting does."""

    models: tuple[str, ...]
    setting: str
    error: str
    fix: FixConfig | None
    source: str | None = None
    """The provider's page on this change. None if we only saw it in our own test."""
    dead_end: str = ""
    """What to tell the user if no setting helps."""
    except_for: tuple[str, ...] = ()

    def concerns(self, model: str) -> bool:
        return model.startswith(self.models) and not model.startswith(self.except_for)


@dataclass(frozen=True)
class Suggestion:
    fix: FixConfig | None
    """The whole fix, including what the user planned already. None if there is nothing to add to it."""
    covers: list[str]
    """The refused settings that it takes care of."""
    sources: list[str]
    undocumented: list[str]
    dead_ends: list[str]
    cut_off: int
    """How many answers of the new model hit the token limit."""
    completes_a_fix: bool

    @property
    def lines(self) -> list[str]:
        if not self.fix:
            return self.dead_ends
        change = {name: value for name, value in self.fix.model_dump().items() if value}
        line = yaml.safe_dump({"fix": change}, default_flow_style=True, width=1000).strip()[1:-1]
        action = f"change it to `{line}` in" if self.completes_a_fix else f"add `{line}` to"
        told = [f"fix to try: {action} shiftlock.yaml and run again"]
        if self.covers:
            told.append(f"It covers {listed(self.covers)}")
        if self.cut_off:
            cut_off = count(self.cut_off, "answer")
            told.append(f"Your token limit cut off {cut_off} of the new model, so this raises it")
        if self.undocumented:
            told.append(f"Not documented, seen in our own test: {', '.join(self.undocumented)}")
        if self.sources:
            told.append(f"Documented here: {', '.join(self.sources)}")
        return [". ".join(told), *self.dead_ends]


def remove(*settings: str) -> FixConfig:
    return FixConfig(remove=list(settings))


# Every setting below was tried on every model below, on the real API (2026-12-25).
CAN_STOP_REASONING = ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-luna", "gpt-6-sol", "gpt-6.1-terra")
ALWAYS_REASON = ("gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra")
DONT_REASON_BY_DEFAULT = ("gpt-5.4-mini", "gpt-5.4-nano")
NEWER_OPENAI_MODELS = CAN_STOP_REASONING + ALWAYS_REASON + DONT_REASON_BY_DEFAULT

STOP_REASONING = FixConfig(set={"reasoning_effort": "none"})
ROLE_FUNCTION = "role function"
FORCED_CALL = "forced tool call"
ASSISTANT_LAST = "assistant message at the end"
# Both lists are from Anthropic's page on errors; tried on 2026-12-25 with Haiku 5.5, Sonnet 5.6, Opus 5.5 and Opus 5.6.
CHOOSE_TOOLS_FREELY = (
    *("claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-5", "claude-sonnet-5-6"),
    *("claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2"),
)
START_THEIR_ANSWERS = (
    *("claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-4-6"),
    *("claude-haiku-5", "claude-sonnet-5", "claude-opus-5", "claude-fable-5", "claude-mythos"),
)
# "Claude 4.7 and later models" take only the defaults: https://platform.claude.com/docs/en/api/migration-2026-10-21
STILL_TAKE_A_TEMPERATURE = (
    *("claude-2", "claude-3", "claude-instant", "claude-haiku-4", "claude-sonnet-4"),
    *("claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2", "claude-opus-4-5", "claude-opus-4-6"),
)
TOOLS_ERROR = "function tools conflict with the (default|requested) 'reasoning_effort'"
SAMPLING_ERRORS = {
    "temperature": "'temperature' does not support",
    "top_p": 'omit the listed fields.*"top_p"',
    "logprobs": 'omit the listed fields.*"logprobs"',
    "presence_penalty": 'omit the listed fields.*"presence_penalty"',
    "frequency_penalty": 'omit the listed fields.*"frequency_penalty"',
}
HARMLESS = {"temperature": 1, "top_p": 1, "logprobs": False, "presence_penalty": 0, "frequency_penalty": 0}

KNOWN_REFUSALS = (
    KnownRefusal(
        NEWER_OPENAI_MODELS, "max_tokens", "'max_tokens' is not supported", remove("max_tokens"), CHAT_REFERENCE
    ),
    KnownRefusal(NEWER_OPENAI_MODELS, "stop", "'stop' is not supported", remove("stop"), CHAT_REFERENCE),
    KnownRefusal(NEWER_OPENAI_MODELS, "logit_bias", "'logit_bias' is not supported", remove("logit_bias")),
    KnownRefusal(CAN_STOP_REASONING, "tools", TOOLS_ERROR, STOP_REASONING, RESPONSES_GUIDE),
    *(KnownRefusal(CAN_STOP_REASONING, name, SAMPLING_ERRORS[name], STOP_REASONING, GPT_6_GUIDE) for name in HARMLESS),
    # With reasoning off, gpt-6-luna answers a penalty with a server error. The five others accept it.
    *(
        KnownRefusal(("gpt-6-luna",), name, f"{SAMPLING_ERRORS[name]}|^HTTP 500", remove(name))
        for name in ("presence_penalty", "frequency_penalty")
    ),
    KnownRefusal(
        ALWAYS_REASON,
        "tools",
        TOOLS_ERROR,
        None,
        GPT_6_GUIDE,
        "function tools here: OpenAI offers them for this model only in its Responses API, "
        "which shiftlock can't test yet",
    ),
    KnownRefusal(
        NEWER_OPENAI_MODELS,
        ROLE_FUNCTION,
        r"\.role' does not support 'function'",
        None,
        CHAT_REFERENCE,
        "messages with the role `function`: your app has to send `tools` and the role `tool` instead of `functions`",
    ),
    KnownRefusal(
        ALWAYS_REASON,
        "reasoning_effort",
        "'reasoning_effort' does not support 'none'",
        remove("reasoning_effort"),
        REASONING_GUIDE,
    ),
    *(
        KnownRefusal(
            ALWAYS_REASON,
            name,
            SAMPLING_ERRORS[name],
            remove(name, "top_logprobs") if name == "logprobs" else remove(name),
            GPT_6_GUIDE,
        )
        for name in HARMLESS
    ),
    *(
        KnownRefusal(
            ("claude-",),
            name,
            f"`{name}` is deprecated for this model",
            remove(name),
            CLAUDE_NOTES,
            except_for=STILL_TAKE_A_TEMPERATURE,
        )
        for name in ("temperature", "top_p", "top_k")
    ),
    KnownRefusal(
        CHOOSE_TOOLS_FREELY,
        FORCED_CALL,
        "tool_choice: type .* not supported",
        None,
        CLAUDE_ERRORS,
        "a forced tool call: your app has to leave `tool_choice` on auto, ask for the tool in the prompt and check "
        "that the answer calls it",
    ),
    KnownRefusal(
        START_THEIR_ANSWERS,
        ASSISTANT_LAST,
        "assistant message prefill",
        None,
        CLAUDE_ERRORS,
        "a conversation that ends with an assistant message: your app has to end it with a user message",
    ),
)


def suggest_fix(
    model: str,
    errors: list[str],
    cases: list[TestCase],
    planned: FixConfig | None = None,
    cut_off: Collection[str] = (),
    default_limit: int = 2048,
) -> Suggestion | None:
    """One change for all that goes wrong with these requests, on top of the user's planned fix.

    An API reports one problem per request, so one known error is enough to look up all the others. `cut_off` names the
    requests whose answer hit the token limit, and a new limit is never below `default_limit`.
    """
    refused = [
        known for known in KNOWN_REFUSALS if known.concerns(model) and any(sends(case, known.setting) for case in cases)
    ]
    if not any(re.search(known.error, error, re.IGNORECASE) for known in refused for error in errors):
        refused = []
    start = planned or FixConfig.model_construct(set={}, remove=[])
    missing = [
        (known, known.fix)
        for known in refused
        if known.fix and not (known.fix.set.items() <= start.set.items() and {*known.fix.remove} <= {*start.remove})
    ]
    dead_ends = [
        f"no setting makes {model} accept {known.dead_end} ({known.source})" for known in refused if not known.fix
    ]
    limit = higher_limit(model, cases, cut_off, default_limit) if cut_off else {}
    if not missing and not dead_ends and not limit:
        return None
    fixes = [start, *(fix for _, fix in missing)]
    removed = list(dict.fromkeys(name for fix in fixes for name in fix.remove if name not in limit))
    replaced = TOKEN_LIMITS if limit else set()
    change = {
        name: value for fix in fixes for name, value in fix.set.items() if name not in removed and name not in replaced
    }
    return Suggestion(
        fix=FixConfig(set=change | limit, remove=removed) if missing or limit else None,
        covers=list(dict.fromkeys(known.setting for known, _ in missing)),
        sources=list(dict.fromkeys(known.source for known, _ in missing if known.source)),
        undocumented=list(dict.fromkeys(known.setting for known, _ in missing if not known.source)),
        dead_ends=dead_ends,
        cut_off=len(cut_off),
        completes_a_fix=planned is not None,
    )


def higher_limit(model: str, cases: list[TestCase], cut_off: Collection[str], default_limit: int) -> dict[str, int]:
    """A fix is the same for every request with a limit, so the new one is at least as high as any that stands there."""
    limits = {case.id: case.max_tokens for case in cases if case.max_tokens is not None}
    too_low = [case_id for case_id in cut_off if case_id in limits]
    if not too_low:
        return {}
    if model.startswith("claude-"):
        name = "max_tokens"
    elif model.startswith(NEWER_OPENAI_MODELS):
        name = "max_completion_tokens"
    else:
        name = next(case.max_tokens_field for case in cases if case.id in too_low)
    return {name: max(default_limit, *limits.values(), *(2 * limits[case_id] for case_id in too_low))}


def sends(case: TestCase, setting: str) -> bool:
    """Whether the request has this setting with a value that matters."""
    if setting == "max_tokens":
        return case.max_tokens is not None and case.max_tokens_field == "max_tokens"
    if setting == "tools":
        return bool(case.offered_tools)
    if setting == ROLE_FUNCTION:
        return any(message["role"] == "function" for message in case.messages)
    if setting == FORCED_CALL:
        return has_to_call(case.wanted_tool)
    if setting == ASSISTANT_LAST:
        return bool(case.messages[-1]["role"] == "assistant")
    if setting == "reasoning_effort":
        return case.settings.get(setting) == "none"
    value = case.temperature if setting == "temperature" else case.settings.get(setting)
    return value is not None and value != HARMLESS.get(setting)


def apply_fix(case: TestCase, fix: FixConfig) -> TestCase:
    """A token limit replaces the one in the request. A request without a limit stays without one."""
    settings = {name: value for name, value in case.settings.items() if name not in fix.remove}
    changes: dict[str, object] = {
        "taken_away": {name: value for name, value in case.settings.items() if name in fix.remove}
    }
    if "temperature" in fix.remove:
        changes["temperature"] = None
    if "max_tokens" in fix.remove:
        # shiftlock always sends a limit, because the cost cap depends on it. Keep the number under the current name.
        changes["max_tokens_field"] = "max_completion_tokens"
    for name, value in fix.set.items():
        if name == "temperature":
            changes["temperature"] = value
        elif name in TOKEN_LIMITS:
            changes |= {"max_tokens_field": name, "max_tokens": value} if case.max_tokens is not None else {}
        else:
            settings[name] = value
    return case.model_copy(update={**changes, "settings": settings})


def apply_fix_to_suite(cases: list[TestCase], fix: FixConfig) -> list[TestCase]:
    fixed = [apply_fix(case, fix) for case in cases]
    if fixed == cases:
        raise ConfigError(f"fix changes nothing: no request in the suite is affected by `{describe(fix)}`")
    return fixed


def describe(fix: FixConfig) -> str:
    parts = [
        f"set {name}={value if isinstance(value, str) else json.dumps(value)}"
        + (" in requests that have a limit" if name in TOKEN_LIMITS else "")
        for name, value in fix.set.items()
    ]
    for name in fix.remove:
        renamed = name == "max_tokens" and "max_completion_tokens" not in fix.set
        parts.append(f"rename {name} to max_completion_tokens" if renamed else f"remove {name}")
    return ", ".join(parts)
