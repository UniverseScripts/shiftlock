"""The user's planned change to their requests, and the documented changes shiftlock can suggest."""

import json
import re
from dataclasses import dataclass

import yaml

from shiftlock.config import FixConfig
from shiftlock.domain import TestCase
from shiftlock.errors import ConfigError


@dataclass(frozen=True)
class Suggestion:
    model_prefix: str
    error: str
    fix: FixConfig
    source: str

    def __str__(self) -> str:
        change = {name: value for name, value in self.fix.model_dump().items() if value}
        line = yaml.safe_dump({"fix": change}, default_flow_style=True, width=1000).strip()[1:-1]
        return f"documented fix to try: add `{line}` to shiftlock.yaml and run again ({self.source})"


# Only rejections reproduced against the real API, each with the provider page that documents the change.
SUGGESTIONS = (
    Suggestion(
        model_prefix="gpt-6-luna",
        # One change clears both: with reasoning off, the model also accepted temperature (reproduced 2026-12-23).
        error=r"function tools conflict with the default 'reasoning_effort'|'temperature' does not support",
        fix=FixConfig(set={"reasoning_effort": "none"}),
        source="https://help.openai.com/en/articles/20001600-migrating-from-gpt-4x-to-gpt-6-luna",
    ),
    Suggestion(
        model_prefix="claude-",
        error=r"`temperature` is deprecated for this model",
        fix=FixConfig(remove=["temperature"]),
        source="https://platform.claude.com/docs/en/release-notes/overview",
    ),
)


def suggest_fix(model: str, errors: list[str]) -> Suggestion | None:
    for suggestion in SUGGESTIONS:
        if model.startswith(suggestion.model_prefix) and any(
            re.search(suggestion.error, error, re.IGNORECASE) for error in errors
        ):
            return suggestion
    return None


def apply_fix(case: TestCase, fix: FixConfig) -> TestCase:
    changes: dict[str, object] = {}
    settings = {name: value for name, value in case.settings.items() if name not in fix.remove}
    if "temperature" in fix.remove:
        changes["temperature"] = None
    if "max_tokens" in fix.remove:
        # shiftlock always sends a limit, because the cost cap depends on it. Keep the number under the current name.
        changes["max_tokens_field"] = "max_completion_tokens"
    for name, value in fix.set.items():
        if name == "temperature":
            changes["temperature"] = value
        elif name in ("max_tokens", "max_completion_tokens"):
            changes |= {"max_tokens_field": name, "max_tokens": value}
        else:
            settings[name] = value
    return case.model_copy(update={**changes, "settings": settings})


def apply_fix_to_suite(cases: list[TestCase], fix: FixConfig) -> list[TestCase]:
    fixed = [apply_fix(case, fix) for case in cases]
    if fixed == cases:
        raise ConfigError(f"fix changes nothing: no request in the suite is affected by `{describe(fix)}`")
    return fixed


def describe(fix: FixConfig) -> str:
    parts = [f"set {name}={value if isinstance(value, str) else json.dumps(value)}" for name, value in fix.set.items()]
    return ", ".join(parts + [f"remove {name}" for name in fix.remove])
