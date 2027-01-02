import re
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shiftlock.command import shiftlock
from shiftlock.domain import Role
from shiftlock.errors import ConfigError
from shiftlock.importers.openai_jsonl import UNREPLAYABLE

CONFIG_FILE = Path("shiftlock.yaml")
MAP_FILE = Path("shiftlock-map.yaml")

ProviderName = Literal["openai", "anthropic"]
CheckKind = Literal["contains", "not_contains", "regex", "max_latency_ms", "max_cost_usd"]
NOT_SETTINGS = {"model", "messages", "tools", "tool_choice", "functions", "function_call", "response_format"}
TOKEN_LIMITS = {"max_tokens", "max_completion_tokens"}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ModelTarget(StrictModel):
    provider: ProviderName
    model: str = Field(min_length=1)


class CheckConfig(StrictModel):
    kind: CheckKind
    value: str | float
    blocking: bool = False

    @model_validator(mode="before")
    @classmethod
    def check_value(cls, rule: Any) -> Any:
        """YAML turns 2023, yes and 12:30 into other values without a word, and a rule must not look for those."""
        if not isinstance(rule, dict) or "value" not in rule:
            return rule
        kind, value = rule.get("kind"), rule["value"]
        if kind in ("max_latency_ms", "max_cost_usd"):
            if type(value) not in (int, float) or not value > 0:
                raise ValueError(f"{kind} needs a number above 0")
        elif not isinstance(value, str):
            raise ValueError(f'{kind} needs its value in quotes, such as value: "12:30"')
        elif not value:
            raise ValueError(f"{kind} needs a text to look for")
        elif kind == "regex":
            try:
                re.compile(value)
            except re.error as error:
                raise ValueError(f"regex can't read this pattern: {error}") from error
        return rule


class Thresholds(StrictModel):
    min_cases: int = Field(default=20, ge=1)
    max_error_rate: float = Field(default=0.10, ge=0, le=1)
    max_cost_increase: float = Field(default=0.20, ge=0)
    max_latency_increase: float = Field(default=0.20, ge=0)


class FixConfig(StrictModel):
    """A change to the request settings. Only a second round of calls to the new model gets it."""

    set: dict[str, Any] = {}
    remove: list[str] = []

    @model_validator(mode="after")
    def check_settings(self) -> Self:
        names = [*self.set, *self.remove]
        problems = {
            "needs at least one setting under `set` or `remove`": not names,
            f"can only change settings, not {', '.join(sorted(NOT_SETTINGS))}": NOT_SETTINGS.intersection(names),
            f"can't use {', '.join(UNREPLAYABLE)}: shiftlock doesn't send them": UNREPLAYABLE.keys() & names,
            "has a setting under both `set` and `remove`": self.set.keys() & self.remove,
            "has an empty value under `set`; use `remove` instead": None in self.set.values(),
            "sets both max_tokens and max_completion_tokens": len(TOKEN_LIMITS & self.set.keys()) > 1,
            "can't remove max_completion_tokens: shiftlock always sends a limit": "max_completion_tokens"
            in self.remove,
            "needs a whole number above 0 as the token limit": any(
                type(self.set[name]) is not int or self.set[name] < 1 for name in TOKEN_LIMITS & self.set.keys()
            ),
            "needs a number as the temperature": type(self.set.get("temperature", 1)) not in (int, float),
        }
        for problem, found in problems.items():
            if found:
                raise ValueError(problem)
        return self


class Config(StrictModel):
    """`old` and `new` in the file. `baseline` and `candidate` work there too, and the code says these."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_by_name=True, validate_by_alias=True)
    version: Literal[1]
    suite: Path
    baseline: ModelTarget = Field(alias="old")
    candidate: ModelTarget = Field(alias="new")
    checks: list[CheckConfig] = []
    thresholds: Thresholds = Thresholds()
    samples_per_case: int = Field(default=1, ge=1, le=10)
    concurrency: int = Field(default=4, ge=1, le=32)
    max_tokens: int = Field(default=2048, ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0)
    prices: Path | None = None
    fix: FixConfig | None = None

    def target(self, role: Role) -> ModelTarget:
        return self.baseline if role is Role.BASELINE else self.candidate


TEMPLATE = """\
version: 1
suite: .shiftlock/suites/default.jsonl
old:
  provider: anthropic
  model: replace-with-current-model-id
new:
  provider: anthropic
  model: replace-with-replacement-model-id
samples_per_case: 3  # how often each request is asked
concurrency: 4
max_tokens: 2048  # for requests that set no limit
max_cost_usd: 5  # a run stops before it costs more
thresholds:
  min_cases: 20
  max_error_rate: 0.10
  max_cost_increase: 0.20
  max_latency_increase: 0.20
checks: []
# To retest with a change you plan to make, uncomment this. Only the new model gets the change.
# fix:
#   set: {reasoning_effort: none}
#   remove: [stop]
"""


def load_config(path: Path = CONFIG_FILE) -> Config:
    if not path.exists():
        raise ConfigError(f"{path} not found. Run `{shiftlock('init')}` first.")
    return load_yaml(path, Config)


def load_yaml[Content: BaseModel](path: Path, content: type[Content]) -> Content:
    try:
        return content.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except UnicodeDecodeError as error:
        raise ConfigError(f"{path} is not saved as UTF-8") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}" for issue in error.errors()
        )
        raise ConfigError(f"{path} is invalid: {problems}") from error
