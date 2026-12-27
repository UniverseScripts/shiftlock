import json
from collections.abc import Iterable
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, model_validator

RULE_VERSION = "v1"
REJECTED_REQUEST_CODES = {400, 422}
MOST_LEVELS = 100  # of lists and objects within each other. Python gives up a comparison at some hundred
TOO_DEEP = "nested too deeply"


class Role(StrEnum):
    BASELINE = "baseline"
    CANDIDATE = "candidate"
    CANDIDATE_WITH_FIX = "candidate_with_fix"


class Outcome(StrEnum):
    COMPLETE = "complete"
    TRUNCATED = "truncated"
    REFUSED = "refused"  # by the model, or broken off by the provider, for instance by its content filter
    ERROR = "error"
    MISSING = "missing"  # never asked: the model is shut down and nobody kept its answer, or it can't get this request


class Source(StrEnum):
    """Where an answer comes from."""

    ASKED = "asked"  # by this run
    SAVED = "saved"  # by an earlier run
    LOG = "log"  # the user's own log


class Decision(StrEnum):
    GO = "go"
    CONDITIONAL = "conditional"
    NO_GO = "no-go"
    INCONCLUSIVE = "inconclusive"


class UnreadableError(ValueError):
    """Why this JSON can't be used. The message never quotes it."""


def read_json(text: str | bytes) -> Any:
    """Raises a ValueError for all that isn't JSON or that nobody could compare, as from a model that got stuck."""
    try:
        value = json.loads(text, parse_constant=refuse)
    except (json.JSONDecodeError, UnicodeDecodeError, UnreadableError):
        raise
    except RecursionError:
        raise UnreadableError(TOO_DEEP) from None
    except ValueError:
        raise UnreadableError("a number with too many digits") from None
    level = [value]
    for _ in range(MOST_LEVELS + 1):
        level = [item for one in level if isinstance(one, dict | list) for item in items_of(one)]
        if not level:
            return value
    raise UnreadableError(TOO_DEEP)


def items_of(value: dict[str, Any] | list[Any]) -> Iterable[Any]:
    return value.values() if isinstance(value, dict) else value


def refuse(constant: str) -> None:
    raise UnreadableError(f"{constant} is not JSON")


def whole_characters(value: Any) -> Any:
    """Half an emoji, which JavaScript's `slice` leaves behind, can be neither stored nor sent.

    OpenAI's tokenizer also puts U+FFFD in its place: https://github.com/openai/tiktoken/blob/main/tiktoken/core.py
    """
    if isinstance(value, dict):
        return {whole_characters(name): whole_characters(item) for name, item in value.items()}
    if isinstance(value, list):
        return [whole_characters(item) for item in value]
    if isinstance(value, str):
        try:
            value.encode()
        except UnicodeEncodeError:
            return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return value


class Storable(BaseModel):
    """What comes from a log or an API, and goes into a file."""

    @model_validator(mode="before")
    @classmethod
    def only_whole_characters(cls, values: Any) -> Any:
        return whole_characters(values)


class ToolCall(Storable):
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: str

    @classmethod
    def read(cls, name: str, raw_arguments: str) -> Self:
        """`arguments` is None if they are no JSON object that can be used."""
        try:
            arguments = read_json(raw_arguments or "{}")
        except ValueError:
            arguments = None
        found = arguments if isinstance(arguments, dict) else None
        return cls(name=name, arguments=found, raw_arguments=raw_arguments)


class Completion(Storable):
    api: str
    text: str | None = None
    tool_calls: list[ToolCall] = []
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int
    outcome: Outcome
    error: str | None = None
    status_code: int | None = None
    attempts: int = 1
    answered_by: str | None = None  # the model's name in the reply, which isn't always the one that was asked


def is_rejection(answer: Completion) -> bool:
    """The API calls the request invalid, e.g. because of a removed parameter. It will do so every time."""
    return answer.status_code in REJECTED_REQUEST_CODES


class TestCase(Storable):
    __test__ = False

    id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = []
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    max_tokens_field: str = "max_completion_tokens"
    settings: dict[str, Any] = {}
    """Every other request setting, sent to the provider exactly as logged."""
    not_replayed: list[str] = []
    """Settings in the log that shiftlock can't send, so the verdict doesn't cover them."""
    taken_away: dict[str, Any] = {}
    """Settings that a `fix` removes. The app's code may count on what they do."""
    logged: Completion | None = None
    """The answer that the app got, from the user's log."""
    logged_models: list[str] = []
    """The model's names in the log: what the app asked for, and what the answer says."""
    expected_text: str | None = None
    expected_tool_calls: list[ToolCall] | None = None
    has_personal_data: bool = False

    @property
    def offered_tools(self) -> list[dict[str, Any]]:
        """The tools, also those of an older app, which sends them as `functions`."""
        return self.tools or [{"type": "function", "function": one} for one in self.settings.get("functions") or []]

    @property
    def wanted_tool(self) -> str | dict[str, Any] | None:
        """The tool choice, also that of an older app, which sends it as `function_call`."""
        wanted = self.settings.get("function_call")
        if self.tool_choice is not None or not isinstance(wanted, dict):
            return self.tool_choice or wanted
        return {"type": "function", "function": wanted}


class CaseResult(BaseModel):
    case_id: str
    sample: int
    role: Role
    provider: str
    model: str
    source: Source | None = Source.ASKED  # None if the answer is missing
    completion: Completion
    cost_usd: float | None = None


class CheckResult(BaseModel):
    case_id: str
    sample: int
    role: Role
    check: str
    blocking: bool
    passed: bool
    detail: str = ""


class Verdict(BaseModel):
    decision: Decision
    reasons: list[str]
    usable_cases: int
    total_cases: int
    regressions: list[str]
    advisory_regressions: list[str]
    baseline_pass_rate: float | None
    candidate_pass_rate: float | None
    error_rate: float
    cost_change: float | None
    latency_change: float | None
    rule_version: str = RULE_VERSION
