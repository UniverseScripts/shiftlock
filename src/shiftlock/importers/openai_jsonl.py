"""Import OpenAI chat-completions JSONL: the Batch API shape or the fine-tuning shape."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from openai.types.chat import ChatCompletion
from openai.types.chat.completion_create_params import CompletionCreateParamsBase
from pydantic import ValidationError

from shiftlock.domain import Completion, Outcome, TestCase, ToolCall
from shiftlock.errors import SuiteImportError

ROLES = {"system", "developer", "user", "assistant", "tool"}
READ_FIELDS = {"model", "messages", "tools", "tool_choice", "response_format", "temperature"}
RECORD_FIELDS = {"custom_id", "id", "method", "url"}
KNOWN_SETTINGS = set(CompletionCreateParamsBase.__annotations__)
# Settings shiftlock can't replay, with the values that change nothing. It reads one whole answer per call, prices
# calls at the standard tier (the cost cap depends on it), and must not add test runs to the provider's stored logs.
UNREPLAYABLE: dict[str, tuple[Any, ...]] = {
    "stream": (False,),
    "stream_options": (),
    "n": (1,),
    "service_tier": ("auto", "default"),
    "store": (False,),
    "metadata": (),
}
PERSONAL_DATA_PATTERNS = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    re.compile(r"\+?\d[\d\s().-]{8,}\d"),
]


@dataclass
class ImportResult:
    cases: list[TestCase] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> list[TestCase]:
        return [case for case in self.cases if case.has_personal_data]


def import_openai_jsonl(path: Path, answers: Path | None = None) -> ImportResult:
    """`answers` is the result file of the Batch API that belongs to the requests in `path`."""
    responses = read_batch_results(answers) if answers else {}
    result = ImportResult()
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if isinstance(record, dict) and record.get("custom_id") in responses:
                    record["response"] = responses[record["custom_id"]]
                case = parse_record(record, default_id=f"line-{line_number}")
            except (json.JSONDecodeError, ValueError) as error:
                result.issues.append(f"line {line_number}: {error}")
                continue
            if case.id in seen_ids:
                result.issues.append(f"line {line_number}: duplicate id {case.id!r}")
                continue
            seen_ids.add(case.id)
            result.cases.append(case)
    return result


def read_batch_results(path: Path) -> dict[str, Any]:
    responses = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    record = json.loads(line)
                    responses[record["custom_id"]] = record["response"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    raise SuiteImportError(
                        f"{path} isn't a result file of the Batch API: see line {line_number}"
                    ) from None
    return responses


def parse_record(record: Any, default_id: str) -> TestCase:
    if not isinstance(record, dict):
        raise ValueError("each line must be a JSON object")
    body = record.get("body", record)
    if not isinstance(body, dict):
        raise ValueError("'body' must be an object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise ValueError(f"message with invalid role: {message!r:.80}")

    expected_text: str | None = None
    expected_tool_calls: list[ToolCall] | None = None
    final: dict[str, Any] = {}
    if "body" not in record and messages[-1]["role"] == "assistant":
        final = messages.pop()
        expected_text = final.get("content") if isinstance(final.get("content"), str) else None
        if final.get("tool_calls"):
            expected_tool_calls = [parse_tool_call(call) for call in final["tool_calls"]]
        if not messages:
            raise ValueError("no input messages before the expected assistant reply")

    tools = body.get("tools") or []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or "name" not in tool.get("function", {}):
            raise ValueError("tools must use the OpenAI function shape")

    response_format = body.get("response_format")
    output_schema = None
    if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
        output_schema = response_format.get("json_schema", {}).get("schema")
        try:
            Draft202012Validator.check_schema(output_schema or {})
        except SchemaError as error:
            raise ValueError(f"invalid JSON schema in response_format: {error.message}") from error

    max_tokens_field = "max_tokens" if body.get("max_tokens") else "max_completion_tokens"
    if body.get("max_completion_tokens"):
        max_tokens_field = "max_completion_tokens"
    settings, not_replayed = split_settings(body, max_tokens_field, is_request="body" in record)
    logged = parse_response(record["response"]) if "body" in record and "response" in record else None

    return TestCase(
        id=str(record.get("custom_id") or (body.get("metadata") or {}).get("id") or default_id),
        messages=messages,
        tools=tools,
        tool_choice=body.get("tool_choice"),
        response_format=response_format,
        output_schema=output_schema,
        temperature=body.get("temperature"),
        max_tokens=body.get(max_tokens_field),
        max_tokens_field=max_tokens_field,
        settings=settings,
        not_replayed=not_replayed,
        expected_text=expected_text,
        expected_tool_calls=expected_tool_calls,
        logged=logged,
        has_personal_data=contains_personal_data([messages, final, logged and logged.model_dump(), settings]),
    )


def split_settings(body: dict[str, Any], max_tokens_field: str, is_request: bool) -> tuple[dict[str, Any], list[str]]:
    """Split the remaining fields into settings to send as logged and names shiftlock can't replay.

    A Batch `body` is a real request, so unknown fields are sent and the API decides. A flat line can also hold the
    team's own keys, so only known settings are sent. A null means the setting was not used.
    """
    already_read = READ_FIELDS | {max_tokens_field} | (set() if is_request else RECORD_FIELDS)
    settings: dict[str, Any] = {}
    not_replayed: list[str] = []
    for name, value in body.items():
        if name in already_read or value is None:
            continue
        if name in UNREPLAYABLE:
            if value not in UNREPLAYABLE[name]:
                not_replayed.append(name)
        elif is_request or name in KNOWN_SETTINGS:
            settings[name] = value
        else:
            not_replayed.append(name)
    return settings, sorted(not_replayed)


def parse_response(response: Any) -> Completion | None:
    """The logged answer. The Batch API wraps it in a `body`. None if that call had failed."""
    if isinstance(response, dict) and "body" in response:
        response = response["body"]
    try:
        return to_completion(ChatCompletion.model_validate(response), latency_ms=0)
    except (ValidationError, IndexError):
        return None


def to_completion(response: ChatCompletion, latency_ms: int) -> Completion:
    choice = response.choices[0]
    message = choice.message
    tool_calls = [
        ToolCall(
            name=call.function.name,
            arguments=parse_arguments(call.function.arguments),
            raw_arguments=call.function.arguments,
        )
        for call in message.tool_calls or []
        if call.type == "function"
    ]
    if choice.finish_reason == "length":
        outcome = Outcome.TRUNCATED
    elif message.refusal:
        outcome = Outcome.REFUSED
    else:
        outcome = Outcome.COMPLETE
    return Completion(
        api="openai.chat.completions",
        text=message.content,
        tool_calls=tool_calls,
        input_tokens=response.usage.prompt_tokens if response.usage else None,
        output_tokens=response.usage.completion_tokens if response.usage else None,
        latency_ms=latency_ms,
        outcome=outcome,
    )


def parse_tool_call(call: dict[str, Any]) -> ToolCall:
    function = call.get("function", {})
    raw_arguments = function.get("arguments", "")
    if not isinstance(raw_arguments, str):
        raw_arguments = json.dumps(raw_arguments)
    return ToolCall(
        name=function.get("name", ""), arguments=parse_arguments(raw_arguments), raw_arguments=raw_arguments
    )


def parse_arguments(raw_arguments: str) -> dict[str, Any] | None:
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return None
    return arguments if isinstance(arguments, dict) else None


def contains_personal_data(logged: Any) -> bool:
    return any(pattern.search(text) for text in texts(logged) for pattern in PERSONAL_DATA_PATTERNS)


def texts(value: Any) -> Iterator[str]:
    """Every text and number in a logged request, except the IDs that link a tool call to its result."""
    if isinstance(value, dict):
        for name, item in value.items():
            if name not in ("id", "tool_call_id"):
                yield from texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item)
    elif value is not None:
        yield str(value)
