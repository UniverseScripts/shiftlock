"""Import OpenAI chat-completions JSONL: the Batch API shape or the fine-tuning shape."""

import codecs
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from pydantic import ValidationError

from shiftlock.domain import Completion, Outcome, TestCase, ToolCall
from shiftlock.errors import SuiteImportError

ROLES = {"system", "developer", "user", "assistant", "tool", "function"}
READ_FIELDS = {"model", "messages", "tools", "tool_choice", "response_format", "temperature"}
RECORD_FIELDS = {"custom_id", "id", "method", "url", "response"}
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
# Every pattern looks at a character a fixed number of times, however long the text is.
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]+\.\w")
NUMBER = re.compile(r"\+?\(?\d(?:[\d\t ().-]|\n(?![\d\t ().-]*\n))*\d")
# Dates, times, decimal numbers and Unix times have as many digits as a phone number.
OTHER_NUMBER = re.compile(
    r"(?<![\d.-])"
    r"(?:\d{4}([-./])\d{1,2}\1\d{1,2}|\d{1,2}([-./])\d{1,2}\2\d{4}|\d{1,2}[:.]\d{2}(?:[:.]\d{2})?"
    r"|(?:0|[1-9]\d*)\.\d+|1[5-9]\d{8}(?:\d{3})?)"
    r"(?![\d-]|\.\d)"
)


class BadLineError(ValueError):
    """What is wrong with a line, in words that don't repeat the user's data."""


@dataclass
class ImportResult:
    cases: list[TestCase] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    """The lines that were skipped."""
    unreadable_answers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> list[TestCase]:
        return [case for case in self.cases if case.has_personal_data]


def import_openai_jsonl(path: Path, answers: Path | None = None) -> ImportResult:
    """`answers` is the result file of the Batch API that belongs to the requests in `path`."""
    responses = read_batch_results(answers) if answers else {}
    result = ImportResult()
    ids: set[str] = set()
    for line_number, line in numbered_lines(path):
        try:
            record = read_json(line)
            if isinstance(record, dict) and str(record.get("custom_id")) in responses:
                record["response"] = responses[str(record["custom_id"])]
            case, problem = parse_record(record, default_id=f"line-{line_number}")
        except Exception as error:
            result.issues.append(f"line {line_number}: {in_one_line(error)}")
            continue
        if case.id in ids:
            result.issues.append(f"line {line_number}: duplicate id {case.id!r}")
            continue
        if problem:
            result.unreadable_answers.append(f"line {line_number}: {problem}")
        ids.add(case.id)
        result.cases.append(case)
    unclaimed = len(responses.keys() - ids)
    if unclaimed and unclaimed == len(responses):
        raise SuiteImportError(
            f"none of the {len(ids)} request(s) in {path} has its answer in {answers}: no custom_id is in both files"
        )
    if unclaimed:
        result.notes.append(f"{unclaimed} of {len(responses)} answers in {answers} belong to no request in {path}")
    return result


def numbered_lines(path: Path) -> Iterator[tuple[int, str | bytes]]:
    """Every line is decoded on its own, so an odd byte costs one line and not the file."""
    with path.open("rb") as file:
        is_utf_16 = file.read(2) in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
    if is_utf_16:  # what `>` writes in Windows PowerShell
        with path.open(encoding="utf-16") as text:
            yield from ((number, line) for number, line in enumerate(text, start=1) if line.strip())
    else:
        with path.open("rb") as file:
            yield from ((number, line) for number, line in enumerate(file, start=1) if line.strip())


def read_json(text: str | bytes) -> Any:
    return json.loads(text, parse_constant=refuse)


def refuse(constant: str) -> None:
    raise BadLineError(f"{constant} is not JSON")


def in_one_line(error: Exception) -> str:
    """What went wrong. Python and pydantic would quote the user's data."""
    match error:
        case BadLineError():
            return str(error)
        case UnicodeDecodeError():
            return "not saved as UTF-8"
        case json.JSONDecodeError():
            return f"not valid JSON at character {error.pos + 1} ({error.msg})"
        case ValidationError():
            return "; ".join(f"{'.'.join(map(str, one['loc']))}: {one['msg']}" for one in error.errors())
    return f"shiftlock can't read it ({type(error).__name__})"


def read_batch_results(path: Path) -> dict[str, Any]:
    responses = {}
    for line_number, line in numbered_lines(path):
        try:
            record = read_json(line)
            responses[str(record["custom_id"])] = record["response"]
        except (ValueError, KeyError, TypeError, RecursionError):
            raise SuiteImportError(f"{path} isn't a result file of the Batch API: see line {line_number}") from None
    return responses


def parse_record(record: Any, default_id: str) -> tuple[TestCase, str | None]:
    """The case, and why its logged answer can't be read."""
    if not isinstance(record, dict):
        raise BadLineError("each line must be a JSON object")
    is_request = "body" in record
    body = record.get("body", record)
    if not isinstance(body, dict):
        raise BadLineError("'body' must be an object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadLineError("'messages' must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise BadLineError("a message without a valid role")

    expected_text: str | None = None
    expected_tool_calls: list[ToolCall] | None = None
    final: dict[str, Any] = {}
    if not is_request and messages[-1]["role"] == "assistant":
        final = messages.pop()
        expected_text = text_of(final.get("content"))
        expected_tool_calls = calls_in(final) or None
        if not messages:
            raise BadLineError("no input messages before the expected assistant reply")

    tools = body.get("tools") or []
    functions = [one.get("function") if one.get("type") == "function" else None for one in tools]
    if not all(isinstance(one, dict) and one.get("name") for one in [*functions, *(body.get("functions") or [])]):
        raise BadLineError("tools must use the OpenAI function shape")

    response_format = body.get("response_format")
    output_schema = None
    if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
        output_schema = (response_format.get("json_schema") or {}).get("schema")
        try:
            Draft202012Validator.check_schema(output_schema or {})
        except SchemaError as error:
            raise BadLineError(f"invalid JSON schema in response_format: {error.message}") from error

    max_tokens_field = "max_tokens" if body.get("max_tokens") else "max_completion_tokens"
    if body.get("max_completion_tokens"):
        max_tokens_field = "max_completion_tokens"
    settings, not_replayed = split_settings(body, max_tokens_field, is_request)
    metadata = body.get("metadata")

    problem, logged, reply = None, None, None
    try:
        if reply := find_reply(record.get("response")):
            logged = to_completion(reply, latency_ms=0)
    except Exception as error:
        problem = in_one_line(error)
    names = [body.get("model"), reply.get("model") if reply else None]

    case = TestCase(
        id=str(record.get("custom_id") or (metadata.get("id") if isinstance(metadata, dict) else None) or default_id),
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
        logged_models=list(dict.fromkeys(name for name in names if name and isinstance(name, str))),
        has_personal_data=contains_personal_data([messages, final, logged and logged.model_dump(), settings]),
    )
    return case, problem


@cache
def known_settings() -> frozenset[str]:
    from openai.types.chat.completion_create_params import CompletionCreateParamsBase  # takes a second to load

    return frozenset(CompletionCreateParamsBase.__annotations__)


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
        elif is_request or name in known_settings():
            settings[name] = value
        else:
            not_replayed.append(name)
    return settings, sorted(not_replayed)


def find_reply(response: Any) -> dict[str, Any] | None:
    """The API's reply in the shapes that logs have. None if there is no answer, for one because the call failed."""
    if isinstance(response, dict) and "body" in response:  # the Batch API wraps it
        response = response["body"]
    if isinstance(response, str):
        response = reply_in(response) if response.strip() else None
    if response is None:
        return None
    if isinstance(response, dict):
        if response.get("role") == "assistant":
            return {"choices": [{"message": response}]}
        if response.get("error") or response.get("choices") == []:
            return None
        if response.get("choices"):
            return response
    raise BadLineError("not a reply of OpenAI's Chat Completions API")


def reply_in(text: str) -> dict[str, Any]:
    """A text column holds the whole reply as JSON, or only the model's words, which can be JSON too."""
    try:
        reply = read_json(text)
    except (ValueError, RecursionError):
        reply = None
    if isinstance(reply, dict) and ("choices" in reply or reply.get("role") == "assistant"):
        return reply
    return {"role": "assistant", "content": text}


def to_completion(reply: dict[str, Any], latency_ms: int) -> Completion:
    """The first answer in a reply of the Chat Completions API."""
    choice = reply["choices"][0]
    message = choice["message"]
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        outcome = Outcome.TRUNCATED
    elif message.get("refusal") or finish_reason == "content_filter":
        outcome = Outcome.REFUSED
    else:
        outcome = Outcome.COMPLETE
    usage = reply.get("usage") or {}
    return Completion(
        api="openai.chat.completions",
        text=text_of(message.get("content")),
        tool_calls=calls_in(message),
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        latency_ms=latency_ms,
        outcome=outcome,
        answered_by=reply["model"] if isinstance(reply.get("model"), str) else None,
    )


def text_of(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(part, dict) and part.get("type") == "text" for part in content):
        return "".join(part["text"] for part in content)
    raise BadLineError("an answer whose content isn't text")


def calls_in(message: dict[str, Any]) -> list[ToolCall]:
    """The function calls in an answer, also in the notation from before `tools`."""
    calls = [call["function"] for call in message.get("tool_calls") or [] if call.get("type", "function") == "function"]
    if message.get("function_call"):
        calls.append(message["function_call"])
    return [parse_call(call) for call in calls]


def parse_call(call: dict[str, Any]) -> ToolCall:
    raw_arguments = call.get("arguments") or ""
    if not isinstance(raw_arguments, str):
        raw_arguments = json.dumps(raw_arguments)
    return ToolCall(name=call["name"], arguments=parse_arguments(raw_arguments), raw_arguments=raw_arguments)


def parse_arguments(raw_arguments: str) -> dict[str, Any] | None:
    try:
        arguments = read_json(raw_arguments or "{}")
    except (ValueError, RecursionError):
        return None
    return arguments if isinstance(arguments, dict) else None


def contains_personal_data(logged: Any) -> bool:
    return any(EMAIL.search(text) or has_phone_number(text) for text in texts(logged))


def has_phone_number(text: str) -> bool:
    return any(is_phone_number(number) for number in NUMBER.findall(OTHER_NUMBER.sub(";", text)))


def is_phone_number(number: str) -> bool:
    """From its form alone, so a card number or an order number counts too. The user decides."""
    groups = re.findall(r"\d+", number)
    if not 9 <= sum(map(len, groups)) <= 19:
        return False
    return number[0] in "+0" or max(map(len, groups)) > 2


def texts(value: Any) -> Iterator[str]:
    """Every text and number in a logged request, except files and the IDs that link a tool call to its result."""
    if isinstance(value, dict):
        for name, item in value.items():
            if name not in ("id", "tool_call_id", "input_audio", "file_data"):
                yield from texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item)
    elif value is not None and not (isinstance(value, str) and value.startswith("data:")):
        yield str(value)
