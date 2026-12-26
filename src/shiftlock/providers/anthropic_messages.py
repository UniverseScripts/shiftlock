"""Anthropic Messages adapter. Test cases are stored in OpenAI chat shape and translated here."""

import json
import time
from itertools import count
from typing import Any

import anthropic
from pydantic import SecretStr

from shiftlock.domain import Completion, Outcome, TestCase, ToolCall
from shiftlock.errors import UntranslatableError
from shiftlock.importers.openai_jsonl import parse_call
from shiftlock.providers.base import SECONDS_TO_ANSWER, SECONDS_TO_CONNECT, connection_error, status_error

# SDK 2.x defaults to 2026-10-21, which rejects temperature on every model; replay logs as production sends them.
API_VERSION = "2023-06-01"
TRANSLATED_SETTINGS = {"stop", "top_p", "functions", "function_call", "parallel_tool_calls"}
AUTHORS = {"system", "developer", "user", "assistant"}
MESSAGE_FIELDS = {"role", "content", "refusal", "tool_calls", "function_call", "tool_call_id"} | {"weight"}
"""What is translated, and the weight in files for fine-tuning, which OpenAI doesn't use to answer."""


class AnthropicMessages:
    name = "anthropic"

    def __init__(self, api_key: SecretStr, workspace_id: str | None = None):
        headers = {"anthropic-version": API_VERSION}
        if workspace_id:
            headers["anthropic-workspace-id"] = workspace_id
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key.get_secret_value(),
            default_headers=headers,
            max_retries=0,
            timeout=anthropic.Timeout(SECONDS_TO_ANSWER, connect=SECONDS_TO_CONNECT),
        )

    async def close(self) -> None:
        await self._client.close()

    async def complete(self, case: TestCase, model: str, max_tokens: int) -> Completion:
        request: dict[str, Any] = {"model": model, "max_tokens": case.max_tokens or max_tokens} | translate(case)
        started = time.perf_counter()
        try:
            response = await self._client.messages.create(**request)
        except anthropic.APIStatusError as error:
            raise status_error(error) from None
        except anthropic.APIConnectionError as error:
            raise connection_error(error) from None
        latency_ms = round((time.perf_counter() - started) * 1000)

        texts = [block.text for block in response.content if block.type == "text"]
        tool_calls = [
            ToolCall(name=block.name, arguments=dict(block.input), raw_arguments=json.dumps(block.input))
            for block in response.content
            if block.type == "tool_use"
        ]
        outcomes = {
            "max_tokens": Outcome.TRUNCATED,
            "refusal": Outcome.REFUSED,
            "model_context_window_exceeded": Outcome.REFUSED,
        }
        return Completion(
            api="anthropic.messages",
            text="".join(texts) if texts else None,
            tool_calls=tool_calls,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
            outcome=outcomes.get(response.stop_reason or "", Outcome.COMPLETE),
            answered_by=getattr(response, "model", None),  # a gateway may leave it out
        )


def translate(case: TestCase) -> dict[str, Any]:
    """The request in Claude's notation. Raises UntranslatableError if a part of it has none."""
    system, messages = translate_messages(case.messages)
    if not messages:  # a system prompt alone is fine for OpenAI, but Claude needs a question
        system, messages = "", [{"role": "user", "content": [text_block(system)]}]
    request: dict[str, Any] = {"messages": messages}
    if system:
        request["system"] = system
    if case.offered_tools:
        request["tools"], tool_choice = translate_tools(case)
        if tool_choice:
            request["tool_choice"] = tool_choice
    if case.output_schema is not None:
        request["output_config"] = {"format": {"type": "json_schema", "schema": case.output_schema}}
    if "stop" in case.settings:
        stop = case.settings["stop"]
        request["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    sampling = {"temperature": case.temperature, "top_p": case.settings.get("top_p")}
    sampling = {name: value for name, value in sampling.items() if value is not None}
    if sampling:
        # The SDK no longer exposes these; send them anyway so the API decides, as in production.
        request["extra_body"] = sampling
    return request


def without_equivalent(case: TestCase) -> set[str]:
    """What the request loses on its way to Claude, by name."""
    lost = case.settings.keys() - TRANSLATED_SETTINGS
    if (case.response_format or {}).get("type") == "json_object":
        lost.add("JSON mode")
    for message in case.messages:
        # Every message of a tool has a name or an ID, and these are translated.
        known = MESSAGE_FIELDS if message["role"] in AUTHORS else {*MESSAGE_FIELDS, "name"}
        lost |= {f"{field} in a message" for field in message.keys() - known if message[field]}
        for part in message["content"] if isinstance(message.get("content"), list) else []:
            match part:
                case {"image_url": {"detail": str(detail)}} if detail != "auto":
                    lost.add("detail of an image")
    return lost


def translate_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    translated: list[dict[str, Any]] = []
    new_ids: dict[str, str] = {}  # Claude wants every ID once, while some providers count from 0 in every turn
    numbers = count(1)
    for message in messages:
        role = message["role"]
        blocks = translate_content(message.get("content") or message.get("refusal"))
        if role in ("system", "developer"):
            if any(block["type"] != "text" for block in blocks):
                raise UntranslatableError("a system message holds more than text")
            system_parts += ["".join(block["text"] for block in blocks)]
            continue
        if role in ("tool", "function"):
            logged_id = message.get("tool_call_id") if role == "tool" else message.get("name")
            tool_use_id = new_ids.get(str(logged_id), str(logged_id))
            blocks = [{"type": "tool_result", "tool_use_id": tool_use_id, "content": blocks}]
            role = "user"
        calls = [(call.get("id"), call["function"]) for call in message.get("tool_calls") or []]
        if old_style := message.get("function_call"):
            calls.append((old_style["name"], old_style))
        for logged_id, function in calls:
            call = parse_call(function)
            if call.arguments is None:
                raise UntranslatableError(f"an earlier call of {call.name} has arguments that aren't a JSON object")
            new_ids[str(logged_id)] = f"call_{next(numbers)}"
            blocks.append(
                {"type": "tool_use", "id": new_ids[str(logged_id)], "name": call.name, "input": call.arguments}
            )
        if message.get("audio"):
            raise UntranslatableError("an earlier answer is audio that is only stored at OpenAI")
        if blocks:
            append_blocks(translated, role, blocks)
    return "\n\n".join(part for part in system_parts if part), translated


def append_blocks(messages: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"].extend(blocks)
    else:
        messages.append({"role": role, "content": blocks})


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def translate_content(content: Any) -> list[dict[str, Any]]:
    """Without empty texts, which Claude refuses."""
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
    return [block for block in map(translate_part, parts) if block.get("text") != ""]


def translate_part(part: dict[str, Any]) -> dict[str, Any]:
    match part:
        case {"type": "text", "text": str(text)} | {"type": "refusal", "refusal": str(text)}:
            return text_block(text)
        case {"type": "image_url", "image_url": {"url": str(address)}}:
            return {"type": "image", "source": translate_address(address)}
        case {"type": "file", "file": {"file_data": str(address)}}:
            source = translate_address(address)
            if source["type"] == "url":
                raise UntranslatableError("the data of a file doesn't start with a `data:` address")
            if source["media_type"] != "application/pdf":
                raise UntranslatableError(f"Claude only takes PDF files this way, not {source['media_type']}")
            return {"type": "document", "source": source}
        case {"type": "file"}:
            raise UntranslatableError("a file is only stored at OpenAI (`file_id`)")
    raise UntranslatableError(f"shiftlock can't translate a part of the type {part.get('type')}")


def translate_address(address: str) -> dict[str, str]:
    if not address.startswith("data:"):
        return {"type": "url", "url": address}
    kind, _, data = address.removeprefix("data:").partition(",")
    media_type, _, encoding = kind.partition(";")
    if not encoding.endswith("base64"):
        raise UntranslatableError("the `data:` address of a picture or file isn't base64")
    # OpenAI also takes the misspelt type.
    media_type = "image/jpeg" if media_type == "image/jpg" else media_type
    return {"type": "base64", "media_type": media_type, "data": data}


def translate_tools(case: TestCase) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The tools, and how Claude may call them. None stands for its default: as it likes."""
    tools, wanted = case.offered_tools, case.wanted_tool
    if other := next((tool.get("type") for tool in tools if "function" not in tool), None):
        raise UntranslatableError(f"shiftlock can't translate a tool of the type {other}")
    if isinstance(wanted, dict) and wanted.get("type") == "allowed_tools":
        names = [tool["function"]["name"] for tool in wanted["allowed_tools"]["tools"]]
        tools = [tool for tool in tools if tool["function"]["name"] in names]
        wanted = wanted["allowed_tools"]["mode"]
    choice: dict[str, Any]
    match wanted:
        case None | "auto":
            choice = {"type": "auto"}
        case "required":
            choice = {"type": "any"}
        case "none":
            choice = {"type": "none"}
        case {"type": "function", "function": {"name": name}}:
            choice = {"type": "tool", "name": name}
        case _:
            raise UntranslatableError("shiftlock can't translate this `tool_choice`")
    if case.settings.get("parallel_tool_calls") is False and choice["type"] != "none":
        choice["disable_parallel_tool_use"] = True
    return [translate_tool(tool["function"]) for tool in tools], choice if choice != {"type": "auto"} else None


def translate_tool(function: dict[str, Any]) -> dict[str, Any]:
    schema = function.get("parameters") or {"type": "object", "properties": {}}
    optional = {name: function[name] for name in ("description", "strict") if function.get(name)}
    return {"name": function["name"], "input_schema": schema} | optional
