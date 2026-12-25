import asyncio
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from pydantic import SecretStr

from shiftlock.config import Config
from shiftlock.domain import Completion, Outcome, TestCase, ToolCall
from shiftlock.errors import ProviderError
from shiftlock.providers.anthropic_messages import AnthropicMessages
from shiftlock.providers.openai_chat import OpenAIChat

Responder = Callable[[TestCase, str], Completion | ProviderError]
Reject = Callable[[dict[str, Any]], str | None]


class FakeProvider:
    name = "fake"

    def __init__(self, responder: Responder):
        self.responder = responder
        self.calls: list[tuple[str, str]] = []
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1

    async def complete(self, case: TestCase, model: str, max_tokens: int) -> Completion:
        self.calls.append((case.id, model))
        response = self.responder(case, model)
        await asyncio.sleep(0)  # a real call waits too, and only then can Ctrl+C reach it
        if isinstance(response, ProviderError):
            raise response
        return response


def openai_with_fake_api(reject: Reject) -> OpenAIChat:
    """The real OpenAI adapter and SDK over an in-memory API. `reject` returns an error message for a 400, or None."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        message = reject(body)
        if message:
            return httpx2.Response(400, json={"error": {"message": message, "type": "invalid_request_error"}})
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
        usage = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [choice],
                "usage": usage,
            },
        )

    adapter = OpenAIChat(SecretStr("test"))
    adapter._client = openai.AsyncOpenAI(
        api_key="test", max_retries=0, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    return adapter


def claude_with_fake_api(stop_reason: str = "end_turn") -> tuple[AnthropicMessages, list[dict[str, Any]]]:
    """The real Claude adapter and SDK over an in-memory API, and the requests that it gets."""
    sent: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        answer = {"id": "x", "type": "message", "role": "assistant", "model": sent[-1]["model"]}
        answer |= {"content": [{"type": "text", "text": "ok"}], "stop_reason": stop_reason}
        return httpx2.Response(200, json=answer | {"usage": {"input_tokens": 5, "output_tokens": 1}})

    adapter = AnthropicMessages(SecretStr("test"))
    adapter._client = adapter._client.with_options(
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    return adapter, sent


def completion(text: str | None = None, tool_calls: list[ToolCall] | None = None, **fields: object) -> Completion:
    values: dict[str, object] = {
        "api": "fake",
        "text": text,
        "tool_calls": tool_calls or [],
        "input_tokens": 100,
        "output_tokens": 20,
        "latency_ms": 500,
        "outcome": Outcome.COMPLETE,
    }
    values.update(fields)
    return Completion.model_validate(values)


def tool_call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(name=name, arguments=dict(arguments), raw_arguments=json.dumps(arguments))


SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": ["refund", "other"]}},
    "required": ["intent"],
    "additionalProperties": False,
}
LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_order",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}


def schema_case(case_id: str = "c1") -> TestCase:
    return TestCase(
        id=case_id,
        messages=[{"role": "user", "content": "I want my money back"}],
        response_format={"type": "json_schema", "json_schema": {"name": "intent", "schema": SCHEMA}},
        output_schema=SCHEMA,
        max_tokens=200,
    )


def tool_case(case_id: str = "t1", expected: list[ToolCall] | None = None) -> TestCase:
    return TestCase(
        id=case_id,
        messages=[{"role": "user", "content": "Where is order A-100?"}],
        tools=[LOOKUP_TOOL],
        expected_tool_calls=expected,
    )


def make_config(**overrides: object) -> Config:
    values: dict[str, object] = {
        "version": 1,
        "suite": ".shiftlock/suites/default.jsonl",
        "baseline": {"provider": "openai", "model": "base-model"},
        "candidate": {"provider": "openai", "model": "new-model"},
        "thresholds": {"min_cases": 1},
    }
    values.update(overrides)
    return Config.model_validate(values)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(autouse=True)
def reset_logging() -> Iterator[None]:
    yield
    logging.getLogger().handlers = []
