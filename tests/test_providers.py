import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from openai.types.chat import ChatCompletion
from pydantic import SecretStr

from shiftlock.domain import Outcome
from shiftlock.providers import unsent_settings
from shiftlock.providers.anthropic_messages import AnthropicMessages, translate_messages
from shiftlock.providers.openai_chat import OpenAIChat
from tests.conftest import LOOKUP_TOOL, SCHEMA, claude_with_fake_api, openai_with_fake_api, schema_case, tool_case


class Recorder:
    def __init__(self, response: Any):
        self.response = response
        self.request: dict[str, Any] = {}

    async def create(self, **request: Any) -> Any:
        self.request = request
        return self.response


def test_translate_messages_moves_system_and_merges_tool_results() -> None:
    system, messages = translate_messages(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Where is A-100?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "lookup_order", "arguments": '{"order_id": "A-100"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "shipped"},
            {"role": "user", "content": "Thanks"},
        ]
    )
    assert system == "Be brief."
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"][0] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "lookup_order",
        "input": {"order_id": "A-100"},
    }
    assert [block["type"] for block in messages[2]["content"]] == ["tool_result", "text"]


def test_arguments_from_claude_that_nobody_could_compare_are_not_used() -> None:
    nested: dict[str, Any] = {}
    for _ in range(700):
        nested = {"order": nested}
    adapter = AnthropicMessages(SecretStr("test"))
    response = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", name="lookup_order", input=nested)],
        usage=SimpleNamespace(input_tokens=50, output_tokens=7),
        stop_reason="tool_use",
    )
    adapter._client = SimpleNamespace(messages=Recorder(response))  # type: ignore[assignment]
    [call] = asyncio.run(adapter.complete(tool_case(), "claude-x", 256)).tool_calls
    assert call.arguments is None and call.raw_arguments.startswith('{"order": {"order": ')


def test_anthropic_request_and_response_mapping() -> None:
    adapter = AnthropicMessages(SecretStr("test"))
    response = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", name="lookup_order", input={"order_id": "A-100"})],
        usage=SimpleNamespace(input_tokens=50, output_tokens=7),
        stop_reason="tool_use",
    )
    recorder = Recorder(response)
    adapter._client = SimpleNamespace(messages=recorder)  # type: ignore[assignment]
    completion = asyncio.run(adapter.complete(tool_case(), "claude-x", 256))
    assert recorder.request["tools"] == [
        {"name": "lookup_order", "input_schema": LOOKUP_TOOL["function"]["parameters"]}
    ]
    assert recorder.request["max_tokens"] == 256
    assert completion.tool_calls[0].arguments == {"order_id": "A-100"}
    assert (completion.input_tokens, completion.outcome) == (50, Outcome.COMPLETE)

    asyncio.run(adapter.complete(schema_case(), "claude-x", 256))
    assert recorder.request["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}

    asyncio.run(adapter.complete(schema_case().model_copy(update={"temperature": 0}), "claude-x", 256))
    assert recorder.request["extra_body"] == {"temperature": 0}
    assert "temperature" not in recorder.request


def test_anthropic_pins_api_version_and_workspace() -> None:
    headers = AnthropicMessages(SecretStr("test"), workspace_id="ws-1")._client.default_headers
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["anthropic-workspace-id"] == "ws-1"


def test_openai_replays_request_and_detects_truncation() -> None:
    adapter = OpenAIChat(SecretStr("test"))
    message = {"role": "assistant", "content": '{"intent": "ref'}
    choices = [{"index": 0, "message": message, "finish_reason": "length"}]
    usage = {"prompt_tokens": 40, "completion_tokens": 5, "total_tokens": 45}
    reply = {"id": "x", "object": "chat.completion", "created": 1, "model": "gpt-x", "choices": choices, "usage": usage}
    recorder = Recorder(ChatCompletion.model_validate(reply))
    adapter._client = SimpleNamespace(chat=SimpleNamespace(completions=recorder))  # type: ignore[assignment]
    case = schema_case().model_copy(update={"max_tokens": None})
    completion = asyncio.run(adapter.complete(case, "gpt-x", 128))
    assert recorder.request["response_format"]["type"] == "json_schema"
    assert recorder.request["max_completion_tokens"] == 128
    assert completion.outcome is Outcome.TRUNCATED
    assert (completion.text, completion.input_tokens, completion.output_tokens) == ('{"intent": "ref', 40, 5)


def test_openai_sends_settings_and_token_limit_as_logged() -> None:
    bodies: list[dict[str, Any]] = []
    case = schema_case().model_copy(
        update={
            "settings": {"stop": ["END"], "reasoning_effort": "none", "setting_from_the_future": 1},
            "max_tokens": 200,
            "max_tokens_field": "max_tokens",
        }
    )
    asyncio.run(openai_with_fake_api(lambda body: bodies.append(body)).complete(case, "gpt-x", 256))
    sent = bodies[0]
    assert sent["stop"] == ["END"]
    assert sent["reasoning_effort"] == "none"
    assert sent["setting_from_the_future"] == 1
    assert sent["max_tokens"] == 200
    assert "max_completion_tokens" not in sent


def test_anthropic_translates_stop_and_top_p_and_names_the_rest() -> None:
    adapter = AnthropicMessages(SecretStr("test"))
    response = SimpleNamespace(
        content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=1), stop_reason="stop_sequence"
    )
    recorder = Recorder(response)
    adapter._client = SimpleNamespace(messages=recorder)  # type: ignore[assignment]
    case = schema_case().model_copy(update={"settings": {"stop": "END", "top_p": 0.9, "seed": 7}, "temperature": 0})
    asyncio.run(adapter.complete(case, "claude-x", 256))
    assert recorder.request["stop_sequences"] == ["END"]
    assert recorder.request["extra_body"] == {"temperature": 0, "top_p": 0.9}
    assert unsent_settings("anthropic", case) == ["seed"]
    assert unsent_settings("openai", case) == []


def test_claude_has_no_json_mode() -> None:
    json_mode = schema_case().model_copy(update={"response_format": {"type": "json_object"}, "output_schema": None})
    text = json_mode.model_copy(update={"response_format": {"type": "text"}})
    assert unsent_settings("anthropic", json_mode) == ["JSON mode"]
    assert unsent_settings("openai", json_mode) == []
    assert unsent_settings("anthropic", text) == []
    assert unsent_settings("anthropic", schema_case()) == []


def test_a_long_answer_may_take_its_time() -> None:
    """Anthropic's SDK refuses a high token limit without streaming, unless the client has a timeout of its own."""
    adapter, sent = claude_with_fake_api()
    case = schema_case().model_copy(update={"max_tokens": 64_000})
    answer = asyncio.run(adapter.complete(case, "claude-opus-5-6", 1))
    assert answer.text == "ok" and sent[0]["max_tokens"] == 64_000
    for client in (adapter._client, OpenAIChat(SecretStr("test"))._client):
        assert client.timeout.read == 600  # type: ignore[union-attr]


@pytest.mark.parametrize("adapter", [OpenAIChat, AnthropicMessages])
def test_closing_an_adapter_closes_its_connections(adapter: type[OpenAIChat] | type[AnthropicMessages]) -> None:
    provider = adapter(SecretStr("test"))
    assert not provider._client.is_closed()
    asyncio.run(provider.close())
    assert provider._client.is_closed()


@pytest.mark.parametrize(
    ("stop_reason", "outcome"),
    [
        ("end_turn", Outcome.COMPLETE),
        ("stop_sequence", Outcome.COMPLETE),
        ("tool_use", Outcome.COMPLETE),
        ("max_tokens", Outcome.TRUNCATED),
        ("refusal", Outcome.REFUSED),
        ("model_context_window_exceeded", Outcome.REFUSED),
        ("schema_enforcement_failed", Outcome.REFUSED),  # "Discard the response, and don't run its tool calls."
    ],
)
def test_what_claudes_stop_reasons_mean(stop_reason: str, outcome: Outcome) -> None:
    adapter, _ = claude_with_fake_api(stop_reason)
    assert asyncio.run(adapter.complete(tool_case(), "claude-x", 100)).outcome is outcome
