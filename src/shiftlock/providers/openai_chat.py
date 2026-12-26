import time
from typing import Any

import openai
from pydantic import SecretStr

from shiftlock.domain import Completion, TestCase
from shiftlock.importers.openai_jsonl import to_completion
from shiftlock.providers.base import SECONDS_TO_ANSWER, SECONDS_TO_CONNECT, connection_error, status_error


class OpenAIChat:
    name = "openai"

    def __init__(self, api_key: SecretStr, base_url: str | None = None):
        self._client = openai.AsyncOpenAI(
            api_key=api_key.get_secret_value(),
            base_url=base_url,
            max_retries=0,
            timeout=openai.Timeout(SECONDS_TO_ANSWER, connect=SECONDS_TO_CONNECT),
        )

    async def close(self) -> None:
        await self._client.close()

    async def complete(self, case: TestCase, model: str, max_tokens: int) -> Completion:
        request: dict[str, Any] = {
            "model": model,
            "messages": case.messages,
            case.max_tokens_field: case.max_tokens or max_tokens,
            # Not keyword arguments: the API must judge every setting, including ones this SDK doesn't know.
            "extra_body": case.settings,
        }
        if case.tools:
            request["tools"] = case.tools
        if case.tool_choice is not None:
            request["tool_choice"] = case.tool_choice
        if case.response_format is not None:
            request["response_format"] = case.response_format
        if case.temperature is not None:
            request["temperature"] = case.temperature

        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(**request)
        except openai.APIStatusError as error:
            raise status_error(error) from None
        except openai.APIConnectionError as error:
            raise connection_error(error) from None
        latency_ms = round((time.perf_counter() - started) * 1000)
        return to_completion(response.model_dump(warnings=False), latency_ms)
