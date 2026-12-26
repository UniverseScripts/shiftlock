import re
from typing import TYPE_CHECKING, Protocol

from shiftlock.domain import Completion, TestCase
from shiftlock.errors import ProviderError
from shiftlock.security import redact

if TYPE_CHECKING:  # they take seconds to load, and most commands ask no model
    import anthropic
    import openai

# As long as the providers' own SDKs wait: a model that thinks first can need minutes, and an answer that nobody waits
# for may still be billed.
SECONDS_TO_ANSWER = 600
SECONDS_TO_CONNECT = 10
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 529}
# The codes and the words for credit that is used up, a spend limit, or a key that can't be used this way. Anthropic
# sends the words with HTTP 400, like a mistake in a request, and both send the codes with HTTP 429, like a busy moment.
# https://developers.openai.com/api/docs/guides/error-codes
# https://platform.claude.com/docs/en/api/rate-limits
# https://github.com/anthropics/anthropic-sdk-typescript/issues/618
ACCOUNT_PROBLEM = re.compile(
    "insufficient_quota|credit_balance_exhausted|spend_limit_exceeded|spend_limit_reached|usage_limit_exceeded"
    "|credit balance is too low|reached your specified (workspace )?API usage limits|not scoped to a workspace"
)


class Provider(Protocol):
    name: str

    async def complete(self, case: TestCase, model: str, max_tokens: int) -> Completion: ...

    async def close(self) -> None: ...


def status_error(error: "openai.APIStatusError | anthropic.APIStatusError") -> ProviderError:
    """The provider's own sentence and what it means. OpenAI's library has unpacked the reply, Anthropic's hasn't."""
    reply = error.body if isinstance(error.body, dict) else {}
    reply = reply["error"] if isinstance(reply.get("error"), dict) else reply
    said = reply.get("message")
    account = bool(ACCOUNT_PROBLEM.search(str(reply)))
    return ProviderError(
        f"HTTP {error.status_code}: {redact(said if isinstance(said, str) else error.message)[:300]}",
        status_code=error.status_code,
        retryable=error.status_code in RETRYABLE_STATUS_CODES and not account,
        retry_after=seconds(error.response.headers.get("retry-after")),
        account=account,
    )


def connection_error(error: "openai.APIConnectionError | anthropic.APIConnectionError") -> ProviderError:
    reason = str(error.__cause__ or "") or str(error)
    return ProviderError(
        f"no answer from {error.request.url.host}: {redact(reason)[:300]}", status_code=None, retryable=True
    )


def seconds(header: str | None) -> float | None:
    try:
        return float(header or "")
    except ValueError:
        return None
