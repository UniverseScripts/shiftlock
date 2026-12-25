import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from shiftlock.config import Config
from shiftlock.domain import Role, TestCase
from shiftlock.pricing import PriceTable, cost_usd, find_price, most_usd, price_key

CHARACTERS_PER_TOKEN = 4  # in English text and JSON
NUMBER = re.compile(r"[0-9]{1,3}")  # no token holds more digits
# What Claude gets on top when a request has tools or a JSON schema. The highest value in Anthropic's list is 804:
# https://platform.claude.com/docs/en/about-claude/pricing (read 2026-12-25)
HIDDEN_PROMPT_TOKENS = 1_000
# The most input tokens that one picture can cost, by the start of the model's name. The empty one is for models that
# the guides don't list. Read 2026-12-25: https://developers.openai.com/api/docs/guides/images-vision and
# https://platform.claude.com/docs/en/build-with-claude/vision
TOKENS_PER_PICTURE = {
    "claude-": 4_784,
    "gpt-4o": 1_445,
    "gpt-4o-mini": 48_169,
    "gpt-4.1": 1_445,
    "gpt-4.1-mini": 6_636,
    "gpt-5.1": 1_190,
    "gpt-5.2": 4_916,
    "gpt-5.4": 12_000,
    "gpt-5.5": 12_000,
    "gpt-5.6": 36_000,
    "": 48_169,
}
TEXT_PARTS = {"text", "refusal"}
UNKNOWN_COST = "a file, audio, web search or predicted output"  # any number of pages, or a fee of its own
SETTINGS_WITH_A_FEE = {"audio", "prediction", "web_search_options"}
PICTURE = "image_url"


@dataclass(frozen=True)
class Call:
    """One request to one model. The case is as it will be sent, so with the fix when the role says so."""

    case: TestCase
    sample: int
    role: Role


@dataclass
class Estimate:
    calls: int = 0
    input_tokens: int = 0
    max_output_tokens: int = 0
    max_cost_usd: float | None = 0.0  # no run costs more than this
    likely_cost_usd: float | None = 0.0  # with an average number of tokens in the requests
    unpriced_models: list[str] = field(default_factory=list)
    unknown_requests: list[str] = field(default_factory=list)  # nobody can tell what these cost


def content_parts(case: TestCase) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for message in case.messages:
        content = message.get("content")
        parts += [part for part in content if isinstance(part, dict)] if isinstance(content, list) else []
    return parts


def request_text(case: TestCase) -> tuple[str, int]:
    """The request as JSON, and the number of pictures. Their data is left out: it says nothing about their cost."""
    pictures = sum(part.get("type") == PICTURE for part in content_parts(case))
    messages = case.messages
    if pictures:
        messages = [
            message
            | {
                "content": [
                    {"type": PICTURE} if isinstance(part, dict) and part.get("type") == PICTURE else part
                    for part in message["content"]
                ]
            }
            if isinstance(message.get("content"), list)
            else message
            for message in messages
        ]
    body = [messages, case.tools, case.output_schema, case.response_format, case.settings]
    return json.dumps(body, ensure_ascii=False), pictures


def tokens_per_picture(model: str) -> int:
    return TOKENS_PER_PICTURE[max((start for start in TOKENS_PER_PICTURE if model.startswith(start)), key=len)]


def hides_its_cost(case: TestCase) -> bool:
    if SETTINGS_WITH_A_FEE & case.settings.keys():
        return True
    return any(part.get("type") not in TEXT_PARTS | {PICTURE} for part in content_parts(case))


def most_input_tokens(case: TestCase, model: str) -> int | None:
    """No request has more tokens than this, because a token is at least one byte long. None if nobody can tell."""
    if hides_its_cost(case):
        return None
    text, pictures = request_text(case)
    hidden = HIDDEN_PROMPT_TOKENS if case.offered_tools or case.output_schema else 0
    return len(text.encode("utf-8", "replace")) + pictures * tokens_per_picture(model) + hidden


def likely_input_tokens(case: TestCase, model: str) -> int:
    """Rather too many than too few: a table of numbers has a token for every few digits and one for what follows them,
    and Chinese or Japanese about one for each character."""
    text, pictures = request_text(case)
    others = len(text) - len(text.encode("ascii", "ignore"))
    tokens = (len(text) - others) // CHARACTERS_PER_TOKEN + others + 2 * len(NUMBER.findall(text))
    return tokens + pictures * tokens_per_picture(model)


def worst_case_cost(call: Call, config: Config, prices: PriceTable) -> float | None:
    """What one try can cost at most. None if the price or the size isn't known."""
    target = config.target(call.role)
    price = find_price(prices, target.provider, target.model)
    return most_usd(price, most_input_tokens(call.case, target.model), call.case.max_tokens or config.max_tokens)


def planned_calls(cases: list[TestCase], fixed_cases: list[TestCase], samples_per_case: int) -> list[Call]:
    """Every request of a check, in the order in which they are sent."""
    fixed = {case.id: case for case in fixed_cases}
    calls = []
    for case in cases:
        requests = {Role.BASELINE: case, Role.CANDIDATE: case}
        if case.id in fixed:
            requests[Role.CANDIDATE_WITH_FIX] = fixed[case.id]
        for sample in range(samples_per_case):
            calls += [Call(request, sample, role) for role, request in requests.items()]
    return calls


def add(total: float | None, amount: float | None) -> float | None:
    return None if total is None or amount is None else total + amount


def estimate_run(calls: Iterable[Call], config: Config, prices: PriceTable) -> Estimate:
    """What the calls can cost. Every answer counts as long as its limit allows."""
    estimate = Estimate()
    for call in calls:
        target, max_tokens = config.target(call.role), call.case.max_tokens or config.max_tokens
        price, key = find_price(prices, target.provider, target.model), price_key(target.provider, target.model)
        if not price and key not in estimate.unpriced_models:
            estimate.unpriced_models.append(key)
        if hides_its_cost(call.case) and call.case.id not in estimate.unknown_requests:
            estimate.unknown_requests.append(call.case.id)
        likely_tokens = likely_input_tokens(call.case, target.model)
        estimate.calls += 1
        estimate.input_tokens += likely_tokens
        estimate.max_output_tokens += max_tokens
        estimate.max_cost_usd = add(estimate.max_cost_usd, worst_case_cost(call, config, prices))
        estimate.likely_cost_usd = add(estimate.likely_cost_usd, cost_usd(price, likely_tokens, max_tokens))
    return estimate
