import re
from datetime import date
from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from shiftlock.errors import ConfigError


class Rates(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)
    cache_write_per_million: float | None = Field(default=None, ge=0)  # for models that cache long prompts unasked


class LongPrompt(Rates):
    above: int = Field(ge=1)  # input tokens


class Price(Rates):
    long_prompt: LongPrompt | None = None  # then these rates count for the whole request
    source: str
    as_of: date

    def rates(self, input_tokens: int) -> Rates:
        return self.long_prompt if self.long_prompt and input_tokens > self.long_prompt.above else self


PriceTable = dict[str, Price]
SHORTEST_CACHED_PROMPT = 1024  # tokens: https://developers.openai.com/api/docs/guides/prompt-caching
DATE_SUFFIX = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")


def price_key(provider: str, model: str) -> str:
    return f"{provider}/{model}"


def find_price(prices: PriceTable, provider: str, model: str) -> Price | None:
    """A dated name costs the same as the plain one, unless the table lists it separately."""
    key = price_key(provider, model)
    return prices.get(key) or prices.get(DATE_SUFFIX.sub("", key))


def load_prices(override: Path | None = None) -> PriceTable:
    raw = yaml.safe_load(files("shiftlock").joinpath("data/prices.yaml").read_text(encoding="utf-8")) or {}
    if override:
        if not override.exists():
            raise ConfigError(f"price file {override} not found")
        raw.update(yaml.safe_load(override.read_text(encoding="utf-8")) or {})
    try:
        return {key: Price.model_validate(value) for key, value in raw.items()}
    except ValidationError as error:
        raise ConfigError(f"invalid price entry: {error}") from error


def cost_usd(price: Price | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if price is None or input_tokens is None or output_tokens is None:
        return None
    rates = price.rates(input_tokens)
    return (input_tokens * rates.input_per_million + output_tokens * rates.output_per_million) / 1_000_000


def most_usd(price: Price | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
    """What a call can have cost at most: some models write a long prompt to a cache by themselves, for more money."""
    cost = cost_usd(price, input_tokens, output_tokens)
    if price is None or cost is None or input_tokens is None or input_tokens < SHORTEST_CACHED_PROMPT:
        return cost
    rates = price.rates(input_tokens)
    extra = max(0.0, (rates.cache_write_per_million or 0.0) - rates.input_per_million)
    return cost + input_tokens * extra / 1_000_000
