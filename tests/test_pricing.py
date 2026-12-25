import re
from datetime import date

import pytest

from shiftlock.pricing import Price, find_price, load_prices
from shiftlock.retirements import load_retirements, replacements
from shiftlock.security import API_KEY_VARIABLES

NOT_CHAT = re.compile("audio|realtime|live|image|tts|transcribe|whisper|codex|cyber")

LISTED = Price(input_per_million=2, output_per_million=8, source="test", as_of=date(2026, 12, 25))
OTHER = LISTED.model_copy(update={"input_per_million": 5})


@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-4.1-2025-04-14", "gpt-4.1-20250414"])
def test_a_dated_model_costs_the_same_as_the_plain_one(model: str) -> None:
    assert find_price({"openai/gpt-4.1": LISTED}, "openai", model) == LISTED


def test_a_dated_model_with_its_own_price_keeps_it() -> None:
    prices = {"openai/gpt-4.1": LISTED, "openai/gpt-4.1-2025-04-14": OTHER}
    assert find_price(prices, "openai", "gpt-4.1-2025-04-14") == OTHER


@pytest.mark.parametrize("model", ["gpt-4.1-mini", "ft:gpt-4.1-2025-04-14:acme::abc123", "gpt-4.1-2025"])
def test_other_models_have_no_known_price(model: str) -> None:
    assert find_price({"openai/gpt-4.1": LISTED}, "openai", model) is None


def test_every_chat_model_that_is_leaving_has_a_price_and_so_do_its_replacements() -> None:
    prices = load_prices()
    checked = max(price.as_of for price in prices.values())
    leaving = [
        entry
        for entry in load_retirements().values()
        if entry.provider in API_KEY_VARIABLES
        and entry.date
        and entry.date > checked
        and not NOT_CHAT.search(entry.model)
    ]
    names = {(entry.provider, name) for entry in leaving for name in (entry.model, *replacements(entry.model))}
    assert ("openai", "gpt-4o") in names and ("anthropic", "claude-opus-4-5") in names
    assert not [name for provider, name in sorted(names) if not find_price(prices, provider, name)]
