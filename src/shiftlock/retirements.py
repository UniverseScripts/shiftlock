"""Announced model shutdowns, as the providers' own pages list them."""

import datetime as dt
import re
from collections.abc import Mapping
from functools import cache
from importlib.resources import files

import yaml
from pydantic import BaseModel, ConfigDict

MODEL_ID = re.compile(r"o\d|[a-z0-9.]+(?:-[a-z0-9.]+)+")


class Retirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    provider: str
    source: str
    checked: dt.date
    date: dt.date | None = None
    replacement: str | None = None  # in the provider's words, so it can name two models
    rerouted: bool = False  # the provider answers these requests with the replacement


@cache
def load_retirements() -> Mapping[str, Retirement]:
    text = files("shiftlock").joinpath("data/retirements.yaml").read_text(encoding="utf-8")
    return {
        model: Retirement(
            model=model,
            provider=provider,
            source=page["source"],
            checked=page["checked"],
            date=row.get("date"),
            replacement=row.get("replacement"),
            rerouted=row.get("rerouted", False),
        )
        for provider, page in yaml.safe_load(text).items()
        for row in page["shutdowns"]
        for model in row["models"]
    }


def find_retirement(model: str) -> Retirement | None:
    """The entry for this model. Anthropic lists dated IDs; the name without the date is the same model."""
    listed = load_retirements()
    if model in listed or not model.startswith("claude-"):
        return listed.get(model)
    dated = re.compile(re.escape(model.removesuffix("-latest")) + r"-\d{8}")
    versions = [entry for name, entry in listed.items() if dated.fullmatch(name)]
    return max(versions, key=lambda entry: entry.date or dt.date.min, default=None)


def has_ended(model: str) -> bool:
    retirement = find_retirement(model)
    return bool(retirement and retirement.date and retirement.date <= dt.date.today())


def model_ids(words: str | None) -> list[str]:
    """The IDs in a provider's own words, such as "gpt-5, or gpt-4.1 for simple tasks"."""
    first_words = [part.split()[0] for part in re.split(r",? or ", words or "") if part.strip()]
    return [word for word in first_words if MODEL_ID.fullmatch(word)]


def final_replacement(retirement: Retirement, listed: Mapping[str, Retirement]) -> str | None:
    """The listed replacement, or its own replacement if that one shuts down too."""
    seen = {retirement.model}
    while named := model_ids(retirement.replacement):
        following = listed.get(named[0])
        if following is None or following.model in seen or not following.replacement:
            break
        seen.add(following.model)
        retirement = following
    return retirement.replacement


def replacements(model: str) -> list[str]:
    """The model IDs that the provider names instead of this one."""
    retirement = find_retirement(model)
    return model_ids(final_replacement(retirement, load_retirements())) if retirement else []
