"""Announced model shutdowns, as the providers' own pages list them."""

import datetime as dt
import re
from collections.abc import Mapping
from functools import cache
from importlib.resources import files

import yaml
from pydantic import BaseModel, ConfigDict

FIRST_ID = re.compile(r"[a-z0-9.]+(?:-[a-z0-9.]+)+")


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


def final_replacement(retirement: Retirement, listed: Mapping[str, Retirement]) -> str | None:
    """The listed replacement, or its own replacement if that one shuts down too."""
    seen = {retirement.model}
    while retirement.replacement and (match := FIRST_ID.search(retirement.replacement)):
        following = listed.get(match.group())
        if following is None or following.model in seen or not following.replacement:
            break
        seen.add(following.model)
        retirement = following
    return retirement.replacement
