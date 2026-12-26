"""Announced model shutdowns, as the providers' own pages list them."""

import datetime as dt
import re
from collections.abc import Mapping
from functools import cache
from importlib.resources import files

import yaml
from pydantic import BaseModel, ConfigDict

MODEL_ID = re.compile(r"o\d|[a-z0-9.]+(?:-[a-z0-9.]+)+")
VERSION = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|\d{4}|\d{3}|latest)$")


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
    entries = [
        Retirement(
            model=model,
            provider=provider,
            source=row.get("source", page["source"]),
            checked=page["checked"],
            date=row.get("date"),
            replacement=row.get("replacement"),
            rerouted=row.get("rerouted", False),
        )
        for provider, page in yaml.safe_load(text).items()
        for row in page["shutdowns"]
        for model in row["models"]
    ]
    # Some models are listed twice, such as for the end of fine-tuning and for the shutdown. The last day counts.
    return {entry.model: entry for entry in sorted(entries, key=last_day)}


def last_day(entry: Retirement) -> dt.date:
    return entry.date or dt.date.min


@cache
def last_versions() -> Mapping[str, Retirement]:
    """The entry that ends last, by the name without its date. "text-embedding" alone could be anything."""
    names = {VERSION.sub("", entry.model): entry for entry in sorted(load_retirements().values(), key=last_day)}
    return {name: entry for name, entry in names.items() if re.search(r"\d", name)}


def find_retirement(model: str) -> Retirement | None:
    """The entry for this model. The pages list some models with their date, some without, and rarely both."""
    if model.startswith("ft:"):  # ft:BASE:ORGANIZATION:NAME:ID. A fine-tuned model ends with its base model.
        model = model.split(":")[1]
    listed = load_retirements()
    name = VERSION.sub("", model)
    is_dated = name != model and not model.endswith("-latest")
    return listed.get(model) or listed.get(name) or (None if is_dated else last_versions().get(name))


def days_left(model: str) -> int | None:
    """Until the listed shutdown: 0 on the last day, less than 0 afterwards, None without a date."""
    retirement = find_retirement(model)
    return (retirement.date - dt.date.today()).days if retirement and retirement.date else None


def has_ended(model: str) -> bool:
    left = days_left(model)
    return left is not None and left < 0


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
