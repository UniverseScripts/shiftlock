"""Did the AI step break quietly when its model changed? Compare the app's saved records before and after that day."""

import datetime as dt
import json
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from enum import StrEnum
from math import sqrt
from pathlib import Path
from typing import Any

from shiftlock.config import CONFIG_FILE, load_config
from shiftlock.errors import ConfigError
from shiftlock.retirements import find_retirement
from shiftlock.saved_data import ANY_DAY, Table, is_empty
from shiftlock.scan import scan_path

WINDOW = dt.timedelta(days=60)
MIN_RECORDS = 14
MIN_SHIFT = 0.30
MIN_Z = 4.0
MIN_SHARE = 0.10
TAKES_OVER = 0.80  # a dead step says the same thing nearly every time
MAX_LABELS = 10
REPEATED = 3
MODEL_NAME = re.compile(
    r"(?:[\w.-]+/)*(?:gpt|chatgpt|claude|gemini|gemma|llama|mistral|mixtral|qwen|deepseek|grok|o\d)-[\w.:-]+",
    re.IGNORECASE,
)
DATE_WORDS = {"date", "time", "timestamp", "year", "month", "week", "day"}


class Kind(StrEnum):
    EMPTY = "empty"
    VALUE = "one value"
    LABELS = "values never saved before"
    TEXTS = "texts that repeat"


@dataclass(frozen=True)
class Change:
    field: str
    before: float  # the share of the records that it applies to
    after: float
    kind: Kind = Kind.VALUE
    value: str = ""  # as JSON; the most frequent one, if there are several


@dataclass
class Comparison:
    table: Table
    since: dt.date
    before: int
    after: int
    fields: int = 0
    alarms: list[Change] = field(default_factory=list)
    switches: list[Change] = field(default_factory=list)  # a model that did not answer before that day
    shifts: list[Change] = field(default_factory=list)  # worth a look, but a step that broke does more
    new_fields: list[str] = field(default_factory=list)

    @property
    def enough(self) -> bool:
        return min(self.before, self.after) >= MIN_RECORDS


def days_of_change(model: str | None, folder: Path) -> dict[dt.date, list[str]]:
    """The past shutdown days of the named model, or else of the models in the code and in shiftlock.yaml."""
    names = {model} if model else {hit.model for hit in scan_path(folder).hits}
    if not model and (folder / CONFIG_FILE).exists():
        names.add(load_config(folder / CONFIG_FILE).baseline.model)
    days: dict[dt.date, list[str]] = {}
    for name in sorted(names):
        retirement = find_retirement(name)
        if retirement and retirement.date and retirement.date <= dt.date.today():
            days.setdefault(retirement.date, []).append(name)
    if not days:
        missing = (
            f"no past shutdown date is known for {model}" if model else "no model in this folder has been shut down"
        )
        raise ConfigError(f"{missing}. Name the old model with --model, or the day of the change with --since")
    return dict(sorted(days.items()))


def field_names(table: Table) -> list[str]:
    """As the user sees them: with the name of the list that holds the records."""
    names = dict.fromkeys(name for _, fields in table.rows for name in fields)
    return [f"{table.name}.{name}" if table.name else name for name in names]


def is_wanted(name: str, wanted: Collection[str]) -> bool:
    return not wanted or any(name == item or name.endswith(f".{item}") for item in wanted)


def compare_records(table: Table, since: dt.date, wanted: Collection[str] = ()) -> Comparison:
    rows = sorted(table.rows, key=lambda row: row[0])
    before = [fields for day, fields in rows if since - WINDOW <= day < since]
    after = [fields for day, fields in rows if since <= day < since + WINDOW]
    result = Comparison(table, since, len(before), len(after))
    if not result.enough:
        return result
    names = [
        name for name in dict.fromkeys(name for record in before + after for name in record) if is_wanted(name, wanted)
    ]
    result.fields = len(names)
    for name in names:
        compare_field(result, name, [record.get(name) for record in before], [record.get(name) for record in after])
    return result


def compare_field(result: Comparison, name: str, old: list[Any], new: list[Any]) -> None:
    empty = Change(name, share(old), share(new), Kind.EMPTY)
    if moved(empty, old, new):
        if empty.after > empty.before:
            result.alarms.append(empty)
        else:
            result.new_fields.append(name)
        return
    if DATE_WORDS.intersection(word.lower() for word in re.findall(r"[A-Z]?[a-z]+", name)):
        return
    # Values that only get rarer are no news: the app grew.
    rising = [
        change for change in value_changes(name, old, new) if change.after > change.before and moved(change, old, new)
    ]
    signs = [change for change in (*rising[:1], new_labels(name, old, new), repeated_texts(name, old, new)) if change]
    takeover = next((change for change in signs if change.after >= TAKES_OVER), None)
    if switches := [change for change in (*rising, takeover) if change and is_new_model(change)]:
        result.switches += dict.fromkeys(switches)
    elif takeover:
        result.alarms.append(takeover)
    else:
        result.shifts += signs[:1]


def is_new_model(change: Change) -> bool:
    """The owner usually switched. A model that already answered some requests and takes over is another matter."""
    value = json.loads(change.value)
    is_name = isinstance(value, str) and ("model" in change.field.lower() or MODEL_NAME.fullmatch(value) is not None)
    return is_name and change.before == 0


def share(values: list[Any]) -> float:
    return sum(map(is_empty, values)) / len(values)


def is_dated(value: Any) -> bool:
    return isinstance(value, str) and len(value) <= 40 and ANY_DAY.search(value) is not None


def value_changes(name: str, old: list[Any], new: list[Any]) -> list[Change]:
    """How often each frequent value occurs, the most frequent one after that day first."""
    was, now = (
        Counter(
            json.dumps(value, ensure_ascii=False) for value in values if not is_empty(value) and not is_dated(value)
        )
        for values in (old, new)
    )
    changes = [Change(name, was[value] / len(old), now[value] / len(new), value=value) for value in was | now]
    return sorted((c for c in changes if max(c.before, c.after) >= MIN_SHARE), key=lambda c: -c.after)


def new_labels(name: str, old: list[Any], new: list[Any]) -> Change | None:
    """A whole new set of labels, such as "positive" and "negative" instead of "Positive" and "Negative"."""
    known = [value for value in old if not is_empty(value)]
    if not all(isinstance(value, str) and not value.isdigit() and not is_dated(value) for value in known):
        return None
    labels = set(known)
    unseen = Counter(value for value in new if isinstance(value, str) and value not in labels and not is_empty(value))
    # Names and texts have many different values, labels only a few that come back.
    if not (0 < len(labels) <= MAX_LABELS and 0 < len(unseen) <= MAX_LABELS) or len(known) < 3 * len(labels):
        return None
    change = Change(name, 0, unseen.total() / len(new), Kind.LABELS, most_frequent(unseen))
    return change if moved(change, old, new) else None


def repeated_texts(name: str, old: list[Any], new: list[Any]) -> Change | None:
    """A few template texts where every record used to have its own."""
    size = min(len(old), len(new))  # more records repeat more
    old, new = (values[:: len(values) // size][:size] for values in (old, new))
    was, now = repeated(old), repeated(new)
    if not 0 < len(now) <= MAX_LABELS:
        return None
    change = Change(name, was.total() / size, now.total() / size, Kind.TEXTS, most_frequent(now))
    return change if moved(change, old, new) else None


def repeated(values: list[Any]) -> Counter[str]:
    counts = Counter(
        value for value in values if isinstance(value, str) and not is_empty(value) and not is_dated(value)
    )
    return Counter({value: count for value, count in counts.items() if count >= REPEATED})


def most_frequent(values: Counter[str]) -> str:
    return json.dumps(values.most_common(1)[0][0], ensure_ascii=False)


def moved(change: Change, old: list[Any], new: list[Any]) -> bool:
    """By 30 points or more, and by far more than chance explains."""
    n, m = len(old), len(new)
    pooled = (change.before * n + change.after * m) / (n + m)
    spread = sqrt(pooled * (1 - pooled) * (1 / n + 1 / m))
    shift = abs(change.after - change.before)
    return shift >= MIN_SHIFT and shift >= MIN_Z * spread
