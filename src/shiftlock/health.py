"""Did the AI step break quietly when its model changed? Compare the app's saved records before and after that day."""

import datetime as dt
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise
from math import sqrt
from pathlib import Path
from statistics import median
from typing import Any

from shiftlock.config import CONFIG_FILE, load_config
from shiftlock.errors import ConfigError
from shiftlock.retirements import find_retirement
from shiftlock.saved_data import Held, Table, is_blank, is_dated, is_empty, is_time
from shiftlock.scan import PROVIDERS, scan_path

WINDOW = dt.timedelta(days=60)
LONGEST = dt.timedelta(days=365)  # for jobs that save so rarely that 60 days hold too few records
A_DAY, A_WEEK = dt.timedelta(days=1), dt.timedelta(days=7)
MIN_RECORDS = 14
MIN_SHIFT = 0.30
MIN_Z = 4.0
MIN_SHARE = 0.10
TAKES_OVER = 0.80  # a dead step says the same thing nearly every time
MAX_LABELS = 10
REPEATED = 3
MOST = 0.5
NEARLY_ALL = 0.9
MANY_TIMES = 5
MODEL_NAME = re.compile(
    r"(?:[\w.-]+/)*(?:gpt|chatgpt|claude|gemini|gemma|llama|mistral|mixtral|qwen|deepseek|grok|o\d)-[\w.:-]+",
    re.IGNORECASE,
)
DATE_WORDS = {"date", "time", "timestamp", "year", "month", "week", "day", "weekday"}

Test = Callable[[Any], bool]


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
    sure: bool = True  # False if chance could explain it

    @property
    def rises(self) -> bool:
        return self.after - self.before >= MIN_SHIFT


@dataclass
class Comparison:
    table: Table
    since: dt.date
    before: int
    after: int
    days_before: int = WINDOW.days
    days_after: int = WINDOW.days
    last: dt.date | None = None  # the day of the newest record
    per_day: tuple[float, float] | None = None  # records before and after, if both sides are a week or longer
    fields: int = 0  # that hold something to compare
    alarms: list[Change] = field(default_factory=list)
    switches: list[Change] = field(default_factory=list)  # a model that did not answer before that day
    shifts: list[Change] = field(default_factory=list)  # worth a look, but a step that broke does more
    unsure: list[Change] = field(default_factory=list)  # with more records, this would be an alarm
    new_fields: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)  # fields that the user chose, but dates can't be compared
    repeats: int = 0  # records since then that were left out, because they had been saved on an earlier day,
    same: str = ""  # in these words

    @property
    def enough(self) -> bool:
        return min(self.before, self.after) >= MIN_RECORDS

    @property
    def too_much_left_out(self) -> bool:
        """Enough records without a date, or that nobody can read, to hide a break."""
        missing = self.table.undated + self.table.damaged
        return missing > 0 and missing >= MIN_SHIFT * (self.after + self.repeats + missing)

    @property
    def has_far_fewer(self) -> bool:
        """An app can skip the answers that it can't read, and then those that it saves are fine."""
        return self.per_day is not None and self.per_day[1] < self.per_day[0] / 2

    @property
    def is_quiet(self) -> bool:
        found = self.alarms or self.switches or self.shifts or self.unsure or self.new_fields or self.dates
        in_doubt = self.too_much_left_out or self.has_far_fewer
        return self.enough and self.fields > 0 and not found and not in_doubt


def days_of_change(model: str | None, folder: Path) -> dict[dt.date, list[str]]:
    """The past shutdown days of the named model, or else of the models in the code and in shiftlock.yaml."""
    hits = [] if model else scan_path(folder).hits
    names = {model} if model else {hit.model for hit in hits if hit.provider in PROVIDERS}
    if not model and (folder / CONFIG_FILE).exists():
        names.add(load_config(folder / CONFIG_FILE).baseline.model)
    days: dict[dt.date, list[str]] = {}
    for name in sorted(names):
        retirement = find_retirement(name)
        if retirement and retirement.date and retirement.date <= dt.date.today():
            days.setdefault(retirement.date, []).append(name)
    if not days:
        elsewhere = sorted({hit.model for hit in hits} - names)
        missing = "no model in this folder has been shut down"
        if model:
            missing = f"no past shutdown date is known for {model}"
        elif elsewhere:
            missing += f" by its provider. Hosts such as Azure set their own dates, here for {', '.join(elsewhere)}"
        raise ConfigError(f"{missing}. Name the old model with --model, or the day of the change with --since")
    return dict(sorted(days.items()))


def field_names(table: Table) -> list[str]:
    """As the user sees them: with the name of the list that holds the records."""
    return [full_name(table, name) for name in dict.fromkeys(name for _, fields in table.rows for name in fields)]


def full_name(table: Table, name: str) -> str:
    return f"{table.name}.{name}" if table.name else name


def is_wanted(name: str, wanted: Collection[str]) -> bool:
    """A field can be named by its last part, or with the list or the object that holds it."""
    return not wanted or any(f".{item}." in f".{name}." for item in wanted)


def compare_records(table: Table, since: dt.date, wanted: Collection[str] = ()) -> Comparison:
    everything = compare_rows(table, table.rows, since, wanted)
    again, same = saved_again(table, table.marks, since), ", word for word"
    if not again:
        # A counter, such as views, makes another record of every one each night. Its texts stay.
        again, same = saved_again(table, table.texts, since), " with the same texts"
        if not takes_in_new_things(table, again, since):
            return everything
    # Among all the old model's records in the newest files, a break in the few new ones would go unnoticed.
    rows = [row for row, is_copy in zip(table.rows, again, strict=True) if not is_copy]
    new = compare_rows(table, rows, since, wanted)
    if everything.alarms and not new.alarms:
        return everything
    new.repeats = sum(is_copy and day >= since for (day, _), is_copy in zip(table.rows, again, strict=True))
    new.same = same
    return new


def saved_again(table: Table, marks: list[int], since: dt.date) -> list[bool]:
    """Which records stood in the save before theirs too, if the app keeps its old records in every new file."""
    marked = [(day, mark) for (day, _), mark in zip(table.rows, marks, strict=False)]
    saves: dict[dt.date, set[int]] = defaultdict(set)
    for day, mark in marked:
        saves[day].add(mark)
    before = [saves[day] for day in sorted(saves) if day < since]
    kept = [len(save & next_save) / len(save) for save, next_save in pairwise(before)]
    if not kept or median(kept) <= MOST:
        return []
    known, last = {}, set[int]()
    for day in sorted(saves):
        known[day] = last
        # After a file that holds only a part of them, the old records are no news.
        last = saves[day] if len(saves[day]) > MOST * len(last) else last | saves[day]
    return [mark in known[day] for day, mark in marked]


def takes_in_new_things(table: Table, again: list[bool], since: dt.date) -> bool:
    """Whether the records that are new in a save are about something new, by the texts that tell its records apart.
    Else the app asks about the same things again every day, and its answers may be in the numbers."""
    saves: dict[dt.date, list[dict[str, Any]]] = defaultdict(list)
    changes = 0
    for (day, fields), is_copy in zip(table.rows, again, strict=False):
        if day < since:
            saves[day].append(fields)
            changes += not is_copy
    first, *later = [saves[day] for day in sorted(saves)] or [[]]
    if not later or len(later[-1]) < MIN_RECORDS:
        return False

    def texts(save: list[dict[str, Any]], name: str) -> set[str]:
        values = (fields.get(name) for fields in save)
        return {value for value in values if isinstance(value, str) and not is_time(value)}

    names = [name for name in later[-1][-1] if len(texts(later[-1], name)) >= NEARLY_ALL * len(later[-1])]
    things = [len(set[str]().union(*(texts(save, name) for save in later)) - texts(first, name)) for name in names]
    return 0 < changes - len(first) <= MANY_TIMES * min(things, default=0)


def compare_rows(
    table: Table, rows: list[tuple[dt.date, dict[str, Any]]], since: dt.date, wanted: Collection[str]
) -> Comparison:
    days_before, before = nearest([((since - day).days, fields) for day, fields in rows if day < since])
    days_after, after = nearest([((day - since).days + 1, fields) for day, fields in rows if day >= since])
    result = Comparison(table, since, len(before), len(after), days_before, days_after)
    if not result.enough:
        return result
    days = [day for day, _ in rows]
    result.last = max(day for day in days if day < since + dt.timedelta(days=days_after))
    result.per_day = records_a_day(result, days)
    for name in dict.fromkeys(name for record in before + after for name in record):
        if is_wanted(full_name(table, name), wanted):
            old, new = ([record.get(name) for record in records] for records in (before, after))
            compare_field(result, name, old, new, chosen=bool(wanted))
    return result


def records_a_day(item: Comparison, days: list[dt.date]) -> tuple[float, float] | None:
    """From the second save on, because the first one can hold the whole past. A save without news counts as a day."""
    saves = [day for day, _ in item.table.rows]
    start = max(min(saves) + A_DAY, item.since - dt.timedelta(days=item.days_before))
    end = min(max(saves) + A_DAY, item.since + dt.timedelta(days=item.days_after))
    if min(item.since - start, end - item.since) < A_WEEK:
        return None
    before, after = sum(start <= day < item.since for day in days), sum(item.since <= day < end for day in days)
    return before / (item.since - start).days, after / (end - item.since).days


def nearest(side: list[tuple[int, dict[str, Any]]]) -> tuple[int, list[dict[str, Any]]]:
    """The records of 60 days, or of as many days as 14 records take. `side` holds the distance in days for each."""
    distances = sorted(distance for distance, _ in side)
    needed = distances[MIN_RECORDS - 1] if len(distances) >= MIN_RECORDS else LONGEST.days
    days = min(max(WINDOW.days, needed), LONGEST.days)
    return days, [fields for distance, fields in side if distance <= days]


def compare_field(result: Comparison, name: str, old: list[Any], new: list[Any], chosen: bool) -> None:
    words = {word.lower() for word in re.findall(r"[A-Z]?[a-z]+", name)}
    is_date = is_dated if chosen or not words & DATE_WORDS else is_time  # the name of a chosen field says nothing
    filled = [value for value in (*old, *new) if not is_empty(value)]
    only_dates = bool(filled) and all(map(is_date, filled))
    if only_dates and chosen:
        result.dates.append(name)
    elif not only_dates and any(value is not Held.OBJECT for value in filled):
        result.fields += 1

    empty = emptied(name, old, new)
    # What an object holds goes empty with it, and is new with it. That is one change, not several.
    changes = (*result.alarms, *result.shifts, *result.unsure)
    holders = [change for change in changes if name.startswith(f"{change.field}.")]
    explained = any(empty.after <= change.after for change in holders)
    if empty.sure and abs(empty.after - empty.before) >= MIN_SHIFT and not explained:
        if empty.rises:
            result.alarms.append(empty)
        elif not any(name.startswith(f"{other}.") for other in result.new_fields):
            result.new_fields.append(name)
        return
    # Values that only get rarer are no news: the app grew.
    rising = [change for change in value_changes(name, old, new, is_date) if change.rises]
    others = [new_labels(name, old, new, is_date), repeated_texts(name, old, new, is_date)]
    signs = [
        *[change for change in rising if change.sure][:1],
        *(change for change in others if change and change.sure),
    ]
    takeover = next((change for change in signs if change.after >= TAKES_OVER), None)
    if switches := [change for change in (*rising, takeover) if change and change.sure and is_new_model(change)]:
        result.switches += dict.fromkeys(switches)
    elif takeover:
        result.alarms.append(takeover)
    else:
        # Where only a few records need the step, less than 30 points are left to lose.
        never = empty.sure and empty.before < empty.after == 1 and not explained
        result.shifts += signs[:1] or ([empty] if never else [])
        hints = [change for change in (*rising, *others) if change and change.after >= TAKES_OVER]
        doubts = [*([empty] if empty.rises and not explained else []), *hints]
        result.unsure += [change for change in doubts if not change.sure][:1]


def is_new_model(change: Change) -> bool:
    """The owner usually switched. A model that already answered some requests and takes over is another matter."""
    value = json.loads(change.value)
    is_name = isinstance(value, str) and ("model" in change.field.lower() or MODEL_NAME.fullmatch(value) is not None)
    return is_name and change.before == 0


def emptied(name: str, old: list[Any], new: list[Any]) -> Change:
    before, after = (sum(map(is_empty, values)) / len(values) for values in (old, new))
    nothing = [value for value in (*new, *old) if is_empty(value)]
    words = Counter(json.dumps(value, ensure_ascii=False) for value in nothing if not is_blank(value))
    word = words.most_common(1)[0][0] if words else ""
    # If the field was never empty and always said "failed", then "failed" is what the user should read.
    kind = Kind.VALUE if word and words[word] == len(nothing) else Kind.EMPTY
    return Change(name, before, after, kind, word, sure=is_sure(before, after, len(old), len(new)))


def value_changes(name: str, old: list[Any], new: list[Any], is_date: Test) -> list[Change]:
    """How often each frequent value occurs, the most frequent one after that day first."""
    was, now = (
        Counter(
            json.dumps(value, ensure_ascii=False)
            for value in values
            if not is_empty(value) and not isinstance(value, Held) and not is_date(value)
        )
        for values in (old, new)
    )
    changes = []
    for value in was | now:
        before, after = was[value] / len(old), now[value] / len(new)
        if max(before, after) >= MIN_SHARE:
            sure = is_sure(before, after, len(old), len(new))
            changes.append(Change(name, before, after, value=value, sure=sure))
    return sorted(changes, key=lambda change: -change.after)


def new_labels(name: str, old: list[Any], new: list[Any], is_date: Test) -> Change | None:
    """A whole new set of labels, such as "positive" and "negative" instead of "Positive" and "Negative"."""
    known = [value for value in old if not is_empty(value)]
    if not all(isinstance(value, str) and not value.isdigit() and not is_date(value) for value in known):
        return None
    labels = set(known)
    unseen = Counter(value for value in new if isinstance(value, str) and value not in labels and not is_empty(value))
    # Names and texts have many different values, labels only a few that come back.
    if not (0 < len(labels) <= MAX_LABELS and 0 < len(unseen) <= MAX_LABELS) or len(known) < 3 * len(labels):
        return None
    after = unseen.total() / len(new)
    change = Change(name, 0, after, Kind.LABELS, most_frequent(unseen), is_sure(0, after, len(old), len(new)))
    return change if change.rises else None


def repeated_texts(name: str, old: list[Any], new: list[Any], is_date: Test) -> Change | None:
    """A few template texts where every record used to have its own."""
    size = min(len(old), len(new))  # more records repeat more
    old, new = (values[:: len(values) // size][:size] for values in (old, new))
    was, now = repeated(old, is_date), repeated(new, is_date)
    if not 0 < len(now) <= MAX_LABELS:
        return None
    before, after = was.total() / size, now.total() / size
    change = Change(name, before, after, Kind.TEXTS, most_frequent(now), is_sure(before, after, size, size))
    return change if change.rises else None


def repeated(values: list[Any], is_date: Test) -> Counter[str]:
    counts = Counter(value for value in values if isinstance(value, str) and not is_empty(value) and not is_date(value))
    return Counter({value: count for value, count in counts.items() if count >= REPEATED})


def most_frequent(values: Counter[str]) -> str:
    return json.dumps(values.most_common(1)[0][0], ensure_ascii=False)


def is_sure(before: float, after: float, n: int, m: int) -> bool:
    """By far more than chance explains, with n records before and m after."""
    pooled = (before * n + after * m) / (n + m)
    return abs(after - before) >= MIN_Z * sqrt(pooled * (1 - pooled) * (1 / n + 1 / m))
