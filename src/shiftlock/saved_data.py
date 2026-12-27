"""Read the records that an app saved in JSON, JSONL, CSV or TSV files, each with the day it was saved."""

import csv
import datetime as dt
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from enum import Enum
from itertools import groupby, islice, pairwise
from operator import itemgetter
from pathlib import Path
from typing import Any, TextIO

from shiftlock.errors import ConfigError
from shiftlock.files import encoding_of
from shiftlock.scan import project_files

COLUMNS, LINES = {".csv", ".tsv"}, {".jsonl", ".ndjson"}
SUFFIXES = COLUMNS | LINES | {".json"}
READABLE = "shiftlock reads JSON, JSONL, CSV and TSV files"
SEPARATORS = ",;\t|"
MANY = 28  # files of one type in one folder: one file per record. A shorter list without any date isn't worth a word
WORDS_FOR_NOTHING = {"unknown", "n/a", "none", "null", "nan", "undefined", "error", "failed"}
MAX_DEPTH = 4
ISO_DAY = re.compile(r"(20\d\d)-?(\d\d)-?(\d\d)(?!\d)")
ANY_DAY = re.compile(r"(?<!\d)(20\d\d)[-_/]?(\d\d)[-_/]?(\d\d)(?!\d)")
YEAR_FIRST = re.compile(r"(20\d\d)([-/.])(\d{1,2})\2(\d{1,2})(?!\d)")
YEAR_LAST = re.compile(r"(\d{1,2})([-/.])(\d{1,2})\2(20\d\d)(?!\d)")  # the day or the month comes first
UNIX_TIME = re.compile(r"\d{10}(\d{3})?(\.\d+)?")
MAX_DATE = 40  # characters, with the time of the day and the time zone
CLOCK = re.compile(r"[T\s,]+(\d{1,2}):?(\d\d)(?::?(\d\d)(?:[.,](\d{1,6}))?)?\s*([ap]m)?", re.IGNORECASE)
MAIL_DATE = re.compile(r"[A-Z][a-z]{2}, \d{1,2} [A-Z][a-z]{2} 20\d\d")
SECONDS = range(1_400_000_000, 2_200_000_000)  # 2014 to 2039
# What a date or a length of time is made of, apart from numbers, such as "Mon", "December" or "5 min".
TIME_WORD = re.compile(
    r"jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sept?(ember)?|oct(ober)?|nov(ember)?"
    r"|dec(ember)?|mon(day)?|tue(s|sday)?|wed(nesday)?|thu(r|rs|rsday)?|fri(day)?|sat(urday)?|sun(day)?"
    r"|spring|summer|autumn|fall|winter|today|ago|[ap]m|utc|gmt|[tz]"
    r"|[smhdwqy]|secs?|mins?|[hy]rs?|wks?|(second|minute|hour|day|week|month|quarter|year)s?"
)
IN_QUOTES = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')
# Parts of the names that say when a record was saved, the best first: the day of the run beats the day of an article.
WHEN = (
    *("created", "saved", "processed", "generated", "analy", "fetched", "scraped", "collected", "added", "inserted"),
    *("first", "run", "sent", "posted", "timestamp", "date", "time", "published", "pub", "updated"),
)


Place = tuple[str, str]  # the file or files, and the list inside them


class Held(Enum):
    """Stands for something in a record that holds more. What it holds has names of its own."""

    LIST = "a list of records"
    OBJECT = "an object"


@dataclass(eq=False)
class Row:
    place: Place
    time: dt.datetime | None  # from the name of the file or the key that holds this record
    parent: "Row | None"
    fields: dict[str, Any] = field(default_factory=dict)
    held: dict[str, Any] = field(default_factory=dict)  # the lists and objects that aren't empty
    mark: int = 0  # the same for records that are equal, word for word, with all that they hold
    texts: int = 0  # the same for records that differ only in numbers, dates and times


Dated = tuple[dt.datetime, str, Row]  # when it was saved, and where that stands


@dataclass(frozen=True)
class Table:
    """The records of one kind. A list inside a record is a table of its own."""

    files: str  # empty for a file that was named directly
    name: str
    dated_by: str
    rows: list[tuple[dt.date, dict[str, Any]]]  # in the order in which they were saved
    undated: int = 0  # records that were left out, because nobody can tell from when they are
    damaged: int = 0  # records that nobody can read. For a whole file, as many as the other files hold on average
    times: list[dt.datetime] = field(default_factory=list)  # of the rows: midnight if the data only names the day
    marks: list[int] = field(default_factory=list)  # of the rows: the same for equal records
    texts: list[int] = field(default_factory=list)  # of the rows: the same for records with the same texts
    copies: list[dt.date] = field(default_factory=list)  # the days of records that an earlier file holds too


def is_blank(value: Any) -> bool:
    """Nothing at all. Python saves NaN for a missing number."""
    if isinstance(value, str):
        return not value.strip()
    return value is None or value == [] or value == {} or (isinstance(value, float) and math.isnan(value))


def is_empty(value: Any) -> bool:
    """Nothing, or a word that stands for it."""
    return is_blank(value) or (isinstance(value, str) and value.strip().lower() in WORDS_FOR_NOTHING)


def read_tables(path: Path, date_field: str | None = None) -> tuple[list[Table], list[str]]:
    """The tables with a date, and what had to be left out."""
    raw: dict[Place, list[Row]] = defaultdict(list)
    damaged = Counter[str]()
    left_out = []
    for files, group in group_files(path).items():
        one_file_per_day = len({day for _, day in group}) > 1
        unreadable = 0
        for file, day in group:
            name = file.name if file == path else file.relative_to(path).as_posix()
            try:
                content, bad_lines = parse(file)
                time = dt.datetime.combine(day, dt.time()) if day and one_file_per_day else None
                collect(content, (files, ""), time, None, raw)
            except (ValueError, csv.Error, OSError, RecursionError) as error:
                if file == path:
                    hint = "" if file.suffix.lower() in SUFFIXES else f". {READABLE}"
                    raise ConfigError(f"can't read {file}: {error}{hint}") from error
                left_out.append(f"{name} (not readable)")
                unreadable += 1
                continue
            if bad_lines:
                damaged[files] += len(bad_lines)
                which = f"line {bad_lines[0]} of {name}"
                if len(bad_lines) > 1:
                    which = f"{len(bad_lines)} lines of {name}, such as line {bad_lines[0]}"
                left_out.append(f"{which} (not readable)")
        if unreadable < len(group):
            damaged[files] += round(unreadable * len(raw[files, ""]) / (len(group) - unreadable))

    everything = [row for rows in raw.values() for row in rows]
    for rows in raw.values():
        write_dates_like_iso(rows, date_field)
    if date_field and not any(parse_day(row.fields.get(date_field)) for row in everything):
        raise ConfigError(why_no_dates(path, everything, date_field))
    named = {place: find_date_field(rows) for place, rows in raw.items()}

    def when(row: Row) -> tuple[dt.datetime | None, str]:
        """The time of a record, and where it comes from."""
        if date_field and date_field in row.fields:
            return parse_time(row.fields[date_field]), f"`{date_field}`"
        if row.time:
            return row.time, "the days in the names"
        if row.parent and len(raw[row.parent.place]) > 1:
            time, source = when(row.parent)
            if time:
                return time, source
        name = named[row.place]
        return (parse_time(row.fields.get(name)), f"`{name}`") if name else (None, "")

    tables = []
    for (files, name), rows in raw.items():
        dated = [(time, source, row) for row in rows for time, source in [when(row)] if time]
        if dated:
            undated, missing = len(rows) - len(dated), 0 if name else damaged[files]
            dated_by = dated[0][1]
            dated, copies = without_copies(dated)
            dated = oldest_first(dated)
            records = [(time.date(), row.held | row.fields) for time, _, row in dated]
            times = [time for time, *_ in dated]
            marks, texts = [row.mark for *_, row in dated], [row.texts for *_, row in dated]
            tables.append(Table(files, name, dated_by, records, undated, missing, times, marks, texts, copies))
        elif len(rows) >= MANY:
            shown = " ".join(filter(None, (files, name))) or "the file itself"
            left_out.append(f"{shown} ({len(rows)} records without a date)")
    if not tables:
        raise ConfigError(why_no_dates(path, everything, date_field))
    return tables, left_out


def without_copies(dated: list[Dated]) -> tuple[list[Dated], list[dt.date]]:
    """A record with a day of its own can stand in every file since then, such as one export a night. The first counts.
    Its numbers can have moved. Equal records in one file, or in files of the same day, are several records."""

    def file_day(item: Dated) -> dt.datetime:
        return item[2].time or dt.datetime.min

    kept, copies, known = [], [], Counter[tuple[dt.datetime, int]]()
    for _, files in groupby(sorted(dated, key=file_day), key=file_day):
        here = Counter[tuple[dt.datetime, int]]()
        for item in files:
            time, _, row = item
            here[time, row.texts] += 1
            if here[time, row.texts] > known[time, row.texts]:
                kept.append(item)
            else:
                copies.append(time.date())
        known |= here
    return kept, copies


def oldest_first(dated: list[Dated]) -> list[Dated]:
    """Many files start with the newest record. Then those with the same time are the wrong way round too."""
    neighbours = [(one[0], next_one[0]) for one, next_one in pairwise(dated)]
    newest_first = sum(one > other for one, other in neighbours) > sum(one < other for one, other in neighbours)
    return sorted(reversed(dated) if newest_first else dated, key=itemgetter(0))


def why_no_dates(path: Path, rows: list[Row], date_field: str | None) -> str:
    values: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        for name, value in row.fields.items():
            if not is_empty(value):
                values[name].append(value)
    names = {name for row in rows for name in row.fields}
    if not names:
        return f"no records found in {path}. {READABLE}"
    if date_field and date_field not in names:
        return f"no field {date_field} in {path}. It has {', '.join(sorted(names)[:20])}"
    if date_field and date_field not in values:
        return f"`{date_field}` is empty in every record of {path}"
    dates = date_field or min((name for name in values if is_named_like_a_date(name)), key=rank, default=None)
    if dates is None:
        return f"no dates found in {path}. Name the field that holds them with --date-field"
    example = next((value for value in values[dates] if parse_day(value) is None), None)
    if example is None:
        tables = {row.place for row in rows if dates in row.fields}
        records = sum(row.place in tables for row in rows)
        found = f"`{dates}` holds a date in only {len(values[dates])} of {records} records"
        return f"{found}. If that is the day on which they were saved, name it with --date-field"
    shown = json.dumps(example, ensure_ascii=False)[: MAX_DATE + 2]
    if isinstance(example, str) and YEAR_LAST.match(example.strip()):
        return f"`{dates}` can be read in two ways, such as {shown}: which is the month? Save it like 2026-12-25"
    known = "2026-12-25, 12/25/2026, 25.12.2026 or Unix time"
    return f"shiftlock can't read every date in `{dates}`, such as {shown}. It knows {known}"


def group_files(path: Path) -> dict[str, list[tuple[Path, dt.date | None]]]:
    """Files with the same kind of records: one per day, or one per record. Any other file is on its own."""
    if path.is_file():
        return {"": [(path, None)]}
    groups: dict[str, list[tuple[Path, dt.date | None]]] = defaultdict(list)
    undated: dict[str, list[Path]] = defaultdict(list)
    for file in project_files(path):
        name = file.relative_to(path)
        if file.suffix.lower() not in SUFFIXES:
            continue
        match = ANY_DAY.search(name.as_posix())
        if match and (day := to_day(match)):
            before, after = name.as_posix()[: match.start()], name.as_posix()[match.end() :]
            folder, rest = before.rpartition("/"), after.partition("/")
            groups["".join([*folder[:2], "*", *(rest[1:] if rest[1] else [file.suffix])])].append((file, day))
        else:
            undated[name.with_name(f"*{file.suffix}").as_posix()].append(file)
    for pattern, files in undated.items():
        for file in files:
            groups[pattern if len(files) >= MANY else file.relative_to(path).as_posix()].append((file, None))
    return groups


def parse(file: Path) -> tuple[Any, list[int]]:
    """What the file holds, and the numbers of the lines that nobody can read."""
    # An odd byte, such as an umlaut from Excel, changes nothing here: only equal and empty values count.
    with file.open(encoding=encoding_of(file), errors="replace", newline="") as opened:
        if file.suffix.lower() in COLUMNS:
            return read_columns(opened), []
        if file.suffix.lower() in LINES:
            return read_lines(opened)
        return json.load(opened), []


def read_columns(opened: TextIO) -> list[dict[str, Any]]:
    """Excel writes semicolons where the comma is the decimal sign, so the file itself has to tell the separator."""
    csv.field_size_limit(100_000_000)  # the default refuses long texts

    def lines(separator: str) -> Iterator[list[str]]:
        opened.seek(0)
        return (row for row in csv.reader(opened, delimiter=separator) if row)

    def fits(separator: str) -> tuple[bool, int]:
        """The right one gives every line the same number of columns. If none does, the most columns count."""
        columns = [len(row) for row in islice(lines(separator), 10)] or [0]
        return columns[0] > 1 and len(set(columns)) == 1, columns[0]

    separator = max(SEPARATORS, key=fits)
    names, seen = [], Counter[str]()
    for name in next(lines(separator), []):
        seen[name] += 1
        names.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return list(csv.DictReader(opened, names, restkey="(more columns)", delimiter=separator))


def read_lines(opened: TextIO) -> tuple[list[Any], list[int]]:
    """One record per line. An app that is still writing leaves half a line at the end."""
    records, damaged, first = [], [], ""
    for number, line in enumerate(opened, start=1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except (ValueError, RecursionError) as error:
                first = first or f"line {number}: {getattr(error, 'msg', error)}"
                damaged.append(number)
    if damaged and not records:
        raise ValueError(first)
    return records, damaged


def collect(
    value: Any, place: Place, time: dt.datetime | None, parent: Row | None, raw: dict[Place, list[Row]]
) -> None:
    if isinstance(value, list):
        for item in value:
            collect(item, place, time, parent, raw)
    elif isinstance(value, dict) and holds_records(value):
        for key, item in value.items():
            collect(item, place, parse_time(key) or time, parent, raw)
    elif isinstance(value, dict):
        written = json.dumps(value, sort_keys=True)
        row = Row(place, time, parent, mark=hash(written), texts=hash(texts_in(written)))
        raw[place].append(row)
        files, table = place
        for name, item in flatten(value):
            if isinstance(item, list) and any(isinstance(entry, dict) for entry in item):
                collect(item, (files, f"{table}.{name}" if table else name), time, row, raw)
                row.held[name] = Held.LIST
            elif item is Held.OBJECT:
                row.held[name] = item
            else:
                row.fields[name] = item


def texts_in(record: str) -> tuple[str, ...]:
    """What a record in JSON says in words, with the names of its fields. Everything else can change by the hour."""
    return tuple(text for text in IN_QUOTES.findall(record) if len(text) > MAX_DATE or not is_time(text[1:-1]))


def holds_records(value: dict[str, Any]) -> bool:
    """A dict of records by day or by ID, such as {"2026-12-01": {...}, "2026-12-02": {...}, ...}."""
    items = list(value.values())
    if len(items) < 3 or not all(isinstance(item, dict | list) for item in items):
        return False
    if all(parse_day(key) for key in value):
        return True
    names = Counter(name for item in items if isinstance(item, dict) for name in item)
    return all(isinstance(item, dict) for item in items) and max(names.values(), default=0) * 2 >= len(items)


def flatten(record: dict[str, Any], prefix: str = "", depth: int = 1) -> Iterator[tuple[str, Any]]:
    for name, value in record.items():
        if isinstance(value, dict) and value and depth < MAX_DEPTH:
            yield f"{prefix}{name}", Held.OBJECT
            yield from flatten(value, f"{prefix}{name}.", depth + 1)
        else:
            yield f"{prefix}{name}", value


def is_dated(value: Any) -> bool:
    if not isinstance(value, str) or len(value) > MAX_DATE:
        return False
    return any(date.search(value) for date in (ANY_DAY, YEAR_LAST))


def is_time(value: Any) -> bool:
    """In a field such as `week` or `reading_time`, 42, "Monday" and "5 min" say as little as a date."""
    if not isinstance(value, str):
        return isinstance(value, int | float) and not isinstance(value, bool)
    words = re.findall(r"[^\W\d_]+", value.lower())
    return is_dated(value) or (re.search(r"\w", value) is not None and all(map(TIME_WORD.fullmatch, words)))


def write_dates_like_iso(rows: Iterable[Row], date_field: str | None) -> None:
    """25.12.2026 and 12/25/2026 become 2026-12-25. Unix time in a CSV file becomes a number, as in a JSON file."""
    to_decide: dict[str, list[tuple[Row, re.Match[str]]]] = defaultdict(list)
    for row in rows:
        for name, value in row.fields.items():
            text = value.strip() if isinstance(value, str) else ""
            if not text[:1].isdigit() or len(text) > MAX_DATE:
                continue
            if found := YEAR_FIRST.match(text):
                row.fields[name] = f"{found[1]}-{found[3]:0>2}-{found[4]:0>2}{text[found.end() :]}"
            elif found := YEAR_LAST.match(text):
                to_decide[name].append((row, found))
            elif UNIX_TIME.fullmatch(text) and (name == date_field or is_named_like_a_date(name)):
                row.fields[name] = float(text)
    for name, column in to_decide.items():
        first, second = (max(int(found[part]) for _, found in column) for part in (1, 3))
        dots = column[0][1][2] == "."  # then the day comes first, everywhere in the world
        if not dots and (first > 12) == (second > 12):
            continue  # nobody can tell the day from the month
        day, month = (1, 3) if dots or first > 12 else (3, 1)
        for row, found in column:
            row.fields[name] = f"{found[4]}-{found[month]:0>2}-{found[day]:0>2}{found.string[found.end() :]}"


def find_date_field(rows: list[Row]) -> str | None:
    """The field that holds a date in nearly every record. With several, the one whose name fits best."""
    filled, dated = Counter[str](), Counter[str]()
    for row in rows:
        for name, value in row.fields.items():
            if not is_empty(value):
                filled[name] += 1
                dated[name] += (isinstance(value, str) or is_named_like_a_date(name)) and parse_day(value) is not None
    candidates = [name for name in filled if dated[name] >= 0.9 * filled[name] and filled[name] >= 0.8 * len(rows)]
    return min(candidates, key=rank, default=None)


def rank(name: str) -> int:
    return next((place for place, part in enumerate(WHEN) if part in name.lower()), len(WHEN))


def is_named_like_a_date(name: str) -> bool:
    return rank(name) < len(WHEN)


def parse_day(value: Any) -> dt.date | None:
    time = parse_time(value)
    return time.date() if time else None


def parse_time(value: Any) -> dt.datetime | None:
    """As it is written, whatever the time zone: an app saves all its records in the same one."""
    if isinstance(value, str):
        text = value.strip()
        if match := ISO_DAY.match(text):
            day = to_day(match)
            return dt.datetime.combine(day, clock(text[match.end() :])) if day else None
        if MAIL_DATE.match(text):
            try:
                return parsedate_to_datetime(text).replace(tzinfo=None)
            except ValueError:
                return None
    elif isinstance(value, int | float) and not isinstance(value, bool) and 0 < value < SECONDS.stop * 1000:
        seconds = value / (1000 if value > SECONDS.stop else 1)
        if int(seconds) in SECONDS:
            return dt.datetime.fromtimestamp(seconds, dt.UTC).replace(tzinfo=None)
    return None


def clock(text: str) -> dt.time:
    """`T08:30:00.25Z`, ` 08:30` or ` 8:30 PM`. Midnight if no time can be read."""
    found = CLOCK.match(text)
    if not found:
        return dt.time()
    hour, minute, second = (int(found[part] or 0) for part in (1, 2, 3))
    if half := found[5]:
        hour = hour % 12 + (12 if half.lower() == "pm" else 0)
    try:
        return dt.time(hour, minute, second, int((found[4] or "0").ljust(6, "0")))
    except ValueError:
        return dt.time()


def to_day(match: re.Match[str]) -> dt.date | None:
    try:
        return dt.date(*map(int, match.groups()))
    except ValueError:
        return None
