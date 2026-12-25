"""Read the records that an app saved in JSON, JSONL or CSV files, each with the day it was saved."""

import csv
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from shiftlock.errors import ConfigError
from shiftlock.scan import project_files

SUFFIXES = {".json", ".jsonl", ".ndjson", ".csv"}
MANY_FILES = 28  # of one type in one folder: one file per record
FILLERS = {"", "unknown", "n/a", "none", "null", "undefined", "error", "failed"}
MAX_DEPTH = 4
ISO_DAY = re.compile(r"(20\d\d)-?(\d\d)-?(\d\d)(?!\d)")
ANY_DAY = re.compile(r"(?<!\d)(20\d\d)[-_/]?(\d\d)[-_/]?(\d\d)(?!\d)")
MAIL_DATE = re.compile(r"[A-Z][a-z]{2}, \d{1,2} [A-Z][a-z]{2} 20\d\d")
SECONDS = range(1_400_000_000, 2_200_000_000)  # 2014 to 2039
# Parts of the names that say when a record was saved, the best first: the day of the run beats the day of an article.
WHEN = (
    *("created", "saved", "processed", "generated", "analy", "fetched", "scraped", "collected", "added", "inserted"),
    *("first", "run", "sent", "posted", "timestamp", "date", "time", "published", "pub", "updated"),
)


Place = tuple[str, str]  # the file or files, and the list inside them


@dataclass(eq=False)
class Row:
    place: Place
    day: dt.date | None  # from the name of the file or the key that holds this record
    parent: "Row | None"
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Table:
    """The records of one kind. A list inside a record is a table of its own."""

    files: str  # empty for a file that was named directly
    name: str
    dated_by: str
    rows: list[tuple[dt.date, dict[str, Any]]]


def is_empty(value: Any) -> bool:
    return value.strip().lower() in FILLERS if isinstance(value, str) else value is None or value == [] or value == {}


def read_tables(path: Path, date_field: str | None = None) -> tuple[list[Table], list[str]]:
    """The tables with a date, and the files in a folder that could not be read."""
    raw: dict[Place, list[Row]] = defaultdict(list)
    skipped = []
    for files, group in group_files(path).items():
        one_file_per_day = len({day for _, day in group}) > 1
        for file, day in group:
            try:
                collect(parse(file), (files, ""), day if one_file_per_day else None, None, raw)
            except (ValueError, csv.Error, OSError) as error:
                if file == path:
                    raise ConfigError(f"can't read {file}: {error}") from error
                skipped.append(file.relative_to(path).as_posix())

    named = {place: find_date_field(rows) for place, rows in raw.items()}

    def when(row: Row) -> tuple[dt.date | None, str]:
        """The day of a record, and where it comes from."""
        if date_field and date_field in row.fields:
            return parse_day(row.fields[date_field]), f"`{date_field}`"
        if row.day:
            return row.day, "the days in the names"
        if row.parent and len(raw[row.parent.place]) > 1:
            day, source = when(row.parent)
            if day:
                return day, source
        name = named[row.place]
        return (parse_day(row.fields.get(name)), f"`{name}`") if name else (None, "")

    tables = []
    for place, rows in raw.items():
        dated = [(day, source, row.fields) for row in rows for day, source in [when(row)] if day]
        if dated:
            tables.append(Table(*place, dated[0][1], [(day, fields) for day, _, fields in dated]))
    return tables, skipped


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
            groups[pattern if len(files) >= MANY_FILES else file.relative_to(path).as_posix()].append((file, None))
    return groups


def parse(file: Path) -> Any:
    csv.field_size_limit(100_000_000)  # the default refuses long texts
    with file.open(encoding="utf-8-sig", newline="") as opened:
        match file.suffix.lower():
            case ".csv":
                return list(csv.DictReader(opened))
            case ".jsonl" | ".ndjson":
                return [json.loads(line) for line in opened if line.strip()]
            case _:
                return json.load(opened)


def collect(value: Any, place: Place, day: dt.date | None, parent: Row | None, raw: dict[Place, list[Row]]) -> None:
    if isinstance(value, list):
        for item in value:
            collect(item, place, day, parent, raw)
    elif isinstance(value, dict) and holds_records(value):
        for key, item in value.items():
            collect(item, place, parse_day(key) or day, parent, raw)
    elif isinstance(value, dict):
        row = Row(place, day, parent)
        raw[place].append(row)
        files, table = place
        for name, item in flatten(value):
            if isinstance(item, list) and any(isinstance(entry, dict) for entry in item):
                collect(item, (files, f"{table}.{name}" if table else name), day, row, raw)
            else:
                row.fields[name] = item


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
            yield from flatten(value, f"{prefix}{name}.", depth + 1)
        else:
            yield f"{prefix}{name}", value


def find_date_field(rows: list[Row]) -> str | None:
    """The field that holds a date in nearly every record. With several, the one whose name fits best."""
    filled, dated = Counter[str](), Counter[str]()
    for row in rows:
        for name, value in row.fields.items():
            if not is_empty(value):
                filled[name] += 1
                dated[name] += (isinstance(value, str) or rank(name) < len(WHEN)) and parse_day(value) is not None
    candidates = [name for name in filled if dated[name] >= 0.9 * filled[name] and filled[name] >= 0.8 * len(rows)]
    return min(candidates, key=rank, default=None)


def rank(name: str) -> int:
    return next((place for place, part in enumerate(WHEN) if part in name.lower()), len(WHEN))


def parse_day(value: Any) -> dt.date | None:
    if isinstance(value, str):
        if match := ISO_DAY.match(value.strip()):
            return to_day(match)
        if MAIL_DATE.match(value):
            try:
                return parsedate_to_datetime(value).date()
            except ValueError:
                return None
    elif isinstance(value, int | float) and not isinstance(value, bool):
        seconds = int(value) // (1000 if value > SECONDS.stop else 1)
        if seconds in SECONDS:
            return dt.datetime.fromtimestamp(seconds, dt.UTC).date()
    return None


def to_day(match: re.Match[str]) -> dt.date | None:
    try:
        return dt.date(*map(int, match.groups()))
    except ValueError:
        return None
