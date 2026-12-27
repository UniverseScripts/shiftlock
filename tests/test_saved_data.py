"""Reading what an app saved: every record counts, or `shiftlock health` says which ones don't."""

import datetime as dt
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from shiftlock import cli
from shiftlock.errors import ConfigError, ExitCode
from shiftlock.saved_data import read_tables

CHANGE = dt.date(2026, 12, 11)
DAYS = [CHANGE + dt.timedelta(days=number) for number in range(-20, 20)]


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def health(*arguments: str) -> Result:
    return CliRunner().invoke(cli.app, ["health", *arguments, "--since", str(CHANGE)])


def summary(day: dt.date) -> str:
    """Its own text for every record, and nothing since the change."""
    return f"Text {day.day}" if day < CHANGE else ""


def table(separator: str = ",", write: Callable[[dt.date], str] = str, days: list[dt.date] = DAYS) -> str:
    rows = [separator.join((write(day), summary(day), "refund")) for day in days]
    return "\n".join([separator.join(("created", "summary", "topic")), *rows]) + "\n"


@pytest.mark.parametrize(
    ("name", "separator"), [("a.csv", ","), ("a.csv", ";"), ("a.csv", "\t"), ("a.csv", "|"), ("a.tsv", "\t")]
)
def test_any_usual_separator_is_read(name: str, separator: str) -> None:
    """Excel writes semicolons where the comma is the decimal sign."""
    Path(name).write_text(table(separator), encoding="utf-8")
    result = health(name)
    assert result.exit_code == ExitCode.NO_GO and "summary: empty in 0% -> 100%" in result.output, result.output


def test_a_file_from_excel_starts_with_a_byte_order_mark() -> None:
    Path("a.csv").write_text(table(";", lambda day: f"{day:%d.%m.%Y}"), encoding="utf-8-sig")
    result = health("a.csv")
    assert result.exit_code == ExitCode.NO_GO and "by `created`" in result.output, result.output


def test_an_empty_first_line_is_skipped() -> None:
    Path("a.csv").write_text("\n\n" + table(";"), encoding="utf-8")
    assert "20 records before and 20 after" in health("a.csv").output


def test_a_comma_in_a_column_name_is_no_separator() -> None:
    text = table(";").replace("topic", '"topic, short"')
    Path("a.csv").write_text(text, encoding="utf-8")
    result = health("a.csv", "--field", "topic, short", "--field", "summary")
    assert result.exit_code == ExitCode.NO_GO and "summary: empty in 0% -> 100%" in result.output, result.output


def test_commas_that_separate_nothing_are_no_separator() -> None:
    """Three columns by commas in the header, but none in the records."""
    text = table(";").replace("topic", "topic (short, plain, English)").replace("refund", "0,5")
    Path("a.csv").write_text(text, encoding="utf-8")
    result = health("a.csv")
    assert result.exit_code == ExitCode.NO_GO and "summary: empty in 0% -> 100%" in result.output, result.output


def test_a_line_that_is_too_long_does_not_change_the_separator() -> None:
    rows = table(";").splitlines()
    rows[3] += ";more;and more"
    Path("a.csv").write_text("\n".join(rows), encoding="utf-8")
    result = health("a.csv")
    assert result.exit_code == ExitCode.NO_GO and "summary: empty in 0% -> 100%" in result.output, result.output


def test_two_columns_with_one_name_are_both_compared() -> None:
    rows = [f"{day},{summary(day)},still fine on day {day.toordinal()}" for day in DAYS]
    Path("a.csv").write_text("\n".join(["created,note,note", *rows]) + "\n", encoding="utf-8")
    result = health("a.csv")
    assert result.exit_code == ExitCode.NO_GO and "note: empty in 0% -> 100%" in result.output, result.output
    assert health("a.csv", "--field", "note (2)").exit_code == ExitCode.GO


@pytest.mark.parametrize(
    "write",
    [
        lambda day: f"{day:%m/%d/%Y} 10:33",  # Excel in the US
        lambda day: f"{day.month}/{day.day}/{day.year}, 10:33:00 AM",  # JavaScript in the US
        lambda day: f"{day:%d/%m/%Y}",
        lambda day: f"{day:%d.%m.%Y}",
        lambda day: f"{day:%d-%m-%Y 10:33}",
        lambda day: f"{day:%Y/%m/%d}",
        lambda day: f"{day:%Y.%m.%d}",
        lambda day: str(int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp())),
        lambda day: str(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp()),
        lambda day: str(int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp()) * 1000),
    ],
)
def test_other_ways_to_write_a_date(write: Callable[[dt.date], str]) -> None:
    Path("a.csv").write_text(table(";", write), encoding="utf-8")
    for arguments in ((), ("--date-field", "created")):
        result = health("a.csv", *arguments)
        assert result.exit_code == ExitCode.NO_GO, f"{write(CHANGE)}: {result.output} {result.exception}"
        assert "20 records before and 20 after, up to 2026-12-30, by `created`" in result.output


def test_dots_say_that_the_day_comes_first() -> None:
    days = [dt.date(2026, 12, 1 + number % 12) for number in range(40)]
    Path("a.csv").write_text(table(";", lambda day: f"{day:%d.%m.%Y}", days), encoding="utf-8")
    assert "6 record(s) since then and 34 before" in health("a.csv").output  # 11 and 12 December, 1 to 10 December


@pytest.mark.parametrize("last", [12, 28])
def test_a_date_that_can_be_read_in_two_ways_is_not_guessed(last: int) -> None:
    """Days up to the 12th, or a file that holds both ways."""
    days = [dt.date(2026, 12, 1 + number % last) for number in range(40)]
    rows = table(",", lambda day: f"{day:%d/%m/%Y}" if day.day <= 20 else f"{day:%m/%d/%Y}", days)
    Path("a.csv").write_text(rows, encoding="utf-8")
    result = health("a.csv")
    assert isinstance(result.exception, ConfigError), result.output
    assert '`created` can be read in two ways, such as "01/12/2026"' in str(result.exception)


@pytest.mark.parametrize("arguments", [(), ("--date-field", "created")])
def test_a_date_that_nobody_can_read_is_shown(arguments: tuple[str, ...]) -> None:
    """It used to say "name the field with --date-field" to somebody who just did."""
    Path("a.csv").write_text(table(";", lambda day: f"{day:%d %b %y}"), encoding="utf-8")
    error = str(health("a.csv", *arguments).exception)
    assert "`created`" in error and '"21 Nov 26"' in error and "2026-12-25" in error
    assert "--date-field" not in error


def test_a_date_field_that_is_not_there_is_an_error() -> None:
    Path("a.csv").write_text(table(), encoding="utf-8")
    error = str(health("a.csv", "--date-field", "createdat").exception)
    assert "createdat" in error and "created" in error and "summary" in error


def test_a_number_in_a_csv_file_is_only_a_date_if_its_name_says_so() -> None:
    rows = [f"{1_766_000_000 + number * (day < CHANGE)},{day}" for number, day in enumerate(DAYS)]
    Path("a.csv").write_text("\n".join(["chat,created", *rows]), encoding="utf-8")
    result = health("a.csv")
    assert "by `created`" in result.output and 'chat: "1766000000" in 5% -> 100%' in result.output, result.output


def test_a_day_without_leading_zeros_is_read() -> None:
    days = [dt.date(2027, 1, 1) + dt.timedelta(days=number) for number in range(-20, 20)]
    records = [{"created": f"{day.year}-{day.month}-{day.day}", "summary": f"Text {day}"} for day in days]
    Path("a.json").write_text(json.dumps(records), encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["health", "a.json", "--since", "2027-01-01"])
    assert "20 records before and 20 after" in result.output, result.output


@pytest.mark.parametrize("arguments", [(), ("--date-field", "processed_at")])
def test_records_without_a_date_are_counted(arguments: tuple[str, ...]) -> None:
    """The step stops halfway, so the broken records are the ones without a date."""
    records = [{"processed_at": str(day), "summary": f"Text {number}"} for number, day in enumerate(DAYS * 4)]
    Path("a.json").write_text(json.dumps(records + [{"processed_at": None, "summary": None}] * 40), encoding="utf-8")
    result = health("a.json", *arguments)
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "40 record(s) have no date, so they were left out" in result.output


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_date_that_most_records_lack_is_named_but_not_used(wrapped: bool) -> None:
    records = [{"created": str(day), "summary": "x"} for day in DAYS] + [{"created": None, "summary": "x"}] * 40
    content = {"made_by": "job", "items": records} if wrapped else records
    Path("a.json").write_text(json.dumps(content), encoding="utf-8")
    error = str(health("a.json").exception)
    assert "`created` holds a date in only 40 of 80 records" in error and "--date-field" in error
    assert "40 record(s) have no date" in health("a.json", "--date-field", "created").output


def test_a_date_field_that_can_not_be_read_is_an_error_even_if_another_can() -> None:
    records = [{"created": str(day), "seen": "last week", "summary": f"Text {day.toordinal()}"} for day in DAYS]
    Path("a.json").write_text(json.dumps(records), encoding="utf-8")
    error = health("a.json", "--date-field", "seen").exception
    assert isinstance(error, ConfigError) and '`seen`, such as "last week"' in str(error)
    Path("a.json").write_text(json.dumps([record | {"seen": None} for record in records]), encoding="utf-8")
    assert "`seen` is empty in every record" in str(health("a.json", "--date-field", "seen").exception)


def test_a_few_records_without_a_date_are_only_mentioned() -> None:
    records = [{"created": str(day), "summary": f"Text {number}"} for number, day in enumerate(DAYS)]
    Path("a.json").write_text(json.dumps([*records, {"created": "", "summary": "x"}]), encoding="utf-8")
    result = health("a.json")
    assert result.exit_code == ExitCode.GO and "1 record(s) have no date" in result.output, result.output


def test_missing_dates_are_mentioned_if_there_are_too_few_records() -> None:
    records = [{"created": str(day), "summary": "x"} for day in DAYS[10:25]] + [{"created": None, "summary": ""}] * 50
    Path("a.json").write_text(json.dumps(records), encoding="utf-8")
    result = health("a.json", "--date-field", "created")
    assert result.exit_code == ExitCode.INCONCLUSIVE and "5 record(s) since then and 10 before" in result.output
    assert "50 record(s) have no date, so they were left out." in result.output


def test_missing_dates_are_mentioned_for_each_file() -> None:
    Path("data").mkdir()
    records: list[dict[str, object]] = [{"created": str(day), "summary": f"Text {day.toordinal()}"} for day in DAYS]
    Path("data/a.json").write_text(json.dumps([*records, {"created": None, "summary": "x"}]), encoding="utf-8")
    Path("data/b.json").write_text(json.dumps(records), encoding="utf-8")
    result = health("data")
    assert result.exit_code == ExitCode.GO, result.output
    assert "a.json (20 before, 20 after, 1 without a date), b.json (20 before, 20 after)" in result.output
    Path("data/a.json").write_text(json.dumps(records + [{"created": None, "summary": ""}] * 9), encoding="utf-8")
    result = health("data")
    assert result.exit_code == ExitCode.INCONCLUSIVE and "This is no all-clear" in result.output, result.output


def test_records_with_nothing_to_compare_get_no_all_clear() -> None:
    records = [{"created": str(day), "due": str(day), "summary": None} for day in DAYS]
    Path("a.json").write_text(json.dumps(records), encoding="utf-8")
    result = health("a.json")
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Nothing to compare: every field is empty or holds a date." in result.output


def test_a_list_without_any_date_is_mentioned() -> None:
    posts = [{"created": str(day), "summary": f"Text {number}"} for number, day in enumerate(DAYS)]
    users = [{"name": f"User {number}"} for number in range(40)]
    Path("a.json").write_text(json.dumps({"posts": posts, "users": users}), encoding="utf-8")
    result = health("a.json")
    assert result.exit_code == ExitCode.GO, result.output
    assert "Left out: users (40 records without a date)" in result.output


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_a_number_that_is_none_is_no_crash(value: str) -> None:
    """Python writes NaN for a missing score. The name `sentiment` holds "sent", like the name of a date."""
    records = [
        {"created": str(day), "sentiment": 0.5 + day.day / 100 if day < CHANGE else float(value)} for day in DAYS
    ]
    Path("a.json").write_text(json.dumps(records), encoding="utf-8")
    result = health("a.json")
    assert result.exit_code == ExitCode.NO_GO, result.output
    said = "empty" if value == "NaN" else value
    assert f"sentiment: {said} in 0% -> 100%" in result.output


def lines(count: int = 40) -> list[str]:
    return [json.dumps({"created": str(DAYS[number]), "summary": f"Text {number}"}) for number in range(count)]


@pytest.mark.parametrize("position", [40, 7])
def test_a_line_that_is_not_readable_is_named_and_left_out(position: int) -> None:
    """An app that is still writing leaves half a line at the end."""
    text = lines()
    text.insert(position, '{"created": "2026-12-2')
    Path("a.jsonl").write_text("\n".join(text), encoding="utf-8")
    result = health("a.jsonl")
    assert result.exit_code == ExitCode.GO, result.output
    assert "20 records before and 20 after" in result.output
    assert f"Left out: line {position + 1} of a.jsonl (not readable)" in result.output


def test_many_unreadable_lines_are_no_all_clear() -> None:
    Path("a.jsonl").write_text("\n".join([*lines(), *["{broken"] * 20]), encoding="utf-8")
    result = health("a.jsonl")
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "20 lines of a.jsonl, such as line 41 (not readable)" in result.output


@pytest.mark.parametrize(("broken", "code"), [(5, ExitCode.GO), (7, ExitCode.INCONCLUSIVE)])
def test_files_that_are_not_readable_count_like_the_others(broken: int, code: ExitCode) -> None:
    """One file per day with two records each. The job that writes them stops halfway."""
    Path("runs").mkdir()
    for number, day in enumerate(DAYS):
        text = json.dumps([{"summary": f"Text {number}"}, {"summary": f"Another text {number}"}])
        Path(f"runs/{day}.json").write_text(text[: 9 if len(DAYS) - number <= broken else None], encoding="utf-8")
    result = health("runs")
    assert result.exit_code == code, result.output
    assert f"40 records before and {40 - 2 * broken} after" in result.output
    assert f"Left out: {DAYS[-broken]}.json (not readable)" in result.output


def test_a_file_without_one_readable_line_is_an_error() -> None:
    Path("a.jsonl").write_text("{broken\n[1, 2\n", encoding="utf-8")
    assert "line 1" in str(health("a.jsonl").exception)


@pytest.mark.parametrize(("name", "text", "times"), [("a.xlsx", "PK", 1), ("a.json", "[", 100_000), ("a.csv", "", 1)])
def test_a_file_that_can_not_be_read_is_an_error_and_no_crash(name: str, text: str, times: int) -> None:
    Path(name).write_text(text * times, encoding="utf-8")
    result = health(name)
    assert isinstance(result.exception, ConfigError) and name in str(result.exception)
    assert ("JSON, JSONL, CSV and TSV" in str(result.exception)) == (name != "a.json")


def test_a_file_in_an_old_encoding_is_read() -> None:
    Path("a.csv").write_bytes(table(";").replace("refund", "Rückgabe").encode("cp1252"))
    result = health("a.csv")
    assert result.exit_code == ExitCode.NO_GO and "summary: empty in 0% -> 100%" in result.output, result.output


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8-sig"])
def test_a_file_from_windows_powershell_is_read(encoding: str) -> None:
    Path("a.jsonl").write_text("\n".join(lines()), encoding=encoding)
    assert "20 records before and 20 after" in health("a.jsonl").output


def test_a_folder_without_data_says_what_can_be_read() -> None:
    Path("data").mkdir()
    Path("data/rows.parquet").write_text("PAR1", encoding="utf-8")
    assert "JSON, JSONL, CSV and TSV" in str(health("data").exception)


# The records come in the order in which they were saved


def numbers_in(name: str, rows: list[dict[str, Any]]) -> tuple[list[int], list[str]]:
    Path(name).write_text(json.dumps(rows), encoding="utf-8")
    [table], _ = read_tables(Path(name))
    assert [day for day, _ in table.rows] == [time.date() for time in table.times]
    return [record["n"] for _, record in table.rows], [f"{time:%H:%M:%S}" for time in table.times]


@pytest.mark.parametrize(
    ("write", "clock"),
    [
        (lambda hour: f"2026-12-25T{hour:02}:30:05", "{:02}:30:05"),
        (lambda hour: f"2026-12-25 {hour:02}:30:05.250Z", "{:02}:30:05"),
        (lambda hour: f"2026-12-25T{hour:02}:30:05-08:00", "{:02}:30:05"),
        (lambda hour: f"20261225T{hour:02}3005Z", "{:02}:30:05"),
        (lambda hour: f"2026-12-25 {hour:02}:30", "{:02}:30:00"),
        (lambda hour: f"12/25/2026, {hour % 12 or 12}:30 {'PM' if hour > 11 else 'am'}", "{:02}:30:00"),
        (lambda hour: f"Fri, 25 Dec 2026 {hour:02}:30:05 +0000", "{:02}:30:05"),
        (lambda hour: 1_798_156_800 + hour * 3600 + 1805, "{:02}:30:05"),
        (lambda hour: (1_798_156_800 + hour * 3600 + 1805) * 1000 + 250, "{:02}:30:05"),
    ],
)
def test_the_time_of_the_day_decides_the_order(write: Callable[[int], Any], clock: str) -> None:
    rows = [{"saved_at": write(hour), "n": hour} for hour in (20, 8, 0, 12)]
    assert numbers_in("runs.json", rows) == ([0, 8, 12, 20], [clock.format(hour) for hour in (0, 8, 12, 20)])


@pytest.mark.parametrize("time", ["2026-12-25", "2026-12-25T25:61:00", "2026-12-25 at noon", "2026-12-25T"])
def test_a_day_without_a_time_that_can_be_read_is_still_a_day(time: str) -> None:
    assert numbers_in("runs.json", [{"saved_at": time, "n": 1}]) == ([1], ["00:00:00"])


def test_a_file_can_start_with_its_newest_record() -> None:
    """Within one day, only the order in the file tells which one was the last."""
    rows = [{"date": f"2026-12-{day:02}", "n": n} for n, day in enumerate((3, 3, 2, 1, 1), start=1)]
    assert numbers_in("newest-first.json", rows)[0] == [5, 4, 3, 2, 1]
    assert numbers_in("oldest-first.json", rows[::-1])[0] == [5, 4, 3, 2, 1]
    assert numbers_in("one-day.json", [row | {"date": "2026-12-03"} for row in rows])[0] == [1, 2, 3, 4, 5]


def test_keys_with_a_time_are_read_too() -> None:
    runs = {f"2026-12-25T{hour:02}:00": [{"n": hour}] for hour in (18, 6, 12)}
    Path("runs.json").write_text(json.dumps(runs), encoding="utf-8")
    [table], _ = read_tables(Path("runs.json"))
    assert [record["n"] for _, record in table.rows] == [6, 12, 18]


@pytest.mark.parametrize(
    ("in_each_file", "kept"), [([1, 1], 1), ([2, 2], 2), ([1, 2], 2), ([1, 1, 2], 2), ([1, 0, 1], 1), ([2, 1, 2], 2)]
)
def test_equal_records_are_new_only_if_no_earlier_file_held_as_many(in_each_file: list[int], kept: int) -> None:
    Path("nights").mkdir()
    for number, count in enumerate(in_each_file, start=1):
        rows = [{"day": "2026-10-01", "label": "news"}] * count + [
            {"day": f"2026-10-0{number}", "label": f"No. {number}"}
        ]
        Path(f"nights/2026-10-0{number}.json").write_text(json.dumps(rows), encoding="utf-8")
    [table], _ = read_tables(Path("nights"), "day")
    assert sum(fields["label"] == "news" for _, fields in table.rows) == kept
    assert len(table.copies) == sum(in_each_file) - kept


def test_a_number_with_hundreds_of_digits_is_no_date() -> None:
    assert numbers_in("runs.json", [{"date": "2026-12-25", "run": 10**400, "n": 1}]) == ([1], ["00:00:00"])
