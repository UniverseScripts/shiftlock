"""Does the app's own saved data show that the AI step broke when its model changed?"""

import csv
import datetime as dt
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from shiftlock import cli
from shiftlock.errors import ExitCode
from shiftlock.retirements import Retirement

CHANGE = dt.date(2026, 10, 23)  # gpt-4-turbo was shut down on that day
Records = list[dict[str, Any]]


def saved(before: Callable[[int], dict[str, Any]], after: Callable[[int], dict[str, Any]], days: int = 40) -> Records:
    """One record a day, from `days` before the change to `days` after it."""
    records = []
    for number in range(-days, days):
        fields = before(number) if number < 0 else after(number)
        records.append(
            {"created_at": f"{CHANGE + dt.timedelta(days=number)}T08:00:00Z", "title": f"Post {number}"} | fields
        )
    return records


def good(number: int) -> dict[str, Any]:
    return {"summary": f"Summary {number}", "score": number % 9, "label": ["news", "tool", "paper"][number % 3]}


def health(*arguments: str) -> Result:
    return CliRunner().invoke(cli.app, ["health", *arguments])


def check(records: object, *arguments: str) -> Result:
    Path("data.json").write_text(json.dumps(records), encoding="utf-8")
    return health("data.json", *(arguments or ("--since", str(CHANGE))))


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("nothing", "said"),
    [
        *((nothing, "empty") for nothing in ("", None, [], {}, "  ", float("nan"))),
        *((word, f'"{word}"') for word in ("N/A", "unknown", "error", "failed", "none", "nan")),
    ],
)
def test_a_field_that_goes_empty_is_found(nothing: object, said: str) -> None:
    result = check(saved(good, lambda number: good(number) | {"summary": nothing}))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert f"summary: {said} in 0% -> 100%" in result.output
    assert "label" not in result.output


@pytest.mark.parametrize("word", ["unknown", "nan", "failed"])
def test_several_ways_to_say_nothing_count_together(word: str) -> None:
    result = check(saved(good, lambda number: good(number) | {"summary": [None, word, word, ""][number % 4]}))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert f'summary: empty in 0% -> 100%, such as "{word}"' in result.output


def test_a_field_that_disappears_is_found() -> None:
    result = check(saved(good, lambda number: {"score": number % 9, "label": ["news", "tool", "paper"][number % 3]}))
    assert result.exit_code == ExitCode.NO_GO and "empty in 0% -> 100%" in result.output


def test_a_default_that_takes_over_is_found() -> None:
    result = check(saved(good, lambda number: good(number) | {"score": 5}))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "score" in result.output and "5 in 12% -> 100%" in result.output


def test_renamed_labels_are_found() -> None:
    result = check(saved(good, lambda number: good(number) | {"label": good(number)["label"].upper()}))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert 'label: values never saved before in 0% -> 100%, such as "NEWS"' in result.output


def test_new_labels_next_to_the_old_ones_are_no_alarm() -> None:
    def channel(number: int) -> dict[str, Any]:
        return good(number) | {"channel": f"new {number % 3}" if number % 2 else ["one", "two"][number % 4 // 2]}

    result = check(saved(lambda number: good(number) | {"channel": ["one", "two"][number % 2]}, channel))
    assert result.exit_code == ExitCode.GO, result.output


def test_template_texts_instead_of_new_ones_are_found() -> None:
    result = check(saved(good, lambda number: good(number) | {"summary": f"This is about topic {number % 5}."}))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert 'summary: texts that repeat in 0% -> 100%, such as "This is about topic' in result.output


def test_an_alarm_says_how_to_leave_out_fields_that_the_model_does_not_write() -> None:
    records = saved(good, lambda number: good(number) | {"summary": ""})
    advice = "If your model doesn't write that field, name the ones it writes with --field"
    assert advice in " ".join(check(records).output.split())
    chosen = check(records, "--since", str(CHANGE), "--field", "summary")
    assert chosen.exit_code == ExitCode.NO_GO, chosen.output
    assert "--field" not in chosen.output


def test_a_template_that_helps_out_is_shown_without_an_alarm() -> None:
    result = check(
        saved(good, lambda number: good(number) | ({"summary": f"About topic {number % 4}."} if number % 2 else {}))
    )
    assert result.exit_code == ExitCode.GO, result.output
    assert "Also changed: summary (texts that repeat in 0% -> 50%, such as" in result.output


def test_more_records_repeat_more_and_that_is_no_alarm() -> None:
    cities = [f"City {number * number % 23 % 8}" for number in range(220)]
    few = [{"day": f"{CHANGE - dt.timedelta(days=number)}", "city": cities[number]} for number in range(1, 21)]
    many = [{"day": f"{CHANGE + dt.timedelta(days=number % 30)}", "city": cities[20 + number]} for number in range(200)]
    result = check(few + many)
    assert result.exit_code == ExitCode.GO, result.output


def test_a_smaller_shift_is_shown_without_an_alarm() -> None:
    result = check(saved(good, lambda number: good(number) | ({"score": 3} if number % 2 else {})))
    assert result.exit_code == ExitCode.GO, result.output
    assert "Also changed: score (3 in 10% -> 5" in result.output


def test_values_that_only_get_rarer_are_not_news() -> None:
    result = check(
        saved(
            lambda number: good(number) | {"source": "main" if number % 5 else "x"},
            lambda number: good(number) | {"source": f"s{number % 20}"},
        )
    )
    assert result.exit_code == ExitCode.GO and "main" not in result.output, result.output


@pytest.mark.parametrize(
    ("field", "old", "new"),
    [
        ("release", "2026-10-01", "2026-11-01"),
        ("last_job", "daily_2026-10-02", "daily_2026-12-02"),
        ("pub_year", "2025", "2026"),
        ("weekNumber", 42, 44),
    ],
)
def test_dates_are_not_compared(field: str, old: object, new: object) -> None:
    result = check(saved(lambda number: good(number) | {field: old}, lambda number: good(number) | {field: new}))
    assert result.exit_code == ExitCode.GO and field not in result.output, result.output


def test_only_the_named_fields_are_compared() -> None:
    records = saved(good, lambda number: good(number) | {"summary": "", "score": 5})
    result = check(records, "--since", str(CHANGE), "--field", "score")
    assert result.exit_code == ExitCode.NO_GO and "summary" not in result.output, result.output
    result = check(records, "--since", str(CHANGE), "--field", "label")
    assert result.exit_code == ExitCode.GO, result.output
    result = check(records, "--since", str(CHANGE), "--field", "sumary")
    assert "sumary" in str(result.exception) and "summary" in str(result.exception)


def test_when_nothing_was_saved_since_then() -> None:
    result = check([record for record in saved(good, good) if record["created_at"] < str(CHANGE)])
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Nothing was saved since then" in result.output and "40 record(s)" in result.output


def test_healthy_data_is_quiet_and_says_what_it_looked_at() -> None:
    result = check(saved(good, good))
    assert result.exit_code == ExitCode.GO, result.output
    assert "40 records before" in result.output and "40 after" in result.output and "created_at" in result.output
    assert "It doesn't read the texts" in result.output


def test_a_new_field_is_a_change_to_the_app_and_no_alarm() -> None:
    result = check(saved(good, lambda number: good(number) | {"language": "en"}))
    assert result.exit_code == ExitCode.GO, result.output
    assert "New since then" in result.output and "language" in result.output


@pytest.mark.parametrize(
    ("field", "old", "new"),
    [
        ("model", "main", "newer"),
        ("ai.model_used", "gpt-4-turbo", "gpt-6-luna"),
        ("classifier", "gemini-2.5-flash", "gemini-3.5-flash-lite"),
        ("written_by", "llama-3.1-8b-instant", "openai/gpt-oss-120b"),
    ],
)
def test_a_new_model_name_is_a_switch_and_no_alarm(field: str, old: str, new: str) -> None:
    result = check(saved(lambda number: good(number) | {field: old}, lambda number: good(number) | {field: new}))
    assert result.exit_code == ExitCode.GO, result.output
    assert f'{field}: "{new}" in 0% -> 100%' in result.output and "if you switched" in result.output
    assert "Nothing else went empty or took over" in result.output


def test_several_new_models_are_a_switch_too() -> None:
    result = check(
        saved(
            lambda number: good(number) | {"model": "main"},
            lambda number: good(number) | {"model": f"new-{number % 4}"},
        )
    )
    assert result.exit_code == ExitCode.GO, result.output
    assert 'model: values never saved before in 0% -> 100%, such as "new-0". Fine if you switched' in result.output


def test_a_backup_model_that_takes_over_is_found() -> None:
    def answered_by(backup_days: int) -> Callable[[int], dict[str, Any]]:
        return lambda number: good(number) | {"model": "backup" if number % 10 < backup_days else "main"}

    result = check(saved(answered_by(1), answered_by(9)))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert 'model: "backup" in 10% -> 90%' in result.output and "if you switched" not in result.output


def test_a_field_that_fills_up_is_no_alarm() -> None:
    result = check(
        saved(lambda number: good(number) | {"tags": []}, lambda number: good(number) | {"tags": [f"t{number}"]})
    )
    assert result.exit_code == ExitCode.GO, result.output


def test_a_few_failures_are_no_alarm() -> None:
    result = check(saved(good, lambda number: good(number) | ({"summary": ""} if number % 5 == 0 else {})))
    assert result.exit_code == ExitCode.GO, result.output


def test_the_day_can_come_from_the_model() -> None:
    result = check(saved(good, lambda number: good(number) | {"summary": ""}), "--model", "gpt-4-turbo")
    assert result.exit_code == ExitCode.NO_GO and "2026-10-23" in result.output and "gpt-4-turbo" in result.output


def test_without_a_day_the_models_in_the_code_decide() -> None:
    Path("app.py").write_text('MODEL = "gpt-4-turbo"\n', encoding="utf-8")
    Path("data.json").write_text(
        json.dumps(saved(good, lambda number: good(number) | {"summary": ""})), encoding="utf-8"
    )
    result = health("data.json")
    assert result.exit_code == ExitCode.NO_GO and "gpt-4-turbo" in result.output, result.output


def test_without_any_day_it_says_how_to_name_one() -> None:
    result = check(saved(good, good), "--date-field", "created_at")
    assert result.exit_code != ExitCode.GO and "--model" in str(result.exception) and "--since" in str(result.exception)


def test_a_model_that_still_runs_has_no_day() -> None:
    result = check(saved(good, good), "--model", "gpt-9-imaginary")
    assert "--since" in str(result.exception)


def test_too_few_records_after_the_change_are_no_all_clear() -> None:
    records = [record for record in saved(good, good) if record["created_at"] < "2026-10-28"]
    result = check(records)
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "5 record(s) since" in result.output and "at least 14" in result.output


def test_jsonl_and_csv_work_too() -> None:
    records = saved(good, lambda number: good(number) | {"summary": ""})
    Path("data.jsonl").write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")
    with Path("data.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for name in ("data.jsonl", "data.csv"):
        result = health(name, "--since", str(CHANGE))
        assert result.exit_code == ExitCode.NO_GO and "empty in 0% -> 100%" in result.output, name + result.output


def test_a_folder_with_one_file_per_day() -> None:
    Path("days").mkdir()
    for record in saved(good, lambda number: good(number) | {"summary": ""}):
        day = record.pop("created_at")[:10]
        Path(f"days/{day}.json").write_text(json.dumps({"items": [record, record]}), encoding="utf-8")
    Path("days/notes.txt").write_text("not data", encoding="utf-8")
    result = health("days", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "80 records before" in result.output and "items" in result.output


def write(name: str, content: object) -> None:
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    Path(name).write_text(json.dumps(content), encoding="utf-8")


def test_every_file_in_a_folder_is_compared_on_its_own() -> None:
    posts = saved(good, lambda number: good(number) | {"summary": ""})
    write("data/posts.json", posts)
    write("data/users.json", [{"joined_date": post["created_at"], "name": post["title"]} for post in posts])
    write("data/news.json", posts[38:42])
    write("data/settings.json", {"theme": "dark"})
    write("data/node_modules/other/posts.json", posts)
    result = health("data", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "posts.json: 40 records before and 40 after" in result.output
    assert "Nothing went empty or took over in users.json" in result.output
    assert "Fewer than 14 records on one side: news.json" in result.output
    assert "settings" not in result.output and "node_modules" not in result.output


@pytest.mark.parametrize(
    "name", ["days/{day}/posts.json", "{day:%Y/%m/%d}/posts.json", "runs/{day:%Y%m%d}-0834-ac{n}.json"]
)
def test_the_day_can_be_anywhere_in_the_path(name: str) -> None:
    for number, record in enumerate(saved(good, lambda number: good(number) | {"summary": ""})):
        day = dt.date.fromisoformat(record.pop("created_at")[:10])
        write("out/" + name.format(day=day, n=number), record)
    result = health("out", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO and "40 records before" in result.output, result.output


def test_a_folder_with_one_file_per_record() -> None:
    for number, record in enumerate(saved(good, lambda number: good(number) | {"summary": ""})):
        write(f"jobs/job-{number * 7919 % 1000:x}.json", record)
    result = health("jobs", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "*.json: 40 records before" in result.output and "created_at" in result.output


def test_lists_inside_a_digest_take_its_date() -> None:
    digests = [
        {
            "date": record["created_at"][:10],
            "model": "a" if record["summary"] else "backup",
            "items": [record | {"created_at": None}],
        }
        for record in saved(good, lambda number: good(number) | {"summary": ""})
    ]
    result = check(digests)
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "items.summary" in result.output and '"backup" in 0% -> 100%' in result.output


@pytest.mark.parametrize(
    "wrap",
    [
        lambda records: {"updated": "2026-12-01", "posts": records},
        lambda records: {f"id-{number}": record for number, record in enumerate(records)},
        lambda records: {record.pop("created_at")[:10]: record for record in records},
    ],
)
def test_other_ways_to_save_records(wrap: Callable[[Records], object]) -> None:
    result = check(wrap(saved(good, lambda number: good(number) | {"summary": ""})))
    assert result.exit_code == ExitCode.NO_GO and "40 records before" in result.output, result.output


def stories(number: int) -> Records:
    return [{"title": f"Story {number}-{place}", "why": f"Because of {number * place}"} for place in range(6)]


@pytest.mark.parametrize("nothing", [{"highlights": []}, {"highlights": None}, {}])
def test_a_list_that_goes_empty_is_found(nothing: dict[str, Any]) -> None:
    result = check(saved(lambda number: {"visits": number, "highlights": stories(number)}, lambda number: nothing))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "highlights: empty in 0% -> 100%" in result.output
    assert "Fewer than" not in result.output  # the list is named already


def test_an_object_with_changing_names_that_goes_empty_is_found() -> None:
    def rated(number: int) -> dict[str, Any]:
        return {"ratings": {f"T{number}": {"rating": "buy"}, f"U{number}": {"rating": "sell"}}}

    result = check(saved(rated, lambda number: {"ratings": {}}))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "ratings: empty in 0% -> 100%" in result.output


def test_what_goes_empty_with_its_object_is_not_listed_again() -> None:
    def answered(number: int) -> dict[str, Any]:
        return {"ai": {"summary": f"Summary {number}", "more": {"why": f"Because {number}"}, "ideas": stories(number)}}

    result = check(saved(answered, lambda number: {"ai": None}))
    assert result.exit_code == ExitCode.NO_GO and "ai: empty in 0% -> 100%" in result.output, result.output
    assert "ai." not in result.output


def test_a_field_that_goes_empty_more_often_than_its_object_is_listed() -> None:
    def broken(number: int) -> dict[str, Any]:
        return {"ai": {"summary": "", "score": number} if number % 2 else None}

    result = check(saved(lambda number: {"ai": {"summary": f"Summary {number}", "score": number}}, broken))
    assert "ai: empty in 0% -> 50%" in result.output and "ai.summary: empty in 0% -> 100%" in result.output
    assert "ai.score" not in result.output


def test_a_new_object_is_named_once() -> None:
    result = check(saved(good, lambda number: good(number) | {"meta": {"version": 3, "source": "feed"}}))
    assert result.exit_code == ExitCode.GO, result.output
    assert "New since then, usually a change to your app: meta\n" in result.output


def test_texts_that_become_records_did_not_go_empty() -> None:
    def tagged(number: int) -> dict[str, Any]:
        return {"tags": [{"name": f"a{number}"}, {"name": f"b{number}"}]}

    result = check(saved(lambda number: {"tags": [f"a{number}", f"b{number}"]}, tagged))
    assert result.exit_code == ExitCode.GO, result.output


def test_a_list_is_something_to_compare() -> None:
    records = [{"date": record["created_at"][:10], "runs": [{"at": "2026-12-01"}]} for record in saved(good, good)]
    result = check(records)
    assert result.exit_code == ExitCode.GO and "Nothing went empty" in result.output, result.output
    records = [{"date": record["created_at"][:10], "seen": {"at": "2026-12-01"}} for record in saved(good, good)]
    result = check(records)
    assert result.exit_code == ExitCode.INCONCLUSIVE and "Nothing to compare" in result.output, result.output


@pytest.mark.parametrize("field", ["items.summary", "summary", "items", "day.items", "day"])
def test_a_field_can_be_named_with_its_list(field: str) -> None:
    def day(summary: str) -> dict[str, Any]:
        return {"day": {"items": [{"summary": summary, "url": f"u{place}"} for place in range(3)]}}

    records = saved(lambda number: day(f"Summary {number}"), lambda number: day(""))
    result = check(records, "--since", str(CHANGE), "--field", field)
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "day.items.summary: empty in 0% -> 100%" in result.output


@pytest.mark.parametrize(
    "original",
    [
        lambda number: {"original": f"Manchete {number}"},
        lambda number: {"original": {"title": f"Manchete {number}", "language": "pt"}},
    ],
)
def test_a_field_that_is_never_filled_any_more_is_mentioned(original: Callable[[int], dict[str, Any]]) -> None:
    """One story in ten used to be translated. The step that did it is dead, but nine in ten never needed it."""

    def stories_of(records: Records, translated: Callable[[int], bool]) -> Records:
        return [
            record
            | (original(place) if place == 0 and translated(day) else {})
            | {"title": f"Story {day}-{place}", "never_used": None}
            for day, record in enumerate(records)
            for place in range(10)
        ]

    days = saved(good, good)
    result = check(stories_of(days, lambda day: day < 40))
    assert result.exit_code == ExitCode.GO, result.output
    assert "Also changed: original (empty in 90% -> 100%)" in result.output
    assert "original." not in result.output and "never_used" not in result.output
    for translated in (lambda day: day >= 40, lambda day: True, lambda day: day in (3, 5)):
        assert "Also changed" not in check(stories_of(days, translated)).output


def test_a_field_that_is_empty_a_little_more_often_is_not_mentioned() -> None:
    def tagged(share: int) -> Callable[[int], dict[str, Any]]:
        return lambda number: good(number) | {"tag": f"tag {number}" if number % 10 < share else ""}

    records = [record for record in saved(tagged(6), tagged(4)) for _ in range(20)]
    result = check(records)
    assert result.exit_code == ExitCode.GO and "tag" not in result.output, result.output


def test_what_an_object_holds_is_not_listed_again_among_the_doubts() -> None:
    def answered(number: int) -> dict[str, Any]:
        return {"ai": {"summary": f"Summary {number}"} if number % 2 else None}

    result = check(saved(answered, lambda number: {"ai": None}, days=14))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Too few records to be sure: ai (empty in 50% -> 100%)\n" in result.output


def test_a_name_that_begins_like_an_object_is_another_field() -> None:
    def answered(number: int) -> dict[str, Any]:
        return {"ai": {"summary": f"Summary {number}"}, "ai_note": f"Note {number}"}

    result = check(saved(answered, lambda number: {"ai": None, "ai_note": ""}))
    assert "ai: empty in 0% -> 100%" in result.output and "ai_note: empty in 0% -> 100%" in result.output


def test_another_list_with_few_records_is_still_mentioned() -> None:
    def ideas(number: int) -> dict[str, Any]:
        return {"ideas": stories(number)} | ({"ideas_old": stories(number)} if number == 3 else {})

    records = saved(ideas, lambda number: {"ideas": []})
    records[0]["ideas_old"] = stories(1)
    result = check(records)
    assert "ideas: empty in 0% -> 100%" in result.output, result.output
    assert "Fewer than 14 records on one side: ideas_old (6 before, 0 after)" in result.output

    for folder, change in (("a", saved(ideas, lambda number: {"ideas": []})), ("b", saved(ideas, good)[:41])):
        write(f"both/{folder}/all.json", change)
    result = health("both", "--since", str(CHANGE))
    assert "ideas: empty in 0% -> 100%" in result.output, result.output
    assert "b/all.json ideas (240 before, 0 after)" in result.output


def test_nested_answers_are_looked_into() -> None:
    def nested(sentiment: str) -> dict[str, Any]:
        return {"ai": {"sentiment": sentiment, "usage": {"tokens": 12}}}

    result = check(saved(lambda number: nested(["good", "bad"][number % 2]), lambda number: nested("neutral")))
    assert result.exit_code == ExitCode.NO_GO and "ai.sentiment" in result.output, result.output


def test_the_day_of_the_run_beats_the_day_of_the_article() -> None:
    records = [record | {"published_at": "2026-09-01"} for record in saved(good, good)]
    assert "by `created_at`" in check(records).output
    result = check(records, "--since", str(CHANGE), "--date-field", "published_at")
    assert result.exit_code == ExitCode.INCONCLUSIVE and "published_at" in result.output


def test_records_without_a_date_need_help() -> None:
    result = check([{"summary": "x"}] * 50)
    assert "--date-field" in str(result.exception)


def test_a_broken_file_is_named() -> None:
    Path("data.json").write_text("{not json", encoding="utf-8")
    result = health("data.json", "--since", str(CHANGE))
    assert result.exit_code != ExitCode.GO and "data.json" in str(result.exception)


def test_saved_text_can_not_steer_the_terminal() -> None:
    result = check(saved(good, lambda number: good(number) | {"label": "\x1b[2J\x07gone"}))
    assert result.exit_code == ExitCode.NO_GO and "\x1b" not in result.output and "\x07" not in result.output


def test_only_sixty_days_on_each_side_count_and_it_says_so() -> None:
    output = check(saved(good, good, days=100)).output
    assert "60 records before and 60 after" in output and "The 60 days before and after 2026-10-23:" in output


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("month", "Autumn", "Winter"),
        ("pub_date", "Oct", "NOV"),
        ("runYear", 2025, 2026),
        ("reading_time", "5 min", "6 min"),
        ("weekday", "Monday", "Tuesday"),
        ("time_of_day", "9:30 am", "10:30 am"),
        ("time_ago", "2 hours ago", "3 days ago"),
    ],
)
def test_dates_in_a_field_named_after_a_date_are_left_out(name: str, old: object, new: object) -> None:
    records = saved(lambda number: {name: old}, lambda number: {name: new})
    result = check(records)
    assert result.exit_code == ExitCode.GO and name not in result.output, result.output
    assert "took over in 1 field(s)" in result.output  # the title
    result = check(records, "--since", str(CHANGE), "--field", name)
    assert result.exit_code == ExitCode.NO_GO and f"{name}: " in result.output, result.output


@pytest.mark.parametrize("name", ["week_summary", "tip_of_the_day", "time_horizon"])
@pytest.mark.parametrize("new", ["Sorry, I can't help with that.", "short", "---", True])
def test_a_name_alone_makes_no_date(name: str, new: object) -> None:
    records = saved(
        lambda number: {name: f"A text number {number} of its own, longer than any date"}, lambda _: {name: new}
    )
    for arguments in ((), ("--field", name)):
        result = check(records, "--since", str(CHANGE), *arguments)
        assert result.exit_code == ExitCode.NO_GO and f"{name}: " in result.output, result.output


def test_a_date_that_can_be_read_in_two_ways_is_still_a_date() -> None:
    records = saved(lambda number: {"due": f"{number % 12 + 1:02}/12/2026"}, lambda number: {"due": "10/12/2023"})
    result = check(records)
    assert result.exit_code == ExitCode.GO and "due" not in result.output, result.output


def test_a_named_field_that_holds_dates_gets_no_all_clear() -> None:
    records = saved(lambda number: {"due": f"2026-12-{number % 28 + 1:02}"}, lambda number: {"due": "2023-12-10"})
    result = check(records, "--since", str(CHANGE), "--field", "due")
    assert result.exit_code == ExitCode.INCONCLUSIVE and "Nothing went empty" not in result.output, result.output
    assert "due holds dates. Only missing ones would have been noticed." in result.output
    result = check(records, "--since", str(CHANGE), "--field", "due", "--field", "title")
    assert result.exit_code == ExitCode.GO and "due holds dates" in result.output, result.output
    assert "Nothing went empty or took over in 1 field(s)" in result.output


@pytest.mark.parametrize(("records", "empty"), [(14, 8), (20, 10), (14, 5)])
def test_a_change_in_few_records_is_shown_as_unsure(records: int, empty: int) -> None:
    result = check(saved(good, lambda number: good(number) | ({"summary": ""} if number < empty else {}), days=records))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert f"Too few records to be sure: summary (empty in 0% -> {empty / records:.0%})" in result.output
    assert "Nothing else went empty or took over" in result.output


def test_an_unsure_change_in_one_of_several_files_is_shown() -> None:
    Path("data").mkdir()
    few = saved(good, lambda number: good(number) | ({"summary": ""} if number < 8 else {}), days=14)
    for name, records in {"many": saved(good, good), "few": few}.items():
        Path(f"data/{name}.json").write_text(json.dumps(records), encoding="utf-8")
    result = health("data", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Too few records to be sure: summary (empty in 0% -> 57%)" in result.output
    assert "Nothing went empty or took over in many.json (40 before, 40 after)" in result.output


def test_a_file_that_ended_before_that_day_does_not_change_the_answer() -> None:
    Path("data").mkdir()
    records = saved(good, good)
    Path("data/now.json").write_text(json.dumps(records), encoding="utf-8")
    Path("data/old.json").write_text(json.dumps(records[:40]), encoding="utf-8")
    result = health("data", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO and "no all-clear" not in result.output, result.output
    assert "Fewer than 14 records on one side: old.json (40 before, 0 after)" in result.output


def test_a_takeover_in_few_records_is_shown_as_unsure() -> None:
    def topic(number: int) -> dict[str, Any]:
        others = number < -9 or 0 <= number < 12
        return {"topic": "other" if others else f"topic {number}"}  # 5 and then 12 of 14

    result = check(saved(topic, topic, days=14))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert 'Too few records to be sure: topic ("other" in 36% -> 86%)' in result.output


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (["good", "bad"], ["Good", "Bad"]),  # labels in another form
        ([f"Text {number}" for number in range(14)], ["Nothing new today.", "No news today."]),  # texts that repeat
    ],
)
def test_half_of_a_few_records_is_neither_an_alarm_nor_a_shift(old: list[str], new: list[str]) -> None:
    def text(number: int) -> dict[str, Any]:
        return {"mood": new[number % len(new)] if 0 <= number < 8 else old[number % len(old)]}

    result = check(saved(text, text, days=14))
    assert result.exit_code == ExitCode.GO and "mood" not in result.output, result.output


def test_a_small_change_in_few_records_is_not_shown() -> None:
    result = check(saved(good, lambda number: good(number) | ({"summary": ""} if number < 4 else {}), days=14))
    assert result.exit_code == ExitCode.GO and "Nothing went empty or took over" in result.output, result.output


FEWER = "Only {} records a {} since then, before that {}. Does your app skip answers that it can't read?"


def test_far_fewer_records_a_day_are_no_all_clear() -> None:
    """The app skips every answer that it can't read. Those that it saves are fine."""
    records = [record for number, record in enumerate(saved(good, good, days=60)) if number < 60 or number % 4 == 0]
    result = check(records)
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Nothing went empty or took over" in result.output and FEWER.format("0.3", "day", "1.0") in result.output


def test_half_as_many_records_a_day_can_be_chance() -> None:
    records = [record for number, record in enumerate(saved(good, good, days=60)) if number < 60 or number % 2 == 0]
    result = check(records)
    assert result.exit_code == ExitCode.GO and "records a day" not in result.output, result.output
    result = check([*records[:60], *saved(good, good, days=60)])  # exactly two a day before and one after
    assert result.exit_code == ExitCode.GO and "records a day" not in result.output, result.output


def test_what_the_app_saves_months_later_says_nothing_about_the_switch() -> None:
    def later(week: int) -> dict[str, Any]:
        return good(week) | {"created_at": str(CHANGE + dt.timedelta(days=60 + 7 * week))}

    result = check(saved(good, good, days=60) + [later(week) for week in range(40)])
    assert result.exit_code == ExitCode.GO and "records a day" not in result.output, result.output


def test_nights_without_a_new_record_count_as_days() -> None:
    records = saved(good, good, days=20)
    every_night(records)
    for night in range(20, 60):
        rows = [record | {"created_at": None} for record in records]
        write(f"nights/{CHANGE + dt.timedelta(days=night)}.json", rows)
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "20 records before and 20 after" in result.output and FEWER.format("0.3", "day", "1.0") in result.output


def test_a_weekend_says_nothing_about_the_records_a_day() -> None:
    def day(number: int, count: int) -> Records:
        date = str(CHANGE + dt.timedelta(days=number))
        return [{"created_at": date, "summary": f"Text {number} {n}"} for n in range(count)]

    before = [record for number in range(-40, 0) for record in day(number, 20)]
    result = check(before + [record for number in range(6) for record in day(number, 3)])
    assert result.exit_code == ExitCode.GO and "records a day" not in result.output, result.output
    result = check(before + [record for number in range(7) for record in day(number, 3)])
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert FEWER.format("3.0", "day", "20") in result.output


def test_the_first_file_may_hold_the_whole_past() -> None:
    records = saved(good, good, days=40)
    every_night(records)
    for night in range(30):
        Path(f"nights/{records[night]['created_at'][:10]}.json").unlink()
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "40 records before and 40 after, up to 2026-12-01, by the days in the names" in result.output


def test_in_a_folder_a_file_with_far_fewer_records_is_named() -> None:
    Path("data").mkdir()
    records = saved(good, good, days=60)
    Path("data/good.json").write_text(json.dumps(records), encoding="utf-8")
    Path("data/fewer.json").write_text(json.dumps(records[:60] + records[60::4]), encoding="utf-8")
    result = health("data", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Nothing went empty or took over in good.json (" in result.output
    assert "fewer.json: 60 records before and 15 after" in result.output and "Only 0.3 records a day" in result.output


def test_a_job_that_saves_once_a_week_can_be_compared() -> None:
    def weekly(before: int, after: int) -> Records:
        days = {number: CHANGE + dt.timedelta(weeks=number) for number in range(-before, after)}
        return [{"created_at": str(day), "summary": f"Text {n}" if n < 0 else ""} for n, day in days.items()]

    result = check(weekly(40, 20))
    assert result.exit_code == ExitCode.NO_GO, result.output
    counts = "14 records in the 98 days before and 14 in the 92 days after, up to 2027-01-22, by `created_at`"
    assert counts in result.output
    result = check(weekly(40, 9))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Before and after 2026-10-23:\n9 record(s) since then and 14 before" in result.output
    assert "Nothing was saved since then, after 14 record(s) in the 98 days before" in check(weekly(40, 0)).output
    result = check(weekly(40, 40)[:40] + weekly(40, 40)[40::3])
    assert FEWER.format("1.5", "month", "4.3") in result.output, result.output


def test_records_from_more_than_a_year_ago_are_no_comparison() -> None:
    monthly = [
        {"created_at": str(CHANGE + dt.timedelta(days=30 * number)), "summary": f"Text {number}"}
        for number in range(-40, 14)
    ]
    result = check(monthly)
    assert result.exit_code == ExitCode.INCONCLUSIVE and "and 12 before" in result.output, result.output


def test_the_models_of_other_hosts_have_no_day() -> None:
    """scan says that Azure sets its own dates, so OpenAI's date isn't the day to compare."""
    Path("app.py").write_text('MODEL = "azure/gpt-4-turbo"\n', encoding="utf-8")
    error = str(check(saved(good, good), "--field", "summary").exception)
    assert "gpt-4-turbo" in error and "Azure" in error and "--since" in error
    Path("more.py").write_text('MODEL = "gpt-4-turbo"\n', encoding="utf-8")
    assert "the day on which gpt-4-turbo ended" in check(saved(good, good), "--field", "summary").output


def test_a_shutdown_that_is_still_to_come_does_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    today = dt.date.today()
    planned = Retirement(
        model="gpt-4o", provider="openai", source="https://example.com", checked=today, date=today + dt.timedelta(1)
    )
    monkeypatch.setattr("shiftlock.health.find_retirement", lambda name: planned)
    result = check(saved(good, good), "--model", "gpt-4o")
    assert "no past shutdown date is known for gpt-4o" in str(result.exception)


def test_half_a_name_is_no_name() -> None:
    result = check(saved(good, good), "--since", str(CHANGE), "--field", "summ")
    assert "no field summ in data.json" in str(result.exception)


def test_an_inner_field_can_be_named_by_its_last_part() -> None:
    records = saved(lambda number: {"ai": {"summary": f"{number}"}}, lambda number: {"ai": {"summary": ""}})
    result = check(records, "--since", str(CHANGE), "--field", "summary")
    assert result.exit_code == ExitCode.NO_GO and "ai.summary" in result.output, result.output


def test_one_export_with_a_day_in_its_name_holds_many_days() -> None:
    Path("exports").mkdir()
    records = saved(good, lambda number: good(number) | {"summary": ""})
    Path("exports/tickets-2026-12-20.json").write_text(json.dumps(records), encoding="utf-8")
    result = health("exports", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO and "40 records before and 40 after" in result.output, result.output


def test_a_file_with_a_byte_order_mark_is_read() -> None:
    Path("data.json").write_text(json.dumps(saved(good, good)), encoding="utf-8-sig")  # as PowerShell writes it
    result = health("data.json", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output


def test_a_broken_file_in_a_folder_is_left_out_and_named() -> None:
    Path("data").mkdir()
    Path("data/good.json").write_text(json.dumps(saved(good, good)), encoding="utf-8")
    Path("data/broken.json").write_text("{not json", encoding="utf-8")
    result = health("data", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "Left out: broken.json (not readable)" in result.output


def test_a_csv_file_may_hold_long_texts() -> None:
    records = saved(good, lambda number: good(number) | ({"summary": "long " * 40_000} if number == 3 else {}))
    with open("data.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = health("data.csv", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output


def test_a_long_value_is_cut() -> None:
    text = "I'm sorry, but I can't help with this request. " * 3
    result = check(saved(good, lambda number: good(number) | {"summary": text}))
    assert result.exit_code == ExitCode.NO_GO and "I'm sorry" in result.output, result.output
    assert "with this request" not in result.output


def every_night(records: Records, moving: Callable[[int, int], dict[str, Any]] = lambda age, night: {}) -> None:
    """The app saves all its records again, in a file of that day. Some fields may be other ones every night."""
    for night, newest in enumerate(records):
        known = enumerate(records[: night + 1])
        rows = [record | {"created_at": None} | moving(night - number, night) for number, record in known]
        write(f"nights/{newest['created_at'][:10]}.json", rows)


def test_old_records_that_are_saved_again_hide_no_break() -> None:
    """In every file since then, most of the records are the old model's."""
    every_night(saved(good, lambda number: good(number) | {"label": None}, days=20))
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "label: empty in 0% -> 100%" in result.output
    assert "20 records before and 20 after" in result.output
    copies = "590 more since then had been saved on an earlier day, word for word, so they were left out."
    assert copies in result.output


def test_healthy_data_that_are_saved_again_every_night_are_quiet() -> None:
    every_night(saved(good, good, days=20))
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "Nothing went empty or took over in 4 field(s)." in result.output
    assert "20 records before and 20 after" in result.output


def counters(age: int, night: int) -> dict[str, Any]:
    stats = {"views": f"{night}", "seen": f"{night + 2} hours ago", "read": age > 3}
    return {"points": 3 * night, "stats": stats, "state": f"Checked on {CHANGE + dt.timedelta(days=night)}"}


def test_old_records_whose_counters_move_hide_no_break() -> None:
    """The points of every record are other ones every night. Its texts aren't."""
    every_night(saved(good, lambda number: good(number) | {"label": None}, days=20), counters)
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "label: empty in 0% -> 100%" in result.output and "20 records before and 20 after" in result.output
    copies = "590 more since then had been saved on an earlier day with the same texts, so they were left out."
    assert copies in result.output


def test_healthy_data_whose_counters_move_are_quiet() -> None:
    every_night(saved(good, good, days=20), counters)
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "20 records before and 20 after" in result.output


def test_a_record_with_another_text_counts_again() -> None:
    """Every record is open for four nights, then it's closed."""

    def state(age: int, night: int) -> dict[str, Any]:
        return {"points": night, "state": "open" if age < 4 else "closed"}

    every_night(saved(good, lambda number: good(number) | {"label": None}, days=20), state)
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "36 records before and 40 after" in result.output and "label: empty in 0% -> 90%" in result.output


def test_a_file_with_only_a_part_of_the_records_makes_no_old_one_new() -> None:
    records = saved(good, lambda number: good(number) | {"label": None}, days=20)
    every_night(records)
    night = CHANGE + dt.timedelta(days=5)
    write(f"nights/{night}.json", [record | {"created_at": None} for record in records[22:26]])
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "20 records before and 20 after" in result.output


def dated_nights(records: Records, moving: Callable[[int], dict[str, Any]] = lambda night: {}) -> Result:
    """All records again in the file of every night, and each of them holds its own day."""
    for night, newest in enumerate(records):
        rows = [record | moving(night) for record in records[: night + 1]]
        write(f"nights/{newest['created_at'][:10]}.json", rows)
    return health("nights", "--since", str(CHANGE), "--date-field", "created_at")


@pytest.mark.parametrize("moving", [lambda night: {}, lambda night: {"views": 5 * night}])
def test_a_record_with_its_own_day_counts_once_however_many_files_hold_it(
    moving: Callable[[int], dict[str, Any]],
) -> None:
    result = dated_nights(saved(good, good, days=30)[:40], moving)
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "10 record(s) since then and 30 before, by `created_at`" in result.output
    assert "45 more since then stand in an earlier file too, so each counts once." in result.output


@pytest.mark.parametrize("moving", [lambda night: {}, lambda night: {"views": 5 * night}])
def test_a_break_in_records_with_their_own_day_is_found_among_copies(
    moving: Callable[[int], dict[str, Any]],
) -> None:
    result = dated_nights(saved(good, lambda number: good(number) | {"label": None}, days=20), moving)
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "label: empty in 0% -> 100%" in result.output and "20 records before and 20 after" in result.output


def test_equal_records_of_one_day_all_count_if_one_file_holds_them() -> None:
    """Or the files of several places, with the same day in their names."""
    for number in range(-20, 20):
        day = str(CHANGE + dt.timedelta(days=number))
        for place in ("asia", "europe"):
            rows = [{"day": day, "label": "news" if number < 0 else "other"}] * 2
            write(f"{place}/{day}.json", rows)
            write(f"both/{place}-{day}.json", rows)
    result = health("both", "--since", str(CHANGE), "--date-field", "day")
    assert result.exit_code == ExitCode.NO_GO and "80 records before and 80 after" in result.output, result.output


def ratings(rate: Callable[[int, int], dict[str, Any]], things: int = 100) -> None:
    """The app asks about the same companies every day."""
    for number in range(-20, 20):
        rows = [{"company": f"Company {n}"} | rate(n, number) for n in range(things)]
        write(f"nights/{CHANGE + dt.timedelta(days=number)}.json", rows)


def test_labels_that_move_to_and_fro_are_no_break() -> None:
    """Every company has three bad days a month. Most that had none before the switch have them after it."""
    ratings(lambda n, number: {"mood": "bad" if (n + number // 3) % 10 == 0 else "good"})
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "Nothing went empty or took over" in result.output


def test_labels_that_never_move_again_are_no_all_clear() -> None:
    ratings(lambda n, number: {"mood": "bad" if (n + min(number, -1) // 3) % 10 == 0 else "good"})
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "Nothing new was saved since then" in result.output and "Does the AI step still run" in result.output
    assert "2000 more since then had been saved on an earlier day" in result.output


def test_numbers_that_the_app_asks_for_again_every_day_all_count() -> None:
    """Their texts stay the same too, but nothing says that these records are old ones."""
    ratings(lambda n, number: {"score": (n * 7 + number * 3) % 10, "sector": f"Sector {n % 4}"})
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "2000 records before and 2000 after" in result.output

    moods = lambda n, number: "bad" if (n + number // 5) % 25 else "good"  # noqa: E731  four of them move every fifth day
    for more in (0, 1):  # one more company since the tenth day
        for number in range(-20, 20):
            rated = [{"score": (n * 7 + number * 3) % 10, "mood": moods(n, number)} for n in range(100 + more)]
            rows = [{"company": f"Company {n}"} | rating for n, rating in enumerate(rated)]
            write(f"nights/{CHANGE + dt.timedelta(days=number)}.json", rows if number > -11 else rows[:100])
        result = health("nights", "--since", str(CHANGE))
        assert result.exit_code == ExitCode.GO, result.output
        assert f"{2000 + 10 * more} records before and {2000 + 20 * more} after" in result.output


def test_the_time_of_an_answer_is_no_name() -> None:
    for number in range(-20, 20):
        day, moods = CHANGE + dt.timedelta(days=number), ["good", "bad", "good", "mixed" if number % 2 else "bad"]
        rows = [{"id": n, "asked": f"{day}T12:00:{n:02}Z", "mood": moods[n % 4]} for n in range(18)]
        write(f"nights/{day}.json", rows)
    result = health("nights", "--since", str(CHANGE), "--field", "mood")
    assert result.exit_code == ExitCode.GO, result.output
    assert "360 records before and 360 after" in result.output


def test_labels_of_a_day_are_no_names() -> None:
    """Two answers a day, and the texts of most days are the same."""
    for number in range(-20, 20):
        labels = ["news", ["tool", "paper", "video", "guide", "event", "model"][number // 2 % 6]]
        rows = [{"label": label, "score": number} for label in labels]
        write(f"nights/{CHANGE + dt.timedelta(days=number)}.json", rows)
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "40 records before and 40 after" in result.output


def test_old_records_alone_are_no_all_clear() -> None:
    every_night(saved(good, good, days=20)[:25])
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output
    assert "5 record(s) since then and 20 before" in result.output and "at least 14" in result.output
    assert "110 more since then had been saved on an earlier day, word for word" in result.output


@pytest.mark.parametrize("change", [0, 1])
def test_a_break_in_answers_about_the_same_things_is_still_found(change: int) -> None:
    """The model is asked about the same companies every day. If it says the same again, that only looks like a copy."""
    for number in range(-20, 20):
        moods = ["good", "bad", "mixed"] if number < 0 else ["mixed"]
        companies = [{"company": f"Company {n}", "mood": moods[(n + number * change) % len(moods)]} for n in range(9)]
        write(f"nights/{CHANGE + dt.timedelta(days=number)}.json", companies)
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert 'mood: "mixed" in 33% -> 100%' in result.output and "180 records before and 180 after" in result.output


def test_what_the_app_did_before_that_day_tells_whether_it_asks_again() -> None:
    """The new model says the same every day, about the same companies. The old one didn't."""
    for number in range(-20, 25):
        moods = [["good", "bad", "mixed"][(n + min(number, 0)) % 3] for n in range(9)]
        companies = [{"company": f"Company {n}", "mood": mood} for n, mood in enumerate(moods)]
        write(f"nights/{CHANGE + dt.timedelta(days=number)}.json", companies)
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "180 records before and 225 after" in result.output


def test_an_app_that_was_growing_fast_saves_its_old_records_again_too() -> None:
    records = saved(good, lambda number: good(number) | {"label": None}, days=50)
    known = {-3: 5, -2: 15, -1: 45} | {number: 46 + number for number in range(20)}
    for number, count in known.items():
        some = records[:count] if number < 0 else [*records[:45], *records[50 : 51 + number]]
        write(f"nights/{CHANGE + dt.timedelta(days=number)}.json", [item | {"created_at": None} for item in some])
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "45 records before and 20 after" in result.output and "label: empty in 0% -> 100%" in result.output


@pytest.mark.parametrize(("new", "said"), [(1, "29 records before and 20 after"), (8, "200 records before and 200")])
def test_most_records_have_to_stay_for_the_next_file(new: int, said: str) -> None:
    """Every file holds ten records."""
    records = [record | {"created_at": None} for record in saved(good, good, days=180)]
    for number in range(40):
        write(f"nights/{CHANGE + dt.timedelta(days=number - 20)}.json", records[number * new : number * new + 10])
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO and said in result.output, result.output
    assert ("word for word" in result.output) == (new == 1)


def test_one_unreadable_file_hides_nothing_if_the_next_one_holds_the_same() -> None:
    every_night(saved(good, good, days=20))
    Path(f"nights/{CHANGE}.json").write_text("{not json", encoding="utf-8")
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "no all-clear" not in result.output


def test_records_that_differ_only_in_a_list_are_no_copies() -> None:
    for number in range(-20, 20):
        articles = [{"title": f"Post {number}.{n}"} for n in range(3)]
        write(f"nights/{CHANGE + dt.timedelta(days=number)}.json", {"count": 3, "articles": articles})
    result = health("nights", "--since", str(CHANGE), "--field", "articles")
    assert result.exit_code == ExitCode.GO, result.output
    assert "nights/*.json (20 before, 20 after)" in result.output.replace("*.json", "nights/*.json", 1)


def test_a_few_records_that_come_again_change_nothing() -> None:
    records = saved(good, good, days=20)
    for record in records:
        write(f"nights/{record['created_at'][:10]}.json", [record | {"created_at": None}] * 2)
    write(f"nights/{CHANGE + dt.timedelta(days=30)}.json", [record | {"created_at": None} for record in records[:15]])
    result = health("nights", "--since", str(CHANGE))
    assert result.exit_code == ExitCode.GO, result.output
    assert "40 records before and 55 after" in result.output and "word for word" not in result.output
