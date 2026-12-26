"""The map of AI steps: written by a coding assistant, checked line by line against the code."""

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner, Result

from shiftlock import cli
from shiftlock.ai_map import HOW_TO, AiMap
from shiftlock.assistant import Assistant
from shiftlock.errors import ConfigError, ExitCode
from shiftlock.retirements import Retirement

TRIAGE = '''from app.config import MODEL

PROMPT = """Return JSON with these fields:
priority: low, normal or high
summary: one sentence"""


def triage(client, ticket):
    try:
        answer = client.chat.completions.create(model=MODEL, messages=[PROMPT, ticket])
        return parse(answer)
    except Exception:
        return {"priority": "normal", "summary": ""}
'''
QUEUE = """def order(tickets):
    return sorted(tickets, key=lambda ticket: ticket["priority"])


def save(db, ticket):
    db.insert(id=ticket["id"], ticket_priority=ticket["priority"])


def page(ticket):
    return f"<h1>{ticket['summary']}</h1>"
"""


def triage_map() -> dict[str, Any]:
    return {
        "steps": [
            {
                "name": "Sorts support tickets",
                "call": "app/triage.py:10 chat.completions.create",
                "model": "gpt-4o",
                "model_at": "app/config.py:1",
                "on_error": {
                    "at": "app/triage.py:13 return",
                    "quiet": True,
                    "effect": "files every ticket as normal",
                },
                "fields": [
                    {
                        "name": "priority",
                        "asked_at": "app/triage.py:4",
                        "saved_as": "ticket_priority",
                        "uses": [
                            {"at": "app/queue.py:2", "effect": "decides which ticket comes first"},
                            {"at": "app/queue.py:6 ticket_priority", "effect": "saved with the ticket"},
                        ],
                    },
                    {
                        "name": "summary",
                        "asked_at": "app/triage.py:5",
                        "uses": [{"at": "app/queue.py:10", "effect": "headline of the ticket page"}],
                    },
                ],
            }
        ]
    }


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("app").mkdir()
    Path("app/config.py").write_text('MODEL = "gpt-4o"\n', encoding="utf-8")
    Path("app/triage.py").write_text(TRIAGE, encoding="utf-8")
    Path("app/queue.py").write_text(QUEUE, encoding="utf-8")


def write_map(content: dict[str, Any] | str) -> None:
    text = content if isinstance(content, str) else yaml.safe_dump(content, sort_keys=False)
    Path("shiftlock-map.yaml").write_text(text, encoding="utf-8")


def show(content: dict[str, Any] | str) -> Result:
    write_map(content)
    return CliRunner().invoke(cli.app, ["map"])


def with_place(place: str, reference: str) -> dict[str, Any]:
    """The good map with one reference replaced."""
    content = triage_map()
    target: Any = content["steps"][0]
    *path, last = place.split(".")
    for part in path:
        target = target[int(part) if part.isdigit() else part]
    target[last] = reference
    return content


def test_a_right_map_is_shown_with_everything_that_depends_on_the_model() -> None:
    result = show(triage_map())
    assert result.exit_code == ExitCode.GO, result.output
    assert "1 AI step, 2 fields, 3 uses" in result.output and "8 lines" in result.output
    for words in ("Sorts support tickets", "gpt-4o", "priority", "app/queue.py:2", "decides which ticket comes first"):
        assert words in result.output


def test_a_step_that_fails_quietly_is_called_that() -> None:
    assert "carries on without an error" in show(triage_map()).output
    content = triage_map()
    content["steps"][0]["on_error"]["quiet"] = False
    assert "carries on without an error" not in show(content).output
    content["steps"][0]["on_error"] = "not caught"
    result = show(content)
    assert result.exit_code == ExitCode.GO and "nothing catches the error" in result.output, result.output


def test_a_map_has_to_say_what_happens_on_an_error() -> None:
    content = triage_map()
    del content["steps"][0]["on_error"]
    assert "steps.0.on_error" in str(show(content).exception)


@pytest.mark.parametrize(
    ("place", "reference", "reason"),
    [
        ("fields.1.uses.0.at", "app/queue.py:10 headline", "doesn't contain `headline`"),
        ("call", "app/triag.py:10 create", "there is no file app/triag.py"),
        ("fields.0.asked_at", "app/triage.py:400", "app/triage.py has only 13 lines"),
        ("model_at", "../outside.py:1", "outside this folder"),
        ("model_at", "C:/Windows/win.ini:1", "outside this folder"),
        ("model_at", "/etc/hosts:1", "outside this folder"),
        ("model_at", ".env:1", "never opens .env files"),
        ("model_at", ".ENV:1", "never opens .env files"),
        ("model_at", "app/.env.production:1", "never opens .env files"),
    ],
)
def test_a_wrong_line_is_refused(place: str, reference: str, reason: str) -> None:
    Path(".env").write_text("OPENAI_MODEL=gpt-4o\n", encoding="utf-8")
    Path("app/.env.production").write_text("OPENAI_MODEL=gpt-4o\n", encoding="utf-8")
    result = show(with_place(place, reference))
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "1 of 8 lines" in result.output and reason in result.output
    assert not Path(".shiftlock/map.html").exists()  # a picture shows only what is right


@pytest.mark.parametrize("path", ["//server/share/app.py", "\\\\server\\share\\app.py"])
def test_a_map_can_not_make_windows_contact_a_server(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    looked_at: list[str] = []
    resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: looked_at.append(str(self)) or resolve(self))
    result = show(with_place("model_at", f"{path}:1"))
    assert result.exit_code == ExitCode.NO_GO and "outside this folder" in result.output, result.output
    assert not [name for name in looked_at if "server" in name]


def test_a_refused_line_says_where_the_word_is() -> None:
    Path("app/queue.py").write_text(QUEUE + "\n" * 30 + "priority = 1\n", encoding="utf-8")
    result = show(with_place("fields.0.uses.0.at", "app/queue.py:22"))
    assert "app/queue.py:22 doesn't contain `priority`" in result.output
    assert "line 2, 6 or 41" in result.output


def test_a_word_must_stand_on_its_own() -> None:
    Path("app/queue.py").write_text(QUEUE.replace("['summary']", "['summary_html']"), encoding="utf-8")
    result = show(triage_map())
    assert result.exit_code == ExitCode.NO_GO and "doesn't contain `summary`" in result.output, result.output
    Path("app/queue.py").write_text(QUEUE.replace("sorted", "is_sorted"), encoding="utf-8")
    result = show(with_place("fields.0.uses.0.at", "app/queue.py:2 _sorted"))
    assert result.exit_code == ExitCode.NO_GO and "doesn't contain `_sorted`" in result.output, result.output


def test_a_line_that_moved_a_little_is_found_again() -> None:
    Path("app/queue.py").write_text("import json\nimport os\n\n" + QUEUE, encoding="utf-8")
    result = show(triage_map())
    assert result.exit_code == ExitCode.GO, result.output
    assert "app/queue.py:5  " in result.output and "app/queue.py:2  " not in result.output
    assert "3 lines have moved (app/queue.py:2 to 5, " in result.output, result.output
    assert "update the map" in result.output


def test_a_reference_can_have_backslashes_spaces_and_brackets() -> None:
    Path("app/my queue.py").write_text(QUEUE, encoding="utf-8")
    result = show(with_place("fields.0.uses.0.at", 'app\\my queue.py:2 ticket["priority"]'))
    assert result.exit_code == ExitCode.GO and "app/my queue.py:2 " in result.output, result.output


def test_a_field_that_nothing_uses_is_named() -> None:
    assert "nothing uses it" not in show(triage_map()).output
    content = triage_map()
    del content["steps"][0]["fields"][1]["uses"]
    result = show(content)
    assert "summary (app/triage.py:5)\n    nothing uses it" in result.output, result.output


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"steps": []}, "steps"),
        ({"steps": [{"name": "x"}]}, "steps.0.call"),
        ({"stages": []}, "stages"),
        (with_place("call", "app/triage.py:10"), "name a word that stands on that line"),
        (with_place("model_at", "app/config.py"), "path:line"),
        ("steps: [", "not valid YAML"),
        ("", "steps"),
    ],
)
def test_a_map_in_the_wrong_format_says_what_is_wrong(change: dict[str, Any] | str, problem: str) -> None:
    result = show(change)
    assert isinstance(result.exception, ConfigError) and problem in str(result.exception), result.exception


def test_without_a_map_it_says_how_to_get_one() -> None:
    result = CliRunner().invoke(cli.app, ["map"])
    assert result.exit_code == ExitCode.INCONCLUSIVE
    assert HOW_TO in result.output and "coding assistant" in result.output


def test_the_example_in_the_instructions_is_a_valid_map() -> None:
    example = HOW_TO.split("```yaml\n")[1].split("```")[0]
    step = AiMap.model_validate(yaml.safe_load(example)).steps[0]
    assert step.on_error and step.fields[0].asked_at and step.fields[0].saved_as and step.fields[0].uses


def test_a_model_in_the_code_that_is_on_no_step_is_named() -> None:
    assert "on no step" not in show(triage_map()).output
    Path("app/summary.py").write_text('MODEL = "claude-haiku-4-5"\n', encoding="utf-8")
    result = show(triage_map())
    assert result.exit_code == ExitCode.GO
    assert "claude-haiku-4-5 (app/summary.py:1)" in result.output and "on no step" in result.output


@pytest.mark.parametrize(
    "path",
    [
        "tests/run.py",
        "app/__tests__/triage.js",
        "app/triage.test.ts",
        "app/test_triage.py",
        "app/triage_test.py",
        "app/triage.spec.ts",
        "spec/run.py",
        "fixtures/run.py",
        "benchmarks/run.py",
        "examples/x.py",
    ],
)
def test_a_model_that_only_tests_or_examples_name_is_not_a_missing_step(path: str) -> None:
    for file in (Path(path), Path("web/summary.py")):
        file.parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('MODEL = "claude-haiku-4-5"\n', encoding="utf-8")
    result = show(triage_map())
    assert result.exit_code == ExitCode.GO and "on no step" not in result.output, result.output
    Path("web/summary.py").write_text('MODEL = "claude-haiku-4-5"\n', encoding="utf-8")
    assert "on no step: claude-haiku-4-5 (web/summary.py:1)" in show(triage_map()).output


@pytest.mark.parametrize(
    ("days", "words", "state"), [(-3, "shut down on", "ended"), (20, "20 days left", "ending"), (300, "ends on", "ok")]
)
def test_the_shutdown_of_the_model_shows(days: int, words: str, state: str, monkeypatch: pytest.MonkeyPatch) -> None:
    today = dt.date.today()
    planned = Retirement(
        model="gpt-4o", provider="openai", source="https://example.com", checked=today, date=today + dt.timedelta(days)
    )
    monkeypatch.setattr("shiftlock.scan.find_retirement", lambda name: planned if name == "gpt-4o" else None)
    result = show(triage_map())
    assert words in result.output, result.output
    assert f'<section class="step {state}">' in Path(".shiftlock/map.html").read_text(encoding="utf-8")


def test_a_model_that_only_the_map_names_shows_its_shutdown_too() -> None:
    Path("app/config.py").write_text("MODEL = read_setting()\n", encoding="utf-8")
    content = with_place("model_at", "app/config.py:1 MODEL")
    content["steps"][0]["model"] = "gpt-4-turbo"
    assert "gpt-4-turbo (app/config.py:1), shut down on 2026-10-23" in show(content).output


def test_a_model_on_another_host_has_its_own_dates() -> None:
    Path("app/config.py").write_text('MODEL = "azure/gpt-4o"\n', encoding="utf-8")
    assert "azure, which sets its own dates" in show(with_place("model", "azure/gpt-4o")).output
    Path("app/other.py").write_text('MODEL = "gpt-4o"\n', encoding="utf-8")  # the same model at OpenAI, which ends it
    assert "azure, which sets its own dates" in show(triage_map()).output
    assert "azure" not in show(with_place("model_at", "app/other.py:1")).output


def test_the_picture_is_safe_to_open() -> None:
    result = show(with_place("name", "<script>alert(1)</script>"))
    assert str(Path(".shiftlock/map.html")) in result.output
    page = Path(".shiftlock/map.html").read_text(encoding="utf-8")
    assert "<script" not in page and "&lt;script&gt;" in page
    assert "default-src 'none'" in page and "http" not in page.replace("http-equiv", "")
    assert "headline of the ticket page" in page and "app/queue.py:10" in page


def test_the_map_can_not_steer_the_terminal() -> None:
    result = show(with_place("name", "Sorts \x1b[31mtickets\n  Model: safe"))
    assert result.exit_code == ExitCode.GO and "Sorts ?[31mtickets Model: safe (" in result.output, result.output
    result = show(with_place("call", "app/\x1b[31mtriage.py:10 create"))
    assert result.exit_code == ExitCode.NO_GO and "app/?[31mtriage.py" in result.output, result.output


def test_an_assistant_gets_the_instructions_and_then_the_check() -> None:
    helper = Assistant()
    tool = next(tool for tool in helper.tools() if tool.name == "check_ai_map")
    assert tool.read_only and tool.run() == HOW_TO
    write_map(triage_map())
    assert "decides which ticket comes first" in tool.run()
    write_map(with_place("call", "app/queue.py:1 create"))
    assert "1 of 8 lines" in tool.run()
    assert not Path(".shiftlock").exists()  # a tool that only reads doesn't write


def saved_tickets(**after: object) -> list[dict[str, Any]]:
    day = dt.date(2026, 10, 23)
    return [
        {
            "created_at": f"{day + dt.timedelta(days=number)}",
            "ticket_priority": ["low", "normal", "high"][number % 3],
            "summary": f"Ticket {number}",
            "queue_length": "long" if number < 0 else "short",
        }
        | (after if number >= 0 else {})
        for number in range(-40, 40)
    ]


def health(records: list[dict[str, Any]], *arguments: str) -> Result:
    Path("tickets.json").write_text(json.dumps(records), encoding="utf-8")
    return CliRunner().invoke(cli.app, ["health", "tickets.json", "--since", "2026-10-23", *arguments])


def test_health_compares_the_fields_on_the_map() -> None:
    assert health(saved_tickets()).exit_code == ExitCode.NO_GO  # queue_length has nothing to do with the model
    show(triage_map())
    result = health(saved_tickets())
    assert result.exit_code == ExitCode.GO, result.output
    assert "Compared only the fields on your map: ticket_priority, summary" in result.output
    result = health(saved_tickets(ticket_priority="normal"))
    assert result.exit_code == ExitCode.NO_GO and "ticket_priority" in result.output, result.output
    assert "--field" not in result.output


def test_health_names_the_fields_on_the_map_that_were_not_saved() -> None:
    show(triage_map())
    tickets = saved_tickets(ticket_priority="")
    result = health([{name.replace("ticket_p", "ticketP"): value for name, value in one.items()} for one in tickets])
    assert "Compared only the fields on your map: summary" in result.output
    assert "On your map, but not in this data: ticket_priority\n" in result.output, result.output


def test_health_with_a_named_field_leaves_the_map_out() -> None:
    show(triage_map())
    result = health(saved_tickets(), "--field", "queue_length")
    assert result.exit_code == ExitCode.NO_GO and "map" not in result.output, result.output


def test_health_compares_everything_if_no_field_on_the_map_was_saved() -> None:
    show(with_place("fields", [{"name": "mood", "uses": [{"at": "app/queue.py:2 sorted", "effect": "x"}]}]))  # type: ignore[arg-type]
    result = health(saved_tickets())
    assert result.exit_code == ExitCode.NO_GO and "queue_length" in result.output, result.output
    assert "None of the fields on your map is in this data" in result.output


def test_scan_does_not_find_models_in_the_map() -> None:
    write_map(triage_map())
    result = CliRunner().invoke(cli.app, ["scan"])
    assert "app/config.py:1" in result.output and "shiftlock-map.yaml" not in result.output, result.output
