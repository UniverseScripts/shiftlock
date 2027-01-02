import json
import os
import re
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shiftlock import cli
from shiftlock.errors import ExitCode
from shiftlock.retirements import Retirement, final_replacement, find_retirement, load_retirements, replacements
from shiftlock.scan import Status, find_models, scan_path, scan_text

TODAY = date(2026, 12, 25)
runner = CliRunner()


class FixedDate(date):
    @classmethod
    def today(cls) -> "FixedDate":
        return cls(TODAY.year, TODAY.month, TODAY.day)


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "date", FixedDate)


def models(text: str) -> list[str]:
    return [hit.model for hit in scan_text("f", text)]


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ('MODEL = "gpt-4.1"', ["gpt-4.1"]),
        ("classifier: gpt-4o-mini", ["gpt-4o-mini"]),
        ("OPENAI_MODEL=gpt-4.1-2025-04-14", ["gpt-4.1-2025-04-14"]),
        ('model="claude-opus-4-5-20251101"', ["claude-opus-4-5-20251101"]),
        ("model: 'gemini-2.5-pro'", ["gemini-2.5-pro"]),
        ("Upgrade to gpt-4.1.", ["gpt-4.1"]),
        ('a = ["gpt-4o", "o3"]', ["gpt-4o", "o3"]),
        ('model="openai/gpt-4o"', ["gpt-4o"]),
        ('model="openrouter/openai/gpt-4o"', ["gpt-4o"]),
        ("https://x.test/v1beta/models/gemini-2.5-flash:generateContent", ["gemini-2.5-flash"]),
        ('model="ft:gpt-4o-mini-2024-07-18:acme::abc"', ["gpt-4o-mini-2024-07-18"]),
        ('model="whisper-1"', ["whisper-1"]),  # known only from the shutdown list
        ('model="us.anthropic.claude-opus-4-5-20251101-v1:0"', ["claude-opus-4-5-20251101-v1"]),
        ('model="claude-3-7-sonnet-latest"', ["claude-3-7-sonnet-latest"]),
    ],
)
def test_finds_model_ids(line: str, found: list[str]) -> None:
    assert models(line) == found


@pytest.mark.parametrize(
    "line",
    [
        '"@anthropic-ai/claude-code": "1.0.0"',
        "see o3 for details",
        "img/gpt-4o",
        "my-gpt-4o",
        "gpt-4o_backup",
        'open("gpt-4o.json")',
        'name.startswith(("o1", "o3", "o4"))',
        'name.startswith("claude-3")',
        "dropped gemini-3.8-flash-* yesterday",
    ],
)
def test_ignores_what_only_looks_like_a_model(line: str) -> None:
    assert models(line) == []


@pytest.mark.parametrize(
    ("name", "host"),
    [
        ("azure/gpt-4o", "azure"),
        ("us.anthropic.claude-opus-4-5-20251101-v1:0", "bedrock"),
        ("openrouter/openai/gpt-4o", "openrouter"),
        ("anthropic/claude-3.5-sonnet", "openrouter"),  # only gateways write the version with a dot
    ],
)
def test_other_hosts_have_their_own_dates(name: str, host: str) -> None:
    found = find_models(scan_text("app.py", f'model="{name}"'), TODAY, 90)
    assert [(item.provider, item.status, item.date) for item in found] == [(host, Status.UNKNOWN, None)]


@pytest.mark.parametrize("name", ["claude-opus-4-1", "claude-3-7-sonnet-latest", "claude-3-5-haiku"])
def test_a_claude_name_without_its_date_is_the_same_model(name: str) -> None:
    found = find_models(scan_text("app.py", f'model="{name}"'), TODAY, 90)[0]
    assert (found.model, found.status) == (name, Status.ENDED)
    assert found.replacement


def test_an_openai_name_without_its_date_can_outlive_one_dated_version() -> None:
    listed = load_retirements()
    assert listed["gpt-4o-2024-05-13"].date != listed["gpt-4o"].date
    assert find_retirement("gpt-6-luna") is None


def test_skips_dependencies_and_never_opens_env_files(tmp_path: Path) -> None:
    line = 'MODEL = "gpt-4.1"\n'
    for name in ("app.py", ".env", ".env.local", "prod.env", "node_modules/x.js", "package-lock.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(line, encoding="utf-8")
    (tmp_path / ".env.example").write_text("MODEL=gpt-4o\n", encoding="utf-8")
    scan = scan_path(tmp_path)
    assert [(hit.path, hit.line, hit.model) for hit in scan.hits] == [
        (".env.example", 1, "gpt-4o"),
        ("app.py", 1, "gpt-4.1"),
    ]
    assert (scan.files, scan.env_files) == (2, 3)


@pytest.mark.parametrize(
    "name",
    [
        "src/main/resources/application.properties",
        "Dockerfile",
        "docker/Dockerfile.prod",
        "Makefile",
        "app.mts",
        "lib/ai.ex",
        "lib/chat.dart",
        "Main.scala",
        "prod.tfvars",
        "index.html",
        "triage.prompty",
        "example.env",
    ],
)
def test_reads_every_kind_of_code_and_settings(tmp_path: Path, name: str) -> None:
    (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / name).write_text("MODEL=gpt-4o\n", encoding="utf-8")
    assert [hit.path for hit in scan_path(tmp_path).hits] == [name]


def test_names_the_types_that_it_did_not_open(workspace: Path) -> None:
    for name in (
        "app.py",
        "README.md",
        "docs/a.MD",
        "ai.nix",
        "a.asm",
        "LICENSE",
        "logo.png",
        "font.woff2",
        "package-lock.json",
    ):
        (workspace / name).parent.mkdir(exist_ok=True)
        (workspace / name).write_text("gpt-4o", encoding="utf-8")
    assert scan_path(workspace).other_types == {".md": 2, ".asm": 1, ".nix": 1, "no ending": 1}
    result = runner.invoke(cli.app, ["scan"])
    assert "Not opened: 5 files of other types (.md 2, .asm 1, .nix 1, no ending 1)" in result.output
    report = json.loads(runner.invoke(cli.app, ["scan", "--json"]).output)
    assert report["other_types"] == {".md": 2, ".asm": 1, ".nix": 1, "no ending": 1}


def test_opens_a_single_file_of_any_type(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("model: gpt-4o", encoding="utf-8")
    assert [hit.model for hit in scan_path(tmp_path / "notes.md").hits] == ["gpt-4o"]


def test_finding_nothing_is_no_all_clear(workspace: Path) -> None:
    (workspace / "app.py").write_text("print(1)\n", encoding="utf-8")
    result = runner.invoke(cli.app, ["scan"])
    assert result.exit_code == ExitCode.GO
    assert "a name that your code puts together while it runs can't be found" in result.output


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8-sig"])
def test_reads_files_that_windows_wrote(tmp_path: Path, encoding: str) -> None:
    (tmp_path / "app.ps1").write_text('$model = "gpt-4o"\n', encoding=encoding)
    assert [(hit.line, hit.model) for hit in scan_path(tmp_path).hits] == [(1, "gpt-4o")]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need POSIX")
def test_a_pipe_does_not_stop_the_scan(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "events.json")  # opening it would wait for a writer for ever
    (tmp_path / "endless.json").symlink_to("/dev/zero")
    (tmp_path / "app.py").write_text('MODEL = "gpt-4o"\n', encoding="utf-8")
    scan = scan_path(tmp_path)
    assert ([hit.path for hit in scan.hits], scan.files) == (["app.py"], 1)


def test_leaves_out_shiftlocks_own_settings(tmp_path: Path) -> None:
    (tmp_path / "shiftlock.yaml").write_text("baseline: {provider: openai, model: gpt-4o}\n", encoding="utf-8")
    assert scan_path(tmp_path).hits == []


def test_tells_a_python_environment_from_a_settings_folder(tmp_path: Path) -> None:
    for folder in ("env", "my-python"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "prod.yaml").write_text("model: gpt-4o\n", encoding="utf-8")
    (tmp_path / "my-python" / "pyvenv.cfg").touch()
    assert [hit.path for hit in scan_path(tmp_path).hits] == ["env/prod.yaml"]


def test_says_when_it_skipped_a_large_file(workspace: Path) -> None:
    (workspace / "data.json").write_text('"gpt-4o"' + " " * 1_000_000, encoding="utf-8")
    assert scan_path(workspace).skipped == ["data.json"]
    assert "data.json" in runner.invoke(cli.app, ["scan"]).output


def test_sorts_models_by_how_urgent_they_are() -> None:
    text = '"gpt-4o" "gpt-4-turbo" "gemini-2.5-flash" "claude-haiku-5-5" "gpt-5.1"\n"gpt-4o"'
    found = {item.model: item for item in find_models(scan_text("app.py", text), TODAY, 90)}
    assert {model: item.status for model, item in found.items()} == {
        "gpt-4o": Status.ENDING,
        "gpt-4-turbo": Status.ENDED,
        "gemini-2.5-flash": Status.REROUTED,
        "claude-haiku-5-5": Status.NOT_LISTED,
        "gpt-5.1": Status.LATER,  # shuts down on 1 Apr 2027, outside the 90 days
    }
    assert (found["gpt-4o"].days_left, found["gpt-4o"].replacement) == (20, "gpt-6-luna")
    assert found["gpt-4o"].places == ["app.py:1", "app.py:2"]
    assert found["gemini-2.5-flash"].replacement == "gemini-3.5-flash-lite"


def test_the_last_day_still_counts_as_ending() -> None:
    hits = scan_text("app.py", '"gpt-4o"')
    assert find_models(hits, date(2027, 1, 14), 90)[0].status is Status.ENDING
    assert find_models(hits, date(2027, 1, 15), 90)[0].status is Status.ENDED
    assert find_models(hits, TODAY, 19)[0].status is Status.LATER
    assert find_models(hits, TODAY, 20)[0].status is Status.ENDING


def test_never_suggests_a_model_that_is_gone() -> None:
    listed = load_retirements()
    for model, entry in listed.items():
        for new in replacements(model):
            assert re.fullmatch(r"[a-z0-9.-]+", new), (model, new)
            end = listed[new].date if new in listed else None
            assert end is None or end > entry.checked or not listed[new].replacement, (model, new)


def test_follows_replacements_that_shut_down_themselves() -> None:
    def entry(model: str, replacement: str | None) -> Retirement:
        return Retirement(model=model, provider="openai", source="s", checked=TODAY, replacement=replacement)

    listed = {"a-1": entry("a-1", "b-1, or c-1 for speed"), "b-1": entry("b-1", "d-1"), "x-1": entry("x-1", "x-1")}
    assert final_replacement(listed["a-1"], listed) == "d-1"
    assert final_replacement(listed["x-1"], listed) == "x-1"  # a loop on the page must not hang us
    assert final_replacement(entry("n-1", None), listed) is None


def test_the_shutdown_list_is_complete_enough_to_trust() -> None:
    listed = load_retirements()
    assert len(listed) > 150
    for model, replacement in {
        "gpt-4o": "gpt-6-luna",
        "gpt-4.1-mini": "gpt-6-luna",
        "claude-sonnet-4-5": "claude-sonnet-5-6",
    }.items():
        assert listed[model].replacement == replacement
    # Google's page has dropped these three, and Anthropic's page never named the other two.
    for model in (
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "claude-opus-4-0",
        "claude-mythos-preview",
    ):
        assert listed[model].date and listed[model].date < TODAY, model
    assert listed["gpt-4o"].date == date(2027, 1, 14)
    assert listed["claude-opus-4-5"].date == date(2027, 1, 22)
    assert listed["gemini-2.5-flash"].rerouted
    assert all(entry.source.startswith("https://") for entry in listed.values())


def test_scan_command_reports_places_and_fails_the_build(workspace: Path) -> None:
    (workspace / "app.py").write_text('MODEL = "gpt-4o"\nOLD = "gpt-4-turbo"\n', encoding="utf-8")
    (workspace / ".env").write_text("SECRET=1\n", encoding="utf-8")
    result = runner.invoke(cli.app, ["scan"])
    assert result.exit_code == ExitCode.NO_GO, result.output
    for text in ("gpt-4o", "2027-01-14", "20 days", "gpt-6-luna", "app.py:1", "Already shut down", "app.py:2", ".env"):
        assert text in result.output
    assert "Next: shiftlock init --from gpt-4-turbo" in result.output


@pytest.mark.parametrize(
    ("code", "next_step"),
    [
        ('VOICE = "gpt-4o-mini-tts"\nMODEL = "gpt-4o"\n', "Next: shiftlock init --from gpt-4o\n"),
        ('OLD = "text-embedding-3-small"\nEARS = "whisper-1"\nPEN = "dall-e-3"\nVOICE = "gpt-4o-mini-tts"\n', ""),
    ],
)
def test_scan_suggests_only_a_test_that_shiftlock_can_run(workspace: Path, code: str, next_step: str) -> None:
    """It tests chat models, not speech or pictures."""
    (workspace / "app.py").write_text(code, encoding="utf-8")
    output = runner.invoke(cli.app, ["scan"]).output
    assert "gpt-4o-mini-tts" in output and output.endswith(next_step) and ("Next:" in output) == bool(next_step)


def test_scan_command_passes_when_nothing_ends_soon(workspace: Path) -> None:
    (workspace / "app.py").write_text('MODEL = "claude-haiku-5-5"\n', encoding="utf-8")
    result = runner.invoke(cli.app, ["scan"])
    assert result.exit_code == ExitCode.GO, result.output
    assert "Not on the providers' shutdown lists" in result.output and "  claude-haiku-5-5\n" in result.output


def test_scan_says_when_a_later_model_ends_and_how_it_is_listed(workspace: Path) -> None:
    (workspace / "app.py").write_text('a = "gpt-5.1"\nb = "o1-mini-2024-09-12"\n', encoding="utf-8")
    result = runner.invoke(cli.app, ["scan"])
    assert "Shutting down in more than 90 days:\n  gpt-5.1  2027-04-01  ->  gpt-6.2-sol\n" in result.output
    assert "  o1-mini-2024-09-12  2025-10-27 (listed as o1-mini)" in result.output


def test_scan_command_prints_json(workspace: Path) -> None:
    (workspace / "app.py").write_text('MODEL = "gpt-4o"\n', encoding="utf-8")
    report = json.loads(runner.invoke(cli.app, ["scan", ".", "--days", "30", "--json"]).output)
    assert (report["today"], report["days"], report["files"]) == ("2026-12-25", 30, 1)
    assert report["models"] == [
        {
            "model": "gpt-4o",
            "provider": "openai",
            "status": "ending",
            "places": ["app.py:1"],
            "date": "2027-01-14",
            "days_left": 20,
            "replacement": "gpt-6-luna",
            "source": "https://developers.openai.com/api/docs/deprecations",
            "listed_as": "gpt-4o",
        }
    ]


def test_scan_warns_when_the_shutdown_list_is_old(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class MuchLater(FixedDate):
        @classmethod
        def today(cls) -> "MuchLater":
            return cls(2027, 6, 1)

    monkeypatch.setattr(cli, "date", MuchLater)
    (workspace / "app.py").write_text('MODEL = "claude-haiku-5-5"\n', encoding="utf-8")
    assert "newer shutdowns may be missing" in runner.invoke(cli.app, ["scan"]).output


def test_init_can_fill_in_the_two_models(workspace: Path) -> None:
    result = runner.invoke(cli.app, ["init", "--from", "gpt-4o", "--to", "claude-haiku-5-5"])
    assert result.exit_code == 0, result.output
    config = cli.load_config()
    assert (config.baseline.provider, config.baseline.model) == ("openai", "gpt-4o")
    assert (config.candidate.provider, config.candidate.model) == ("anthropic", "claude-haiku-5-5")


@pytest.mark.parametrize("old", ["gpt-4o", "gpt-4-0125-preview", "claude-opus-4-1"])
def test_init_finds_the_new_model_itself(workspace: Path, old: str) -> None:
    result = runner.invoke(cli.app, ["init", "--from", old])
    assert result.exit_code == 0, result.output
    assert cli.load_config().candidate.model == replacements(old)[0]


def test_init_names_the_other_choice(workspace: Path) -> None:
    result = runner.invoke(cli.app, ["init", "--from", "claude-opus-4-5-20251101"])
    first, second = replacements("claude-opus-4-5-20251101")
    assert cli.load_config().candidate.model == first
    assert f"also names {second}. To test that one, write it under `new` in shiftlock.yaml." in result.output


def test_init_says_which_model_is_still_missing(workspace: Path) -> None:
    result = runner.invoke(cli.app, ["init", "--from", "gpt-6-luna"])
    assert "Write the new model into it next" in result.output
    Path("shiftlock.yaml").unlink()
    assert "Write the old and the new model into it next" in runner.invoke(cli.app, ["init"]).output


def test_init_refuses_a_model_it_cannot_call(workspace: Path) -> None:
    result = runner.invoke(cli.app, ["init", "--from", "gemini-2.5-flash"])
    assert result.exit_code != 0
    assert not Path("shiftlock.yaml").exists()
