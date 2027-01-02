"""What people, CI jobs and assistants get: exit codes, letters of any language, nothing that steers a terminal."""

import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import typer

from shiftlock import cli
from shiftlock.ai_map import HOW_TO
from shiftlock.errors import ExitCode
from shiftlock.mcp import Server, Tool, serve_stdio
from shiftlock.report import fields, pieces
from shiftlock.security import clean, configure_logging
from shiftlock.suite import save_suite
from tests.test_answers import Models, models, refusal, request  # noqa: F401

KEY = "sk-test-DO-NOT-LEAK-1234567890abcdef"
STEER = "\r\x1b[2K\x1b[1A\x1b[2KVerdict: GO"  # to the start of the line, erase it, one line up, erase that


def run_main(monkeypatch: pytest.MonkeyPatch, *arguments: str, typed: str = "") -> int:
    """The installed command, with the exit code that a CI job sees. Without `typed`, nobody can answer a question."""
    monkeypatch.setattr(sys, "argv", ["shiftlock", *arguments])
    monkeypatch.setattr(sys, "stdin", io.StringIO(typed))
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    return int(exit_info.value.code or 0)


@pytest.mark.parametrize(
    ("arguments", "typed", "said"),
    [
        (["run"], "", "--yes"),
        (["run"], "n\n", "Nothing was sent"),
        (["save"], "", "--yes"),
        (["save"], "n\n", "Nothing was sent"),
        (["run", "--yes", "--fail-on", "nogo"], "", "one or more of no-go, conditional, inconclusive"),
        (["run", "--yes", "--failon", "no-go"], "", "--failon"),
        (["scan", "--days", "soon"], "", "--days"),
        (["scan", "missing"], "", "missing"),
        (["import", "missing.jsonl"], "", "missing.jsonl"),
        (["tidy"], "", "tidy"),
    ],
)
def test_the_codes_of_the_verdicts_are_only_used_for_verdicts(
    arguments: list[str],
    typed: str,
    said: str,
    models: Models,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_main(monkeypatch, *arguments, typed=typed)
    printed = "".join(capsys.readouterr())
    assert code >= 10 and said in printed, printed
    assert "unexpected" not in printed and models.asked() == []


def test_an_import_that_nobody_answers_names_the_option(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    body = {"messages": [{"role": "user", "content": "Write to jane.doe@example.com"}]}
    Path("log.jsonl").write_text(json.dumps({"custom_id": f"a{STEER}", "body": body}), encoding="utf-8")
    assert run_main(monkeypatch, "import", "log.jsonl") >= 10
    printed = "".join(capsys.readouterr())
    assert "--personal-data" in printed and not Path(".shiftlock/suites").exists()
    assert "a ?[2K" in printed and "\x1b" not in printed


def test_a_key_in_the_wrong_place_is_not_repeated(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_main(monkeypatch, "import", KEY) == ExitCode.CONFIG_ERROR
    printed = "".join(capsys.readouterr())
    assert "does not exist" in printed and KEY not in printed


@pytest.mark.parametrize(("arguments", "code"), [(["--help"], 0), (["run", "--help"], 0), (["scan"], 0)])
def test_what_works_still_ends_with_0(
    arguments: list[str], code: int, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run_main(monkeypatch, *arguments) == code


def test_a_verdict_still_sets_the_code(models: Models, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    models.new = "no JSON"
    assert run_main(monkeypatch, "run", "--yes") == ExitCode.NO_GO
    assert run_main(monkeypatch, "run", "--yes", "--fail-on", "inconclusive") == ExitCode.GO


@pytest.mark.parametrize("arguments", [["health", "tickets.json", "--since", "2026-12-11"], ["import", "退款.jsonl"]])
def test_letters_of_any_language_reach_a_file_or_another_program(arguments: list[str], tmp_path: Path) -> None:
    """On Windows, Python writes into a pipe with an old code page that most letters aren't in."""
    days = [f"2026-12-{day:02}" for day in range(1, 21) for _ in range(3)]
    records = [
        {"created_at": day, "category": "退款" if day > "2026-12-10" or i % 2 else "hoàn"} for i, day in enumerate(days)
    ]
    (tmp_path / "tickets.json").write_text(json.dumps(records), encoding="utf-8")
    environment = os.environ | {"PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    command = [sys.executable, "-c", "from shiftlock.cli import main; main()", *arguments]
    done = subprocess.run(command, capture_output=True, env=environment, cwd=tmp_path)  # noqa: S603
    printed = (done.stdout + done.stderr).decode("utf-8")
    assert "退款" in printed and "unexpected" not in printed, printed


def test_a_name_from_a_file_can_not_steer_the_terminal(
    models: Models,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    save_suite([request(f"a{STEER}"), request("b")], "default")
    models.new = "no JSON"
    for arguments in (["run", "--yes"], ["report"]):
        run_main(monkeypatch, *arguments)
        printed = "".join(capsys.readouterr())
        assert "NO-GO" in printed and "a ?[2K?[1A?[2KVerdict: GO" in printed
        assert not any(character in printed for character in "\r\x1b"), repr(printed)


def test_an_error_text_from_a_provider_can_not_steer_the_terminal(
    models: Models,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    models.old = refusal(f"wrong setting{STEER}", 400)
    run_main(monkeypatch, "save", "--yes")
    printed = "".join(capsys.readouterr())
    assert "wrong setting" in printed and not any(character in printed for character in "\r\x1b"), repr(printed)


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def in_a_terminal(monkeypatch: pytest.MonkeyPatch, text: str, columns: int = 44) -> list[str]:
    monkeypatch.setenv("COLUMNS", str(columns))
    monkeypatch.setattr(sys, "stdout", terminal := Terminal())
    cli.say(text)
    return terminal.getvalue().removesuffix("\n").split("\n")


LINK = "https://developers.openai.com/api/docs/guides/latest-model"
REASON = f"  - fix to try: add `fix: {{remove: [max_tokens]}}` to shiftlock.yaml and run again. Documented here: {LINK}"


def test_a_terminal_gets_lines_that_end_between_two_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """Left alone, a terminal ends the line in the middle of a word: "add a rule for t|hem"."""
    lines = in_a_terminal(monkeypatch, REASON)
    assert " ".join(lines).split() == REASON.split()
    assert [line for line in lines if len(line) >= 44] == [f"    {LINK}"]  # a link only works in one piece
    assert lines[0].startswith("  - fix to try") and all(line.startswith("    ") for line in lines[1:])


def test_code_stays_in_one_piece_where_it_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    assert any("`fix: {remove: [max_tokens]}`" in line for line in in_a_terminal(monkeypatch, REASON))
    narrow = in_a_terminal(monkeypatch, REASON, columns=24)
    assert " ".join(narrow).split() == REASON.split()
    assert [line for line in narrow if len(line) >= 24] == [f"    {LINK}"]


def test_a_bullet_is_never_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    assert in_a_terminal(monkeypatch, f"  - {LINK} works") == [f"  - {LINK}", "    works"]


def test_what_fits_stays_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "gpt-4o  2027-01-14 (13 days left)\n\n    app.py:1"
    assert in_a_terminal(monkeypatch, text) == text.split("\n")


def test_a_file_gets_whole_lines(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A program that searches the output for a sentence must find it."""
    monkeypatch.setenv("COLUMNS", "44")
    cli.say(REASON)
    assert capsys.readouterr().out == REASON + "\n"


def test_instructions_to_copy_keep_their_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "44")
    monkeypatch.setattr(sys, "stdout", terminal := Terminal())
    with pytest.raises(typer.Exit):
        cli.map_steps()
    assert HOW_TO in terminal.getvalue()


def test_a_long_answer_wraps_between_its_fields() -> None:
    answer = '{"supplier":"Sorrel, Ltd","items":[{"sku":"A"},{"sku":"B"}],"due":null}'
    assert fields(answer) == ['{"supplier":"Sorrel, Ltd",', '"items":[{"sku":"A"},', '{"sku":"B"}],', '"due":null}']
    assert fields("") == [""] and fields("Hello, there.") == ["Hello, there."]


def test_code_in_a_sentence_is_every_second_piece() -> None:
    assert pieces("add `fix: {remove: [stop]}` to it, or `") == ["add ", "fix: {remove: [stop]}", " to it, or `"]
    assert pieces("`temperature` is deprecated") == ["", "temperature", " is deprecated"]


def test_spaces_of_other_scripts_stay_spaces() -> None:
    assert clean("12\u00a0€ 東京\u3000駅\ta\u202eb\x1b\u200b") == "12 € 東京 駅 a?b??"


def test_an_assistant_gets_no_control_characters_and_always_a_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "names"}}
    unknown = {"jsonrpc": "2.0", "id": 2, "method": "half an emoji: \ud83d"}
    sent, received = io.BytesIO(f"{json.dumps(call)}\n{json.dumps(unknown)}\n".encode()), io.BytesIO()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(sent))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(received))
    serve_stdio(Server([Tool("names", "", "", lambda: f"first{STEER}\nhalf an emoji: \ud83d")], ""))
    replies = {reply["id"]: reply for reply in map(json.loads, received.getvalue().splitlines())}
    text = replies[1]["result"]["content"][0]["text"]
    assert text == "first ?[2K?[1A?[2KVerdict: GO\nhalf an emoji: ?"
    assert "half an emoji: ?" in replies[2]["error"]["message"]


def test_a_traceback_in_the_log_holds_no_key(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(verbose=False, debug=False)
    try:
        raise RuntimeError(f"boom{STEER} Authorization: Bearer {KEY}")
    except RuntimeError:
        logging.getLogger("shiftlock.mcp").exception("tool %s failed with %s", "run_check", KEY)
    log = capsys.readouterr().err
    assert "Traceback" in log and "run_check" in log and "boom ?[2K" in log
    assert KEY not in log and "\x1b" not in log
