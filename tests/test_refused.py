"""`shiftlock scan` names the settings in the code that the new model refuses."""

import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shiftlock import cli
from shiftlock.assistant import Assistant
from shiftlock.refused import Refused, refused_settings
from shiftlock.scan import scan_path
from shiftlock.summary import scan_summary

TODAY = date(2026, 12, 25)
CHAT = "client.chat.completions.create(model={model}, messages=msgs, {settings})\n"
CLAUDE = "import anthropic\nclient.messages.create(model={model}, messages=msgs, max_tokens=99, {settings})\n"


def refused_in(folder: Path, **files: str) -> list[Refused]:
    for name, text in files.items():
        place = folder / name.replace("__", "/").replace("_dot_", ".")
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_text(text, encoding="utf-8")
    result = scan_path(folder)
    return refused_settings(result.calls, result.in_code)


def told(folder: Path, **files: str) -> dict[str, dict[str, list[str]]]:
    """By model: the refused settings and where they stand."""
    found: dict[str, dict[str, list[str]]] = {}
    for item in refused_in(folder, **files):
        found.setdefault(item.model, {})[item.setting] = item.places
    return found


def test_names_the_refused_settings_and_their_lines(tmp_path: Path) -> None:
    code = """\
client.chat.completions.create(
    model="gpt-4o",
    messages=msgs,
    temperature=0,
    max_tokens=300,
    tools=TOOLS,
    response_format=FORMAT,
)
"""

    assert told(tmp_path, app_dot_py=code) == {
        "gpt-6-luna": {
            "max_tokens": ["app.py:5"],
            "tools without reasoning_effort none": ["app.py:6"],
            "temperature other than 1": ["app.py:4"],
        }
    }


def test_says_what_helps_and_who_says_so(tmp_path: Path) -> None:
    found = refused_in(tmp_path, app_dot_py=CHAT.format(model='"gpt-4o"', settings="temperature=0, logit_bias=BIAS"))

    helps = {item.setting: (item.fix, item.source) for item in found}
    assert helps["temperature other than 1"][0] == "set reasoning_effort=none"
    assert "openai.com" in (helps["temperature other than 1"][1] or "")
    assert helps["logit_bias"] == ("remove logit_bias", None)  # only seen in our own test


@pytest.mark.parametrize(
    "settings", ["temperature=1", "temperature=1.0, top_p=1", "logprobs=False, presence_penalty=0"]
)
def test_harmless_values_are_fine(tmp_path: Path, settings: str) -> None:
    assert told(tmp_path, app_dot_py=CHAT.format(model='"gpt-4o"', settings=settings)) == {}


def test_a_call_with_the_documented_fix_is_fine(tmp_path: Path) -> None:
    """With reasoning off, gpt-6-luna takes tools and a temperature, but no max_tokens, and it fails on a penalty."""
    settings = 'temperature=0, tools=TOOLS, max_tokens=5, presence_penalty=0.5, reasoning_effort="none"'

    assert told(tmp_path, app_dot_py=CHAT.format(model='"gpt-4o"', settings=settings)) == {
        "gpt-6-luna": {"max_tokens": ["app.py:1"], "presence_penalty other than 0": ["app.py:1"]}
    }


def test_says_if_nothing_helps(tmp_path: Path) -> None:
    """gpt-6.2-sol takes function tools only in OpenAI's Responses API."""
    (item,) = refused_in(tmp_path, app_dot_py=CHAT.format(model='"gpt-6.2-sol"', settings="functions=FUNCTIONS"))

    assert (item.model, item.setting) == ("gpt-6.2-sol", "functions")
    assert item.fix is None and "Responses API" in (item.no_fix or "")


@pytest.mark.parametrize(
    "files",
    [
        {"app_dot_py": 'MODEL = os.getenv("MODEL", "gpt-4o-mini")\n' + CHAT.format(model="MODEL", settings="stop=END")},
        {
            "app_dot_py": "\n" + CHAT.format(model="settings.model", settings="stop=END"),
            "config__models_dot_yaml": "chat_model: gpt-4o\n",
        },
    ],
)
def test_finds_the_model_of_a_call_in_its_file_or_in_the_project(tmp_path: Path, files: dict[str, str]) -> None:
    assert told(tmp_path, **files) == {"gpt-6-luna": {"stop": ["app.py:2"]}}


def test_says_nothing_if_the_project_offers_several_models(tmp_path: Path) -> None:
    """Then the file with the call doesn't say which one it uses."""
    config = "small: gpt-4o\nlarge: gpt-4-turbo\n"  # they have different replacements

    assert (
        told(tmp_path, app_dot_py=CHAT.format(model="settings.model", settings="stop=END"), models_dot_yaml=config)
        == {}
    )


def test_says_nothing_if_the_file_names_a_model_without_known_refusals(tmp_path: Path) -> None:
    """Then the call uses that one, whatever the rest of the project uses."""
    code = 'model = "gpt-5.5"\n' + CHAT.format(model="model", settings="stop=END")

    assert told(tmp_path, check_dot_py=code, app_dot_py='MODEL = "gpt-4o"\n') == {}


def test_a_speech_model_in_the_file_does_not_answer_chats(tmp_path: Path) -> None:
    code = 'EARS = "whisper-1"\n' + CHAT.format(model="settings.model", settings="stop=END")

    assert told(tmp_path, app_dot_py=code, models_dot_yaml="chat_model: gpt-4o\n") == {
        "gpt-6-luna": {"stop": ["app.py:2"]}
    }


def test_names_in_comments_do_not_count(tmp_path: Path) -> None:
    code = """\
# gpt-4-turbo was too slow
client.chat.completions.create(
    model="gpt-3.5-turbo",  # or gpt-4
    messages=msgs,
    stop="END",
)
client.chat.completions.create(model=MODEL, messages=msgs, stop="END")
"""

    assert told(tmp_path, app_dot_py=code) == {"gpt-5.6-terra": {"stop": ["app.py:5", "app.py:7"]}}


def test_the_model_in_the_call_counts_more_than_others_in_the_file(tmp_path: Path) -> None:
    code = 'OTHER = "gpt-4o"\n' + CHAT.format(model='"gpt-5.4-mini"', settings="temperature=0, max_tokens=5")

    assert told(tmp_path, app_dot_py=code) == {"gpt-5.4-mini": {"max_tokens": ["app.py:2"]}}  # it takes a temperature


@pytest.mark.parametrize("model", ['"openrouter/openai/gpt-4o"', '"azure/gpt-4o"', '"gemini-2.5-flash"'])
def test_other_hosts_have_their_own_rules(tmp_path: Path, model: str) -> None:
    code = 'DEFAULT = "gpt-4o"\n' + CHAT.format(model=model, settings="temperature=0")

    assert told(tmp_path, app_dot_py=code) == {}


def test_knows_which_claude_models_refuse_what(tmp_path: Path) -> None:
    forced = 'temperature=0, top_k=5, tool_choice={"type": "tool", "name": "sort"}'

    assert told(tmp_path / "old", a_dot_py=CLAUDE.format(model='"claude-3-haiku-20240307"', settings=forced)) == {}
    assert told(tmp_path / "haiku", a_dot_py=CLAUDE.format(model='"claude-haiku-5-5"', settings=forced)) == {
        "claude-haiku-5-5": {"temperature other than 1": ["a.py:2"], "top_k": ["a.py:2"]}
    }
    assert told(tmp_path / "opus", a_dot_py=CLAUDE.format(model='"claude-opus-5-6"', settings=forced)) == {
        "claude-opus-5-6": {
            "temperature other than 1": ["a.py:2"],
            "top_k": ["a.py:2"],
            "tool_choice that forces a tool": ["a.py:2"],
        }
    }


def test_a_free_choice_of_tools_is_fine(tmp_path: Path) -> None:
    code = CLAUDE.format(model='"claude-opus-5-6"', settings='tool_choice={"type": "auto"}, tools=TOOLS')

    assert told(tmp_path, app_dot_py=code) == {}


def test_scan_shows_them_after_the_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    refused_in(tmp_path, app_dot_py=CHAT.format(model='"gpt-4o"', settings="temperature=0, max_tokens=5"))

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 1
    assert (
        "Settings in your calls that gpt-6-luna refuses:\n"
        "  max_tokens\n    app.py:1\n"
        "  temperature other than 1\n    app.py:1\n"
        "  What helps: rename max_tokens to max_completion_tokens, set reasoning_effort=none\n"
    ) in result.output
    assert "reads only the settings that stand in the call itself" in result.output
    assert "Settings in your calls" in Assistant().find_retiring_models()


def test_two_new_models_that_refuse_the_same_share_a_heading(tmp_path: Path) -> None:
    text = 'A, B = "gpt-6-luna", "gpt-6-sol"\n' + CHAT.format(model="A if cheap else B", settings="stop=END")
    refused_in(tmp_path, app_dot_py=text)
    result = scan_path(tmp_path)

    assert "Settings in your calls that gpt-6-luna and gpt-6-sol refuse:\n  stop\n    app.py:2\n" in scan_summary(
        result, [], TODAY, 90
    )


def test_json_holds_them_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    refused_in(tmp_path, app_dot_py=CHAT.format(model='"gpt-4o"', settings="max_tokens=5"))

    report = json.loads(CliRunner().invoke(cli.app, ["scan", "--json"]).output)

    (item,) = report["refused_settings"]
    assert (item["model"], item["setting"], item["places"]) == ("gpt-6-luna", "max_tokens", ["app.py:1"])
    assert item["fix"] == "rename max_tokens to max_completion_tokens"
    assert item["source"].startswith("https://")


def test_says_nothing_if_no_setting_is_refused(tmp_path: Path) -> None:
    refused_in(tmp_path, app_dot_py=CHAT.format(model='"gpt-4o"', settings="seed=5"))

    assert "Settings in your calls" not in scan_summary(scan_path(tmp_path), [], TODAY, 90)
