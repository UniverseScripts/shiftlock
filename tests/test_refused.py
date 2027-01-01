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
    return refused_settings(result.calls, result.in_code).refused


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
    assert "settings that come from another file or from a library" in result.output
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


def test_only_the_model_of_the_call_counts(tmp_path: Path) -> None:
    """The others belong to other calls or to a list of prices."""
    code = (
        'SMALL = "gpt-4o-mini"\nLARGE = "gpt-5"\nPRICES = {"gpt-4o-mini": 0.15, "gpt-5": 1.25, "o3-mini": 1.1}\n'
        + CHAT.format(model="SMALL", settings="stop=END")
        + CHAT.format(model="LARGE", settings="seed=5")
    )

    assert told(tmp_path, app_dot_py=code) == {"gpt-6-luna": {"stop": ["app.py:4"]}}


def test_a_new_model_that_takes_the_setting_is_fine(tmp_path: Path) -> None:
    """Haiku 4.5 still takes a temperature, Opus 5.6 doesn't."""
    code = (
        'FAST = "claude-3-5-haiku-20241022"\nSMART = "claude-opus-4-5"\n'
        + CLAUDE.format(model="FAST", settings="temperature=0")
        + CLAUDE.format(model="SMART", settings="system=s")
    )

    assert told(tmp_path, app_dot_py=code) == {}


@pytest.mark.parametrize(
    "other",
    [
        'from groq import Groq\nMODEL = "llama-3.3-70b-versatile"\nclient = Groq()\n',
        'MODEL = "qwen2.5-7b-instruct"\nclient = OpenAI(base_url="http://localhost:1234/v1")\n',
        'MODEL = "qwen2.5-7b-instruct"\nclient = OpenAI(base_url=settings.url)\n',
        'MODEL = "gemini-2.5-flash"\nclient = OpenAI(base_url=settings.url)\n',
        'MODEL = os.getenv("MODEL", "my-own-model")\nclient = OpenAI(base_url=settings.url)\n',
        "client = Groq()\n",
    ],
)
def test_a_call_to_another_host_is_not_blamed_on_the_projects_model(tmp_path: Path, other: str) -> None:
    cloud = CHAT.format(model='"gpt-4o"', settings="seed=5")
    code = other + CHAT.format(model="MODEL", settings="stop=END")

    assert told(tmp_path, cloud_dot_py=cloud, other_dot_py=code) == {}


def test_a_model_on_bedrock_has_other_dates(tmp_path: Path) -> None:
    direct = CLAUDE.format(model='"claude-opus-4-5"', settings="system=s")
    bedrock = 'MODEL = "us.anthropic.claude-opus-4-5-20251101-v1:0"\n' + CLAUDE.format(
        model="MODEL", settings="temperature=0"
    )

    assert told(tmp_path, direct_dot_py=direct, bedrock_dot_py=bedrock) == {}


def test_an_open_host_counts_for_the_models_of_openai(tmp_path: Path) -> None:
    code = """\
PROVIDERS = {
    "openai": {"url": "https://api.openai.com/v1", "model": "gpt-4o"},
    "deepseek": {"url": "https://api.deepseek.com", "model": "deepseek-chat"},
}
provider = PROVIDERS[name]
client = OpenAI(base_url=provider["url"])
""" + CHAT.format(model='provider["model"]', settings="stop=END")

    assert told(tmp_path, app_dot_py=code) == {"gpt-6-luna": {"stop": ["app.py:7"]}}


def test_finds_the_model_in_a_table_that_a_loop_goes_through(tmp_path: Path) -> None:
    code = """\
PROVIDERS = [
    ("Groq", "https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b"),
    ("OpenAI", "https://api.openai.com/v1/chat/completions", "gpt-4o"),
]
for name, url, model in PROVIDERS:
    body = {"model": model, "messages": msgs}
    if name != "Groq":
        body["stop"] = ["END"]
    requests.post(url, headers={"Authorization": "Bearer x", "X-Title": "my-app"}, json=body)
"""

    assert told(tmp_path, app_dot_py=code) == {"gpt-6-luna": {"stop": ["app.py:8"]}}


@pytest.mark.parametrize("line_break", ["\f", "\u2028", "\x1c", "\r\n"])
def test_finds_the_model_on_its_own_line(tmp_path: Path, line_break: str) -> None:
    code = f'x = 1{line_break}\nMODEL = os.getenv(\n    "MODEL",\n    "gpt-4o",\n)\nOTHER = "gpt-5"\n'
    (tmp_path / "app.py").write_bytes((code + CHAT.format(model="MODEL", settings="stop=END")).encode())
    result = scan_path(tmp_path)

    (item,) = refused_settings(result.calls, result.in_code).refused
    line = code.replace("\r\n", "\n").count("\n") + 1
    assert (item.model, item.setting, item.places) == ("gpt-6-luna", "stop", [f"app.py:{line}"])


def test_messages_with_the_old_role_need_another_app(tmp_path: Path) -> None:
    code = """\
client.chat.completions.create(
    model="gpt-4o",
    messages=[q, {"role": "function", "name": "get_order", "content": result}],
)
"""
    (item,) = refused_in(tmp_path, app_dot_py=code)

    assert (item.model, item.setting, item.places) == ("gpt-6-luna", "role function", ["app.py:3"])
    assert item.fix is None and "the role `tool`" in (item.no_fix or "")


def test_claude_no_longer_goes_on_with_an_answer(tmp_path: Path) -> None:
    messages = '[{"role": "user", "content": q}, {"role": "assistant", "content": "{"}]'
    code = CLAUDE.format(model='"claude-opus-4-5"', settings="system=s").replace("msgs", messages)
    (item,) = refused_in(tmp_path, app_dot_py=code)

    assert (item.model, item.setting) == ("claude-opus-5-6", "assistant message at the end")
    assert item.fix is None and item.no_fix


@pytest.mark.parametrize(
    ("path", "text"),
    [
        (
            "a.php",
            "$body = ['model' => 'claude-opus-4-5', 'messages' => $m, 'tool_choice' => ['type' => 'any']];\n"
            "$http->post('https://api.anthropic.com/v1/messages', ['json' => $body]);\n",
        ),
        ("a.rb", 'client.messages.create(model: "claude-opus-4-5", messages: m, tool_choice: {type: :any})\n'),
        ("a.py", 'client.messages.create(model="claude-opus-4-5", messages=m, tool_choice=dict(type="any"))\n'),
        ("b.py", 'client.messages.create(model="claude-opus-4-5", messages=m, tool_choice=ToolChoiceAnyParam())\n'),
        (
            "a.go",
            "client.Messages.New(ctx, anthropic.MessageNewParams{Model: anthropic.ModelClaudeOpus4_5, Messages: m,"
            ' ToolChoice: anthropic.ToolChoiceUnionParam{OfTool: &anthropic.ToolChoiceToolParam{Name: "sort"}}})\n',
        ),
    ],
)
def test_knows_a_forced_tool_in_other_languages(tmp_path: Path, path: str, text: str) -> None:
    (tmp_path / path).write_text(text, encoding="utf-8")
    result = scan_path(tmp_path)

    assert [(item.model, item.setting) for item in refused_settings(result.calls, result.in_code).refused] == [
        ("claude-opus-5-6", "tool_choice that forces a tool")
    ]


def test_advice_is_as_short_as_possible(tmp_path: Path) -> None:
    """Without the penalty there is no need to switch the model's reasoning off."""
    settings = "presence_penalty=0.5, logit_bias=BIAS"
    found = refused_in(tmp_path, app_dot_py=CHAT.format(model='"gpt-4o"', settings=settings))

    assert [item.fix for item in found] == ["remove logit_bias", "remove presence_penalty"]


def scan_in(folder: Path, monkeypatch: pytest.MonkeyPatch, *options: str, **files: str) -> str:
    monkeypatch.chdir(folder)
    refused_in(folder, **files)
    return CliRunner().invoke(cli.app, ["scan", *options]).output


def test_says_how_many_calls_it_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fine = CHAT.format(model='"gpt-4o"', settings="seed=5")

    assert "Read the settings of 2 calls. None that the new model is known to refuse." in scan_in(
        tmp_path, monkeypatch, app_dot_py=fine * 2
    )


def test_names_the_calls_that_it_cannot_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two models in the project have different replacements, and the code doesn't say which one this call gets."""
    code = CHAT.format(model="settings.model", settings="stop=END")
    files = {"app_dot_py": code, "models_dot_yaml": "small: gpt-4o\nlarge: gpt-4-turbo\n"}

    output = scan_in(tmp_path, monkeypatch, **files)
    report = json.loads(scan_in(tmp_path, monkeypatch, "--json", **files))

    assert "The code leaves the model, the host or some settings of 1 call open: app.py:1" in output
    assert report["calls"] == {"read": 0, "open": ["app.py:1"]}


def test_names_the_calls_with_settings_from_elsewhere(tmp_path: Path) -> None:
    code = """\
def ask(msgs, **more):
    return client.chat.completions.create(model="gpt-4o", messages=msgs, stop=END, **more)

def ask_shortly(msgs):
    return client.chat.completions.create(model="gpt-4o", messages=msgs, max_tokens=5)
"""
    (tmp_path / "app.py").write_text(code, encoding="utf-8")
    (tmp_path / "fix.py").write_text('body.pop("max_tokens", None)\n', encoding="utf-8")
    result = scan_path(tmp_path)

    found = refused_settings(result.calls, result.in_code)
    assert [(item.setting, item.places) for item in found.refused] == [
        ("max_tokens", ["app.py:5"]),
        ("stop", ["app.py:2"]),
    ]
    assert (found.read, found.open) == (1, ["app.py:2"])


def test_says_if_it_found_no_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence would look as if all were well."""
    output = scan_in(tmp_path, monkeypatch, app_dot_py='llm = ChatOpenAI(model="gpt-4o", temperature=0)\n')

    assert "No call found whose settings shiftlock can read" in output
    assert "None that the new model" not in output


def test_says_nothing_about_calls_without_a_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "No call found" not in scan_in(tmp_path, monkeypatch, app_dot_py="x = 1\n")
