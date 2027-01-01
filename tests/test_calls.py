"""Reading the requests to a chat model out of source code, without running it."""

import time

import pytest

from shiftlock.calls import UNKNOWN, Call, calls_in

PYTHON_CALL = """\
import openai
client = openai.OpenAI()

def ask(question):
    return client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        temperature=0.2,
        max_tokens=LIMIT,
    )
"""


def only(path: str, text: str) -> Call:
    (call,) = calls_in(path, text)
    return call


def values(path: str, text: str) -> dict[str, object]:
    return {name: setting.value for name, setting in only(path, text).settings.items()}


def test_reads_a_call_with_the_line_of_every_setting() -> None:
    call = only("app.py", PYTHON_CALL)

    assert (call.path, call.provider, call.model, call.model_line) == ("app.py", "openai", "MODEL", 6)
    assert {name: (setting.line, setting.value) for name, setting in call.settings.items()} == {
        "temperature": (8, 0.2),
        "max_tokens": (9, UNKNOWN),
    }


@pytest.mark.parametrize(
    ("path", "text"),
    [
        (
            "a.ts",
            "const r = await openai.chat.completions.create({ model: 'gpt-4o', messages: [{ role: 'user', content: q }]"
            ", temperature: 0.2, max_tokens: 99 });",
        ),
        (
            "a.mjs",
            "await fetch('https://api.openai.com/v1/chat/completions', { method: 'POST', body: JSON.stringify({"
            " model: MODEL, messages, temperature: 0.2, max_tokens: 99 }) });",
        ),
        (
            "a.py",
            'URL = "https://api.openai.com/v1/chat/completions"\n'
            'payload = {"model": MODEL, "messages": messages, "temperature": 0.2, "max_tokens": 99}\n',
        ),
        (
            "a.py",
            'requests.post("https://api.openai.com/v1/chat/completions", headers=h, json={"model": m,'
            ' "messages": [{"role": "user", "content": "hi"}], "temperature": 0.2, "max_tokens": 99})',
        ),
        (
            "a.py",
            "params = dict(model=m, messages=msgs, temperature=0.2, max_tokens=99)\n"
            "client.chat.completions.create(**params)\n",
        ),
        ("a.py", "openai.ChatCompletion.create(model=m, messages=msgs, temperature=0.2, max_tokens=99)"),
        ("a.py", "client.beta.chat.completions.parse(model=m, messages=msgs, temperature=0.2, max_tokens=99)"),
        (
            "a.go",
            'url := "https://api.openai.com/v1/chat/completions"\n'
            "req := ChatRequest{Model: c.model, Messages: msgs, Temperature: 0.2, MaxTokens: 99}\n",
        ),
        (
            "a.php",
            "$body = ['model' => 'gpt-4o', 'messages' => $messages, 'temperature' => 0.2, 'max_tokens' => 99];\n"
            "curl_init('https://api.openai.com/v1/chat/completions');",
        ),
        (
            "job.yml",
            "run: |\n  python - <<'EOF'\n  client.chat.completions.create(\n      model='gpt-4o', messages=m,\n"
            "      temperature=0.2, max_tokens=99)\n  EOF\n",
        ),
        (
            "job.sh",
            "curl https://api.openai.com/v1/chat/completions -d '{\n"
            '  "model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}],\n'
            '  "temperature": 0.2, "max_tokens": 99\n}\'\n',
        ),
    ],
)
def test_knows_the_usual_ways_to_send_a_request(path: str, text: str) -> None:
    assert only(path, text).provider == "openai"
    assert values(path, text) == {"temperature": 0.2, "max_tokens": 99}


def test_knows_claude_calls() -> None:
    call = only(
        "a.py",
        "client.messages.create(model=m, system=s, messages=msgs, max_tokens=500, top_k=5,"
        ' tool_choice={"type": "tool", "name": "sort"})',
    )

    assert call.provider == "anthropic"
    assert {name: setting.value for name, setting in call.settings.items()} == {
        "max_tokens": 500,
        "top_k": 5,
        "tool_choice": '{"type": "tool", "name": "sort"}',
    }


@pytest.mark.parametrize(
    ("value", "read"),
    [
        ("0", 0),
        ("1.0", 1),
        ("-0.5", -0.5),
        ("True", True),
        ("false", False),
        ('"none"', "none"),
        ("'low'", "low"),
        ("0.2 if strict else 1", UNKNOWN),
        ("settings.temperature", UNKNOWN),
        ("Some(0.2)", UNKNOWN),
    ],
)
def test_reads_a_value_only_if_it_stands_there(value: str, read: object) -> None:
    text = f"client.chat.completions.create(model=m, messages=msgs, temperature={value})"

    assert values("a.py", text) == {"temperature": read}


@pytest.mark.parametrize(
    "value", ["None", "null", "nil", "undefined", "[]", "{}", "NOT_GIVEN", "openai.NOT_GIVEN", "omit"]
)
def test_a_setting_without_a_value_is_not_sent(value: str) -> None:
    assert values("a.py", f"client.chat.completions.create(model=m, messages=msgs, tools={value})") == {}


def test_names_without_a_value_are_settings_in_javascript() -> None:
    text = "openai.chat.completions.create({ model, messages, temperature, max_tokens });"

    assert values("a.js", text) == {"temperature": UNKNOWN, "max_tokens": UNKNOWN}


def test_only_the_settings_of_the_request_itself_count() -> None:
    text = """\
client.chat.completions.create(
    model=m,
    messages=[{"role": "user", "content": "max_tokens=5", "stop": 1}],
    # temperature=0.2,
    response_format={"type": "json_schema", "json_schema": {"schema": {"properties": {
        "temperature": {"type": "number"}, "stop": {"type": "string"}}}}},
)
"""

    assert values("weather.py", text) == {}


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.py", "def ask(model, messages, temperature=0.7, max_tokens=500):\n"),
        ("a.py", "async def ask(model: str, messages: list, temperature: float = 0.7) -> str:\n"),
        ("a.js", "async function ask({ model, messages, temperature = 0.7 }) {\n"),
        ("a.js", "const ask = async ({ model, messages, temperature = 0.7 }) => {\n"),
        ("a.js", "class Chat { async ask({ model, messages, temperature = 0.7 }) { } }\n"),
        ("a.ts", "interface Request { model: string; messages: Message[]; temperature: number }\n"),
        ("a.ts", "type Request = { model?: string, messages: Message[], temperature?: number };\n"),
        ("a.ts", "const { model, messages, temperature } = request.body;\n"),
        ("a.rs", "struct Request { model: String, messages: Vec<Message>, temperature: f32 }\n"),
        ("a.py", "answer = ask_with_retries(model=m, messages=msgs, temperature=0.7)\n"),
    ],
)
def test_definitions_and_calls_to_the_users_own_functions_are_no_requests(path: str, text: str) -> None:
    sends = 'URL = "https://api.openai.com/v1/chat/completions"\n'

    assert calls_in(path, sends + text) == []


def test_needs_a_sign_that_the_request_goes_to_openai_or_anthropic() -> None:
    record = 'save({"model": m, "messages": msgs, "temperature": 0.7})\n'

    assert calls_in("a.py", record) == []
    assert only("a.py", record + "client.chat.completions.create(**request)").provider == "openai"
    assert only("a.py", record + 'post("https://api.anthropic.com/v1/messages")').provider == "anthropic"


def test_says_nothing_if_a_file_talks_to_both() -> None:
    """Then a bare dictionary could be for either. A call through a library still says where it goes."""
    request = "request = {'model': m, 'messages': msgs, 'temperature': 0.7}\n"
    both = "client.chat.completions.create(model=a, messages=b, stop='x')\nclaude.messages.create(**request)\n"

    (call,) = calls_in("a.py", request + both)

    assert (call.provider, list(call.settings)) == ("openai", ["stop"])


@pytest.mark.parametrize(
    "address", ["https://openrouter.ai/api/v1", "https://api.groq.com/openai/v1", "http://localhost:11434/v1"]
)
def test_leaves_out_files_that_talk_to_another_host(address: str) -> None:
    client = f'client = OpenAI(base_url="{address}")\n'

    assert calls_in("app.py", client + PYTHON_CALL) == []
    assert len(calls_in("app.py", client + 'default = "https://api.openai.com/v1"\n' + PYTHON_CALL)) == 1


def test_the_nearest_address_says_where_a_request_goes() -> None:
    """Small apps often try a second host if the first one fails, in the same file."""
    text = """\
async function first(model) {
  return fetch("https://api.groq.com/openai/v1/chat/completions", {
    body: JSON.stringify({ model, messages, stop: "A" }),
  });
}

async function second(model) {
  return fetch("https://api.openai.com/v1/chat/completions", {
    body: JSON.stringify({ model, messages, stop: "B" }),
  });
}
"""

    assert values("a.js", text) == {"stop": "B"}


def test_an_address_close_by_helps_if_a_file_talks_to_both() -> None:
    text = """\
const ask = {
  openai: () => post("https://api.openai.com/v1/chat/completions", { model, messages, stop: "A" }),
  claude: () => post("https://api.anthropic.com/v1/messages", { model, messages, stop: "B" }),
  sonar: () => post("https://api.perplexity.ai/chat/completions", { model, messages, stop: "C" }),
};
"""

    assert [(call.provider, call.settings["stop"].value) for call in calls_in("a.js", text)] == [
        ("openai", "A"),
        ("anthropic", "B"),
    ]


def test_an_address_far_away_does_not_help_if_a_file_talks_to_both() -> None:
    addresses = 'A = "https://api.openai.com/v1/chat/completions"\nB = "https://api.anthropic.com/v1/messages"\n'

    assert calls_in("a.py", addresses + "x = 1\n" * 1000 + "body = {'model': m, 'messages': msgs, 'stop': 'A'}\n") == []


@pytest.mark.parametrize(
    ("addresses", "found"),
    [
        ('OPENAI = "https://api.openai.com/v1"\nGEMINI = "https://generativelanguage.googleapis.com/v1beta"\n', 1),
        ('GEMINI = "https://generativelanguage.googleapis.com/v1beta"\nGROQ = "https://api.groq.com/openai/v1"\n', 0),
    ],
)
def test_which_address_far_away_is_last_says_nothing(addresses: str, found: int) -> None:
    request = "post(f'{OPENAI}/chat/completions', json={'model': m, 'messages': msgs})\n"

    assert len(calls_in("a.py", addresses + "x = 1\n" * 1000 + request)) == found


def test_an_address_counts_where_its_constant_is_used() -> None:
    far = "x = 1\n" * 1000
    text = (
        'OPENAI = os.environ.get("OPENAI_URL") or "https://api.openai.com/v1"\n'
        'DEEPSEEK: str = "https://api.deepseek.com"\n'
        + far
        + "post(DEEPSEEK + '/chat/completions', json={'model': m, 'messages': msgs, 'stop': 'A'})\n"
        + far
        + "post(f'{OPENAI}/chat/completions', json={'model': m, 'messages': msgs, 'stop': 'B'})\n"
    )

    assert [call.settings["stop"].value for call in calls_in("a.py", text)] == ["B"]


def test_a_constant_with_two_addresses_says_nothing() -> None:
    addresses = 'URL = "https://api.groq.com/openai/v1"\nif large:\n    URL = "https://api.openai.com/v1"\n'
    request = "post(f'{URL}/chat/completions', json={'model': m, 'messages': msgs})\n"

    assert len(calls_in("a.py", addresses + "x = 1\n" * 1000 + request)) == 1


def test_a_news_feed_is_not_a_host() -> None:
    feed = 'FEED = "https://huggingface.co/blog/feed.xml"\n'

    assert len(calls_in("a.py", feed + "post(f'{BASE}/chat/completions', json={'model': m, 'messages': msgs})")) == 1


def test_leaves_out_azure() -> None:
    client = "client = AzureOpenAI(api_version=VERSION)\n"

    assert calls_in("app.py", client + "client.chat.completions.create(model=NAME, messages=msgs, stop='.')") == []


def test_a_library_without_another_address_goes_to_its_own_host() -> None:
    gemini = 'URL = "https://generativelanguage.googleapis.com/v1beta/models"\n'

    assert len(calls_in("app.py", gemini + PYTHON_CALL)) == 1


def test_a_stray_bracket_does_not_hide_the_rest_of_the_file() -> None:
    text = (
        "const open = text.match(/\\{/); const quote = /[\"']/; // it's {\n"
        "openai.chat.completions.create({ model: 'gpt-4o', messages, stop: 'END' });\n"
    )

    assert values("a.js", text) == {"stop": "END"}


def test_comments_count_for_nothing() -> None:
    text = """\
openai.chat.completions.create({
  model /* the cheap one */, // it's fine
  messages, /* temperature: 0.2, { */
  stop: "//", // "
});
"""

    assert values("a.js", text) == {"stop": "//"}


@pytest.mark.parametrize("path", ["a.js", "a.py"])
@pytest.mark.parametrize(
    "piece", ["a /* b\n", "x '''\n", "`\n", "([{", "\"'", "model", "       ", "{ model, ", "//\n", "/*/"]
)
def test_strange_files_take_no_time(path: str, piece: str) -> None:
    text = PYTHON_CALL + piece * (100_000 // len(piece))

    started = time.perf_counter()
    found = calls_in(path, text)

    assert time.perf_counter() - started < 5  # usually far below one second
    assert [call.provider for call in found] == ["openai"]


def test_a_file_full_of_recorded_requests_takes_no_time() -> None:
    request = '{"url": "https://api.openai.com/v1/chat/completions", "body": {"model": "gpt-4o", "messages": []}}\n'

    started = time.perf_counter()
    found = calls_in("log.json", request * 8000)

    assert time.perf_counter() - started < 10  # about two seconds
    assert len(found) == 8000
