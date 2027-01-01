"""Reading the requests to a chat model out of source code, without running it."""

import time

import pytest

from shiftlock.calls import UNKNOWN, Call, Piece, calls_in

OPENAI = "https://api.openai.com/v1/chat/completions"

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

    assert (call.path, call.provider, call.models) == ("app.py", "openai", [Piece("MODEL", 6)])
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
    record = 'record = {"model": m, "messages": msgs, "temperature": 0.7}\n'

    assert calls_in("a.py", record) == []
    assert only("a.py", record + "client.chat.completions.create(**request)").provider == "openai"
    assert only("a.py", record + 'post("https://api.anthropic.com/v1/messages")').provider == "anthropic"


@pytest.mark.parametrize(
    ("way", "provider"),
    [
        ("claude.messages.create(**request)", "anthropic"),
        ("client.chat.completions.create(**request)", "openai"),
        ("self.send(request)", None),
    ],
)
def test_a_request_goes_where_the_code_uses_it(way: str, provider: str | None) -> None:
    """If a file talks to both and doesn't show the way, a dictionary could be for either."""
    request = "request = {'model': m, 'messages': msgs, 'temperature': 0.7}\n"
    both = (
        "client.chat.completions.create(model=a, messages=b, stop='x')\nclaude.messages.create(model=a, messages=b)\n"
    )

    found = calls_in("a.py", f"{request}{way}\n{both}")

    assert [(call.provider, list(call.settings)) for call in found] == [
        (provider, ["temperature"]),
        ("openai", ["stop"]),
        ("anthropic", []),
    ]


@pytest.mark.parametrize(
    "address",
    [
        "https://openrouter.ai/api/v1/chat/completions",
        "https://api.groq.com/openai/v1/chat/completions",
        "http://localhost:11434/v1/chat/completions",
        "/api/chat",
    ],
)
def test_leaves_out_requests_to_another_host(address: str) -> None:
    there, here = (f"requests.post('{url}', json={{'model': m, 'messages': msgs}})\n" for url in (address, OPENAI))

    assert calls_in("app.py", there + "URL = 'https://api.openai.com/v1/chat/completions'") == []
    assert len(calls_in("app.py", there + here)) == 1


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


def test_two_addresses_without_a_way_to_them_leave_the_host_open() -> None:
    addresses = 'A = "https://api.openai.com/v1/chat/completions"\nB = "https://api.anthropic.com/v1/messages"\n'

    assert only("a.py", addresses + "body = {'model': m, 'messages': msgs, 'stop': 'A'}\n").provider is None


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


@pytest.mark.parametrize(
    ("path", "call"),
    [
        ("log.json", '{"url": "/v1/chat/completions", "custom_id": 1, "body": {"model": "a", "messages": []}}\n'),
        ("log.json", f'{{"url": "{OPENAI}", "body": {{"model": "a", "messages": [{{"role": "function"}}]}}}}\n'),
        ("tests.py", "client.chat.completions.create(model=m, messages=x, max_tokens=5)\n"),
        ("tests.py", "client.chat.completions.create(model=m, messages=[{'role': 'function'}, *x])\n"),
    ],
)
def test_a_file_full_of_requests_takes_no_time(path: str, call: str) -> None:
    started = time.perf_counter()
    found = calls_in(path, call * 8000)

    assert time.perf_counter() - started < 15  # about two seconds
    assert len(found) == 8000


@pytest.mark.parametrize("size", [6, 400])
def test_names_that_stand_for_many_names_take_no_time(size: int) -> None:
    """Each of them leads to three others, and in the end to one of the first ones again."""
    names = "".join(
        f"n{number} = {{'a': n{(number + 1) % size}.b, 'b': [n{(number + 2) % size}.a, n{(number + 3) % size}.c]}}\n"
        for number in range(size)
    )

    started = time.perf_counter()
    only("a.py", names + "client = make(n0.a)\nclient.chat.completions.create(model=n1.a, messages=n2.b)\n")

    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("a.py", "b%d = {'model': m, 'messages': q}\nb%d['stop'] = 'A'\nclient.chat.completions.create(**b%d)\n"),
        ("a.py", "b = {'model': m, 'messages': q}\nclient.chat.completions.create(**b)  # %d %d %d\n"),
        ("a.py", "if c%d:\n    b = {'model': m, 'messages': q}  # %d %d\n"),
        ("a.js", "if (c%d) {\n  b = { model, messages }; // %d\n} else if (d%d) {\n  b = { model, messages };\n}\n"),
        ("a.py", "a%d = {**a%d, **a%d}\n"),
        ("a.py", "self.make(a%d.b(c%d), d%d=self.e)\n"),
    ],
)
def test_many_names_take_no_time(path: str, line: str) -> None:
    text = PYTHON_CALL + "".join(line % (number + 1, number, number) for number in range(2000))

    started = time.perf_counter()
    calls_in(path, text + "client.chat.completions.create(model=m, messages=q, **b, **a2000)\n")

    assert time.perf_counter() - started < 15  # about two seconds


@pytest.mark.parametrize("word", ["a", "a:", "for", "a !=", "b not in", "del a", "role", "}", "ref'", "ask(", "<<A"])
@pytest.mark.parametrize("sign", [" ", "\n", "a", ".", "'", "("])
def test_long_runs_take_no_time(word: str, sign: str) -> None:
    started = time.perf_counter()
    calls_in("a.py", PYTHON_CALL + word + sign * 30_000 + " x = 1\n")

    assert time.perf_counter() - started < 5


def test_a_name_with_thousands_of_dots_takes_no_time() -> None:
    started = time.perf_counter()
    only("a.py", "a." * 3000 + "chat.completions.create(model=m, messages=q)\n")

    assert time.perf_counter() - started < 5


def test_a_file_without_a_statement() -> None:
    text = f'[\n{{"url": "{OPENAI}", "body": {{"messages": [], a = 5,\n"model": a}}}}\n]'

    assert len(calls_in("log.json", text)) == 1


def test_a_file_that_ends_behind_a_name() -> None:
    text = f'post("{OPENAI}", json={{"model": model, "messages": messages}})\nmodel = '

    assert len(calls_in("a.py", text)) == 1


def test_a_very_long_number_takes_no_time() -> None:
    started = time.perf_counter()
    only("a.py", PYTHON_CALL.replace("max_tokens=LIMIT", "max_tokens=" + "1" * 50_000 + "x"))

    assert time.perf_counter() - started < 5


NAMES = {"temperature": 0.2, "max_tokens": 99}


@pytest.mark.parametrize(
    ("path", "text"),
    [
        (
            "a.rb",
            "client.chat(\n  parameters: {\n"
            "    model: 'gpt-4o', messages: msgs, temperature: 0.2, max_tokens: 99\n  }\n)",
        ),
        (
            "a.php",
            "$client->chat()->create("
            "['model' => 'gpt-4o', 'messages' => $m, 'temperature' => 0.2, 'max_tokens' => 99]);",
        ),
        (
            "b.php",
            "OpenAI::chat()->createStreamed([\n  'model' => $model, 'messages' => $m, 'temperature' => 0.2,"
            " 'max_tokens' => 99,\n]);",
        ),
        (
            "a.go",
            "client.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{\n  Model: openai.ChatModelGPT4o,"
            " Messages: msgs,\n  Temperature: openai.Float(0.2), MaxTokens: openai.Int(99),\n})",
        ),
        (
            "b.go",
            "params := openai.ChatCompletionNewParams{Model: m, Messages: msgs, Temperature: openai.Float(0.2),"
            " MaxTokens: openai.Int(99)}\nclient.Chat.Completions.NewStreaming(ctx, params)",
        ),
        (
            "c.go",
            "resp, err := client.CreateChatCompletion(ctx, openai.ChatCompletionRequest{\n  Model: openai.GPT4oMini,"
            " Messages: msgs, Temperature: 0.2, MaxTokens: 99,\n})",
        ),
        (
            "a.py",
            "await asyncio.to_thread(\n    client.chat.completions.create, model=m, messages=msgs, temperature=0.2,"
            " max_tokens=99\n)",
        ),
        (
            "b.py",
            "ask = functools.partial(client.chat.completions.create, model=m, messages=msgs, temperature=0.2,"
            " max_tokens=99)",
        ),
        (
            "c.py",
            "answer = (\n    client.chat.completions\n"
            "    .create(model=m, messages=msgs, temperature=0.2, max_tokens=99)"
            "\n)",
        ),
        (
            "a.sh",
            f'curl {OPENAI} -d "{{\\"model\\": \\"gpt-4o\\", \\"messages\\": [{{\\"role\\": \\"user\\",'
            ' \\"content\\": \\"$1\\"}], \\"temperature\\": 0.2, \\"max_tokens\\": 99}"\n',
        ),
        (
            "b.sh",
            f'curl {OPENAI} -d \'{{"model": "gpt-4o", "messages": [{{"role": "user", "content": "\'"$1"\'"}}],'
            ' "temperature": 0.2, "max_tokens": 99}\' -H \'Content-Type: application/json\'\n',
        ),
        (
            "c.sh",
            'BODY=$(jq -n --arg text "$1" \'{model: "gpt-4o", messages: [{role: "user", content: $text}],'
            f' temperature: 0.2, max_tokens: 99}}\')\ncurl {OPENAI} -d "$BODY"\n',
        ),
        (
            "Makefile",
            f"ping:\n\tcurl {OPENAI}"
            ' -d \'{"model": "gpt-4o", "messages": [], "temperature": 0.2, "max_tokens": 99}\'\n',
        ),
        (
            "d.go",
            'body := []byte(`{"model": "gpt-4o", "messages": [], "temperature": 0.2, "max_tokens": 99}`)\n'
            f'http.Post("{OPENAI}", "application/json", bytes.NewReader(body))\n',
        ),
        (
            "Ask.java",
            'String body = """\n'
            '    {"model": "gpt-4o", "messages": [], "temperature": 0.2, "max_tokens": 99}\n    """;\n'
            f'HttpRequest.newBuilder(URI.create("{OPENAI}")).POST(BodyPublishers.ofString(body)).build();\n',
        ),
        (
            "Ask.cs",
            'var body = new Dictionary<string, object> { ["model"] = "gpt-4o", ["messages"] = messages,'
            f' ["temperature"] = 0.2, ["max_tokens"] = 99 }};\nawait http.PostAsJsonAsync("{OPENAI}", body);\n',
        ),
    ],
)
def test_knows_more_libraries_and_spellings(path: str, text: str) -> None:
    assert only(path, text).provider == "openai"
    assert values(path, text) == NAMES


@pytest.mark.parametrize(
    ("path", "text"),
    [
        (
            "a.go",
            "client.Messages.New(ctx, anthropic.MessageNewParams{\n  Model: anthropic.ModelClaudeOpus4_5,"
            " Messages: msgs, MaxTokens: 99, Temperature: anthropic.Float(0.2),\n})",
        ),
        ("a.php", "$client->messages->create(maxTokens: 99, messages: $m, model: $model, temperature: 0.2);"),
        ("a.rb", "anthropic.messages.create(model: m, messages: msgs, max_tokens: 99, temperature: 0.2)"),
        (
            "a.py",
            "client.messages.batches.create(requests=[\n    Request(custom_id='1', params="
            "MessageCreateParamsNonStreaming(\n"
            "        model=m, messages=msgs, max_tokens=99, temperature=0.2,\n    )),\n])",
        ),
        (
            "a.ts",
            "await anthropic.messages.batches.create({ requests: [{ custom_id: '1', params: {\n"
            "  model, messages, max_tokens: 99, temperature: 0.2 } }] });",
        ),
    ],
)
def test_knows_the_libraries_of_anthropic(path: str, text: str) -> None:
    assert only(path, text).provider == "anthropic"
    assert values(path, text) == NAMES


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.ts", "const { model, messages, temperature }: ChatRequest = await request.json();\n"),
        ("a.js", "const { body: { model, messages, temperature } } = request;\n"),
        ("a.ts", 'interface Request { model: "gpt-4o" | "gpt-4o-mini"; messages: Message[]; temperature: number }\n'),
        ("a.ts", 'export type Request = {\n  model: Model["id"]; messages: Message[]; temperature?: number };\n'),
        ("a.ts", "const Body = z.object({ model: z.enum(NAMES), messages: z.array(Msg), temperature: z.number() });\n"),
        (
            "a.json",
            '{"properties": {"model": {"type": "string"}, "messages": {"type": "array"}, "stop": {"type": "a"}}}\n',
        ),
        ("a.rs", "pub struct Request<'a> { model: &'a str, messages: Vec<Message>, temperature: f32 }\n"),
        ("a.go", "type Request struct {\n  Model string; Messages []Message; Temperature float32 }\n"),
        ("a.ts", "logger.info('asking', { model, messages, temperature });\n"),
        ("a.js", 'import { model, messages, tools } from "./prompt.js";\n'),
        ("a.ts", 'import type { model, messages, tools } from "./prompt";\n'),
        ("a.ts", "const answer = await chat({ model: m, messages, maxTokens: 20, temperature: 0 });\n"),
        ("a.ts", "const { text } = await generateText({ model: openai(m), messages, temperature: 0 });\n"),
        ("a.py", "answer = chat({'model': m, 'messages': msgs, 'temperature': 0})\n"),
    ],
)
def test_types_schemas_logs_and_the_users_own_functions_are_no_requests(path: str, text: str) -> None:
    sends = f'const URL = "{OPENAI}";\n' if path != "a.py" else f'URL = "{OPENAI}"\n'

    assert calls_in(path, sends + text) == []


def test_an_object_that_the_users_own_function_takes_apart_is_no_request() -> None:
    """`maxTokens` is the word of this function. What it sends stands in its own call."""
    text = """\
const chat = async ({ model, messages, maxTokens }: Options) =>
  openai.chat.completions.create({ model, messages, max_completion_tokens: maxTokens, reasoning_effort: "none" });
export const label = (text) => chat({ model: "gpt-4o", messages: [text], maxTokens: 20, temperature: 0 });
"""

    assert values("a.ts", text) == {"reasoning_effort": "none"}


@pytest.mark.parametrize(
    "text",
    [
        "return { model: m, messages, stop: 'A' };\n",
        "const body = { model: m, messages, stop: 'A' };\n",
        "const body: Body = { model: m, messages, stop: 'A' };\n",
        "const build = (messages) => ({ model: m, messages, stop: 'A' });\n",
        "export const body = { model: m, messages, stop: 'A' };\n",
        "await axios.post(URL, { model: m, messages, stop: 'A' });\n",
        "await send(URL, { method: 'POST', body: { model: m, messages, stop: 'A' } });\n",
        "const body = JSON.stringify({ model: m, messages, stop: 'A' });\n",
    ],
)
def test_a_body_that_the_code_puts_together_is_a_request(text: str) -> None:
    assert values("a.ts", f'const URL = "{OPENAI}";\n' + text) == {"stop": "A"}


def test_javascript_sends_only_the_names_of_the_api() -> None:
    """maxTokens is the word of some library. OpenAI's API doesn't know it."""
    assert values("a.ts", "openai.chat.completions.create({ model, messages, maxTokens: 5, stop: 'A' });") == {
        "stop": "A"
    }


GPT = 'client.chat.completions.create(model="gpt-4o", messages=msgs, stop="A")\n'


@pytest.mark.parametrize(
    "client",
    [
        "client = Groq()",
        "client = AsyncGroq(api_key=KEY)",
        "client = AzureOpenAI()",
        'client = OpenAI(base_url="http://localhost:1234/v1")',
        'client = OpenAI(base_url="https://llm.example.com/v1")',
        'BASE = "https://openrouter.ai/api/v1"\nclient = OpenAI(api_key=KEY, base_url=BASE)',
        'def connect():\n    return OpenAI(base_url="https://api.deepseek.com")\nclient = connect()',
        'client = wrap(OpenAI(base_url="https://api.deepseek.com"))',
        'openai.api_base = "https://openrouter.ai/api/v1"',
        'openai.base_url = "https://openrouter.ai/api/v1/"',
        'client = OpenAI(base_url=os.getenv("URL", "https://api.deepseek.com"))',
        "from g4f.client import Client\ndef connect():\n    return Client()\nclient = connect()",
        "from app.groq_client import (\n    client,\n    other,\n)",
        "from lib.ai import deepseek as client",
    ],
)
def test_leaves_out_clients_of_other_hosts(client: str) -> None:
    assert calls_in("a.py", f"{client}\n{GPT}") == []


@pytest.mark.parametrize(
    "line",
    [
        'import { client } from "./openrouter.js";',
        'import client, { other } from "@/lib/groq";',
        'const { client } = require("../deepseek");',
        'const client = require("./groq-client");',
    ],
)
def test_leaves_out_clients_from_files_named_after_other_hosts(line: str) -> None:
    text = f"{line}\nclient.chat.completions.create({{ model, messages, stop: 'A' }});\n"

    assert calls_in("a.ts", text) == []


@pytest.mark.parametrize(
    "client",
    [
        "client = OpenAI()",
        "client = openai.AsyncOpenAI(api_key=KEY, timeout=20)",
        'client = OpenAI(base_url="https://api.openai.com/v1")',
        'client = OpenAI(base_url=os.getenv("OPENAI_URL", "https://api.openai.com/v1"))',
        "client = OpenAI(base_url=None)",
        "client = instructor.from_openai(OpenAI())",
        'client = OpenAI()\nother = OpenAI(base_url="https://api.deepseek.com")',
        'other = Groq()\nclient = OpenAI()\nSITE = "http://localhost:3000"',
        "from .ai import client",
        "from .google_sheets import rows\nfrom .ai import client",
        "from openai import AzureOpenAI, OpenAI\nclient = OpenAI()",
        "from azure.helpers import OpenAI, KEY\nfrom openai import OpenAI\nclient = OpenAI(api_key=KEY)",
    ],
)
def test_knows_clients_of_openai(client: str) -> None:
    assert only("a.py", f"{client}\n{GPT}").provider == "openai"


def test_an_address_that_comes_from_outside_is_open() -> None:
    assert only("a.py", f"client = OpenAI(base_url=settings.url)\n{GPT}").provider is None


def test_each_function_has_its_own_client_and_address() -> None:
    text = """\
def ask_openai(msgs):
    client = OpenAI()
    return client.chat.completions.create(model=m, messages=msgs, stop="A")

def ask_deepseek(msgs):
    client = OpenAI(base_url="https://api.deepseek.com")
    return client.chat.completions.create(model=m, messages=msgs, stop="B")

def post_to_deepseek(msgs):
    url = "https://api.deepseek.com/chat/completions"
    payload = {"model": m, "messages": msgs, "stop": "C"}
    return requests.post(url, json=payload)

def post_to_openai(
    msgs,
):
    payload = {
        "model": m, "messages": msgs, "stop": "D",
        "user": \"\"\"
a text that starts at the left edge
\"\"\",
    }
    return requests.post("https://api.openai.com/v1/chat/completions", json=payload)
"""

    assert [call.settings["stop"].value for call in calls_in("a.py", text)] == ["A", "D"]


def test_each_branch_has_its_own_address() -> None:
    text = """\
def ask(provider, msgs):
    if provider == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {"model": m, "messages": msgs, "stop": "A"}
    else:
        url = "https://api.openai.com/v1/chat/completions"
        payload = {"model": m, "messages": msgs, "stop": "B"}
    return requests.post(url, json=payload)
"""

    assert [call.settings["stop"].value for call in calls_in("a.py", text)] == ["B"]


def test_a_request_keeps_the_address_of_its_branch() -> None:
    """Also if a loop sends it, which stands as deep in the code as the branches."""
    text = """\
def ask(key, msgs):
    if key:
        url = "https://models.github.ai/inference/chat/completions"
        body = json.dumps({"model": m, "messages": msgs, "stop": "A"})
    else:
        url = "https://api.openai.com/v1/chat/completions"
        body = json.dumps({"model": m, "messages": msgs, "stop": "B"})
    for attempt in range(3):
        requests.post(url, data=body)
"""

    assert [call.settings["stop"].value for call in calls_in("a.py", text)] == ["B"]


@pytest.mark.parametrize(
    ("adds", "provider"),
    [
        ('options["base_url"] = "https://api.deepseek.com"', None),
        ('if name in BASES:\n    options["base_url"] = "https://api.deepseek.com"', "open"),
        ('if name in BASES:\n    options["base_url"] = BASES[name]', "open"),
        ('options["base_url"] = "https://api.openai.com/v1"', "openai"),
        ('options["timeout"] = 5', "openai"),
    ],
)
def test_a_client_can_get_its_address_later(adds: str, provider: str | None) -> None:
    client = f'options = {{"api_key": key}}\n{adds}\nclient = OpenAI(**options)\n'

    found = [call.provider or "open" for call in calls_in("a.py", client + GPT)]
    assert found == ([provider] if provider else [])


@pytest.mark.parametrize(
    ("name", "is_ours"),
    [
        ("DeepSeekProvider", False),
        ("ask_groq", False),
        ("OpenAIProvider", True),
        ("openai_or_groq", True),
        ("Chat", True),
    ],
)
@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.py", "class NAME:\n    def ask(self, m):\n        return self.CALL(model=self.model, messages=m)\n"),
        ("b.py", "def NAME(client, m):\n    return CALL(model=MODEL, messages=m)\n"),
        ("a.ts", "class NAME {\n  ask(messages) {\n    return this.CALL({ model: this.model, messages });\n  }\n}\n"),
        ("b.ts", "const NAME = async (client, messages) => {\n  return CALL({ model, messages });\n};\n"),
        (
            "c.py",
            f"def NAME(url, m):\n    requests.post(url, json={{'model': MODEL, 'messages': m}})\n\nA = '{OPENAI}'\n",
        ),
    ],
)
def test_the_name_around_a_call_can_say_who_gets_it(path: str, text: str, name: str, is_ours: bool) -> None:
    code = text.replace("NAME", name).replace("CALL", "client.chat.completions.create")

    assert [call.provider for call in calls_in(path, code)] == ["openai"] * is_ours


def test_an_address_says_more_than_the_name_around_it() -> None:
    client = 'client = OpenAI(base_url="https://api.openai.com/v1")'
    text = f"def ask_groq_first(m):\n    {client}\n    return client.chat.completions.create(model=MODEL, messages=m)\n"

    assert only("a.py", text).provider == "openai"


def test_a_table_of_providers_leaves_the_host_open() -> None:
    """Whichever of them stands last."""
    rows = [
        'openai: { url: "https://api.openai.com/v1", model: "gpt-4o" },\n',
        'deepseek: { url: "https://api.deepseek.com", model: "deepseek-chat" },\n',
    ]
    call = """\
const ask = (provider, messages) => {
  const client = new OpenAI({ baseURL: PROVIDERS[provider].url });
  return client.chat.completions.create({ model: PROVIDERS[provider].model, messages, stop: "A" });
};
"""

    for table in (rows, rows[::-1]):
        found = only("a.ts", "const PROVIDERS = {\n" + "".join(table) + "};\n" + call)
        assert found.provider is None
        assert '"gpt-4o"' in [piece.text for piece in found.models]


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.py", 'MODEL = "gpt-4o"\nclient.chat.completions.create(model=MODEL, messages=m)'),
        ("a.py", 'def ask(m, model="gpt-4o"):\n    return client.chat.completions.create(model=model, messages=m)'),
        (
            "a.py",
            'class A:\n  def __init__(self, name="gpt-4o"):\n    self.name = name\n\n  def ask(self, m):\n'
            "    return client.chat.completions.create(model=self.name, messages=m)",
        ),
        ("a.py", 'MODELS = {"fast": "gpt-4o"}\nclient.chat.completions.create(model=MODELS["fast"], messages=m)'),
        (
            "a.py",
            'MODEL: str = os.getenv(\n    "MODEL",\n    "gpt-4o",\n)\nclient.chat.completions.create(model=MODEL,'
            " messages=m)",
        ),
        (
            "a.ts",
            "const MODELS = { fast: 'x', smart:\n  \"gpt-4o\" };\nopenai.chat.completions.create({ model:"
            " MODELS.smart, messages })",
        ),
        (
            "a.ts",
            'async function ask(messages, { model = "gpt-4o" } = {}) {\n'
            "  return openai.chat.completions.create({ model, messages });\n}",
        ),
        (
            "a.go",
            'const defaultModel = "gpt-4o"\nreq := openai.ChatCompletionRequest{Model: defaultModel, Messages: m}',
        ),
        ("a.php", "$model = \"gpt-4o\";\n$client->chat()->create(['model' => $model, 'messages' => $m]);"),
    ],
)
def test_follows_the_name_of_the_model(path: str, text: str) -> None:
    texts = [piece.text for piece in only(path, text).models]

    assert any('"gpt-4o"' in piece for piece in texts)
    assert not any("'x'" in piece for piece in texts)


@pytest.mark.parametrize(
    ("path", "text", "found"),
    [
        (
            "a.py",
            """\
class Chat:
    def __init__(self, provider, model=None):
        if provider == "openai":
            self.model = model or "gpt-4o"
        else:
            self.model = model or "claude-3"

    def ask(self, m):
        return self.client.chat.completions.create(model=self.model, messages=m)
""",
            ["claude-3", "gpt-4o"],
        ),
        (
            "a.py",
            """\
if LOCAL:
    MODEL = "llama"
else:
    MODEL = "gpt-4o"

def ask(m):
    return client.chat.completions.create(model=MODEL, messages=m)
""",
            ["gpt-4o", "llama"],
        ),
        (
            "a.py",
            """\
def ask(m):
    if small:
        model = "gpt-4o-mini"
    else:
        model = "gpt-4o"
    for attempt in range(3):
        client.chat.completions.create(model=model, messages=m)
""",
            ["gpt-4o", "gpt-4o-mini"],
        ),
        (
            "a.js",
            """\
let model = "gpt-4o";
if (process.env.SMALL) model = "gpt-4o-mini";
openai.chat.completions.create({ model, messages });
""",
            ["gpt-4o", "gpt-4o-mini"],
        ),
        (
            "a.js",
            """\
let model = "gpt-4o";
if (small) {
  model = "gpt-4o-mini";
  log(model);
} else {
  openai.chat.completions.create({ model, messages });
}
""",
            ["gpt-4o"],
        ),
        (
            "a.cs",
            """\
var model = "gpt-4o";
if (small)
{
    model = "gpt-4o-mini";
}
else
{
    client.PostAsync("https://api.openai.com/v1/chat/completions", new { model = model, messages = messages });
}
""",
            ["gpt-4o"],
        ),
        (
            "a.py",
            """\
def ask(m):
    if small:
        model = "gpt-4o-mini"
    model = "gpt-4o"
    client.chat.completions.create(model=model, messages=m)
""",
            ["gpt-4o"],
        ),
    ],
)
def test_a_name_can_have_a_value_from_each_branch(path: str, text: str, found: list[str]) -> None:
    texts = [piece.text for piece in only(path, text).models]
    models = ("claude-3", "gpt-4o", "gpt-4o-mini", "llama")

    assert [model for model in models if any(f'"{model}"' in piece for piece in texts)] == found


@pytest.mark.parametrize(
    "loop",
    [
        "for url, model in providers:\n    SEND",
        "for url, model in providers: SEND",
    ],
)
def test_what_a_loop_goes_through_ends_with_its_first_line(loop: str) -> None:
    """Otherwise all that the loop does would count as the model."""
    send = "requests.post(url, headers={'X': 'my-app'}, json={'model': model, 'messages': m})"
    text = f'providers = [("{OPENAI}", "gpt-4o")]\n{loop}\n'.replace("SEND", send)

    assert [piece.text for piece in only("a.py", text).models][:2] == ["model", "providers"]


def test_a_name_means_what_its_own_function_says() -> None:
    text = """\
def label(m):
    model = "gpt-4o-mini"
    return client.chat.completions.create(model=model, messages=m)

def think(m, model="gpt-5"):
    return client.chat.completions.create(model=model, messages=m)
"""
    small, large = calls_in("a.py", text)

    assert [piece.text for piece in small.models] == ["model", '"gpt-4o-mini"']
    assert [piece.text for piece in large.models] == ["model", '"gpt-5"']
    assert [piece.line for piece in large.models] == [6, 5]


@pytest.mark.parametrize(
    "text",
    [
        'const clean = (t) => t.replace(/```(?:json)?/g, "").trim();\n{call}const note = `done`;\n',
        'const base = (url) => url.replace(/\\/*$/, "");\n{call}/* the end */\n',
        "const parts = text.split(\n  /[`'\"]/,\n);\n{call}",
    ],
)
def test_patterns_in_javascript_hide_nothing(text: str) -> None:
    call = "openai.chat.completions.create({ model, messages, stop: 'A' });\n"

    assert values("a.js", text.replace("{call}", call)) == {"stop": "A"}


def test_settings_in_extra_body_are_sent_as_well() -> None:
    """For a library that is older than the setting."""
    text = 'client.chat.completions.create(model=m, messages=msgs, extra_body={"reasoning_effort": "none"})'

    assert values("a.py", text) == {"reasoning_effort": "none"}


POST = {
    "a.py": "requests.post(URL, json=body)",
    "a.js": "fetch(URL, { body: JSON.stringify(body) });",
    "a.rb": "http.post(URL, body.to_json)",
    "a.php": "$http->post(URL, $body);",
}


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.py", 'body = {"model": m, "messages": msgs}\nif key:\n    body["stop"] = "A"\n'),
        ("a.py", 'body = {"model": m, "messages": msgs}\nbody.setdefault("stop", "A")\n'),
        ("a.py", 'body = dict(model=m, messages=msgs)\nbody.update(stop="A")\n'),
        ("a.py", 'MORE = {"stop": "A"}\nbody = {"model": m, "messages": msgs}\nbody.update(MORE)\n'),
        ("a.py", 'MORE = {"stop": "A"}\nbody = {"model": m, "messages": msgs, **MORE}\n'),
        ("a.py", 'body = {"model": m, "messages": msgs, **({"stop": "A"} if key else {})}\n'),
        ("a.py", 'def more():\n    return {"stop": "A"}\n\nbody = {"model": m, "messages": msgs, **more()}\n'),
        ("a.js", 'const body = { model, messages };\nif (key) body.stop = "A";\n'),
        ("a.js", 'const body = { model, messages };\nbody["stop"] = "A";\n'),
        ("a.js", 'const body = { model, messages };\nObject.assign(body, { stop: "A" });\n'),
        ("a.js", 'const body = { model, messages, ...(key ? { stop: "A" } : {}) };\n'),
        ("a.js", 'const MORE = { stop: "A" };\nconst body = { ...MORE, model, messages };\n'),
        ("a.rb", 'body = { model: m, messages: msgs }\nbody[:stop] = "A"\n'),
        ("a.rb", 'body = { model: m, messages: msgs }\nbody.merge!(stop: "A")\n'),
        ("a.php", "$body = ['model' => $m, 'messages' => $msgs];\n$body['stop'] = \"A\";\n"),
    ],
)
def test_sees_settings_that_the_code_adds(path: str, text: str) -> None:
    call = only(path, f"{text}{POST[path]}\n".replace("URL", f"'{OPENAI}'"))

    assert ({name: setting.value for name, setting in call.settings.items()}, call.is_open) == ({"stop": "A"}, False)
    assert call.settings["stop"].line == 1 + text[: text.index("stop")].count("\n")


def test_sees_settings_that_the_code_adds_in_go() -> None:
    text = """\
params := openai.ChatCompletionNewParams{Model: m, Messages: msgs}
if limit > 0 {
	params.MaxTokens = openai.Int(5)
}
client.Chat.Completions.New(ctx, params)
"""

    assert only("a.go", text).settings == {"max_tokens": (3, 5.0)}


def test_a_setting_belongs_to_the_request_that_gets_it() -> None:
    text = f"""\
def ask(msgs):
    body = {{"model": m, "messages": msgs}}
    other = {{}}
    other["stop"] = "A"
    requests.post("{OPENAI}", json=body)
    body = {{"text": msgs}}
    body["stop"] = "B"
    requests.post("https://example.com/search", json=body)
"""

    assert values("a.py", text) == {}


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.py", 'def ask(msgs, **more):\n    body = {"model": m, "messages": msgs, **more}\n    '),
        ("a.py", 'def ask(msgs, more=None):\n    body = {"model": m, "messages": msgs, **(more or {})}\n    '),
        ("a.py", 'def ask(msgs, more):\n    body = {"model": m, "messages": msgs}\n    body.update(more)\n    '),
        ("a.py", 'def ask(msgs, name):\n    body = {"model": m, "messages": msgs}\n    body[name] = 5\n    '),
        ("a.js", "const body = { model, messages, ...options };\n"),
        ("a.js", "const body = { model, messages };\nObject.assign(body, options);\n"),
    ],
)
def test_says_if_more_settings_come_from_elsewhere(path: str, text: str) -> None:
    call = only(path, f"{text}{POST[path]}\n".replace("URL", f"'{OPENAI}'"))

    assert (call.settings, call.is_open) == ({}, True)


@pytest.mark.parametrize(
    ("path", "take_out"),
    [
        ("a.py", 'if is_new(m):\n    del body["max_tokens"]\n'),
        ("a.py", 'body["max_completion_tokens"] = body.pop("max_tokens")\n'),
        ("a.py", 'def adapted(body):\n    return {k: v for k, v in body.items() if k != "max_tokens"}\n'),
        ("a.js", "if (isNew(model)) delete body.max_tokens;\n"),
        ("a.js", 'delete body["max_tokens"];\n'),
        ("a.js", "const { max_tokens, ...rest } = body;\n"),
        ("a.rb", "body.delete(:max_tokens)\n"),
        ("a.php", "unset($body['max_tokens']);\n"),
    ],
)
def test_a_setting_that_the_code_takes_out_again_is_open(path: str, take_out: str) -> None:
    """Such an app may know the rules of the new models already."""
    bodies = {
        "a.py": 'body = {"model": m, "messages": msgs, "max_tokens": 5, "stop": "A"}\n',
        "a.js": 'const body = { model, messages, max_tokens: 5, stop: "A" };\n',
        "a.rb": 'body = { model: m, messages: msgs, max_tokens: 5, stop: "A" }\n',
        "a.php": "$body = ['model' => $m, 'messages' => $msgs, 'max_tokens' => 5, 'stop' => \"A\"];\n",
    }
    call = only(path, f"{bodies[path]}{take_out}{POST[path]}\n".replace("URL", f"'{OPENAI}'"))

    assert ({name: setting.value for name, setting in call.settings.items()}, call.is_open) == ({"stop": "A"}, True)


@pytest.mark.parametrize(
    "messages",
    [
        '[q, {"role": "function", "name": "get_order", "content": result}]',
        "[{'role': 'function', 'content': result}, q]",
    ],
)
def test_sees_messages_with_the_old_role(messages: str) -> None:
    assert only("a.py", f"client.chat.completions.create(model=m, messages={messages})").settings.keys() == {
        "role function"
    }


def test_the_old_role_belongs_to_the_closest_call() -> None:
    """Messages that are written out hold all that is sent. Others may get more elsewhere in the code."""
    call = "client.chat.completions.create(model=m, messages={})\n".format
    written_out = [call("[{'role': 'user', 'content': 'Hi'}]"), call("[{'role': 'function', 'content': 'x'}]")]
    added = "def ask(messages):\n    messages.append({'role': 'function', 'content': x})\n    return " + call(
        "messages"
    )

    assert [list(one.settings) for one in calls_in("a.py", "".join(written_out))] == [[], ["role function"]]
    assert [one.settings["role function"].line for one in calls_in("a.py", "".join(written_out) + added * 2)[1:]] == [
        2,
        4,
        7,
    ]


@pytest.mark.parametrize(
    ("messages", "seen"),
    [
        ('[{"role": "user", "content": t}, {"role": "assistant", "content": "{"}]', True),
        ('[{"role": "user", "content": t}, {"content": "{", "role": "assistant"},\n]', True),
        ('[{"role": "assistant", "content": "{"}, {"role": "user", "content": t}]', False),
        ('[{"role": "assistant", "content": "Hi"}, *history]', False),
        ("history", False),
    ],
)
def test_sees_an_answer_that_the_code_starts_itself(messages: str, seen: bool) -> None:
    text = f"client.messages.create(model=m, max_tokens=5, messages={messages})"

    assert ("assistant message at the end" in only("a.py", text).settings) is seen


@pytest.mark.parametrize("line_break", ["\f\n", "\u2028\n", "\r\n", "\r", "\x1c\n"])
def test_counts_lines_as_editors_do(line_break: str) -> None:
    call = only("a.py", f"x = 1{line_break}y = 2\nclient.chat.completions.create(model=m, messages=msgs, stop='A')")

    assert call.settings["stop"].line == 3
