"""Which names in people's code are models, and who serves them."""

import time
import typing
from datetime import date

import pytest
from anthropic.types.model import Model
from openai.types.shared.chat_model import ChatModel

from shiftlock.retirements import find_retirement
from shiftlock.scan import Status, find_models, scan_text

TODAY = date(2026, 12, 25)


def names(line: str) -> list[tuple[str, str]]:
    return [(hit.model, hit.provider) for hit in scan_text("f", line)]


@pytest.mark.parametrize(
    "line",
    ["model: o3", "OPENAI_MODEL=o3", "default_model = o3  # the strong one", "llm --model o3 'hello'", "- model: o3"],
)
def test_finds_o3_without_quotes_where_a_model_is_set(line: str) -> None:
    assert names(line) == [("o3", "openai")]


@pytest.mark.parametrize(
    ("name", "model", "host"),
    [
        ("claude-opus-4-5@20251101", "claude-opus-4-5", "vertex_ai"),
        ("vertex_ai/claude-3-5-sonnet-v2@20241022", "claude-3-5-sonnet-v2", "vertex_ai"),
        ("google-vertex:gemini-2.5-pro", "gemini-2.5-pro", "google-vertex"),
        ("projects/p/locations/l/publishers/google/models/gemini-2.5-pro", "gemini-2.5-pro", "vertex_ai"),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", "claude-3-5-sonnet-20240620-v1", "bedrock"),
        ("bedrock/us-east-1/anthropic.claude-3-haiku-20240307-v1:0", "claude-3-haiku-20240307-v1", "bedrock"),
        ("anthropic.claude-v2:1", "claude-v2", "bedrock"),
        ("us.openai.gpt-5.6-sol", "gpt-5.6-sol", "bedrock"),
        ("azure/eu/gpt-4o-2024-08-06", "gpt-4o-2024-08-06", "azure"),
        ("azure_openai:gpt-4o", "gpt-4o", "azure_openai"),
        ("openrouter:openai/gpt-4o", "gpt-4o", "openrouter"),
        ("vercel_ai_gateway/openai/gpt-4o", "gpt-4o", "vercel_ai_gateway"),
        ("github/gpt-4o", "gpt-4o", "github"),
        ("our-proxy/gpt-4o", "gpt-4o", "our-proxy"),
        ("databricks/databricks-claude-opus-4-1", "claude-opus-4-1", "databricks"),
        ("deepinfra/anthropic/claude-opus-4-1", "claude-opus-4-1", "deepinfra"),
        ("direct/openai/gpt-4o", "gpt-4o", "openai"),  # an app's own prefix must not hide the date
        ("openai.gpt-4.1", "gpt-4.1", "openai"),  # Bedrock never had it
        ("openrouter.openai/gpt-4o", "gpt-4o", "openai"),
        ("gpt-6-luna@default", "gpt-6-luna", "openai"),
        ("openai/responses/gpt-4o", "gpt-4o", "openai"),
        ("https://api.openai.com/v1/models/gpt-4o", "gpt-4o", "openai"),
        ("openai:gpt-4o", "gpt-4o", "openai"),
    ],
)
def test_reads_the_host_from_the_name(name: str, model: str, host: str) -> None:
    for line in (f'model="{name}"', f"model: {name}", f'{{"model": "{name}"}}'):
        assert names(line) == [(model, host)], line


def test_knows_the_route_of_litellm_in_a_plain_list() -> None:
    assert names('["openai/responses/gpt-4o"]') == [("gpt-4o", "openai")]


@pytest.mark.parametrize(
    ("line", "host"),
    [
        ("AZURE_OPENAI_DEPLOYMENT=gpt-4o", "azure"),
        ('llm = AzureChatOpenAI(temperature=0, azure_deployment="gpt-4o")', "azure"),
        ('azure_client.chat.completions.create(model="gpt-4o", messages=m)', "azure"),
        ('const model = azure("gpt-4o")', "azure"),
        ('llm = ChatVertexAI(model="gemini-2.5-pro")', "vertex_ai"),
        ('use_azure = False; model = "gpt-4o"', "openai"),
        ('client = AzureOpenAI() if azure else OpenAI(); model = "gpt-4o"', "openai"),
    ],
)
def test_reads_the_host_from_the_setting_or_the_call(line: str, host: str) -> None:
    assert [found for _, found in names(line)] == [host]


@pytest.mark.parametrize(
    "line",
    [
        "pollutants: [pm25, o3, no2]",
        "ozone: o3",
        'AutoTokenizer.from_pretrained("Xenova/gpt-4o")',
        'load("fixtures/responses/gpt-4o")',
        'model="/gpt-4o"',
        'model_url = "https://example.com/gpt-4o"',
        'pipeline("text-embedding")',
        "uses: some-org/gpt-4-review@v1",
        "UserModel.V2 = 1",
        "PollutantModel.O3",
        "GPT4 = os.environ['X']",
        "const GPT_4O_PROMPT = 1",
    ],
)
def test_ignores_what_is_not_a_model(line: str) -> None:
    assert names(line) == []


@pytest.mark.parametrize(
    ("line", "model"),
    [
        ("Model: openai.ChatModelGPT4o,", "gpt-4o"),  # OpenAI's Go library
        ("Model: shared.ChatModelGPT4_1Mini2025_04_14,", "gpt-4.1-mini-2025-04-14"),
        ("Model: openai.ChatModelO3,", "o3"),
        (".model(ChatModel.GPT_4O)", "gpt-4o"),  # its Java and Kotlin library
        ("model: OpenAI::Models::ChatModel::GPT_4_1", "gpt-4.1"),  # its Ruby library
        ("Model: anthropic.ModelClaudeOpus4_5_20251101,", "claude-opus-4-5-20251101"),  # Anthropic's Go library
        (".model(Model.CLAUDE_3_7_SONNET_LATEST)", "claude-3-7-sonnet-latest"),  # its Java library
        ("Model: openai.GPT3Dot5Turbo0613,", "gpt-3.5-turbo-0613"),  # sashabaranov/go-openai
        (".modelName(OpenAiChatModelName.GPT_4_O_MINI)", "gpt-4o-mini"),  # LangChain4j
        ("Model: openai.GPT4oLatest,", "chatgpt-4o-latest"),
        ("Model: openai.GPT4Turbo0125,", "gpt-4-0125-preview"),
        ("Model: openai.GPT3TextDavinci003,", "text-davinci-003"),
        ("Model: openai.CodexCodeDavinci002,", "code-davinci-002"),
        (".model(ChatModel.CODEX_MINI_LATEST)", "codex-mini-latest"),
        ("Model: anthropic.ModelClaudeOpus4_1_20250805,", "claude-opus-4-1-20250805"),
        ("Model: anthropic.ModelClaude3OpusLatest,", "claude-3-opus-latest"),
        ("Model: openai.O1Mini20240912,", "o1-mini"),  # only the undated name is listed
        ("Model: openai.ChatModelGPT6Luna,", "GPT6Luna"),  # not on the list, so shown as it is
        (".model(Model.CLAUDE_OPUS_9_1)", "CLAUDE_OPUS_9_1"),
    ],
)
def test_finds_the_constants_of_other_libraries(line: str, model: str) -> None:
    assert [found for found, _ in names(line)] == [model]


def test_no_constant_is_taken_for_another_model() -> None:
    in_libraries = [name for part in (ChatModel, *typing.get_args(Model)) for name in typing.get_args(part)]
    assert len(in_libraries) > 90
    for model in in_libraries:
        constant = model.upper().replace("-", "_").replace(".", "_")
        ((found, host),) = names(f"ChatModel.{constant}")
        assert host == ("anthropic" if model.startswith("claude") else "openai")
        assert find_retirement(found) == find_retirement(model), model
        assert find_retirement(model) or found in (model, constant)


@pytest.mark.parametrize(
    "text",
    [
        "MODELS = [\n    'gpt-4o',\n    'o3',\n]",
        "assert parsed['model'] == 'o3'",
        'config: withDefaultModel(openAiChatV1, "o3"),',
        '{ id: "o3", name: "OpenAI o3" }',
        'fallbacks: ["openai/o3"]',
    ],
)
def test_finds_o3_next_to_other_signs_of_ai(text: str) -> None:
    assert "o3" in [hit.model for hit in scan_text("f", text)]


@pytest.mark.parametrize(
    "text",
    [
        "{ id: 'o1', amount: 40 }",
        'owner_id="o1"',
        'tmp_path / "o1"',
        'model = "gpt-4o"\n\n\n\n\nowner_id="o1"',
        'ids = ["o2", "o4", "o5"]  # openai',
        's.includes("openai") || s.includes("o1")',
        '["gpt-4", "o1"].some((prefix) => name.startsWith(prefix))',
    ],
)
def test_a_test_id_is_no_model(text: str) -> None:
    assert not {"o1", "o2", "o4", "o5"} & {hit.model for hit in scan_text("f", text)}


def test_a_long_line_does_not_take_minutes() -> None:
    line = '"gpt-4o","o3",ChatModel.GPT_4O,' * 7_000
    start = time.perf_counter()
    hits = scan_text("a.json", line)
    assert len(hits) == 21_000
    assert time.perf_counter() - start < 10
    assert [item.places for item in find_models(hits, TODAY, 90)] == [["a.json:1"]] * 2


def test_many_places_do_not_take_minutes() -> None:
    hits = scan_text("a.json", '"gpt-4o"\n' * 100_000)
    start = time.perf_counter()
    assert len(find_models(hits, TODAY, 90)[0].places) == 100_000
    assert time.perf_counter() - start < 5


def test_a_name_that_never_ends_is_no_model() -> None:
    assert names('"chatgpt-' + "1" * 100_000 + '."') == []


@pytest.mark.parametrize(
    ("name", "listed_as"),
    [
        ("o1-mini-2024-09-12", "o1-mini"),
        ("gpt-4o-audio-preview-2025-06-03", "gpt-4o-audio-preview"),
        ("gpt-4o-search-preview", "gpt-4o-search-preview-2025-03-11"),
        ("gpt-3.5-turbo-16k", "gpt-3.5-turbo-16k-0613"),
        ("claude-3-7-sonnet-latest", "claude-3-7-sonnet-latest"),
        ("gemini-1.5-flash-002", "gemini-1.5-flash"),
        ("gemini-1.5-pro-latest", "gemini-1.5-pro"),
        ("claude-sonnet-4-0", "claude-sonnet-4-0"),
        ("claude-mythos-preview", "claude-mythos-preview"),
        ("claude-1.3-100k", "claude-1.3-100k"),
    ],
)
def test_a_retired_model_is_found_with_and_without_its_date(name: str, listed_as: str) -> None:
    (found,) = find_models(scan_text("a.py", f'model="{name}"'), TODAY, 90)
    assert (found.model, found.status, found.listed_as) == (name, Status.ENDED, listed_as)
    assert found.date and found.date < TODAY


def test_a_newer_version_does_not_end_with_the_older_one() -> None:
    (found,) = find_models(scan_text("a.py", 'model="gpt-4o-search-preview-2026-09-09"'), TODAY, 90)
    assert (found.status, found.date) == (Status.NOT_LISTED, None)


def test_a_model_that_is_listed_twice_ends_on_the_later_day() -> None:
    (found,) = find_models(scan_text("a.py", 'model="davinci-002"'), TODAY, 90)
    assert (found.date, found.replacement) == (date(2026, 9, 28), "gpt-5.6-terra")
