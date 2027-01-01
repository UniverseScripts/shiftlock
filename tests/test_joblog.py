import time
import zipfile

import pytest
from typer.testing import CliRunner

from shiftlock import cli
from shiftlock.errors import ConfigError, ExitCode
from shiftlock.joblog import Cause, State, read_log, report_on

GONE = (
    "openai.NotFoundError: Error code: 404 - {'error': {'message': 'The model `gpt-4-turbo` has been deprecated, "
    "learn more here: https://platform.openai.com/docs/deprecations', 'type': 'invalid_request_error', "
    "'param': None, 'code': 'model_not_found'}}"
)
CLAUDE = "claude-3-opus-20240229"
QUOTA = "exceeded your current quota"
CHAT = "https://api.openai.com/v1/chat/completions"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
ANSWERED = 'INFO httpx: HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"'
STEP = ["##[group]Run python digest.py", "env:", "  OPENAI_API_KEY: ***", "##[endgroup]"]


def refusals(*lines):
    return [(refusal.cause, refusal.name) for refusal in report_on(lines).refusals]


def test_a_log_that_names_a_model_that_is_gone():
    report = report_on(["Loaded 12 articles", GONE, "Saved 12 articles"])
    assert [(item.cause, item.name, item.line) for item in report.refusals] == [(Cause.MODEL, "gpt-4-turbo", 2)]
    assert report.state is State.REFUSED


@pytest.mark.parametrize(
    ("said", "cause", "name"),
    [
        ("The model `gpt-5-nano-x` does not exist or you do not have access to it.", Cause.MODEL, "gpt-5-nano-x"),
        ("Error code: 400 - The model 'gpt-image-1' does not exist.", Cause.MODEL, "gpt-image-1"),
        (f"{{'type': 'not_found_error', 'message': 'model: {CLAUDE}'}}", Cause.MODEL, CLAUDE),
        (f'{{"type":"not_found_error","message":"model: {CLAUDE}"}}', Cause.MODEL, CLAUDE),
        ("This model models/gemini-2.0-flash is no longer available.", Cause.MODEL, "gemini-2.0-flash"),
        ("'models/gemini-3-flash-preview is not found for API version v1'", Cause.MODEL, "gemini-3-flash-preview"),
        ("The model `llama3-70b-8192` has been decommissioned", Cause.MODEL, "llama3-70b-8192"),
        ("openai/gpt-4-vision-preview is not a valid model ID", Cause.MODEL, "openai/gpt-4-vision-preview"),
        ("No endpoints found for qwen/qwen-2.5-72b-instruct:free.", Cause.MODEL, "qwen/qwen-2.5-72b-instruct:free"),
        ("{'code': 'model_not_found'}", Cause.MODEL, None),
        ("Unsupported parameter: 'max_tokens' is not supported with this model.", Cause.SETTING, "max_tokens"),
        ("Unsupported value: 'temperature' does not support 0.2 with this model.", Cause.SETTING, "temperature"),
        ("`temperature` is deprecated for this model.", Cause.SETTING, "temperature"),
        ("Incorrect API key provided: sk-proj-****", Cause.KEY, None),
        ("anthropic.AuthenticationError: 401 invalid x-api-key", Cause.KEY, None),
        ('"message": "API key not valid. Please pass a valid API key."', Cause.KEY, None),
        ("The api_key client option must be set either by passing api_key to the client", Cause.KEY, None),
        ("Could not resolve authentication method. Expected one of apiKey, authToken", Cause.KEY, None),
        ("Error code: 401 - Token is invalid.", Cause.KEY, None),
        ("Error code: 400 - This API key is not scoped to a workspace.", Cause.KEY, None),
        ('HTTP Request: POST https://api.openai.com/v1/responses "HTTP/1.1 401 Unauthorized"', Cause.KEY, None),
        ("401 Client Error: Unauthorized for url: https://api.openai.com/v1/chat/completions", Cause.KEY, None),
        ("Error code: 429 - You have no credits remaining. Add credits to continue", Cause.CREDIT, None),
        ("{'type': 'insufficient_quota', 'code': 'credit_balance_exhausted'}", Cause.CREDIT, None),
        ("Your credit balance is too low to access the Anthropic API.", Cause.CREDIT, None),
        ("You have reached your specified API usage limits.", Cause.CREDIT, None),
        ("402 RESOURCE_EXHAUSTED. 'Your prepayment credits are depleted.'", Cause.CREDIT, None),
        ('{"error":{"message":"Insufficient Balance"}}', Cause.CREDIT, None),
        ("This model is unavailable for free. The paid version is available now", Cause.MODEL, None),
        ("[OpenAI] OpenAI API error: 401 Unauthorized", Cause.KEY, None),
        ("[codex] LLM call failed: Error: 401 Invalid API key", Cause.KEY, None),
        (f"404 Client Error: Not Found for url: {CHAT}", Cause.MODEL, None),
        (f'HTTP Request: POST {CHAT} "HTTP/1.1 404 Not Found"', Cause.MODEL, None),
        (f"404 Client Error: Not Found for url: {GEMINI}?key=AIzaInvented", Cause.MODEL, "gemini-2.0-flash"),
        (f"400 Client Error: Bad Request for url: {CHAT}", Cause.REQUEST, None),
        (f'HTTP Request: POST {CHAT} "HTTP/1.1 400 Bad Request"', Cause.REQUEST, None),
    ],
)
def test_what_the_providers_say(said, cause, name):
    assert refusals(said) == [(cause, name)]


@pytest.mark.parametrize(
    "line",
    [
        "Error code: 429 - Rate limit reached for gpt-4o on requests per min (RPM): Limit 3",
        "You exceeded your current quota, please check your plan and billing details. For more information on this "
        "error, head to: https://ai.google.dev/gemini-api/docs/rate-limits",
        "anthropic.InternalServerError: Error code: 529 - {'type': 'overloaded_error', 'message': 'Overloaded'}",
        "401 Client Error: Unauthorized for url: https://api.example.com/feed",
        'HTTP Request: GET https://example.com/feed "HTTP/1.1 401 Unauthorized"',
        "404 Client Error: Not Found for url: https://example.com/model",
        "404 Client Error: Not Found for url: https://api.openai.com/v1/files/file-123",
        "Weather service: 401 Invalid API key",
    ],
)
def test_what_goes_away_by_itself_or_is_no_ai(line):
    assert refusals(line) == []


@pytest.mark.parametrize(
    "line",
    [
        '    raise RuntimeError("insufficient_quota")',
        '        if "model_not_found" in str(error):',
        "    # insufficient_quota means that the account is empty",
        "tests/test_llm.py::test_reports_model_not_found PASSED",
        "✓ explains insufficient_quota to the user (3 ms)",
        "test_invalid_api_key (tests.test_llm.ErrorTest) ... ok",
    ],
)
def test_source_code_and_tests_that_only_mention_an_error(line):
    assert refusals(line) == []


@pytest.mark.parametrize(
    "line",
    [
        f"404 Client Error: Not Found for url: {GEMINI}?key=AIzaInvented",
        f'HTTP Request: POST {GEMINI}?key=AIzaInvented "HTTP/1.1 404 Not Found"',
        f'HTTP Request: POST {GEMINI}?key=AIzaInvented "HTTP/1.1 401 Unauthorized"',
        "Incorrect API key provided: sk-invented-key",
    ],
)
def test_a_key_in_the_log_is_never_repeated(line):
    assert "nvented" not in str(report_on([line]))


@pytest.mark.parametrize(
    ("line", "said"),
    [
        ("[OpenAI] Anna Meier's letter: 401 Unauthorized", "401 Unauthorized"),
        ("Error code: 429 - You exceeded your current quota, Anna Meier, https://platform.openai.com/docs", QUOTA),
        (f"Anna Meier: 404 Client Error: Not Found for url: {CHAT} Anna", "HTTP 404 from api.openai.com"),
        (f'HTTP Request: POST {CHAT} "HTTP/1.1 400 Bad Request"', "HTTP 400 from api.openai.com"),
        (f"401 Client Error: Unauthorized for url: {GEMINI}", "HTTP 401 from generativelanguage.googleapis.com"),
        ("Error code: 401 - Anna Meier", "Error code: 401"),
        ("Anna: The model `gpt-4-turbo` has been deprecated, Anna", "The model `gpt-4-turbo` has been deprecated"),
    ],
)
def test_only_the_known_words_are_repeated(line, said):
    assert [item.said for item in report_on([line]).refusals] == [said]


def test_an_unusual_address_isn_t_repeated():
    assert report_on([f"404 Client Error: Anna Meier (1984) for url: {CHAT}"]).refusals == []


def test_one_refused_request_may_be_the_only_one():
    assert report_on([f"400 Client Error: Bad Request for url: {CHAT}"]).state is State.UNCLEAR
    assert report_on([f"400 Client Error: Bad Request for url: {CHAT}", GONE]).state is State.REFUSED


def test_the_script_of_a_step_is_no_error():
    script = [
        "##[group]Run if grep -q insufficient_quota out.txt; then",
        "grep model_not_found out.txt",
        "##[endgroup]",
    ]
    assert refusals(*script) == []
    assert refusals(*script, GONE) == [(Cause.MODEL, "gpt-4-turbo")]


def test_githubs_time_and_colours_don_t_matter():
    report = report_on([f"2026-12-31T06:00:12.1234567Z \x1b[31m{GONE}\x1b[0m"])
    assert [item.name for item in report.refusals] == ["gpt-4-turbo"]


def test_an_answered_call():
    report = report_on([*STEP, ANSWERED])
    assert (report.answered, report.state) == (1, State.ANSWERED)


@pytest.mark.parametrize(
    "line",
    [
        'HTTP Request: GET https://api.openai.com/v1/models "HTTP/1.1 200 OK"',
        'HTTP Request: POST https://api.openai.com/v1/embeddings "HTTP/1.1 200 OK"',
        'HTTP Request: POST https://example.com/v1/messages "HTTP/1.1 200 OK"',
    ],
)
def test_other_calls_say_nothing_about_the_model(line):
    assert report_on([line]).answered == 0


def test_refused_and_answered_leaves_it_open():
    assert report_on([GONE, ANSWERED]).state is State.UNCLEAR


def test_an_app_that_goes_on_with_another_model():
    report = report_on([GONE, "Falling back to gpt-4.1"])
    assert [item.name for item in report.refusals] == ["gpt-4-turbo"]
    assert report.state is State.UNCLEAR


@pytest.mark.parametrize(
    "line",
    [
        "DeprecationWarning: The `punycode` module is deprecated. Please use a userland alternative instead.",
        "Please try again",
        "Retrying in 5 s",
    ],
)
def test_words_that_don_t_mean_another_model(line):
    assert report_on([GONE, line]).state is State.REFUSED


def test_the_providers_own_advice_is_no_other_model():
    said = "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."
    assert report_on([said]).state is State.REFUSED


def test_an_app_whose_last_model_is_refused_too():
    last = "Error: The model `gpt-4o` has been deprecated"
    assert report_on([GONE, "Trying gpt-4o instead", last, "Saved 0 summaries"]).state is State.REFUSED


def test_a_log_that_says_nothing_about_the_ai():
    assert report_on([*STEP, "Done"]).state is State.SILENT
    assert report_on(["Done"]).state is State.NO_AI


def test_an_empty_key():
    report = report_on(["##[group]Run python digest.py", "env:", "  OPENAI_API_KEY: ", "##[endgroup]", "Done"])
    assert (report.empty_keys, report.state) == (["OPENAI_API_KEY"], State.NO_KEY)


def test_a_key_that_only_another_step_has():
    empty = ["##[group]Run python setup.py", "env:", "  OPENAI_API_KEY:", "##[endgroup]"]
    assert report_on([*empty, *STEP]).state is State.SILENT


def test_an_empty_key_next_to_another_providers_key():
    lines = ["##[group]Run x", "  OPENAI_API_KEY:", "  ANTHROPIC_API_KEY: ***", "##[endgroup]"]
    assert report_on(lines).state is State.SILENT


@pytest.mark.parametrize("name", ["GOOGLE_API_KEY", "TOGETHER_API_KEY", "LLM_TOKEN", "AZURE_AI_SECRET"])
def test_other_providers_keys_that_shiftlock_knows(name):
    assert report_on(["  OPENAI_API_KEY:", f"  {name}: ***"]).state is State.SILENT


def test_github_models_need_no_key():
    lines = ["  OPENAI_API_KEY:", "Asking https://models.github.ai/inference ..."]
    assert report_on(lines).state is State.SILENT


def test_a_log_of_10_megabytes(tmp_path):
    path = tmp_path / "job.log"
    line = "2026-12-31T06:00:12.1234567Z 06:00:12 INFO digest: wrote the summary of 'How models age' to out.json\n"
    path.write_text(line * (10_000_000 // len(line)), encoding="utf-8")
    start = time.perf_counter()
    assert read_log(path).state is State.NO_AI
    assert time.perf_counter() - start < 3


def test_a_refusal_says_more_than_an_empty_key():
    assert report_on(["  OPENAI_API_KEY:", GONE]).state is State.REFUSED


def test_many_refusals_take_no_time():
    start = time.perf_counter()
    assert len(report_on([GONE, "Falling back to gpt-4.1"] * 20_000).refusals) == 20_000
    assert time.perf_counter() - start < 4


def test_a_log_from_windows(tmp_path):
    path = tmp_path / "job.log"
    path.write_text(f"Start\n{GONE}\n", encoding="utf-16")
    assert read_log(path).refusals[0].line == 2


def test_the_zip_file_from_githubs_website(tmp_path):
    path = tmp_path / "logs_123.zip"
    with zipfile.ZipFile(path, "w") as pack:
        pack.writestr("0_digest.txt", f"2026-12-31T06:00:12.1234567Z {GONE}\n")
        pack.writestr("digest/2_Run python.txt", f"2026-12-31T06:00:12.1234567Z {GONE}\n")
    assert len(read_log(path).refusals) == 1


@pytest.mark.parametrize(
    "text", ["a", "https://api.openai.com/", "models/", "The model `", "x " * 50 + " " * 500, "try ", "' : \"", "\x1b["]
)
def test_a_long_line_without_an_end_takes_no_time(tmp_path, text):
    path = tmp_path / "job.log"
    path.write_text(text * (1_000_000 // len(text)), encoding="utf-8")
    start = time.perf_counter()
    assert read_log(path).refusals == []
    assert time.perf_counter() - start < 2


def test_a_very_long_line_counts_as_one():
    (found,) = report_on(["first\n", "x" * 10_000, "x" * 10_000, "x\n", GONE]).refusals
    assert found.line == 3


def health(*arguments):
    return CliRunner().invoke(cli.app, ["health", *arguments])


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def write(*lines):
        (tmp_path / "job.log").write_text("\n".join(lines), encoding="utf-8")
        return "job.log"

    return write


def test_what_the_command_says_about_a_refused_job(log):
    name = log("Start", GONE, "The article of Anna Meier got no summary", GONE, GONE)
    result = health("--log", name)
    assert result.exit_code == ExitCode.NO_GO
    assert (
        result.output
        == """\
job.log: the AI is refused
  "The model `gpt-4-turbo` has been deprecated" (3 times, first in line 2)
    Shut down on 2026-10-23. The provider names gpt-5.6-sol

Next: shiftlock init --from gpt-4-turbo
"""
    )


@pytest.mark.parametrize(
    ("line", "meaning"),
    [
        ("The model `gpt-9-invented` does not exist", "isn't in shiftlock's list of shutdowns"),
        ("Unsupported parameter: 'max_tokens'", "shiftlock scan"),
        ("Incorrect API key provided: sk-invented", "got no key that it accepts"),
        ("Your credit balance is too low to access the API", "no credits left, or a limit of it is reached"),
    ],
)
def test_what_each_refusal_means(log, line, meaning):
    result = health("--log", log(line))
    assert (result.exit_code, meaning in result.output) == (ExitCode.NO_GO, True), result.output


def test_a_model_that_the_provider_still_lists(log, monkeypatch):
    monkeypatch.setattr("shiftlock.log_summary.has_ended", lambda model: False)
    result = health("--log", log("The model `gpt-4-turbo` does not exist"))
    assert "lists it until 2026-10-23" in result.output
    assert "init --from" not in result.output


@pytest.mark.parametrize(
    ("lines", "code", "words"),
    [
        ([ANSWERED, ANSWERED], ExitCode.GO, "the AI answered 2 times, and no call was refused"),
        ([ANSWERED], ExitCode.GO, "the AI answered once, and no call was refused"),
        ([ANSWERED, GONE], ExitCode.INCONCLUSIVE, "some calls are refused, and the AI answered once"),
        ([GONE, "Falling back to gpt-4.1"], ExitCode.INCONCLUSIVE, "a call is refused, and the app goes on with"),
        ([f"400 Client Error: Bad Request for url: {CHAT}"], ExitCode.INCONCLUSIVE, "at least one request is refused"),
        (["  OPENAI_API_KEY: "], ExitCode.INCONCLUSIVE, "the key for the AI is empty (OPENAI_API_KEY)"),
        (["  OPENAI_API_KEY: ***"], ExitCode.INCONCLUSIVE, "the log doesn't say whether the AI answered"),
        (["Hello"], ExitCode.INCONCLUSIVE, "no sign of an AI"),
    ],
)
def test_what_the_command_says_about_other_logs(log, lines, code, words):
    result = health("--log", log(*lines))
    assert (result.exit_code, words in result.output) == (code, True), result.output


def test_a_second_ai_may_have_answered(log):
    keys = ["  OPENAI_API_KEY: ***", "  GEMINI_API_KEY: ***"]
    assert "keys for more than one AI (OPENAI_API_KEY, GEMINI_API_KEY)" in health("--log", log(*keys, GONE)).output
    keys = ["  OPENAI_API_KEY: ***", "  OPENAI_ADMIN_KEY: ***"]
    assert "more than one AI" not in health("--log", log(*keys, GONE)).output


def test_a_zip_has_no_line_numbers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with zipfile.ZipFile("logs.zip", "w") as pack:
        pack.writestr("0_job.txt", GONE)
    result = health("--log", "logs.zip")
    assert result.exit_code == ExitCode.NO_GO
    assert "line" not in result.output


def test_one_source_at_a_time(log):
    name = log(GONE)
    for arguments in ([], [name, "--log", name], ["--log", name, "--github", "me/app"]):
        result = health(*arguments)
        assert isinstance(result.exception, ConfigError) and "--github" in str(result.exception)
    for option in (["--since", "2026-12-11"], ["--model", "gpt-4o"], ["--field", "a"], ["--date-field", "b"]):
        result = health("--log", name, *option)
        assert isinstance(result.exception, ConfigError) and "saved data" in str(result.exception)
