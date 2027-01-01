import gzip
import io
import time
import zipfile

import anthropic
import httpx2
import openai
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
CLAUDE_CALL = "https://api.anthropic.com/v1/messages"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
OLD_CALL = (
    "You tried to access openai.ChatCompletion, but this is no longer supported in openai>=1.0.0 - see the README"
)
AZURE = "https://anna-meier.openai.azure.com/openai/deployments/patients/chat/completions?api-version=2024-10-21"
OWN = "https://ai.anna-meier.example/v1/chat/completions"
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
        (f"404 model: {CLAUDE} (request_id: req_1, path: /v1/messages, type: not_found_error)", Cause.MODEL, CLAUDE),
        ("403 Not for this key. (request_id: req_1, path: /v1/messages, type: permission_error)", Cause.KEY, None),
        ("402 Check your billing. (request_id: req_1, path: /v1/messages, type: billing_error)", Cause.CREDIT, None),
        ("400 messages: too few (request_id: req_1, type: invalid_request_error)", Cause.REQUEST, None),
        (f"There's an issue with the selected model ({CLAUDE}). It may not exist", Cause.MODEL, CLAUDE),
        ("Credit balance is too low", Cause.CREDIT, None),
        ("Invalid API key · Fix external API key", Cause.KEY, None),
        ("Login expired · Please run /login", Cause.KEY, None),
        (
            "{'code': 'model_not_found', 'message': 'The model `gpt-5-nano` has been deprecated'",
            Cause.MODEL,
            "gpt-5-nano",
        ),
        ("Project `proj_1` does not have access to model `gpt-4-turbo`", Cause.MODEL, "gpt-4-turbo"),
        ("Error code: 404 - {'detail': 'Not Found'}", Cause.MODEL, None),
        ("Error code: 402 - {'code': 402, 'msg': 'No money left'}", Cause.CREDIT, None),
        ("Error code: 403 - Country, region, or territory not supported", Cause.KEY, None),
        ("Error code: 400 - {'error': {'message': 'Organization has been restricted.'}}", Cause.REQUEST, None),
        ("Error code: 422 - {'detail': 'Field required'}", Cause.REQUEST, None),
        (f'HTTP Request: POST {OPENROUTER} "HTTP/1.1 402 Payment Required"', Cause.CREDIT, None),
        (f'HTTP Request: POST {GEMINI} "HTTP/1.1 403 Forbidden"', Cause.KEY, "gemini-2.0-flash"),
        (f"410 Client Error: Gone for url: {CHAT}", Cause.MODEL, None),
        (f'HTTP Request: POST {CHAT} "HTTP/1.1 422 Unprocessable Entity"', Cause.REQUEST, None),
        ('HTTP Request: POST https://ai.example.com/v1/chat/completions "HTTP/1.1 404 Not Found"', Cause.MODEL, None),
        ("Gemini error: 400 {'message': 'API key not valid. Please pass a valid API key.'}", Cause.KEY, None),
        (f"httpx.HTTPStatusError: Client error '404 Not Found' for url '{CHAT}'", Cause.MODEL, None),
        (f"Client error '400 Bad Request' for url '{GEMINI}?key=x'", Cause.REQUEST, "gemini-2.0-flash"),
        ("Error: OpenAI API error: 404 Not Found", Cause.MODEL, None),
        ("Gemini API request failed: 403 Forbidden", Cause.KEY, None),
        (OLD_CALL, Cause.LIBRARY, None),
    ],
)
def test_what_the_providers_say(said, cause, name):
    assert refusals(said) == [(cause, name)]


def answering(status, body):
    return httpx2.Client(transport=httpx2.MockTransport(lambda request: httpx2.Response(status, json=body)))


@pytest.mark.parametrize(
    ("status", "kind", "said", "expected"),
    [
        (404, "not_found_error", f"model: {CLAUDE}", (Cause.MODEL, CLAUDE)),
        (400, "invalid_request_error", "`temperature` is deprecated for this model.", (Cause.SETTING, "temperature")),
        (400, "invalid_request_error", "Your credit balance is too low to access the API.", (Cause.CREDIT, None)),
        (400, "invalid_request_error", "messages: at least one message is required", (Cause.REQUEST, None)),
        (401, "authentication_error", "invalid x-api-key", (Cause.KEY, None)),
        (403, "permission_error", "Your API key does not have permission to do this.", (Cause.KEY, None)),
        (402, "billing_error", "There's an issue with your billing information.", (Cause.CREDIT, None)),
    ],
)
def test_how_the_installed_anthropic_library_says_it(status, kind, said, expected):
    """Its wording has changed once. This uses whichever version is installed."""
    body = {"type": "error", "error": {"type": kind, "message": said}, "request_id": "req_1"}
    client = anthropic.Anthropic(api_key="x", max_retries=0, http_client=answering(status, body))
    with pytest.raises(anthropic.APIStatusError) as caught:
        client.messages.create(model=CLAUDE, max_tokens=10, messages=[{"role": "user", "content": "Hi"}])
    assert refusals(f"anthropic.{type(caught.value).__name__}: {caught.value}") == [expected]


@pytest.mark.parametrize(
    ("status", "said", "expected"),
    [
        (404, "The model `gpt-4-turbo` has been deprecated, learn more here: https://x", (Cause.MODEL, "gpt-4-turbo")),
        (403, "Project `proj_1` does not have access to model `gpt-4-turbo`", (Cause.MODEL, "gpt-4-turbo")),
        (400, "Unsupported parameter: 'max_tokens' is not supported with this model.", (Cause.SETTING, "max_tokens")),
        (402, "Insufficient credits. Add more using https://openrouter.ai/settings/credits", (Cause.CREDIT, None)),
        (403, "Country, region, or territory not supported", (Cause.KEY, None)),
    ],
)
def test_how_the_installed_openai_library_says_it(status, said, expected):
    body = {"error": {"message": said, "type": "invalid_request_error", "param": None, "code": None}}
    client = openai.OpenAI(api_key="x", max_retries=0, http_client=answering(status, body))
    with pytest.raises(openai.APIStatusError) as caught:
        client.chat.completions.create(model="gpt-4-turbo", messages=[{"role": "user", "content": "Hi"}])
    assert refusals(f"openai.{type(caught.value).__name__}: {caught.value}") == [expected]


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
        'HTTP Request: GET https://api.github.com/repos/acme/llm-digest/issues "HTTP/1.1 401 Unauthorized"',
        "ERROR gemini_digest: Client error '401 Unauthorized' for url 'https://hooks.example.com/T1'",
        "Claude digest: posting to https://hooks.example.com/T1 failed: 401 Unauthorized",
        "failed to push ghcr.io/acme/llm-digest:latest: unexpected status: 401 Unauthorized",
        'restartPolicy: Unsupported value: "OnFailure": supported values: "Always"',
        'mail not sent: {"statusCode":401,"name":"invalid_api_key","message":"API key is invalid"}',
        '<HttpError 400 when requesting https://youtube.googleapis.com/v3/search returned "API key not valid.">',
        '    "message": "API key not valid. Please pass a valid API key.",',
        'HTTP Request: GET https://generativelanguage.googleapis.com/v1beta/files/x "HTTP/1.1 403 Forbidden"',
        'HTTP Request: GET https://api.openai.com/v1/responses/resp_1 "HTTP/1.1 404 Not Found"',
        "529 Overloaded (request_id: req_1, path: /v1/messages, type: overloaded_error)",
        "Error code: 429 - {'error': {'message': 'Too many requests'}}",
        "OpenAI API error: 429 Too Many Requests",
        "Anthropic News: 404 Not Found",
        "OpenAI blog: 403 Forbidden",
        "LLM API at https://api.example.com/v1: 404 Not Found",
        "Error code: 500 - {'error': {'message': 'The server had an error'}}",
    ],
)
def test_what_goes_away_by_itself_or_is_no_ai(line):
    assert refusals(line) == []


def test_googles_words_about_a_key_need_a_sign_of_its_ai():
    """YouTube and Maps use the same words."""
    said = '    "message": "API key not valid. Please pass a valid API key.",'
    assert refusals("  OPENAI_API_KEY: ***", said) == []
    assert refusals("  GEMINI_API_KEY: ***", said) == refusals(said, "Gemini gave no answer") == [(Cause.KEY, None)]


@pytest.mark.parametrize(
    "line",
    [
        '    raise RuntimeError("insufficient_quota")',
        '        if "model_not_found" in str(error):',
        "    # insufficient_quota means that the account is empty",
        "tests/test_llm.py::test_reports_model_not_found PASSED",
        "✓ explains insufficient_quota to the user (3 ms)",
        "test_invalid_api_key (tests.test_llm.ErrorTest) ... ok",
        '    log.error("model_not_found and others are handled here")',
        '    logging.warning("model_not_found")',
        '  } else if (error.code === "model_not_found") {',
        '      return "insufficient_quota"',
        "ok 12 - explains insufficient_quota",
        "FAIL src/llm.test.ts > explains insufficient_quota",
    ],
)
def test_source_code_and_tests_that_only_mention_an_error(line):
    assert refusals(line) == []


@pytest.mark.parametrize(
    "start",
    [
        "##[error]",
        "##[warning]",
        "✗ ",
        "✘ ",
        "❌ ",
        "FAILED to ask the AI: ",
        "FAIL: ",
        "returned 404: ",
        "raised ",
        "printing failed: ",
        "if this goes on, ask for help: ",
        "log.txt: ",
    ],
)
def test_a_real_error_however_its_line_begins(start):
    assert refusals(start + GONE) == [(Cause.MODEL, "gpt-4-turbo")]


@pytest.mark.parametrize(
    "line",
    [
        f"404 Client Error: Not Found for url: {GEMINI}?key=AIzaInvented",
        f'HTTP Request: POST {GEMINI}?key=AIzaInvented "HTTP/1.1 404 Not Found"',
        f'HTTP Request: POST {GEMINI}?key=AIzaInvented "HTTP/1.1 401 Unauthorized"',
        "Incorrect API key provided: sk-invented-key",
        "gsk_Invented7Yk2mixedUpKey is not a valid model ID",
        "The model `AQ.Invented7Yk2mixedUpKey` does not exist",
        "The model `xai-Invented7Yk2mixedUpKey` does not exist",
        "The model `hf_Invented7Yk2mixedUpKey` does not exist",
        "The model `pplx-Invented7Yk2mixedUpKey` does not exist",
        "The model `nvapi-Invented7Yk2mixedUpKey` does not exist",
        "The model `ghp_Invented7Yk2mixedUpKey` does not exist",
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
        (f'HTTP Request: POST {GEMINI} "HTTP/1.1 403 Forbidden"', "HTTP 403 from generativelanguage.googleapis.com"),
        (f"404 Client Error: Not Found for url: {AZURE}", "HTTP 404 from openai.azure.com"),
        (f"404 Client Error: Not Found for url: {OWN}", "HTTP 404 from an address for chat completions"),
        ("403 Anna Meier (request_id: Anna, type: permission_error)", "permission_error"),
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


def test_a_log_saved_with_gh_run_view():
    """It puts the job and the step before each line."""
    saved = [f"digest\tUNKNOWN STEP\t2026-12-31T06:00:12.1234567Z {line}" for line in STEP]
    first = "digest\tUNKNOWN STEP\t\ufeff2026-12-31T06:00:11.1234567Z Start"
    assert report_on([first, *saved]).filled_keys == ["OPENAI_API_KEY"]
    start = "digest\tRun python digest.py\t2026-12-31T06:00:13.1234567Z "
    assert report_on([*saved, start + GONE]).state is State.REFUSED
    assert report_on([start + "✓ explains insufficient_quota to the user (3 ms)"]).refusals == []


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
        f'HTTP Request: POST {CLAUDE_CALL}/count_tokens "HTTP/1.1 200 OK"',
        f'HTTP Request: POST {CLAUDE_CALL}/batches "HTTP/1.1 200 OK"',
        'HTTP Request: POST https://api.openai.com/v1/responses/input_tokens "HTTP/1.1 200 OK"',
        'HTTP Request: POST https://api.openai.com/v1/responses/resp_1/cancel "HTTP/1.1 200 OK"',
        'HTTP Request: POST https://api.openai.com/v1/threads/thread_1/messages "HTTP/1.1 200 OK"',
        f'HTTP Request: POST {GEMINI.replace("generateC", "batchGenerateC")} "HTTP/1.1 200 OK"',
    ],
)
def test_other_calls_say_nothing_about_the_model(line):
    assert report_on([line]).answered == 0


@pytest.mark.parametrize(
    "address",
    [
        CHAT,
        CLAUDE_CALL,
        f"{GEMINI}?key=AIzaInvented",
        GEMINI.replace("generateC", "streamGenerateC") + "?alt=sse",
        "https://eu.api.openai.com/v1/responses",
        "https://acme.openai.azure.com/openai/deployments/x/chat/completions?api-version=2024-10-21",
        "https://ai.example.com/v1/chat/completions",
    ],
)
def test_calls_that_a_model_answers(address):
    assert report_on([f'HTTP Request: POST {address} "HTTP/1.1 200 OK"']).answered == 1


def test_refused_and_answered_leaves_it_open():
    assert report_on([GONE, ANSWERED]).state is State.UNCLEAR


def test_an_app_that_goes_on_with_another_model():
    report = report_on([GONE, "Falling back to gpt-4.1"])
    assert [item.name for item in report.refusals] == ["gpt-4-turbo"]
    assert report.state is State.UNCLEAR


@pytest.mark.parametrize(
    "line",
    [
        "trying gpt-4o fallback...",
        "using gpt-6-luna instead",
        "🔄 Trying deepseek...",
        "[TRY   ] openai ...",
        "Switching to Claude",
        "Gemini model gemini-2.5-flash unavailable, trying next...",
        "trying the next model",
        "GPT-5 Mini failed -> Gemini fallback",
        "Retrying without temperature",
    ],
)
def test_ways_to_go_on(line):
    assert report_on([GONE, line]).state is State.UNCLEAR


@pytest.mark.parametrize(
    "line",
    [
        "✅ deepseek succeeded!",
        "[OK] Gemini (gemini-3.5-flash-lite) 调用成功！",  # noqa: RUF001
        "✓ claude       -> 3 names (3210ms)",
        "Gemini: success",
    ],
)
def test_another_ai_that_worked(line):
    assert report_on([GONE, *["..."] * 8, line]).state is State.UNCLEAR
    assert report_on([GONE, line, GONE]).state is State.REFUSED
    assert report_on([line, GONE]).state is State.REFUSED


@pytest.mark.parametrize(
    "line",
    ["✅ Saved 3 articles", "✔ Added [AI Tools]: A design library", "Claude was unsuccessful", "Gemini: 0 answers"],
)
def test_what_doesn_t_mean_that_another_ai_worked(line):
    assert report_on([GONE, line]).state is State.REFUSED


def test_a_success_much_later_belongs_to_something_else():
    line = "Artifact benchmark-anthropic has been successfully uploaded"
    assert report_on([GONE, *["..."] * 30, line]).state is State.REFUSED


@pytest.mark.parametrize(
    "line",
    [
        "DeprecationWarning: The `punycode` module is deprecated. Please use a userland alternative instead.",
        "Please try again",
        "Retrying in 5 s",
        "Trying again with gpt-4-turbo",
        "LLM failed for TSLA, use template fallback: OpenAI(OpenRouter) request failed",
        "Falling back to rule-based summary",
        "used cache fallback where available",
        "Please update your code to use models/gemini-3.8-flash instead",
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


@pytest.mark.parametrize(
    ("line", "name"),
    [
        ("  openai-api-key: ***", "openai-api-key"),
        ("  anthropic_api_key: ***", "anthropic_api_key"),
        ("  model-api-key: ***", "model-api-key"),
        ("  MODEL_API_KEY: ***", "MODEL_API_KEY"),
        ("  GEMINI_API_KEYS: ***", "GEMINI_API_KEYS"),
        ("  CLAUDE_CODE_OAUTH_TOKEN: ***", "CLAUDE_CODE_OAUTH_TOKEN"),
        ("export OPENAI_API_KEY=***", "OPENAI_API_KEY"),
        ('  export OPENAI_API_KEY="***"', "OPENAI_API_KEY"),
    ],
)
def test_ways_to_write_a_key(line, name):
    report = report_on([line])
    assert (report.filled_keys, report.state) == ([name], State.SILENT)


@pytest.mark.parametrize("line", ["export OPENAI_API_KEY=", 'export OPENAI_API_KEY=""', "  openai-api-key: "])
def test_ways_to_write_an_empty_key(line):
    assert report_on([line]).state is State.NO_KEY


@pytest.mark.parametrize(
    "line", ["  OPENAI_MAX_TOKENS: 500", "  llm_tokens: 5321", "  NGROK_AUTHTOKEN: ***", "  SLACK_TOKEN: ***"]
)
def test_what_is_no_key_for_an_ai(line):
    assert report_on([line]).state is State.NO_AI
    assert report_on(["  OPENAI_API_KEY:", line]).state is State.NO_KEY


@pytest.mark.parametrize(
    "line",
    [
        "  model: gpt-4o-mini",
        "  OPENAI_MODEL_NAME: deepseek-flash",
        "  review-model: anthropic/claude-sonnet-4-5",
        "Base address: https://api.openai.com/v1",
        "curl https://ai.example.com/v1/chat/completions",
        "openai.APIConnectionError: Connection error.",
        "anthropic.APITimeoutError: Request timed out.",
    ],
)
def test_other_signs_of_an_ai(line):
    report = report_on(["Start", line, line])
    assert (report.sign, report.state) == (2, State.SILENT)


@pytest.mark.parametrize(
    "line",
    [
        "Collecting openai",
        "+ @anthropic-ai/sdk@0.70.0",
        "import openai",
        "  model: Model 3",
        "  data-model: orders",
        "Read https://openai.com/blog",
    ],
)
def test_what_is_no_sign_of_an_ai(line):
    assert report_on([line]).state is State.NO_AI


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


def test_a_zip_that_was_packed_again(tmp_path):
    """Safari unpacks each download. Packed again, everything lies in one folder."""
    path = tmp_path / "logs.zip"
    with zipfile.ZipFile(path, "w") as pack:
        pack.writestr("logs_123/0_digest.txt", GONE)
        pack.writestr("logs_123/digest/2_Run python.txt", GONE)
        pack.writestr("__MACOSX/logs_123/._0_digest.txt", "Mac OS X")
    assert len(read_log(path).refusals) == 1


def zipped(name="0_digest.txt"):
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as pack:
        pack.writestr(name, GONE)
    return content.getvalue()


def locked(content):
    """Python can't lock a zip file with a password, but it believes the mark for it."""
    marked, where = bytearray(content), content.index(b"PK\x01\x02")
    marked[6], marked[where + 8] = 1, 1
    return bytes(marked)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(zipped("app.py"), id="a zip without a log"),
        pytest.param(b"PK\x05\x06" + bytes(18), id="an empty zip"),
        pytest.param(zipped()[:-30], id="a download that stopped early"),
        pytest.param(zipped().replace(b"gpt-4-turbo", b"gpt-4-turbX"), id="a damaged zip"),
        pytest.param(locked(zipped()), id="a zip with a password"),
        pytest.param(gzip.compress(GONE.encode()), id="gzip"),
        pytest.param(GONE.encode("utf-16-le"), id="UTF-16 without its mark"),
    ],
)
def test_a_file_that_holds_no_log(tmp_path, content):
    path = tmp_path / "job.log"
    path.write_bytes(content)
    with pytest.raises(ConfigError, match=r"job\.log holds no log that shiftlock can read"):
        read_log(path)


def test_a_log_with_some_binary_rubbish(tmp_path):
    path = tmp_path / "job.log"
    path.write_bytes(b"\0\0\1\2 " + GONE.encode())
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
        ([GONE, "Falling back to gpt-4.1"], ExitCode.INCONCLUSIVE, "a call is refused, and the app tries another way"),
        (
            ["Error code: 400 - Sorry"],
            ExitCode.INCONCLUSIVE,
            "shiftlock doesn't know this reason. Look it up in the log",
        ),
        ([OLD_CALL], ExitCode.NO_GO, "Your version of the library no longer has this call. Update the code"),
        ([GONE, "✅ deepseek succeeded!"], ExitCode.INCONCLUSIVE, "but then another AI seems to have worked"),
        ([f"400 Client Error: Bad Request for url: {CHAT}"], ExitCode.INCONCLUSIVE, "at least one request is refused"),
        (["  OPENAI_API_KEY: "], ExitCode.INCONCLUSIVE, "the key for the AI is empty (OPENAI_API_KEY)"),
        (["  OPENAI_API_KEY: ***"], ExitCode.INCONCLUSIVE, "the log doesn't say whether the AI answered"),
        (["Start", "  model: gpt-4o-mini"], ExitCode.INCONCLUSIVE, "whether the AI answered. It names one (line 2)"),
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
    with zipfile.ZipFile("logs.zip", "w") as pack:
        pack.writestr("0_job.txt", "  model: gpt-4o-mini")
    assert "whether the AI answered. It names one\n" in health("--log", "logs.zip").output


def test_one_source_at_a_time(log):
    name = log(GONE)
    for arguments in ([], [name, "--log", name], ["--log", name, "--github", "me/app"]):
        result = health(*arguments)
        assert isinstance(result.exception, ConfigError) and "--github" in str(result.exception)
    for option in (["--since", "2026-12-11"], ["--model", "gpt-4o"], ["--field", "a"], ["--date-field", "b"]):
        result = health("--log", name, *option)
        assert isinstance(result.exception, ConfigError) and "saved data" in str(result.exception)
