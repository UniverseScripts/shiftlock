"""The words by which a line of a log shows how a call to an AI ended."""

import re
from dataclasses import dataclass
from enum import StrEnum

from shiftlock.providers.base import ACCOUNT_PROBLEM
from shiftlock.security import redact

HTTP = "HTTP "

NAME = r"([\w.:/@-]{1,100}\w)"
QUOTE = r"\\?[`'\"]"
AZURE = "openai.azure.com"
HOSTS = re.compile(
    r"(?:\w\w\.)?api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com"
    r"|(?:[\w-]{1,40}-)?aiplatform\.googleapis\.com|openrouter\.ai|api\.groq\.com|api\.mistral\.ai|api\.deepseek\.com"
    rf"|models\.github\.ai|\w[\w-]{{0,80}}\.{re.escape(AZURE)}"
)
OTHER_ADDRESS = re.compile(rf"https?://(?!{HOSTS.pattern})")
ADDRESS = re.compile(r"https?://(?P<host>[\w.-]{1,100})(?::\d{1,5})?(?P<path>/[^\s\"'?]{0,300})?")
# Other paths count tokens, cancel a batch or look up an old answer. Google has the model in the address.
ASKS_A_MODEL = re.compile(
    rf"(?:models/{NAME}:(?:streamG|g)enerateContent|/completions|/responses|/v1/messages)[^\w/-]{{0,3}}$"
)
CHAT = re.compile(r"/chat/completions[^\w/-]{0,3}$")  # the form that most providers have taken over from OpenAI
# As the Python libraries requests and httpx word an error, and as httpx logs every call.
STATUS_BEFORE = re.compile(
    r"(\d{3}) Client Error: [A-Za-z ]{0,40} for url: $|Client error '(\d{3}) [A-Za-z ]{0,40}' for url '$"
)
STATUS_AFTER = re.compile(r"[^\s\"]{0,400}\s+\"HTTP/[\d.]+ (\d{3})\b")


class Cause(StrEnum):
    """Only what doesn't go away by itself. A busy provider or a limit per minute may be over at the next run."""

    MODEL = "model"
    SETTING = "setting"
    CREDIT = "credit"
    KEY = "key"
    LIBRARY = "library"
    REQUEST = "request"  # shiftlock doesn't know why, so it may be this one request only


@dataclass(frozen=True)
class Refusal:
    line: int
    cause: Cause
    name: str | None  # the model or the setting
    said: str  # the provider's words that shiftlock knows, and nothing else of the line
    goes_on: bool = False  # the next lines speak of another model


BY_STATUS = {
    400: Cause.REQUEST,
    401: Cause.KEY,
    402: Cause.CREDIT,
    403: Cause.KEY,
    404: Cause.MODEL,
    410: Cause.MODEL,
    422: Cause.REQUEST,
}
GOOGLES_WORDS = "API key not valid"  # also those of YouTube and Maps
# A line often holds several of these. The more one tells, the earlier it stands.
SAYS = [
    (
        Cause.MODEL,
        rf"The model {QUOTE}{NAME}{QUOTE} (?:has been (?:deprecated|decommissioned)|does not exist)"
        rf"|does not have access to model {QUOTE}{NAME}{QUOTE}"
        rf"|models/{NAME} is (?:not found for API version|no longer available)"
        rf"|(?<![\w.:/@-]){NAME} is not a valid model ID"
        rf"|No endpoints found for {NAME}"
        rf"|not_found_error\W{{1,9}}message\W{{1,9}}model: {NAME}"
        rf"|\b404 model: {NAME}(?= \([^()]{{0,300}}type: not_found_error\))"
        rf"|issue with the selected model \({NAME}(?=\))",
    ),
    (
        Cause.SETTING,
        r"Unsupported (?:parameter|value): \\?[`']([\w.\[\]]{2,60})\\?[`']|`(\w{2,60})` is deprecated for this model",
    ),
    (
        Cause.KEY,
        r"Incorrect API key provided|code\W{1,9}invalid_api_key|invalid x-api-key|You didn't provide an API key"
        r"|x-api-key header is required|api_key client option must be set|Could not resolve authentication method"
        r"|not scoped to a workspace|Invalid API key(?= \W Fix external API key)|Please run /login|OAuth token revoked",
    ),
    (
        Cause.CREDIT,  # its words include the one about the workspace
        rf"{ACCOUNT_PROBLEM.pattern}|You have no credits remaining|Credit balance is too low"
        r"|exceeded your current quota(?=.{0,120}platform\.openai)"  # Google says it about a limit per minute, too
        r"|prepayment credits are depleted|Insufficient Balance",
    ),
    (Cause.MODEL, "model_not_found|This model is unavailable for free"),
    (Cause.KEY, r"(?<=type: )authentication_error(?=\))|type\W{1,5}(?P<said>permission_error)\b"),
    (Cause.CREDIT, r"type\W{1,5}(?P<said>billing_error)\b"),
    (Cause.REQUEST, r"(?<=type: )invalid_request_error(?=\))"),
    (Cause.LIBRARY, r"You tried to access openai\.\w+, but this is no longer supported in openai>=1\.0\.0"),
]
RULES = [(cause, re.compile(words)) for cause, words in SAYS]
ERROR_CODE = re.compile(r"Error code: (\d{3})(?= - )")  # the libraries of OpenAI and Anthropic
# These words are everybody's, so an AI must stand next to them, and no address of somebody else. Without "API", a 404
# is often the news page of the AI's company.
LOOSE = re.compile(
    r"(?<![\w/.@-])(?:openai|anthropic|claude|gemini|groq|llm|codex)(?![\w/@-])"
    r"(?:.{0,60}(?P<said>401 Unauthorized|invalid API key)"
    r"| API\b[^:]{0,30}: (?P<status>402 Payment Required|403 Forbidden|404 Not Found|410 Gone))"
    rf"|{GOOGLES_WORDS}",
    re.IGNORECASE,
)
# One of these stands in every line that matters. Looking for them first saves most of the time, and the set of their
# first letters half of the rest.
WORTH_A_LOOK = re.compile(
    "(?=[mNUqCcliwIa4AEHp_/On])"
    "(?:model|No endpoints|Unsupported|quota|[Cc]redit|limit|workspace|Insufficient|authentication|40[1-4] |410 "
    "|[Aa][Pp][Ii].?[Kk][Ee][Yy]|Client [Ee]rror|HTTP/|Error code: 4|_error|/login|OAuth|no longer supported)"
)
# A line of source code, as in a traceback or a script, and the result of a test only mention an error.
SOURCE = re.compile(
    r"^\s*(?:\}\s*)?(?:(?:raise|throw|echo|return)\b|(?:print|sys\.exit|log(?:ger|ging)?\.\w+|console\.\w+)\s*\("
    r"|#(?!#\[)|//|(?:el(?:se )?)?if\b.*(?:[:{]|\bthen)$)"
    r"|\b(?:raise|print|echo|throw new Error|sys\.exit|::error|::warning)\b\s*\(?[\"']"
)
TEST = re.compile(
    r"^\s*(?:[◇✔✓√]|(?:not )?ok \d|PASS\b|test_)|::test_|\.(?:test|spec)\.[cm]?[jt]sx?\b|\.\.\. (?:ok|FAIL|ERROR)$"
)

AN_AI = (
    r"(?:gpt|chatgpt|openai|claude|anthropic|sonnet|opus|haiku|gemini|gemma|grok|groq|deepseek|mistral|llama|qwen"
    r"|openrouter|kimi|glm)"
)
OTHER = r"(?:the |an?)? ?(?:next|other|different|fallback|backup)"
GOES_ON = re.compile(
    rf"(?:\btrying|\[try\s{{0,9}}\]|\bswitching to|\bfall(?:ing|s)? ?back to)[\W_]{{0,8}}(?:the )?(?:model )?"
    rf"(?:[\w.-]{{1,40}}/)?{AN_AI}"
    rf"|{AN_AI}[\w.:/-]{{0,60}} (?:fallback|폴백)|\busing {AN_AI}[\w.:/-]{{0,60}} instead"
    rf"|\btrying (?:the )?next\b|\bnext model\b|\b(?:trying|using|to) {OTHER} (?:model|provider)\b"
    r"|\bretrying without\b",
    re.IGNORECASE,
)
# The name of an AI right behind the mark: otherwise it is often the headline of an article.
WORKED = re.compile(
    rf"(?:[✓✔✅☑]\ufe0f?|\[OK\])\W{{0,4}}(?:{AN_AI}|llm\b)(?![_/])"
    rf"|(?<![\w-])(?:{AN_AI}|llm\b)[^'\"_]{{0,40}}"
    r"(?:\bsucce(?:eded|ss(?:ful(?:ly)?)?)\b(?!\W{1,4}(?:false|0\b))|成功|完了|완료)",
    re.IGNORECASE,
)


def refusal(number: int, line: str) -> Refusal | None:
    if SOURCE.search(line) or TEST.search(line):
        return None
    for cause, words in RULES:
        if match := words.search(line):
            said = match.groupdict().get("said") or match[0]
            name = next((group for group in match.groups() if group and group != said), None)
            return Refusal(number, cause, name and redact(name), redact(said))
    if (match := ERROR_CODE.search(line)) and (by_status := BY_STATUS.get(int(match[1]))):
        return Refusal(number, by_status, None, match[0])
    if (match := LOOSE.search(line)) and not OTHER_ADDRESS.search(line):
        cause = BY_STATUS[int(match["status"][:3])] if match["status"] else Cause.KEY
        return Refusal(number, cause, None, match["status"] or match["said"] or GOOGLES_WORDS)
    return refused_address(number, line)


def refused_address(number: int, line: str) -> Refusal | None:
    for address in ADDRESS.finditer(line):
        status, asks = status_of(line, address), asks_a_model(address)
        if status in BY_STATUS and (asks or (status == 401 and is_ai(address))):
            name = asks[1] if asks and asks.lastindex else None
            return Refusal(number, BY_STATUS[status], name, f"{HTTP}{status} from {host_of(address)}")
    return None


def has_answer(line: str) -> bool:
    return any(
        status_of(line, address) // 100 == 2 and asks_a_model(address) and line.endswith("POST ", 0, address.start())
        for address in ADDRESS.finditer(line)
    )


def is_ai(address: re.Match[str]) -> bool:
    return bool(HOSTS.fullmatch(address["host"]))


def asks_a_model(address: re.Match[str]) -> re.Match[str] | None:
    return (ASKS_A_MODEL if is_ai(address) else CHAT).search(address["path"] or "")


def status_of(line: str, address: re.Match[str]) -> int:
    found = STATUS_BEFORE.search(line, 0, address.start()) or STATUS_AFTER.match(line, address.end())
    return int(next(filter(None, found.groups()))) if found else 0


def host_of(address: re.Match[str]) -> str:
    """The name in front of Azure's and the address of somebody's own server can say who it is."""
    if not is_ai(address):
        return "an address for chat completions"
    return AZURE if address["host"].endswith(AZURE) else address["host"]


KEYS = re.compile(
    "OPENAI|ANTHROPIC|CLAUDE|GEMINI|GOOGLE_API|GOOGLE_AI|GENAI|MISTRAL|GROQ|DEEPSEEK|OPEN_?ROUTER|XAI|(?<!N)GROK|AZURE_AI"
    "|COHERE|HUGGING|HF_|PERPLEXITY|TOGETHER|FIREWORKS|CEREBRAS|MOONSHOT|KIMI|QWEN|DASHSCOPE|ZHIPU|NVIDIA|LLM|GPT|AI_"
    "|MODEL_(?:API_)?KEY"
)
IS_A_KEY = re.compile("KEY|TOKEN(?!S)|SECRET")
ASSIGNMENT = re.compile(r"(?=\s|export )\s*(?:export )?(?P<name>[A-Za-z][\w-]{1,80})(?:: ?|=)(?P<value>.*)")
MODEL = re.compile(rf"(?:[\w.-]{{1,40}}/)?(?:{AN_AI}|o\d\b|mixtral|magistral|codestral|command-|sonar)", re.IGNORECASE)
GITHUB_MODELS = re.compile(r"models\.github\.ai|models\.inference\.ai\.azure\.com|actions/ai-inference")
LIBRARY_ERROR = re.compile(r"\b(?:openai|anthropic|groq|mistralai|google\.genai)\.(?:\w{1,40}\.){0,3}\w{0,60}Error\b")
GOOGLE = re.compile(r"gemini|generativelanguage|google_(?:gen)?ai|google_api_key|google\.genai", re.IGNORECASE)


def ai_of_key(name: str) -> str | None:
    """Which AI a key is for, by its name."""
    name = name.upper().replace("-", "_")
    return match[0] if IS_A_KEY.search(name) and (match := KEYS.search(name)) else None


def names_an_ai(line: str) -> bool:
    """Apart from a key. The installation of a library and its name in the code are no sign: every CI job has those."""
    if (setting := ASSIGNMENT.match(line)) and re.search("(?i)model", setting["name"]):
        return bool(MODEL.match(setting["value"].strip("\"' ")))
    if "://" in line and any(is_ai(address) or asks_a_model(address) for address in ADDRESS.finditer(line)):
        return not TEST.search(line)
    return "Error" in line and bool(LIBRARY_ERROR.search(line)) and not TEST.search(line)
