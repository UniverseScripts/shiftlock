"""What a job's own log says about its AI calls. Many programs catch the error, and then the job ends well anyway."""

import io
import re
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TextIO

from shiftlock.files import encoding_of
from shiftlock.providers.base import ACCOUNT_PROBLEM
from shiftlock.security import redact

HTTP = "HTTP "
LONGEST_LINE = 10_000  # a longer one is read in pieces
MAX_LETTERS = 300_000_000

NAME = r"([\w.:/@-]{1,100}\w)"
HOSTS = (
    r"(?:api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com|openrouter\.ai|api\.groq\.com"
    r"|api\.mistral\.ai|api\.deepseek\.com|models\.github\.ai|\w[\w-]{0,80}\.openai\.azure\.com)"
)
# Google has the model in the address, and some programs put the key behind a question mark.
ASKS_A_MODEL = (
    rf"https://{HOSTS}/(?:[^\s\"?]{{0,60}}models/{NAME}:\w*[gG]enerateContent"
    r"|[^\s\"?]{0,120}(?:completions|responses|messages))"
)


def http_error(status: int, address: str = ASKS_A_MODEL) -> str:
    """As the Python libraries requests and httpx print it."""
    requests = rf"{status} Client Error: [A-Za-z ]{{0,40}} for url: {address}"
    return rf"{requests}|{address}[^\s\"]{{0,200}}\s+\"HTTP/[\d.]+ {status}"


ANSWERED = re.compile(rf"POST {ASKS_A_MODEL}[^\s\"]{{0,200}}\s+\"HTTP/[\d.]+ 2\d\d")


class Cause(StrEnum):
    """Only what doesn't go away by itself. A busy provider or a limit per minute may be over at the next run."""

    MODEL = "model"
    SETTING = "setting"
    CREDIT = "credit"
    KEY = "key"
    REQUEST = "request"  # the log doesn't say why, so it may be this one request only


HTTP_STATUS = {Cause.MODEL: 404, Cause.KEY: 401, Cause.REQUEST: 400}
SAYS = {
    Cause.MODEL: re.compile(
        rf"The model [`'\"]{NAME}[`'\"] (?:has been (?:deprecated|decommissioned)|does not exist)"
        rf"|models/{NAME} is (?:not found for API version|no longer available)"
        rf"|(?<![\w.:/@-]){NAME} is not a valid model ID"
        rf"|No endpoints found for {NAME}"
        rf"|not_found_error\W{{1,9}}message\W{{1,9}}model: {NAME}"
        rf"|model_not_found|This model is unavailable for free|{http_error(HTTP_STATUS[Cause.MODEL])}"
    ),
    Cause.SETTING: re.compile(
        r"Unsupported (?:parameter|value): [`'\"]([\w.\[\]]{2,60})[`'\"]|`(\w{2,60})` is deprecated for this model"
    ),
    Cause.KEY: re.compile(
        r"Incorrect API key provided|invalid_api_key|invalid x-api-key|API key not valid|You didn't provide an API key"
        r"|x-api-key header is required|api_key client option must be set|Could not resolve authentication method"
        r"|not scoped to a workspace|Error code: 401(?= - )"
        r"|(?i:openai|anthropic|claude|gemini|groq|llm|codex).{0,60}(?P<said>(?i:401 Unauthorized|invalid API key))"
        rf"|{http_error(HTTP_STATUS[Cause.KEY], f'https://{HOSTS}')}"
    ),
    Cause.CREDIT: re.compile(  # its words include the one about the workspace
        rf"{ACCOUNT_PROBLEM.pattern}|You have no credits remaining"
        r"|exceeded your current quota(?=.{0,120}platform\.openai)"  # Google says it about a limit per minute, too
        r"|prepayment credits are depleted|Insufficient Balance"
    ),
    Cause.REQUEST: re.compile(http_error(HTTP_STATUS[Cause.REQUEST])),
}
# One of these stands in every line that matters. Looking for them first saves most of the time.
WORTH_A_LOOK = re.compile(
    "model|No endpoints|Unsupported|quota|credit|limit|workspace|Insufficient|authentication|401|(?i:api.?key)"
    "|Client Error|HTTP/"
)
# A line of source code, as in a traceback or a script, and the result of a test only mention an error.
SOURCE = re.compile(
    r"^\s*(?:raise|print|echo|console\.|throw|if|elif|return|sys\.exit|logger?\.|#|//)"
    r"|\b(?:raise|print|echo|throw new Error|sys\.exit|::error|::warning)\b\s*\(?[\"']"
)
TEST = re.compile(r"^\s*(?:[◇✔✓✗✘√]|ok \d|not ok|PASS|FAIL|test_)|::test_|\.\.\. (?:ok|FAIL|ERROR)$")
GOES_ON = re.compile(r"\btrying (?!again|to\b)|fall(?:ing|s)?[ -]?back|switching to|next model", re.IGNORECASE)
LINES_TO_GO_ON = 3

AI = (
    "OPENAI|ANTHROPIC|CLAUDE|GEMINI|GOOGLE_A|GOOGLE_GENAI|GENAI|MISTRAL|GROQ|DEEPSEEK|OPEN_?ROUTER|XAI|GROK|AZURE_AI"
    "|COHERE|HUGGING|HF_|PERPLEXITY|TOGETHER|FIREWORKS|CEREBRAS|MOONSHOT|KIMI|QWEN|DASHSCOPE|ZHIPU|NVIDIA|LLM|GPT|AI_"
)
KEY_LINE = re.compile(rf"^\s+(?P<name>\w*(?:{AI})\w*): ?(?P<value>.*)$")
IS_A_KEY = re.compile("KEY|TOKEN|SECRET")
GITHUB_MODELS = re.compile(r"models\.github\.ai|models\.inference\.ai\.azure\.com|actions/ai-inference")
GITHUB_TIME = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ")
COLOUR = re.compile(r"\x1b\[[0-9;]*m")


@dataclass(frozen=True)
class Refusal:
    line: int
    cause: Cause
    name: str | None  # the model or the setting
    said: str  # the provider's words that shiftlock knows, and nothing else of the line
    goes_on: bool = False  # the next lines speak of another model


class State(StrEnum):
    REFUSED = "refused"
    NO_KEY = "no key"
    UNCLEAR = "unclear"
    ANSWERED = "answered"
    SILENT = "silent"
    NO_AI = "no AI"


@dataclass(frozen=True)
class LogReport:
    refusals: list[Refusal]
    answered: int
    empty_keys: list[str]
    filled_keys: list[str]

    @property
    def state(self) -> State:
        if self.refusals:
            is_open = self.answered or all(one.goes_on or one.cause is Cause.REQUEST for one in self.refusals)
            return State.UNCLEAR if is_open else State.REFUSED
        if self.answered:
            return State.ANSWERED
        if self.empty_keys and not self.filled_keys:
            return State.NO_KEY
        return State.SILENT if self.filled_keys else State.NO_AI


def report_on(lines: Iterable[str]) -> LogReport:
    refusals: list[Refusal] = []
    goes_on: set[int] = set()
    keys: dict[str, bool] = {}
    answered, in_script = 0, False
    number, goes_on_there = 0, False
    for raw in lines:
        number += not goes_on_there
        goes_on_there = len(raw) == LONGEST_LINE and not raw.endswith("\n")
        line = GITHUB_TIME.sub("", raw)
        if "\x1b" in line:
            line = COLOUR.sub("", line)
        in_script = line.startswith("##[group]Run ") or (in_script and not line.startswith("##[endgroup]"))
        if line[:1].isspace() and (key := KEY_LINE.match(line)) and IS_A_KEY.search(key["name"]):
            keys[key["name"]] = bool(key["value"].strip()) or keys.get(key["name"], False)
        if GITHUB_MODELS.search(line):
            keys["GITHUB_TOKEN"] = True
        if not in_script and WORTH_A_LOOK.search(line):
            answered += bool(ANSWERED.search(line))
            refusals += filter(None, [refusal(number, line)])
        if refusals and refusals[-1].line >= number - LINES_TO_GO_ON and GOES_ON.search(line):
            goes_on.update(range(number - LINES_TO_GO_ON, number + 1))
    empty = [name for name, filled in keys.items() if not filled]
    return LogReport(
        refusals=[replace(one, goes_on=one.line in goes_on) for one in refusals],
        answered=answered,
        empty_keys=empty,
        filled_keys=[name for name in keys if name not in empty],
    )


def refusal(number: int, line: str) -> Refusal | None:
    for cause, words in SAYS.items():
        if (match := words.search(line)) and not SOURCE.search(line) and not TEST.search(line.rstrip()):
            said = match.groupdict().get("said") or match[0]
            name = next((group for group in match.groups() if group and group != said), None)
            if address := re.search(f"https://({HOSTS})", said):  # the rest of it can hold a key
                said = f"{HTTP}{HTTP_STATUS[cause]} from {address[1]}"
            return Refusal(number, cause, name, redact(said))
    return None


def is_pack(path: Path) -> bool:
    return zipfile.is_zipfile(path)


def read_log(path: Path) -> LogReport:
    if is_pack(path):
        with zipfile.ZipFile(path) as pack:
            return report_on(lines_of_pack(pack))
    with path.open(encoding=encoding_of(path), errors="replace") as file:
        return report_on(pieces(file))


def lines_of_pack(pack: zipfile.ZipFile) -> Iterator[str]:
    """GitHub packs one file for each job, and the same lines again in one folder for each job."""
    for entry in pack.infolist():
        if "/" not in entry.filename:
            with pack.open(entry) as file:
                yield from pieces(io.TextIOWrapper(file, encoding="utf-8", errors="replace"))


def pieces(file: TextIO) -> Iterator[str]:
    letters = 0
    while letters < MAX_LETTERS and (line := file.readline(LONGEST_LINE)):
        letters += len(line)
        yield line
