"""Find the requests to a chat model in source code, and the settings that stand in them. Nothing is run.

In every language a request is something in brackets that names both a `model` and `messages`: the arguments of a call,
a dictionary, an object or a struct.
"""

import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import NamedTuple

UNKNOWN = object()  # the code works the value out while it runs

SETTINGS = (
    *("temperature", "top_p", "top_k", "logprobs", "presence_penalty", "frequency_penalty", "logit_bias"),
    *("max_tokens", "stop", "tools", "functions", "tool_choice", "reasoning_effort"),
)
API_NAMES = {name.replace("_", ""): name for name in ("model", "messages", *SETTINGS)}  # maxTokens, MaxTokens

# '{"model": ...}' is the body of a curl command, so it counts as code.
TEXT = (
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\[\s\S]|[^"\\\n])*"'
    r'|\'(?!\{\s*")(?:\\[\s\S]|[^\'\\\n])*\'|`(?:\\[\s\S]|[^`\\])*`'
)
HASH_COMMENTS = re.compile(rf"(?P<text>{TEXT})|#[^\n]*")
SLASH_COMMENTS = re.compile(rf"(?P<text>{TEXT})|//[^\n]*|/\*[\s\S]*?\*/")
USE_HASH = set(
    [".py", ".rb", ".r", ".jl", ".ex", ".exs", ".pl", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".yml", ".yaml", ".toml"]
)
TOKEN = re.compile(rf"{TEXT}|([()\[\]{{}},;])")
SPACE = re.compile(r"\s*")
# model=MODEL, model: MODEL, "model": MODEL, 'model' => MODEL
PAIR = re.compile(r"(?:([A-Za-z_]\w*)|([\"'`])(\w+)\2)(\?)?\s*(?:=>|=(?![=>])|:(?![:=]))")
NAME_ONLY = re.compile(r"([A-Za-z_]\w*)\s*(?=[,}])")  # { model, messages }

OPENAI_CALL = re.compile(
    r"(?:chat\.completions\.(?:with_\w+\.)?(?:create|parse|stream|runTools)|ChatCompletion\.a?create)\s*$"
)
CLAUDE_CALL = re.compile(r"\bmessages\.(?:with_\w+\.)?(?:create|parse|stream)\s*$")
OPENAI_SIGN = re.compile(r"chat/completions|chat\.completions|ChatCompletion\b")
CLAUDE_SIGN = re.compile(r"v1/messages|\bmessages\.(?:with_\w+\.)?(?:create|parse|stream)\b")
ABOUT_CLAUDE = re.compile("anthropic|claude", re.IGNORECASE)  # Twilio has a messages.create, too
HOST = re.compile(
    r"api\.(?P<own>openai|anthropic)\.com"
    r"|openrouter\.ai|models\.github\.ai|azure\.com|AzureOpenAI\(|generativelanguage|dashscope|:11434"
    r"|(?:router|api-inference)\.huggingface\.co"
    r"|api\.(?:groq|deepseek|together|mistral|x|perplexity|cerebras|fireworks|moonshot|siliconflow|nvidia)\."
)
CONSTANT = re.compile(r"\s*(?:export\s+)?(?:const\s+)?([A-Z][A-Z0-9_]+)\s*(?::[^=\n]{0,40})?=(?![=>])")
IN_CAPITALS = re.compile(r"\b[A-Z][A-Z0-9_]+\b")
CHOOSES_A_HOST = re.compile(r"base_?url|AzureOpenAI\(", re.IGNORECASE)
BEFORE = 80  # letters before a bracket that hold the name of the call
CLOSE_BY = 1500  # letters between an address and its request, about 40 lines

TYPE = re.compile(r"&?(?:str|string|String|Option<.*>)")  # model: string
DEFINITION = re.compile(r"\s*(?::[^={;()]*)?(?:=>|\{)")  # function ask({ model, messages }) {
TAKEN_APART = re.compile(r"\s*=(?![=>])")  # const { model, messages } = body
NOT_SENT = re.compile(r"(?:\w+\.)*(?:None|null|nil|undefined|NOT_GIVEN|NotGiven\(\)|omit|Omit\(\))|\[\s*\]|\{\s*\}")
NUMBER = re.compile(r"(-?\d*\.?\d+)[fFdD]?")


@dataclass(frozen=True)
class Setting:
    line: int
    value: object  # a number, a text, True or False, or UNKNOWN


@dataclass(frozen=True)
class Call:
    path: str
    provider: str
    model: str  # as the code puts it: "gpt-4o" in quotes, or a name such as MODEL
    model_line: int
    settings: dict[str, Setting]


@dataclass
class Brackets:
    start: int
    outer: "Brackets | None"
    end: int = 0
    pairs: dict[str, tuple[int, str]] = field(default_factory=dict)  # by name: where it stands, and its value
    is_type: bool = False  # { model?: string }
    pending: tuple[str, int, int] | None = None


class Address(NamedTuple):
    start: int
    owner: str | None  # None for another host


def calls_in(path: str, text: str) -> list[Call]:
    to_openai, to_claude = bool(OPENAI_SIGN.search(text)), bool(CLAUDE_SIGN.search(text))
    if not (to_openai or to_claude):
        return []
    to_claude &= bool(ABOUT_CLAUDE.search(text))
    sign = None if to_openai == to_claude else "openai" if to_openai else "anthropic"
    text = without_comments(path, text)
    addresses = addresses_in(text)
    calls = []
    for found in list(brackets_in(text)):
        if not {"model", "messages"} <= found.pairs.keys() or found.is_type or TYPE.fullmatch(found.pairs["model"][1]):
            continue
        if provider := provider_of(text, found, addresses, sign):
            calls.append(to_call(path, text, provider, found))
    return calls


def without_comments(path: str, text: str) -> str:
    """The same text with spaces for the comments, so that everything else stays where it was."""
    comments = HASH_COMMENTS if PurePath(path).suffix.lower() in USE_HASH else SLASH_COMMENTS
    last_end = text.rfind("*/") + 1
    text = text[:last_end] + text[last_end:].replace("/*", "  ")  # never closed: looking for the end would take long
    return comments.sub(lambda found: found[0] if found["text"] else re.sub(r"[^\n]", " ", found[0]), text)


def brackets_in(text: str) -> Iterator[Brackets]:
    """Everything in brackets. A bracket too many, such as one in a regular expression, only spoils its surroundings."""
    still_open: list[Brackets] = []
    for token in TOKEN.finditer(text):
        sign = token[1]
        if sign is None:  # a text
            continue
        if sign in "([{":
            still_open.append(Brackets(token.start(), still_open[-1] if still_open else None))
        elif not still_open:
            continue
        current = still_open[-1]
        if current.pending:
            name, place, value_at = current.pending
            current.pairs.setdefault(name, (place, text[value_at : token.start()].strip()))
            current.pending = None
        if sign in ")]}":
            current.end = token.end()
            yield still_open.pop()
        else:
            read_name(text, token.end(), current)


def read_name(text: str, after: int, current: Brackets) -> None:
    """What stands behind a bracket or a comma: name=value, or only a name."""
    space = SPACE.match(text, after)
    place = space.end() if space else after
    if pair := PAIR.match(text, place):
        current.is_type |= bool(pair[4])
        if name := api_name(pair[1] or pair[3]):
            current.pending = (name, place, pair.end())
    elif text[current.start] == "{" and (alone := NAME_ONLY.match(text, place)) and (name := api_name(alone[1])):
        current.pairs.setdefault(name, (place, alone[1]))


def api_name(name: str) -> str | None:
    return API_NAMES.get(name.replace("_", "").lower())


def addresses_in(text: str) -> list[Address]:
    """Where a known host is named, and where a constant is used that holds its address."""
    found = [Address(address.start(), address["own"]) for address in HOST.finditer(text)]
    constants: dict[str, set[str | None]] = {}
    for address in found:
        line = text[max(0, address.start - 200) : address.start].rpartition("\n")[2]
        if constant := CONSTANT.match(line):
            constants.setdefault(constant[1], set()).add(address.owner)
    owners = {name: next(iter(owners)) for name, owners in constants.items() if len(owners) == 1}
    if owners:
        found += [Address(word.start(), owners[word[0]]) for word in IN_CAPITALS.finditer(text) if word[0] in owners]
    return sorted(found, key=lambda address: address.start)


def provider_of(text: str, found: Brackets, addresses: list[Address], sign: str | None) -> str | None:
    """Who gets this request? None if it isn't one, if it goes to another host, or if the code leaves that open."""
    library = library_called(text, found)
    if not library and not is_a_value(text, found):
        return None
    if library and not CHOOSES_A_HOST.search(text):
        return library
    after = bisect_left(addresses, found.start, key=lambda address: address.start)
    around = addresses[max(0, after - 1) : after + 1]
    nearest = min(around, key=lambda address: abs(address.start - found.start), default=None)
    if nearest and abs(nearest.start - found.start) < CLOSE_BY:
        return nearest.owner and (library or nearest.owner)
    if addresses and not any(address.owner for address in addresses):
        return None
    return library or sign


def library_called(text: str, found: Brackets) -> str | None:
    """Whose library gets this request: create(model=...) or create({ model: ... })."""
    for brackets in (found, found.outer):
        if brackets and text[brackets.start] == "(":
            before = text[max(0, brackets.start - BEFORE) : brackets.start]
            if OPENAI_CALL.search(before):
                return "openai"
            if CLAUDE_CALL.search(before):
                return "anthropic"
    return None


def is_a_value(text: str, found: Brackets) -> bool:
    """A dictionary or an object, not the arguments of some function and not a pattern that takes an object apart."""
    if text[found.start] == "(":
        return bool(re.search(r"\bdict\s*$", text[max(0, found.start - BEFORE) : found.start]))
    outer = found.outer
    in_definition = outer and text[outer.start] == "(" and outer.end and DEFINITION.match(text, outer.end)
    return not in_definition and not TAKEN_APART.match(text, found.end)


def to_call(path: str, text: str, provider: str, found: Brackets) -> Call:
    model_at, model = found.pairs["model"]
    settings = {}
    for name in SETTINGS:
        if name in found.pairs:
            place, value = found.pairs[name]
            if not NOT_SENT.fullmatch(value):
                settings[name] = Setting(line_of(text, place), read_value(value))
    return Call(path, provider, model, line_of(text, model_at), settings)


def line_of(text: str, place: int) -> int:
    return text.count("\n", 0, place) + 1


def read_value(value: str) -> object:
    if number := NUMBER.fullmatch(value):
        return float(number[1])
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if quoted := re.fullmatch(r"([\"'`])([^\"'`]*)\1", value):
        return quoted[2]
    return value if value[:1] in {"{", "["} else UNKNOWN
