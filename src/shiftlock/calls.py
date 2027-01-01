"""Find the requests to a chat model in source code, and the settings that stand in them. Nothing is run.

In every language a request is something in brackets that names both a `model` and `messages`: the arguments of a call,
a dictionary, an object or a struct.
"""

import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

from shiftlock.fix import ASSISTANT_LAST, ROLE_FUNCTION
from shiftlock.hosts import NOWHERE, OTHER, SIGN, STRUCTS, Hosts
from shiftlock.source import TAKEN_APART, Pair, Source, Span

UNKNOWN = object()  # the code works the value out while it runs

SETTINGS = (
    *("temperature", "top_p", "top_k", "logprobs", "presence_penalty", "frequency_penalty", "logit_bias"),
    *("max_tokens", "stop", "tools", "functions", "tool_choice", "reasoning_effort"),
)
NAMES = {"model", "messages", "extra_body", *SETTINGS}
OTHER_SPELLINGS = {name.replace("_", ""): name for name in NAMES}  # MaxTokens, maxTokens
# In these languages the library translates its own spelling into the names of the API
TRANSLATED = {".go", ".cs", ".php", ".swift", ".kt", ".kts", ".java", ".scala", ".groovy", ".dart", ".fs", ".vb"}

# del body["max_tokens"]; body.pop("max_tokens"); { k: v ... if k != "max_tokens" }
NAMED = rf"(?P<{{}}>{'|'.join(SETTINGS)})\b"
TAKEN_OUT = re.compile(
    rf"\b(?:del|delete|unset\s*+\()\s*+\$?[\w.]+\s*+(?:\[\s*+[\"'`:]|\.|->){NAMED.format('deleted')}"
    rf"|\.(?:pop|delete|[rR]emove|except!?)\s*+\(\s*+[\"':]{NAMED.format('popped')}"
    rf"|(?:!==?|\bnot\s++in)\s*+[(\[{{]?\s*+[\"'](?!stop\b){NAMED.format('filtered')}"  # not finish_reason != "stop"
)
LEFT_BEHIND = re.compile(r"\{([^{}]{1,400}),\s*\.\.\.\w+\s*\}\s*=(?![=>])")  # { max_tokens, ...rest } = body

MESSAGES = re.compile(r"\b[Mm]essages\b")
# What a file needs to be worth reading: the methods of a library, its types or the address of an API
TYPES_OF_LIBRARIES = "|".join(names.pattern for names in STRUCTS.values())
WORTH_READING = re.compile(rf"{SIGN.pattern}|[mM]essages\s*(?:\?\.|!?\.|->)|chat\s*\(|{TYPES_OF_LIBRARIES}")

TYPE = re.compile(r"&?(?:'\w+\s+)?(?:str|string|String|Option<.*>|Optional\[.*\]|[\w.]+\[\])")  # model: string
TYPE_BEFORE = re.compile(
    r"\b(?:interface|struct|class|enum|trait|protocol)\s+\w[^;{}()=]*$|\btype\s+\w+[^;{}()=]*=\s*$|\bas\s*$|<\s*$"
    r"|\btype\s+\w+\s+struct\s*$"
)
SCHEMA = re.compile(r"(?:z|zod|[jJ]oi|[yY]up|Type|t|v|S|Schema)\s*\.\s*[a-zA-Z]+\s*\(")  # z.string()
SCHEMA_KEYS = {"type", "$ref", "ref", "items", "enum", "anyOf", "description"}
IMPORTED = re.compile(r"\b(?:import|export)\s+(?:type\s+)?(?:[\w$]+\s*,\s*)?$")  # import { model, messages } from
OBJECT = re.compile(r"\b(?:dict|array|list)\s*$")  # dict(model=MODEL)

NOT_SENT = re.compile(r"(?:\w+\.)*(?:None|null|nil|undefined|NOT_GIVEN|NotGiven\(\)|omit|Omit\(\))|\[\s*\]|\{\s*\}")
NUMBER = re.compile(r"(-?(?:\d+(?:\.\d*)?|\.\d+))[fFdD]?")
IN_GO = re.compile(r"(?:openai|anthropic|param)\.(?:Float|Int|Bool|String|NewOpt)\((.*)\)")  # openai.Float(0.2)
FUNCTION_ROLE = re.compile(r"\brole[\"']?\s*(?:=>|:|=(?!=))\s*[\"']function[\"']")


class Setting(NamedTuple):
    line: int
    value: object  # a number, a text, True or False, or UNKNOWN


class Piece(NamedTuple):
    text: str
    line: int


@dataclass(frozen=True)
class Call:
    path: str
    provider: str | None  # None if the code leaves open who gets it
    models: list[Piece]  # what the call says, such as MODEL or "gpt-4o", and then what its names stand for
    settings: dict[str, Setting]
    is_open: bool = False  # the code may send more settings than these


def calls_in(path: str, text: str) -> list[Call]:
    if not (MESSAGES.search(text) and WORTH_READING.search(text)):
        return []
    source = Source(path, text)
    hosts = Hosts(source)
    found = requests_in(source)
    source.hidden = {pairs["model"].at for _, pairs in found}
    sends_itself = bool(SIGN.search(source.text))
    calls: list[Call] = []
    requests: set[int] = set()
    for index, pairs in found:
        if is_description(source, index, pairs) or any(outer in requests for outer in outers_of(source, index)):
            continue
        is_sent = hosts.library_around(index) or is_struct(source, index)
        if not is_sent and not (sends_itself and is_body(source, index)):
            continue
        requests.add(index)
        owner = hosts.owner_of(index)
        if owner not in {OTHER, NOWHERE}:
            calls.append(to_call(source, path, owner, index, pairs))
    return calls


def requests_in(source: Source) -> list[tuple[int, dict[str, Pair]]]:
    """All brackets that name both a model and messages."""
    around = {source.around(place.start()) for place in MESSAGES.finditer(source.text)} - {-1}
    found = ((index, pairs_of(source, index)) for index in sorted(around))
    return [(index, pairs) for index, pairs in found if {"model", "messages"} <= pairs.keys()]


def pairs_of(source: Source, index: int) -> dict[str, Pair]:
    """What these brackets give to the names of the API."""
    return in_names_of_the_api(source, source.pairs(index))


def in_names_of_the_api(source: Source, pairs: dict[str, Pair]) -> dict[str, Pair]:
    found: dict[str, Pair] = {}
    for name, pair in pairs.items():
        if name not in NAMES and not pair.quoted and source.ending in TRANSLATED:
            name = OTHER_SPELLINGS.get(name.replace("_", "").lower(), name)
        if name in NAMES:
            found.setdefault(name, pair)
    return found


def outers_of(source: Source, index: int) -> Iterator[int]:
    while (index := source.outers[index]) >= 0:
        yield index


def is_struct(source: Source, index: int) -> bool:
    name = source.name_before(source.starts[index])
    return any(names.fullmatch(name) for names in STRUCTS.values())


def is_description(source: Source, index: int, pairs: dict[str, Pair]) -> bool:
    """An interface or a schema says what a request looks like. A block of code isn't one either."""
    start = source.starts[index]
    if source.is_block(index) or TYPE_BEFORE.search(source.code, max(0, start - 200), start):
        return True
    if source.sign(index) == "{" and next(source.on_this_level(Span(start + 1, source.ends[index] - 1), ";"), 0):
        return True
    for pair in (pairs["model"], pairs["messages"]):
        value = source.text[pair.value.start : pair.value.end]
        inside = source.at(pair.value.start)
        if pair.optional or TYPE.fullmatch(value) or SCHEMA.match(value):
            return True
        if value.startswith("{") and inside >= 0 and SCHEMA_KEYS & source.pairs(inside).keys():
            return True
    return False


def is_body(source: Source, index: int) -> bool:
    """A dictionary or an object, not the arguments of some function and not a pattern that takes an object apart."""
    start = source.starts[index]
    if source.sign(index) == "(":
        return bool(OBJECT.search(source.code, max(0, start - 20), start))
    if IMPORTED.search(source.code, max(0, start - 200), start):
        return False
    while index >= 0 and not source.is_block(index):
        if index in source.functions.headers or TAKEN_APART.match(source.code, source.ends[index]):
            return False
        index = source.outers[index]
    return True


def to_call(source: Source, path: str, provider: str | None, index: int, pairs: dict[str, Pair]) -> Call:
    def read(span: Span) -> Piece:
        return Piece(source.text[span.start : span.end], source.line_of(span.start))

    more = source.more_pairs(index)
    pairs = in_names_of_the_api(source, more.pairs) | pairs
    if extra := pairs.get("extra_body"):
        pairs = pairs | pairs_of(source, inside) if (inside := source.at(extra.value.start)) >= 0 else pairs
    settings, taken_out = {}, pairs.keys() & settings_taken_out(source)
    for name in SETTINGS:
        if name in pairs.keys() - taken_out and not NOT_SENT.fullmatch(value := read(pairs[name].value).text):
            settings[name] = Setting(
                source.line_of(pairs[name].at), value if name == "tool_choice" else read_value(value)
            )
    roles = old_roles(source)
    if provider != "anthropic" and (place := closest_role(source, pairs["messages"].value, roles)) >= 0:
        settings[ROLE_FUNCTION] = Setting(source.line_of(place), True)
    if provider != "openai" and (place := started_answer(source, pairs["messages"].value)) >= 0:
        settings[ASSISTANT_LAST] = Setting(source.line_of(place), True)
    models = [read(piece) for level in source.levels(pairs["model"].value) for piece in level]
    return Call(path, provider, models, settings, is_open=bool(taken_out) or not more.is_all)


@lru_cache(maxsize=1)
def settings_taken_out(source: Source) -> set[str]:
    """Somewhere in this file, by an app that may know the rules of the new models already."""
    found = {name for taken in TAKEN_OUT.finditer(source.text) for name in taken.groupdict().values() if name}
    for names in LEFT_BEHIND.finditer(source.text):
        found.update(re.findall(r"\w+", names[1]))
    return found & set(SETTINGS)


@lru_cache(maxsize=1)
def old_roles(source: Source) -> list[int]:
    return [role.start() for role in FUNCTION_ROLE.finditer(source.text)]


def read_value(value: str) -> object:
    if wrapped := IN_GO.fullmatch(value):
        value = wrapped[1]
    if number := NUMBER.fullmatch(value):
        return float(number[1])
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if quoted := re.fullmatch(r"([\"'`])([^\"'`]*)\1", value):
        return quoted[2]
    return value if value[:1] in {"{", "["} else UNKNOWN


def closest_role(source: Source, messages: Span, roles: list[int]) -> int:
    """Where the code writes a message with the role `function`: in these messages, or else close to them.

    -1 if it doesn't, or if all of these messages are written out here.
    """
    places = [messages]
    if source.names_in(messages):
        function = source.functions.around(messages.start)
        places += [source.functions.parts[function].span] if function >= 0 else []
        places.append(Span(0, len(source.text)))
    for start, end in places:
        nearest = bisect_left(roles, start)
        if nearest < len(roles) and roles[nearest] < end:
            return roles[nearest]
    return -1


def started_answer(source: Source, messages: Span) -> int:
    """Where the code ends a list of messages with one of the assistant, which the model shall go on with."""
    index = source.at(messages.start)
    if index < 0 or source.ends[index] != messages.end or not (items := source.items(index)):
        return -1
    last = items[-1]
    role = source.pairs(source.at(last.start)).get("role") if source.at(last.start) >= 0 else None
    is_one = role and source.text[role.value.start : role.value.end].strip("\"'`") == "assistant"
    return last.start if is_one or source.text.startswith("anthropic.NewAssistantMessage(", last.start) else -1
