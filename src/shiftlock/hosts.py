"""Who gets a request: OpenAI, Anthropic, another host, nobody, or does the code leave that open? Nothing is run."""

import re
from bisect import bisect_left
from collections.abc import Iterator
from functools import cached_property
from itertools import islice

from shiftlock.source import DOT, MOST_MEANINGS, MOST_STEPS, PAIR, SCRIPTS, Definition, Source, Span

OTHER = "another host"
NOWHERE = "nowhere"  # it ends in a log, in a cache or in a function that we can't see
LOST = "lost"  # it goes on, but the code doesn't show where

WITH = rf"(?:with_\w+{DOT})?"  # with_raw_response
METHODS = {
    "openai": rf"chat{DOT}completions{DOT}{WITH}(?:create|parse|stream|runTools)"
    rf"|Chat{DOT}Completions{DOT}New(?:Streaming)?|chat\s*\(\s*\){DOT}create(?:Streamed)?"
    r"|ChatCompletion\s*\.\s*a?create|[cC]reateChatCompletion(?:Stream)?",
    "anthropic": rf"[mM]essages{DOT}(?:[bB]atches{DOT})?{WITH}(?:create|parse|stream|New(?:Streaming)?)",
}
USES = {library: re.compile(rf"\b(?:{methods})\b") for library, methods in METHODS.items()}
CALLED = {
    library: re.compile(rf"(?:{DOT})?\b(?:{methods})\s*(?:<[^<>()]{{0,80}}>)?\s*$")
    for library, methods in METHODS.items()
}
RUBY_CHAT = re.compile(rf"{DOT}chat\s*$")  # client.chat(parameters: { ... })
STRUCTS = {
    "openai": re.compile(r"(?:Create)?ChatCompletion(?:NewParams|(?:Create)?Request|CreateParams\w*)"),
    "anthropic": re.compile(r"Message(?:New|Create|BatchNew)Params\w*"),
}

# In the name of a client, a function, a key or a host that belongs to somebody else
ANOTHER_HOST = re.compile(
    r"azure|bedrock|vertex|groq|together|mistral|cerebras|fireworks|openrouter|inferenceclient|ollama|deepseek|g4f"
    r"|perplexity|gemini|google|grok|xai|moonshot|kimi|qwen|dashscope|zhipu|siliconflow|sambanova|nvidia|vllm"
    r"|lm_?studio|llama_?cpp|cohere|hugging_?face|databricks|nebius|hyperbolic|novita|deepinfra|minimax",
    re.IGNORECASE,
)
CLIENT = re.compile(
    r"\b(?:Async)?(?:OpenAI|Anthropic)(?:Client|Api|::Client\.new|::client|::factory)?\s*\("
    r"|\b(?:openai|anthropic)\.NewClient\w*\s*\("
)
MADE = re.compile(r"(?<![\w$])([A-Z]\w*)\s*\(")  # Groq(), new ZhipuAI()
# from FILE import NAMES; import NAMES from "FILE"; const NAMES = require("FILE")
IMPORTS = (
    re.compile(r"^[ \t]*+from[ \t]++(?P<file>[\w.]++)[ \t]++import\b(?P<names>[ \t]*+\([^()]*+\)|.*+)", re.MULTILINE),
    re.compile(
        r"(?:^[ \t]*+import\b|\b(?:const|let|var)\b)(?P<names>[^;\"'()=]{1,1000}?)"
        r"(?:\bfrom\s*+|=\s*+(?:await\s++import|require)\s*+\(\s*+)[\"'](?P<file>[^\"'\n]++)",
        re.MULTILINE,
    ),
)
RENAMED = re.compile(r"(\w+)(?:\s+as\s+|\s*:\s*)(\w+)")

BASE = r"(?i:(?:azure_?)?(?:(?:with_?)?(?:api_?)?base_?(?:url|uri|path)|(?:uri|api)_?base|(?:api_?)?endpoint))"
ADDRESS_NAME = re.compile(rf"{BASE}|(?i:(?:\w*_)?(?:url|uri|host(?:name)?))")
NOTHING = re.compile(r"None|null|nil|undefined|NOT_GIVEN")
ADDRESS = re.compile(
    r"https?://(?P<host>[^/\s\"'`]+)(?P<path>[^\s\"'`]*)"
    r"|(?<=[\"'`])(?P<bare>(?:[\w-]+\.)+(?:com|ai|io|dev|net|org|co|cloud)|localhost)(?::\d+)?"
    r"(?P<rest>/[^\s\"'`]*)?(?=[\"'`])"
    r"|(?<=[\"'`])(?P<own_path>/[\w./-]+)(?=[\"'`])"  # on the app's own server
)
OF_THE_API = re.compile(r"chat/completions|v1/messages")
SIGN = re.compile(rf"{OF_THE_API.pattern}|chat{DOT}completions|ChatCompletion\b")
API_HOST = re.compile(r"^(?:api|router|generativelanguage|dashscope|models)[.-]|\.azure\.com|:11434")
NAMED_IN_THE_CODE = re.compile(r"[{$]")  # https://{host}/v1
ABOUT_THE_APP = re.compile(r"(?i:referer|origin|title|site)[\"']?\s*\]?\s*(?:[:=,]|=>)\s*\w?[\"'`]?$")

# What is done to a request before it is sent, what sends it, and what never does
PACKS = re.compile(
    r"dumps?|stringify|(?:json_)?encode|marshal\w*|serialize\w*|to_?json(?:string)?|writevalueas\w+|generate|json"
    r"|dict|array|bytes?|bytearray|from|of\w*|assign|freeze|new_?(?:reader|buffer\w*)|(?:string|json)content",
    re.IGNORECASE,
)
SENDS = re.compile(r"post\w*|put|fetch\w*|axios|\w*request|ky|got|send|urlopen", re.IGNORECASE)
NEVER_SENDS = re.compile(
    r"\w*log(?:ger)?|print\w*|info|debug|warn(?:ing)?|error|trace|assert\w*|expect|to\w*equal|sha\d*\w*|md5|blake\w*"
    r"|\w*hash\w*|create|insert\w*|upsert|update\w*",  # the last ones store it in a database
    re.IGNORECASE,
)
NO_FUNCTION = {
    *("return", "await", "yield", "if", "elif", "else", "while", "for", "in", "and", "or", "not", "new", "case"),
    *("when", "unless", "throw", "raise"),
}
HEREDOC = re.compile(r"<<-?\s*[\"']?\w+[\"']?[^\n]*$")
LONGEST_COMMAND = 200  # lines
MOST_KEYS = 20  # in the name of a client, such as self.app.state.client


class Hosts:
    """Follows the requests in one file to where they go."""

    def __init__(self, source: Source) -> None:
        self.source = source
        self.known_addresses: dict[tuple[Span, bool, int], set[str | None]] = {}
        self.known_owners: dict[tuple[Span, bool], set[str]] = {}
        self.known_clients: dict[tuple[str, Span], str | None] = {}

    def owner_of(self, index: int) -> str | None:
        """Who gets what stands in these brackets?"""
        source = self.source
        if called := self.library_around(index):
            return self.owner_of_client(*called)
        struct = source.name_before(source.starts[index])
        library = next((library for library, names in STRUCTS.items() if names.fullmatch(struct)), None)
        origin, waiting = source.starts[index], [source.whole(index)]
        seen, ends = set(waiting), set()
        for step in range(5):
            owners: set[str | None] = set()
            following: list[Span] = []
            for span in waiting:
                found, further = self.way_out(span, origin, is_itself=not step)
                owners |= found
                following += [use for use in further if use not in seen]
                seen.update(further)
            ends |= owners & {LOST, NOWHERE}
            if owners := owners - {LOST, NOWHERE}:
                return only_one(owners)
            waiting = following[:20]
        if ends == {NOWHERE} and not waiting:
            return NOWHERE
        if self.is_named_after_another_host(origin):
            return OTHER
        return self.in_file[library] if library else self.by_file

    def is_named_after_another_host(self, place: int) -> bool:
        """class DeepSeekProvider, def ask_groq(...): this is who gets the requests in there."""
        for scope in (self.source.functions, self.source.classes):
            around = scope.around(place)
            while around >= 0:
                name = scope.parts[around].name
                if ANOTHER_HOST.search(name) and not re.search(r"openai|anthropic", name.lower()):
                    return True
                around = scope.outers[around]
        return False

    # Requests that a library sends

    def library_around(self, index: int) -> tuple[str, Span] | None:
        """The library that gets what stands in these brackets, and the client in front of its method."""
        source = self.source
        for _ in range(5):
            if index < 0 or source.is_block(index):
                return None
            if source.sign(index) == "(":
                if called := self.library_called(index):
                    return called
                name = source.name_before(source.starts[index])
                if not (name[:1].isupper() or PACKS.fullmatch(name)):  # Request(params=...)
                    return None
            index = source.outers[index]
        return None

    def library_called(self, index: int) -> tuple[str, Span] | None:
        source, start = self.source, self.source.starts[index]
        for library, called in CALLED.items():
            if found := called.search(source.code, max(0, start - 200), start):
                return library, Span(source.start_of_call(found.start()), found.start())
            for item in source.items(index)[:3]:  # asyncio.to_thread(client.chat.completions.create, model=...)
                if handed_over := called.search(source.code, max(item.start, item.end - 200), item.end):
                    return library, Span(source.start_of_call(handed_over.start()), handed_over.start())
        before = RUBY_CHAT.search(source.code, max(0, start - 20), start)
        if before and "parameters" in source.pairs(index):
            return "openai", Span(source.start_of_call(before.start()), before.start())
        return None

    def owner_of_client(self, library: str, client: Span) -> str | None:
        """Who gets the requests of this client, such as `client` or OpenAI(base_url=URL)?"""
        if (library, client) not in self.known_clients:
            self.known_clients[library, client] = self.follow_client(library, client)
        return self.known_clients[library, client]

    def follow_client(self, library: str, client: Span) -> str | None:
        source = self.source
        pieces = list(dict.fromkeys(islice(self.meanings_of_client(client), MOST_STEPS)))[:MOST_MEANINGS]
        names = {name for piece in pieces for _, name, _ in source.names_in(piece)}
        bases = [value for one in self.bases_set_later if one.of in names for value in source.value_of(one)]
        made, unknown, may_be_ours = 0, False, False
        for piece in pieces:
            if has_one(self.calls_named_after_others, piece):
                return OTHER
            unknown |= bool(MADE.search(source.code[piece.start : piece.end]))
            bases += source.named(BASE, piece)
            for found in CLIENT.finditer(source.code, *piece):
                made += 1
                more = source.more_pairs(source.at(found.end() - 1))  # OpenAI(**options)
                added = [name for name in more.pairs if re.fullmatch(BASE, name)]
                bases += [more.pairs[name].value for name in added]
                may_be_ours |= not more.maybe.isdisjoint(added)
        if bases := list(dict.fromkeys(bases)):
            owners = self.owners_of_bases(library, bases)
            if may_be_ours or made > len(bases):
                owners.add(library)
            owner = only_one(owners)
            has_another_key = any(has_one(self.names_of_others, piece) for piece in pieces)
            return OTHER if owners == {None} and has_another_key else owner
        if made:
            return library
        if unknown:
            return None
        is_another = ANOTHER_HOST.search(source.code, *client) or not names.isdisjoint(self.taken_from_others)
        return OTHER if is_another or self.is_named_after_another_host(client.start) else self.in_file[library]

    @cached_property
    def names_of_others(self) -> list[int]:
        """Where the file names another host, such as in GROQ_API_KEY."""
        return [found.start() for found in ANOTHER_HOST.finditer(self.source.text)]

    @cached_property
    def calls_named_after_others(self) -> list[int]:
        calls = re.finditer(r"\b([A-Za-z_]\w*+)\s*+\(", self.source.code)
        taken = self.taken_from_others
        return [found.start() for found in calls if found[1] in taken or ANOTHER_HOST.search(found[1])]

    @cached_property
    def taken_from_others(self) -> set[str]:
        """What the file imports from a library or a file that is named after another host."""
        source, taken = self.source, set()
        for found in (found for imports in IMPORTS for found in imports.finditer(source.text)):
            if source.code[found.start() : found.start("names")] != source.text[found.start() : found.start("names")]:
                continue  # it stands in a text
            names = set(re.findall(r"\w+", found["names"]))
            parts = found["file"].split("/" if "/" in found["file"] else ".")
            if ANOTHER_HOST.search(parts[0]) or ANOTHER_HOST.search(parts[-1]):
                taken |= names
            else:
                renamed = RENAMED.findall(found["names"])
                taken = taken - names | {new for old, new in renamed if ANOTHER_HOST.search(old)}
        return taken

    def meanings_of_client(self, client: Span) -> Iterator[Span]:
        yield client
        for place, name, all_keys in self.source.names_in(client):
            keys = all_keys[:MOST_KEYS]
            while not (values := self.source.picked(place, name, keys)) and keys:
                keys = keys[:-1]  # client.with_options(timeout=5)
            for value in values:
                for level in self.source.levels(value):
                    yield from level

    def owners_of_bases(self, library: str, bases: list[Span]) -> set[str | None]:
        owners: set[str | None] = set()
        for base in bases:
            is_own = NOTHING.fullmatch(self.source.text, *base)
            owners |= {library} if is_own else self.addresses(base, everywhere=True) or {None}
        return owners

    @cached_property
    def bases_set_later(self) -> list[Definition]:
        """openai.api_base = URL, config.BaseURL = URL"""
        definitions = self.source.definitions.items()
        return [one for name, known in definitions if re.fullmatch(BASE, name) for one in known if one.of]

    @cached_property
    def in_file(self) -> dict[str, str | None]:
        """By library, for a client that comes from elsewhere."""
        return {library: self.owner_in_file(library) for library in METHODS}

    def owner_in_file(self, library: str) -> str | None:
        """The only client that this file makes, or else the library's own host."""
        source = self.source
        owners: set[str | None] = set()
        for found in MADE.finditer(source.code):
            name = found[1].lower()
            is_client = ANOTHER_HOST.search(name) or CLIENT.match(source.code, found.start())
            if is_client and ("anthropic" in name) == (library == "anthropic"):
                index = source.at(found.end() - 1)
                owners.add(self.owner_of_client(library, Span(found.start(), source.ends[index])))
        if not owners:
            bases = [value for one in self.bases_set_later for value in source.value_of(one)]
            owners = self.owners_of_bases(library, bases) or {library}
        return only_one(owners)

    # Requests that the code sends itself

    def way_out(self, span: Span, origin: int, is_itself: bool) -> tuple[set[str | None], list[Span]]:
        """The owners of the addresses beside this piece of code, or the places where the code goes on with it."""
        source = self.source
        index = source.around(span.start)
        while index >= 0 and not source.is_block(index):
            name = source.name_before(source.starts[index]) if source.sign(index) == "(" else ""
            if name and (called := self.library_called(index)):
                return {self.owner_of_client(*called)}, []
            if beside := self.beside(index, span, origin):
                return beside, []
            if name and name not in NO_FUNCTION and not PACKS.fullmatch(name):
                if NEVER_SENDS.fullmatch(name):
                    return {NOWHERE}, []
                if uses := self.uses_in_own_function(name, index, span):
                    return set(), uses
                return {NOWHERE if is_itself and self.is_unknown(name, index, span) else LOST}, []
            span, index, is_itself = source.whole(index), source.outers[index], False
        if holder := source.holder_of(span):
            return set(), list(source.uses(*holder))
        if source.ending in SCRIPTS and (owners := self.in_command(span)):
            return owners, []
        return ({LOST}, []) if not (calls := self.calls_of_function_around(span)) else (set(), calls)

    def is_unknown(self, name: str, index: int, span: Span) -> bool:
        """chat({...}) and log({...}) may do anything with it. send({...}) and chat(body={...}) say what they do."""
        if SENDS.fullmatch(name) or self.source.ending in WITHOUT_OBJECTS:
            return False
        return not any(item.start < span.start < item.end for item in self.source.items(index))

    def uses_in_own_function(self, name: str, index: int, span: Span) -> list[Span]:
        """Where a function of this file uses what it gets in these brackets."""
        source, functions = self.source, self.source.functions
        items = source.items(index)
        position = next((number for number, item in enumerate(items) if item.start <= span.start < item.end), -1)
        pair = PAIR.match(source.text, *items[position])
        for function in functions.by_name.get(name, ()):
            names = source.parameters(function)
            parameter = pair["bare"] if pair else names[position] if 0 <= position < len(names) else ""
            for one in source.definitions.get(parameter or "", ()):
                if functions.around(one.at) == function:
                    return list(source.uses(parameter, one))
        return []

    def calls_of_function_around(self, span: Span) -> list[Span]:
        """Where the code goes on with a request that a function returns."""
        source, functions = self.source, self.source.functions
        around = functions.around(span.start)
        if around < 0 or not (name := functions.parts[around].name):
            return []
        before = source.code[functions.starts[around] : source.start_of_call(span.start)].rstrip()
        if not re.search(r"(?:\b(?:return|yield)|=>)(?:\s+(?:await|new))?$", before):
            return []
        return [Span(source.starts[index] - len(name), source.ends[index]) for index in source.calls_of(name)]

    def in_command(self, span: Span) -> set[str | None]:
        """Who owns the addresses in the command line around this text: curl URL -d '{...}'."""
        text = self.source.text
        start = text.rfind("\n", 0, span.start) + 1
        for _ in range(LONGEST_COMMAND):
            before = text.rfind("\n", 0, max(0, start - 1)) + 1
            line = text[before:start].rstrip()
            if not start or not (line.endswith("\\") or not line or HEREDOC.search(line)):
                break
            start = before
        end = re.compile(r"(?<!\\)(?:\n|$)").search(text, span.end)
        parts = [Span(start, span.start), Span(span.end, end.start() if end else len(text))]
        return {owner for part in parts for owner in self.addresses(part, everywhere=True)}

    def beside(self, index: int, span: Span, origin: int) -> set[str | None]:
        """Who owns the addresses next to this piece of code: post(URL, json=body), {"url": URL, "body": body}."""
        source, values = self.source, []
        pairs = source.pairs(index)
        for name, pair in pairs.items():
            if ADDRESS_NAME.fullmatch(name) and not pair.value.start <= span.start < pair.value.end:
                values.append(pair.value)
        if values and "custom_id" in pairs and OF_THE_API.match(source.text[values[0].start + 2 :]):
            return {self.in_file["openai"]}  # a line of OpenAI's batch files: "url": "/v1/chat/completions"
        items = source.items(index)
        if source.sign(index) != "{" and len(items) <= 30:
            values += [
                item
                for item in items
                if not item.start <= span.start < item.end
                and source.code[item.start] != "{"
                and not PAIR.match(source.text, *item)
            ]
        found: set[str | None] = set()
        for value in values:
            owners = self.addresses(value, everywhere=True)
            if len(owners) > 1:  # each branch has its own address, and its own request
                owners = self.addresses(value, everywhere=True, seen_from=origin) or owners
            found |= owners
        if not found and source.sign(index) == "(":
            start = source.starts[index]
            found |= self.addresses(Span(source.start_of_call(start), start))
        return found

    # Addresses

    def addresses(self, span: Span, *, everywhere: bool = False, seen_from: int = -1) -> set[str | None]:
        """Who owns the addresses in this expression. Unless it has to be one, only those of an API count."""
        asked = (span, everywhere, seen_from)
        if asked not in self.known_addresses:
            pieces = [piece for level in self.source.levels(span, seen_from) for piece in level]
            self.known_addresses[asked] = {owner for piece in pieces for owner in self.owners_in(piece, everywhere)}
        return self.known_addresses[asked]

    def owners_in(self, piece: Span, everywhere: bool) -> set[str]:
        if (piece, everywhere) not in self.known_owners:
            self.known_owners[piece, everywhere] = set(self.read_addresses(piece, everywhere))
        return self.known_owners[piece, everywhere]

    def read_addresses(self, piece: Span, everywhere: bool) -> Iterator[str]:
        text = self.source.text
        for address in ADDRESS.finditer(text, *piece):
            host = (address["host"] or address["bare"] or "").lower()
            path = address["path"] or address["rest"] or address["own_path"] or ""
            if ABOUT_THE_APP.search(text, max(0, address.start() - 60), address.start()):
                continue
            if host.endswith("api.openai.com"):
                yield "openai"
            elif host.endswith("api.anthropic.com"):
                yield "anthropic"
            elif not host:
                if everywhere and not OF_THE_API.search(path):
                    yield OTHER
            elif not NAMED_IN_THE_CODE.search(host) and (everywhere or API_HOST.search(host) or "/v1" in path):
                yield OTHER

    @cached_property
    def by_file(self) -> str | None:
        """For a request whose way the code doesn't show: the only one that this file talks to."""
        owners: set[str | None] = set(self.owners_in(Span(0, len(self.source.text)), everywhere=False))
        for library, used in USES.items():
            if used.search(self.source.code):
                owners.add(self.in_file[library])
        return only_one(owners)


# { } never holds a value here, unless it is JSON in a text
WITHOUT_OBJECTS = {".java", ".go", ".cs", ".kt", ".kts", ".swift", ".rs", ".scala", ".c", ".cc", ".cpp", ".h", ".hpp"}


def has_one(places: list[int], span: Span) -> bool:
    return bisect_left(places, span.start) < bisect_left(places, span.end)


def only_one(owners: set[str | None]) -> str | None:
    return next(iter(owners)) if len(owners) == 1 else None
