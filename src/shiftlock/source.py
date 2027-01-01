"""Source code as brackets and names, in any language that puts the settings of a call in brackets. Nothing is run."""

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import cached_property, lru_cache
from itertools import islice, pairwise
from pathlib import PurePath
from typing import NamedTuple

SCRIPTS = {"", ".sh", ".bash", ".zsh", ".fish", ".dockerfile", ".yml", ".yaml"}  # "" is a Makefile or a Dockerfile
WITH_HASH = SCRIPTS | {
    *(".py", ".rb", ".r", ".jl", ".ex", ".exs", ".pl", ".ps1", ".toml", ".tf", ".tfvars", ".hcl"),
    *(".ini", ".cfg", ".conf", ".properties", ".prompty", ".example", ".sample", ".template", ".dist"),
}
WITH_PATTERNS = {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts", ".vue", ".svelte", ".astro", ".html"}
BY_INDENTATION = {".py", ".rb", ".ex", ".exs", ".jl"}  # the others put the body of a function in { }
WITHOUT_BLOCKS = BY_INDENTATION | {".json", ".jsonc", ".json5", ".toml", ".pl"}  # here { } always holds a value
WITH_KEYWORD = {".go", ".rs", ".swift", ".kt", ".kts", ".groovy", ".scala"}  # every function begins with func or fn
FIELDS_ARE_NAMES = {".java", ".cs", ".kt", ".kts", ".swift", ".scala", ".groovy", ".dart"}  # model, not this.model
LAST_LINE_COUNTS = {".rb", ".ex", ".exs", ".rs", ".scala", ".jl", ".r"}  # as the result of a function

# A text that holds JSON counts as code: curl -d '{"model": ...}'. In a Python f-string it begins with {{.
JSON = re.compile(r'\s*\{{1,2}\s*"\w+"\s*:')
JQ = r'\s*\{\s*(?:"\w+"|\w+)\s*:'  # jq -n '{model: "gpt-4o"}'
JSON_WITH_BACKSLASHES = re.compile(r'"(\s*\{{1,2}\s*\\"(?:\\[\s\S]|\$\([^()]*\)|[^"\\])*+)"')
# /["'`]/ in JavaScript, only where no division can stand
PATTERN = r"(?P<before>=>|[(,=:!&|?\[{;+]|\breturn)\s*+/(?![/*])(?:\\.|\[(?:\\.|[^\]\\\n])*+\]|[^/\\\[\n])++/[a-z]*|"

NAME = re.compile(r"(?<![\w$])[@$]*[A-Za-z_]\w*")
NAME_IN_A_TEXT = re.compile(r"\{\s*([A-Za-z_][\w.]*)|\$([A-Za-z_]\w*)")  # f"{BASE}/chat", `${BASE}/chat`, "$BASE/chat"
DOT = r"\s*(?:\?\.|!?\.|->|::)\s*"
STEP = re.compile(rf"{DOT}\$?([A-Za-z_]\w*)|(?:\?\.)?(\()|(?:\?\.)?(\[)")
SELF = {"self", "this", "cls"}
PICKS = {"get", "fetch", "dig"}  # settings.get("model", "gpt-4o")
IS_A_KEY = re.compile(r"\s*(?:=(?![=>])|:(?!:))")  # of an argument or an entry
A_WORD = re.compile(r"\s*([\"'`])([\w.-]+)\1\s*(?=$|,|[)\]])")

KEY = r"(?:(?P<quote>[\"'`])(?P<quoted>[\w-]+)(?P=quote)\s*+\]?|:?(?P<bare>[A-Za-z_]\w*))"
PAIR = re.compile(rf"\[?{KEY}(?P<optional>\?)?\s*(?:=>|=(?![=>])|:(?![:=]))\s*")

TYPE = r"(?:\s*+\??\s*+:(?![:=])[^=\n;{}()]{0,80})?"
ASSIGNED = re.compile(
    rf"(?<![\w$@.])(?:(?P<of>\$?\w++)\s*+(?:\.|->)\s*+)*+(?P<at>@*)\$?(?P<name>[A-Za-z_]\w*+)"
    rf"{TYPE}[ \t]*(?P<sign>(?:\|\||\?\?|:)?=)(?![=>~])\s*"
)
SEVERAL = re.compile(
    r"^[ \t]*(?:(?:const|let|var|my|local)\s*)?[\[(]?((?:[\w$]+[ \t]*,[ \t]*)+[\w$]+)[\])]?[ \t]*:?=(?![=>~])\s*", re.M
)
TAKEN_APART = re.compile(r"\s*(?::\s*[^=;(){}]{1,80})?=(?![=>])\s*")  # { model, url } = settings
WITH_AS = re.compile(r"\bwith\s+([^\n]{1,300}?)\s+as\s+(\w+)")
LOOP = re.compile(
    r"\bfor\s*+\(?\s*+(?:(?:const|let|var)\s++)?[\[(]?([\w$]++(?:\s*+,\s*+[\w$]++)*+)[\])]?\s++(?:in|of)\s+"
)
ONLY_BRACKETS = re.compile(r"[\s{}()\[\];,]*$", re.M)
ON_A_CONDITION = re.compile(r"[}\s]*(?:if|else|elif|elsif|elseif|unless|case|when|default|for|foreach|while)\b")
ANOTHER_BRANCH = re.compile(r"[}\s]*(?:else|elif|elsif|elseif|case|when|default)\b")

INDENTED = re.compile(
    r"^([ \t]*)(?:((?:async[ \t]+)?def|defp|class|module|function)[ \t]+(?:self\.)?([\w.:]+[?!]?)|\S)", re.M
)
CLASS = re.compile(r"\b(?:class|struct|object|impl|enum)\s+([A-Za-z_]\w*)[^;(){}]{0,200}\{")
ARROW = re.compile(r"(?<![\w.$'\"])([A-Za-z_$][\w$]*)\s*=>")  # x => x.id
CONTROL = re.compile(
    r"\b(?:if|for|while|switch|catch|with|foreach|elseif|unless|match|when|using|lock|guard|select|return)\s*$"
    r"|\bnew\s+[\w.<>\[\], ]{1,80}$"  # new Request(url) { Content = body }
)
KEYWORD = re.compile(r"\b(?:func|fn|fun|def|init)\b[^{}\n]{0,120}$")
RESULT = re.compile(r":(?!:)|->|(?:throws|rethrows|async|const|override|noexcept|where|use)\b")
GIVEN_TO = re.compile(r"([A-Za-z_$][\w$]*)\s*(?::[^=\n]{1,80})?[=:]\s*(?:async\s*)?(?:function\s*\*?\s*)?$")
RETURNS = re.compile(r"\breturn\b(?!\s*[;\n}])\s*")
OPENS_A_BLOCK = re.compile(
    r"(?:^|\W)(?:else|try|do|finally|loop|unsafe|begin|defer|go)$"
    r"|^(?:\w+\s+)*(?:class|interface|struct|impl|enum|namespace|module|trait|object|extension)\b"
    r"|\)\s*(?:async\s+|throws\s+|const\s+)*(?::(?!:)|->|(?:throws|where)\b)[^;{}]*[\w>\]?!]$"  # ask(): Promise<string>
)
WITHOUT_BRACKETS = re.compile(r"[}\s]*(?:else\s+)?(?:if|for|while|match|switch|select|loop)\b(?!.*\breturn\b)")
GOES_ON_AFTER = re.compile(r"(?:[=?:|&+(\[{,.\\]|=>|\b(?:and|or|not|in|else|await|return|new))\s*$")
GOES_ON_BEFORE = re.compile(r"\s*(?:\?|\.(?!\.)|->|::|:|\|\||&&|\+|or\b|and\b)")

# How code adds to an object: **MORE, ...more; body["stop"] = END; body.update(MORE); Object.assign(body, more)
SPREAD = re.compile(r"\*\*|\.\.\.")
SETS_A_KEY = re.compile(
    r"\s*(?:\[\s*(?:([\"'`])(?P<quoted>[\w-]+)\1|:(?P<symbol>\w+)|(?P<unknown>[^\]\n]{1,80}))\s*\]"
    r"|(?:\.|->)\s*(?P<bare>\w+))\s*(?:\|\||\?\?)?=(?![=>~])\s*"
)
PUTS = re.compile(r"\s*(?:\.|->)\s*(?P<method>update|merge!|putAll|setdefault|put|[aA]dd)\s*\(")
ASSIGN = re.compile(r"\bassign\s*$")
AN_OBJECT = re.compile(r"\b(?:dict|array)\s*$")  # dict(stop=END)

DEEPEST = 200  # brackets in brackets. Code never gets there; a file made to keep us busy does
DEEPEST_NAME = 12  # names that stand for names
DEEPEST_OBJECT = 10  # objects that take entries from objects
MOST_MEANINGS = 60
MOST_NAMES = 200  # in one expression. If there are more, it's no expression but the rest of a broken file
MOST_USES = 200
MOST_STEPS = 1000  # from names to what they stand for, for one question


class Span(NamedTuple):
    start: int
    end: int


class Pair(NamedTuple):
    at: int
    value: Span
    quoted: bool
    optional: bool  # { model?: string }


class More(NamedTuple):
    pairs: dict[str, Pair]
    maybe: set[str]  # names that only count if a condition holds
    is_all: bool  # False if more may come from where we can't see it


NO_MORE = More({}, set(), True)
CANT_SAY = More({}, set(), False)


def merged(found: list[More], *, are_choices: bool = False) -> More:
    """All of these together, or whichever of them the code chooses. The first one wins."""
    pairs: dict[str, Pair] = {}
    for more in reversed(found):
        pairs.update(more.pairs)
    always = [more.pairs.keys() - more.maybe for more in found] or [set()]
    surely = set.intersection(*always) if are_choices else set().union(*always)
    return More(pairs, pairs.keys() - surely, all(more.is_all for more in found))


class Definition(NamedTuple):
    at: int
    value: int  # where it begins, or -1 for a parameter without a value
    of: str = ""  # config.model = ... is a model of config
    key: str = ""  # const { model } = settings
    end: int = -1  # only where the value doesn't say itself how long it is
    is_class: bool = False


def ending_of(path: str) -> str:
    return PurePath(path).suffix.lower()


@lru_cache
def texts(ending: str) -> str:
    """A regular expression for everything in quotes."""
    single = r"'(?:\\[\s\S]|[^'\\\n])*+'"
    if ending == ".rs":
        single = r"'(?:\\[^\n]{1,8}|[^'\\\n])'"  # &'a str is no text
    elif ending in SCRIPTS:  # '{"content": "'"$1"'"}' is one text
        single = rf"'{JQ}(?:[^']|'\"[^\"'\n]{{0,200}}\"'|'\$\{{?\w+\}}?')*+'|{single}"
    nested = r"\$\{(?:[^{}`]++|\{[^{}`]*+\}|`[^`]{0,2000}+`){0,20}+\}"  # `<ul>${list.map((x) => `<li>${x}`)}</ul>`
    return (
        rf'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\[\s\S]|[^"\\\n])*+"|{single}'
        rf"|`(?:\\[\s\S]|{nested}|[^`\\])*+`|\\[\s\S]"
    )


@lru_cache
def texts_and_comments(ending: str) -> re.Pattern[str]:
    pattern = PATTERN if ending in WITH_PATTERNS else "(?P<before>(?!))|"
    comment = r"(?<![\w$&/{])#[^\n]*" if ending in WITH_HASH else r"(?<!:)//[^\n]*|/\*[\s\S]*?\*/"
    return re.compile(rf"(?P<text>{texts(ending)})|{pattern}{comment}")


def without_comments(path: str, text: str) -> str:
    """The same lines with spaces for the comments, and JSON that stands in a text as if it stood in the code."""
    ending = ending_of(path)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = JSON_WITH_BACKSLASHES.sub(
        lambda found: re.sub(r'\\(["\\/$`])', r"\1", found[1]) if is_whole(found[1]) else found[0], text
    )
    last_end = text.rfind("*/") + 1
    text = text[:last_end] + text[last_end:].replace("/*", "  ")  # never closed: looking for the end would take long
    return texts_and_comments(ending).sub(lambda found: only_code(found, ending in SCRIPTS), text)


def is_whole(json: str) -> bool:
    return json.count("{") == json.count("}")


def only_code(found: re.Match[str], in_script: bool) -> str:
    whole = found[0]
    if not found["text"]:
        kept = found["before"] or ""
        return kept + re.sub(r"[^\n]", " ", whole[len(kept) :])
    quotes = 3 if whole[:3] in {'"""', "'''"} else 1
    inside = whole[quotes:-quotes]
    if (JSON.match(inside) or (in_script and re.match(JQ, inside))) and is_whole(inside):
        return " " * quotes + inside + " " * quotes
    return whole


class Source:
    """One file. Places are the same in `text`, which has no comments, and in `code`, where texts are blank, too."""

    def __init__(self, path: str, text: str) -> None:
        self.ending = ending_of(path)
        self.text = without_comments(path, text)
        self.code = re.sub(
            texts(self.ending), lambda found: found[0][0] + " " * (len(found[0]) - 2) + found[0][-1], self.text
        )
        self.starts: list[int] = []  # of all brackets, in order
        self.ends: list[int] = []  # the place behind the closing bracket
        self.outers: list[int] = []  # the index of the brackets around them, or -1
        self.hidden: set[int] = set()  # names at these places stand for nothing: they belong to the requests
        self.known_blocks: dict[int, bool] = {}
        self.known_items: dict[int, list[Span]] = {}
        self.known_pairs: dict[int, dict[str, Pair]] = {}
        self.known_more: dict[int, More] = {}
        self.known_entries: dict[Span, More] = {}
        self.known_defined: dict[tuple[str, int], list[Definition]] = {}
        self.known_names: dict[Span, list[tuple[int, str, list[str]]]] = {}
        self.known_values: dict[tuple[str, Span], list[Span]] = {}
        self.meanings: dict[tuple[int, str, tuple[str, ...]], list[Span]] = {}
        self.depth = 0
        self.read_brackets()

    # Brackets

    def read_brackets(self) -> None:
        """A bracket too many, or one that is missing, only spoils its surroundings."""
        still_open: list[int] = []
        for found in re.finditer(r"[()\[\]{}]", self.code):
            sign, place = found[0], found.start()
            if sign in "([{":
                if len(still_open) < DEEPEST:
                    self.starts.append(place)
                    self.ends.append(len(self.code) + 1)
                    self.outers.append(still_open[-1] if still_open else -1)
                    still_open.append(len(self.starts) - 1)
                continue
            partner = "([{"[")]}".index(sign)]
            for back in range(1, min(len(still_open), 5) + 1):
                if self.code[self.starts[still_open[-back]]] == partner:
                    for index in still_open[-back:]:
                        self.ends[index] = place + 1
                    del still_open[-back:]
                    break

    @cached_property
    def breaks(self) -> list[int]:
        return [found.start() for found in re.finditer("\n", self.text)]

    def line_of(self, place: int) -> int:
        return bisect_left(self.breaks, place) + 1

    def around(self, place: int) -> int:
        """The index of the innermost brackets that hold this place, or -1."""
        return innermost(bisect_left(self.starts, place) - 1, place, self.ends, self.outers)

    def at(self, place: int) -> int:
        """The index of the brackets that open here, or -1."""
        index = bisect_left(self.starts, place)
        return index if index < len(self.starts) and self.starts[index] == place else -1

    def sign(self, index: int) -> str:
        return self.code[self.starts[index]]

    def whole(self, index: int) -> Span:
        return Span(self.starts[index], self.ends[index])

    def trim(self, start: int, end: int) -> Span:
        piece = self.text[start:end]
        return Span(start + len(piece) - len(piece.lstrip()), max(start, end - len(piece) + len(piece.rstrip())))

    def on_this_level(self, span: Span, signs: str) -> Iterator[int]:
        """The places of these signs, except for those in further brackets."""
        wanted, place = re.compile(rf"[(\[{{{signs}]"), span.start
        while found := wanted.search(self.code, place, span.end):
            place = found.end()
            if found[0] not in "([{":
                yield found.start()
            elif (index := self.at(found.start())) >= 0:
                place = self.ends[index]

    def items(self, index: int) -> list[Span]:
        """What stands between the commas of these brackets."""
        if index not in self.known_items:
            span = Span(self.starts[index] + 1, self.ends[index] - 1)
            places = [span.start - 1, *self.on_this_level(span, ",;"), span.end]
            items = [self.trim(before + 1, after) for before, after in pairwise(places)]
            self.known_items[index] = [item for item in items if item.start < item.end]
        return self.known_items[index]

    def pairs(self, index: int) -> dict[str, Pair]:
        """The names in these brackets with their values: name=value, name: value, "name" => value, or only a name."""
        if index not in self.known_pairs:
            pairs = self.known_pairs[index] = {}
            for start, end in self.items(index):
                if pair := PAIR.match(self.text, start, end):
                    value = self.trim(pair.end(), end)
                    if value.start >= value.end:  # { model:, messages: } in Ruby
                        value = Span(*pair.span("bare"))
                    name = pair["quoted"] or pair["bare"]
                    pairs.setdefault(name, Pair(start, value, bool(pair["quoted"]), bool(pair["optional"])))
                elif self.sign(index) == "{" and self.text[start:end].isidentifier():  # { model, messages }
                    pairs.setdefault(self.text[start:end], Pair(start, Span(start, end), False, False))
        return self.known_pairs[index]

    def more_pairs(self, index: int) -> "More":
        """What else the code puts into the object in these brackets, here or further down."""
        if index not in self.known_more:
            self.known_more[index] = NO_MORE  # the answer for an object that leads back to itself
            self.known_more[index] = self.read_more(index)
        return self.known_more[index]

    def read_more(self, index: int) -> "More":
        found = [
            self.entries_of(Span(sign.end(), end))
            for start, end in self.items(index)
            if (sign := SPREAD.match(self.code, start, end))
        ]
        if holder := self.holder_of(self.whole(index)):
            for use in self.uses(*holder):
                if added := self.added_at(use):
                    is_sure = self.rows.always_follows(use.start, holder[1])
                    found.append(added if is_sure else added._replace(maybe=set(added.pairs)))
        return merged(found)

    def added_at(self, use: Span) -> "More | None":
        """What the code puts into an object where it uses its name, if it does."""
        if sets := SETS_A_KEY.match(self.text, use.end):
            name = sets["quoted"] or sets["symbol"] or sets["bare"]
            pair = Pair(use.start, self.value_from(sets.end()), bool(sets["quoted"]), False)
            return More({name: pair} if name else {}, set(), bool(name))
        if puts := PUTS.match(self.code, use.end):
            index = self.at(puts.end() - 1)
            items = self.items(index) if index >= 0 else []
            if puts["method"] in {"setdefault", "put", "add", "Add"}:
                word = A_WORD.match(self.text, *items[0]) if len(items) == 2 else None
                return More({word[2]: Pair(use.start, items[1], True, False)}, set(), True) if word else None
            named = More(self.pairs(index), set(), True) if index >= 0 else CANT_SAY
            return merged([named, *(self.entries_of(item) for item in items if not PAIR.match(self.text, *item))])
        index = self.around(use.start)
        if index >= 0 and ASSIGN.search(self.code, max(0, self.starts[index] - 20), self.starts[index]):
            first, *others = self.items(index)
            return merged([self.entries_of(item) for item in others]) if first == use else None
        return None

    def entries_of(self, span: Span) -> "More":
        """The entries of the objects that this expression can stand for: MORE, more(), key ? { stop } : {}."""
        if span not in self.known_entries:
            if self.depth >= DEEPEST_OBJECT:
                return CANT_SAY
            self.depth += 1
            self.known_entries[span] = NO_MORE  # if it leads back to itself
            self.known_entries[span] = self.read_entries(span)
            self.depth -= 1
        return self.known_entries[span]

    def read_entries(self, span: Span) -> "More":
        own: list[int] = []
        for index in range(bisect_left(self.starts, span.start), bisect_left(self.starts, span.end)):
            if (not own or self.starts[index] >= self.ends[own[-1]]) and self.is_object(index):
                own.append(index)
        found = [merged([More(self.pairs(index), set(), True), self.more_pairs(index)]) for index in own]
        if not any(more.pairs for more in found):
            for place, name, keys in self.names_in(span):
                if not self.is_argument(place, span):
                    values = [self.entries_of(value) for value in self.picked(place, name, keys)]
                    found.append(merged(values, are_choices=True) if values else CANT_SAY)
        return merged(found, are_choices=True) if found else CANT_SAY

    def is_object(self, index: int) -> bool:
        if self.sign(index) == "(":
            return bool(AN_OBJECT.search(self.code, max(0, self.starts[index] - 20), self.starts[index]))
        return self.ending == ".php" or (self.sign(index) == "{" and not self.is_block(index))

    def is_argument(self, place: int, span: Span) -> bool:
        """Does this name stand in the brackets of a call or of a key? Others only hold things together: (more or {})"""
        index = self.around(place)
        while index >= 0 and self.starts[index] >= span.start:
            if self.sign(index) != "(" or self.name_before(self.starts[index]) not in {"", "or", "and", "if", "else"}:
                return True
            index = self.outers[index]
        return False

    def is_block(self, index: int) -> bool:
        """Statements in { }, not the entries of an object."""
        if index not in self.known_blocks:
            self.known_blocks[index] = self.holds_statements(index)
        return self.known_blocks[index]

    def holds_statements(self, index: int) -> bool:
        start = self.starts[index]
        if self.code[start] != "{" or self.ending in WITHOUT_BLOCKS:
            return False
        before = self.code[max(0, start - 200) : start].rstrip()
        if before.endswith(")"):
            end = start - len(self.code[max(0, start - 200) : start]) + len(before)
            call = self.start_of_call(end)
            return not re.search(r"\bnew\s*$", self.code[max(0, call - 20) : call])
        if self.ending in SCRIPTS:
            return False
        if before.endswith("interface{}"):  # map[string]interface{}{"model": MODEL} in Go
            return False
        if not before or before.endswith(("=>", ";", "{", "}")):
            return True
        line = before.rpartition("\n")[2].strip()
        has_keyword = self.ending in WITH_KEYWORD and (WITHOUT_BRACKETS.match(line) or KEYWORD.search(line))
        return bool(has_keyword or OPENS_A_BLOCK.search(line))

    # Expressions

    def value_from(self, start: int) -> Span:
        """The expression that begins here, up to a comma, a bracket or a line break after which nothing goes on."""
        index = self.around(start)
        limit = self.ends[index] - 1 if index >= 0 else len(self.code)
        lines_count = index < 0 or self.is_block(index)
        for place in self.on_this_level(Span(start, limit), ",;\n" if lines_count else ",;"):
            if self.code[place] != "\n" or not (
                GOES_ON_AFTER.search(self.code, max(start, place - 20), place)
                or not self.code[start:place].strip()
                or GOES_ON_BEFORE.match(self.code, place + 1, limit)
            ):
                return self.trim(start, place)
        return self.trim(start, limit)

    def start_of_call(self, place: int) -> int:
        """Where the expression begins that ends here: the `a` of `a.b(c).d`."""
        while place > 0:
            before = self.code[max(0, place - 80) : place]
            if before[-1] in ")]" and (index := self.around(place - 1)) >= 0 and self.ends[index] == place:
                place = self.starts[index]
                if self.code[place - 1 : place] not in {"", *" \n\t=(,[{!&|?:;<>+-"}:
                    continue
                return place
            word = re.search(r"[@$]*\w+$", before)
            if not word:
                return place
            place -= len(word[0])
            joined = re.search(rf"{DOT}$", self.code[max(0, place - 80) : place])
            if not joined:
                return place
            place -= len(joined[0])
        return place

    def name_before(self, place: int) -> str:
        """The last word in front of this place, such as the name of the function that is called."""
        found = re.search(r"([A-Za-z_]\w*)[!?]?(?:<[^<>()]{0,80}>)?\s*$", self.code[max(0, place - 120) : place])
        return found[1] if found else ""

    @cached_property
    def rows(self) -> "Rows":
        return Rows(self)

    # Functions and classes

    @cached_property
    def functions(self) -> "Spans":
        """From the first parameter to the end of their bodies."""
        if self.ending in BY_INDENTATION:
            return Spans(part for part in self.indented if not part.is_class)
        found: list[Part] = []
        ends: dict[int, int] = {}  # of functions that are only an expression. The last one is read first
        for index in range(len(self.starts) - 1, -1, -1):
            if self.sign(index) == "(" and (body := self.body_behind(index, ends)):
                start = self.starts[index]
                ends[start] = body.end
                before = self.code[max(0, start - 120) : start]
                given = GIVEN_TO.search(before)
                found.append(Part(Span(start, body.end), index, given[1] if given else self.name_before(start), body))
        if self.ending not in {".php", ".rb", ".pl", ".json"}:
            for arrow in reversed(list(ARROW.finditer(self.code))):
                body = self.body_of_arrow(arrow.end(), ends)
                ends[arrow.start()] = body.end
                given = GIVEN_TO.search(self.code[max(0, arrow.start() - 120) : arrow.start()])
                found.append(Part(Span(arrow.start(), body.end), -1, given[1] if given else "", body))
        return Spans(found)

    def body_behind(self, header: int, ends: dict[int, int]) -> Span | None:
        """The body of the function whose parameters these brackets hold. None if they hold something else."""
        before = self.code[max(0, self.starts[header] - 120) : self.starts[header]]
        if CONTROL.search(before) or (self.ending in WITH_KEYWORD and not KEYWORD.search(before)):
            return None
        first = place = self.ends[header]
        while found := re.compile(r"=>|[{}()=;,]").search(self.code, place, place + 300):
            between = self.code[first : found.start()].strip()
            if between and self.ending != ".go" and not RESULT.match(between):
                return None
            if found[0] == "=>":
                return self.body_of_arrow(found.end(), ends)
            index = self.at(found.start())
            if index < 0 or (found[0] == "(" and between and self.ending == ".go"):
                return None
            if found[0] == "{" and not between.endswith(("<", "|", "&", ":", ",", "->")):
                return self.whole(index)
            place = self.ends[index]  # Promise<{ text: string }>
        return None

    def body_of_arrow(self, place: int, ends: dict[int, int]) -> Span:
        start = place + len(self.code[place : place + 200]) - len(self.code[place : place + 200].lstrip())
        if self.code[start : start + 1] == "{" and (index := self.at(start)) >= 0:
            return self.whole(index)
        return Span(start, ends[start]) if start in ends else self.value_from(start)

    @cached_property
    def indented(self) -> list["Part"]:
        """The functions and classes of a language like Python, where the indentation says how far they go."""
        pieces, last = [], 0
        for start, end, outer in zip(self.starts, self.ends, self.outers, strict=True):
            if outer < 0:  # one line for each statement, also if its brackets go over several
                pieces += [self.code[last:start], self.code[start:end].replace("\n", " ")]
                last = end
        statements = "".join([*pieces, self.code[last:]])
        found: list[Part] = []
        still_open: list[tuple[int, int, int, str, bool]] = []

        def close(end: int) -> None:
            _, start, header, name, is_class = still_open.pop()
            found.append(Part(Span(start, end), header, name, Span(start, end), is_class))

        for line in INDENTED.finditer(statements):
            width = len(line[1].expandtabs())
            while still_open and still_open[-1][0] >= width:
                close(line.start())
            if line[2]:
                still_open.append((width, line.end(), self.at(line.end()), line[3], line[2] in {"class", "module"}))
        while still_open:
            close(len(self.code))
        return found

    @cached_property
    def classes(self) -> "Spans":
        if self.ending in BY_INDENTATION:
            return Spans(part for part in self.indented if part.is_class)
        found = []
        for named in CLASS.finditer(self.code):
            if (index := self.at(named.end() - 1)) >= 0:
                found.append(Part(self.whole(index), -1, named[1], self.whole(index), True))
        return Spans(found)

    def parameters(self, function: int) -> list[str]:
        """The names of the parameters in their order, without `self`. One that is taken apart has none."""
        header = self.functions.parts[function].header
        names = []
        for start, end in self.items(header) if header >= 0 else []:
            found = list(NAME.finditer(self.code[start:end].partition("=")[0].partition(":")[0]))
            is_taken_apart = self.code[start] in "{["
            if found or is_taken_apart:
                name = "" if is_taken_apart else found[0 if self.ending == ".go" else -1][0]
                names.append(name.lstrip("$@"))
        return names[1:] if names[:1] in (["self"], ["cls"]) else names

    # What names stand for

    @cached_property
    def definitions(self) -> dict[str, list[Definition]]:
        """By name: every place that gives it a value."""
        found: dict[str, list[Definition]] = defaultdict(list)
        for name in ASSIGNED.finditer(self.code):
            index = self.around(name.start("name"))
            if index < 0 or self.sign(index) != "(" or name["sign"] == ":=":
                of = "self" if name["at"] else (name["of"] or "").lstrip("$")
                found[name["name"]].append(Definition(name.start("name"), name.end(), of))
        for loop in LOOP.finditer(self.code):
            end = self.end_of_loop(loop)
            for name in re.finditer(r"[\w$]+", loop[1]):
                found[name[0].lstrip("$")].append(Definition(loop.start(1) + name.start(), loop.end(), end=end))
        for several in SEVERAL.finditer(self.code):
            names = list(re.finditer(r"[\w$]+", several[1]))
            for name, value in zip(names, self.values_from(several.end(), len(names)), strict=True):
                one = Definition(several.start(1) + name.start(), value.start, end=value.end)
                found[name[0].lstrip("$")].append(one)
        for known in WITH_AS.finditer(self.code):
            found[known[2]].append(Definition(known.start(2), known.start(1), end=known.end(1)))
        for index, start in enumerate(self.starts):
            if self.code[start] == "{" and (behind := TAKEN_APART.match(self.code, self.ends[index])):
                for key, pair in self.pairs(index).items():
                    if local := NAME.match(self.code, *pair.value):
                        found[local[0]].append(Definition(pair.at, behind.end(), key=key))
        for part in (*self.functions.parts, *self.classes.parts):
            if part.header >= 0:
                self.read_parameters(part.header, found)
            if part.name:
                at = self.code.rfind(part.name, 0, part.span.start)
                found[part.name].append(Definition(at, part.body.start, end=part.body.end, is_class=part.is_class))
        return {name: sorted(set(known)) for name, known in found.items()}

    def end_of_loop(self, loop: re.Match[str]) -> int:
        """Where the list ends that a loop goes through, not where the loop ends."""
        span = self.value_from(loop.end())
        if self.ending == ".py":  # for name in names: ...
            return next(self.on_this_level(span, ":"), span.end)
        block = -1 if "(" in loop[0] else self.code.find("{", *span)  # for name in names { ... }
        return block if block >= 0 else span.end

    def values_from(self, start: int, count: int) -> list[Span]:
        """For small, large = "gpt-4o-mini", "gpt-4o": one for each name. A single value is for all of them."""
        index = self.at(start)
        if index >= 0 and len(self.items(index)) == count:
            return self.items(index)
        values = [self.value_from(start)]
        while len(values) < count and self.code[values[-1].end : values[-1].end + 1] == ",":
            values.append(self.value_from(values[-1].end + 1))
        return values if len(values) == count else values[:1] * count

    def read_parameters(self, header: int, found: dict[str, list[Definition]]) -> None:
        for start, end in self.items(header):
            if (index := self.at(start)) >= 0:  # function ask({ model = "gpt-4o" } = {})
                self.read_parameters(index, found)
                continue
            equals = next((at for at in self.on_this_level(Span(start, end), "=") if self.code[at + 1] != "="), -1)
            before = self.code[start : equals if equals >= 0 else end]
            names = list(NAME.finditer(before.partition(":")[0]))
            value = self.trim(equals + 1, end).start if equals >= 0 else -1
            for name in names[-1:] if equals >= 0 else names:
                found[name[0].lstrip("$@")].append(Definition(start + name.start(), value, end=end))

    @cached_property
    def by_function(self) -> dict[str, dict[int, list[Definition]]]:
        """Without the fields of a class, unless a method can use them by their bare names, and without `hidden`."""
        found: dict[str, dict[int, list[Definition]]] = {}
        for name, known in self.definitions.items():
            groups = found[name] = defaultdict(list)
            for one in known:
                is_bare = not one.of and one.at not in self.hidden
                if is_bare and (self.ending in FIELDS_ARE_NAMES or not self.is_field(one)):
                    groups[self.functions.around(one.at)].append(one)
        return found

    def is_field(self, one: Definition) -> bool:
        around, function = self.classes.around(one.at), self.functions.around(one.at)
        return around >= 0 and (function < 0 or self.classes.starts[around] > self.functions.starts[function])

    @cached_property
    def by_class(self) -> dict[tuple[str, int], dict[int, list[Definition]]]:
        """self.model = ... and the fields of a class, by name and class, and then by the method around them."""
        found: dict[tuple[str, int], dict[int, list[Definition]]] = {}
        for name, known in self.definitions.items():
            for one in known:
                if one.of in SELF or (not one.of and self.is_field(one)):
                    key = (name if one.of else f"{name}:", self.classes.around(one.at))  # "model:" is a field
                    found.setdefault(key, defaultdict(list))[self.functions.around(one.at)].append(one)
        return found

    def defined(self, name: str, place: int) -> list[Definition]:
        """What gives this name its value at this place, as far as the function around it or the file says so."""
        if (name, place) not in self.known_defined:
            self.known_defined[name, place] = self.look_up(name, place)
        return self.known_defined[name, place]

    def look_up(self, name: str, place: int) -> list[Definition]:
        groups = self.by_function.get(name, {})
        function = own = self.functions.around(place)
        while True:
            if here := groups.get(function):
                return self.rows.hold_at(here, place) if function == own else self.rows.hold_in_the_end(here)
            if function < 0:
                return []
            function = self.functions.outers[function]

    def attributes(self, name: str, of: str, place: int) -> list[Definition]:
        """What gives config.model or self.model its value. `self` is the class around this place."""
        if of not in SELF:
            return [one for one in self.definitions.get(name, ()) if one.of == of]
        around = self.classes.around(place)
        if not (methods := self.by_class.get((name, around))):
            return [one for fields in self.by_class.get((f"{name}:", around), {}).values() for one in fields]
        if (own := methods.get(self.functions.around(place))) and own[0].at < place:
            return self.rows.hold_at(own, place)
        before = [known for known in methods.values() if known[0].at < place]
        return self.rows.hold_in_the_end(before[-1] if before else next(iter(methods.values())))

    def value_of(self, one: Definition) -> list[Span]:
        """The expression behind the name, or what the function of this name returns."""
        if one.value < 0:
            return []
        span = Span(one.value, one.end) if one.end >= 0 else self.value_from(one.value)
        if one.key:
            return self.entries(one.key, [span])
        if one.is_class:
            return [span]
        if "return" in self.code[span.start : span.end]:
            return [self.value_from(found.end()) for found in RETURNS.finditer(self.code, *span)]
        is_body = span.start in self.functions.bodies and self.code[span.start] == "{"
        return [] if is_body and self.ending not in LAST_LINE_COUNTS else [span]

    def names_in(self, span: Span) -> list[tuple[int, str, list[str]]]:
        """The names in an expression and what it picks from them: MODELS["fast"].id is MODELS with "fast" and "id".

        An empty text stands for an entry that only the running code knows: MODELS[size].
        """
        if span not in self.known_names:
            self.known_names[span] = list(islice(self.all_names_in(span), MOST_NAMES))
        return self.known_names[span]

    def all_names_in(self, span: Span) -> Iterator[tuple[int, str, list[str]]]:
        waiting = [span]
        while waiting:
            start, end = waiting.pop()
            for found in NAME_IN_A_TEXT.finditer(self.text, start, end):
                if self.code[found.start()] == " ":
                    head, *keys = (found[1] or found[2]).split(".")
                    yield found.start(), head, [key for key in keys if key]
            place = start
            while name := NAME.search(self.code, place, end):
                keys, place, arguments = self.steps(name.end(), end)
                waiting += arguments
                before = self.code[max(0, name.start() - 50) : name.start()].rstrip()[-1:]
                if before not in {"", *"{,("} or keys or arguments or not IS_A_KEY.match(self.code, place):
                    yield name.start(), name[0], keys

    def steps(self, place: int, end: int) -> tuple[list[str], int, list[Span]]:
        """What the code does with a name: the keys, the place behind it all, and the arguments on the way."""
        keys: list[str] = []
        arguments = []
        while step := STEP.match(self.code, place, end):
            if step[1]:
                place = step.end()
                keys.append(step[1])
                continue
            index = self.at(step.end() - 1)
            if index < 0:
                break
            inside = Span(self.starts[index] + 1, min(end, self.ends[index] - 1))
            word = A_WORD.match(self.text, *inside)
            if step[3]:
                keys.append(word[2] if word else "")
            elif word and keys and keys[-1] in PICKS:
                keys[-1] = word[2]
            arguments.append(inside)
            place = self.ends[index]
        return keys, max(place, 0), arguments

    def levels(self, span: Span, seen_from: int = -1) -> Iterator[list[Span]]:
        """This expression, then what its names stand for, then what the names in that stand for, and so on."""
        seen, newest = {span}, [span]
        for _ in range(5):
            if not newest:
                return
            yield newest
            following = self.behind_names_in(newest, seen_from)
            newest = [value for value in following if value not in seen][: MOST_MEANINGS - len(seen)]
            seen.update(newest)
            seen_from = -1

    def behind_names_in(self, pieces: list[Span], seen_from: int = -1) -> list[Span]:
        """What the names in these pieces of code stand for, each thing once."""
        found = (
            value
            for piece in pieces
            for place, name, keys in self.names_in(piece)
            for value in self.picked(seen_from if seen_from >= 0 else place, name, keys)
        )
        return list(dict.fromkeys(islice(found, MOST_STEPS)))

    def picked(self, place: int, name: str, keys: list[str]) -> list[Span]:
        """What this name stands for, such as a constant, self.model or MODELS["fast"]."""
        asked = (place, name, tuple(keys))
        if asked not in self.meanings:
            if self.depth > DEEPEST_NAME:
                return []
            self.meanings[asked] = []  # the answer for a name that leads back to itself
            self.depth += 1
            self.meanings[asked] = self.meaning_of(place, name, keys)
            self.depth -= 1
        return self.meanings[asked]

    def meaning_of(self, place: int, name: str, keys: list[str]) -> list[Span]:
        if name.startswith("@"):
            name, keys = "self", [name.lstrip("@"), *keys]
        name = name.lstrip("$")
        if name in SELF:
            if not keys or not keys[0]:
                return []
            known, keys = self.attributes(keys[0], name, place), keys[1:]
        elif keys and (direct := self.attributes(keys[-1], keys[-2] if len(keys) > 1 else name, place)):
            known, keys = direct, []
        else:
            known = self.defined(name, place)
        known = [one for one in known if one.at not in self.hidden and (keys or not one.is_class)]
        values = list(islice((value for one in known for value in self.value_of(one)), MOST_MEANINGS))
        for key in keys:
            values = self.entries(key, values) if key else values
        return values

    def entries(self, key: str, spans: list[Span]) -> list[Span]:
        """The value of this name in an object, in the arguments of a constructor or in a class."""
        for _ in range(3):
            if found := [value for span in spans for value in self.named(re.escape(key), span)]:
                return found
            spans = self.behind_names_in(spans)[:MOST_MEANINGS]
        return []

    def named(self, name: str, span: Span) -> list[Span]:
        """The values that this piece of code gives to a name, those in the fewest brackets only."""
        if (name, span) not in self.known_values:
            self.known_values[name, span] = self.find_named(name, span)
        return self.known_values[name, span]

    def find_named(self, name: str, span: Span) -> list[Span]:
        found: dict[int, list[Span]] = defaultdict(list)
        for entry in re.compile(
            rf"(?<![\w$.-])(?P<quote>[\"'`])?(?P<name>{name})(?(quote)(?P=quote))\]?"
            r"(?:\s*(?P<sign>=>|=(?![=>])|:(?![:=])|\()\s*|(?=\s*[,}]))"
        ).finditer(self.text, *span):
            place = entry.start()
            if self.code[place] == " " or place in self.hidden or entry.start("name") in self.hidden:
                continue
            if entry["sign"] == "(":
                value = Span(entry.end(), max(entry.end(), self.ends[self.at(entry.end("sign") - 1)] - 1))
            elif entry["sign"]:
                value = self.value_from(entry.end())
            elif not entry["quote"]:  # { model }
                value = Span(*entry.span("name"))
            else:
                continue
            index, depth = self.around(place), 0
            while index >= 0 and self.starts[index] >= span.start:
                index, depth = self.outers[index], depth + 1
            found[depth].append(value)
        return found[min(found)] if found else []

    # Where values go

    def holder_of(self, span: Span) -> tuple[str, Definition] | None:
        """The variable that holds this piece of code."""
        function = self.functions.around(span.start)
        place = bisect_right(self.in_order, span.start, key=lambda item: item[1].value)
        for name, one in reversed(self.in_order[max(0, place - 20) : place]):
            in_same_function = self.functions.around(one.at) == function
            if in_same_function and one.end < 0 and not one.key and self.value_from(one.value).end >= span.end:
                return name, one
        return None

    @cached_property
    def in_order(self) -> list[tuple[str, Definition]]:
        found = [(name, one) for name, known in self.definitions.items() for one in known if one.value >= 0]
        return sorted(found, key=lambda item: item[1].value)

    def uses(self, name: str, one: Definition) -> Iterator[Span]:
        """Where the code uses the value that this definition gives to the name."""
        scope = self.classes if one.of in SELF else self.functions
        around = scope.around(one.at)
        limit = scope.ends[around] if around >= 0 else len(self.code)
        start = self.value_from(one.value).end if one.value >= 0 and one.end < 0 else one.at + len(name)
        known = self.definitions[name]
        after = bisect_right(known, one.at, key=lambda other: other.at)
        others = [other for other in known[after : after + MOST_MEANINGS] if other.of == one.of]
        if not one.of:
            limit = min([limit, *(other.at for other in others if self.rows.always_follows(other.at, one))])
        places = {other.at for other in others}
        words = self.words.get(name, [])
        for place in islice(words, bisect_left(words, start), min(bisect_left(words, start) + MOST_USES, len(words))):
            if place >= limit:
                break
            before = self.text[max(0, place - 2) : place]
            is_attribute = before.endswith((".", "->", "@")) and not before.endswith("..")
            if place in places or is_attribute != bool(one.of):
                continue
            if self.code[place] == " " and before[-1:] not in {"$", "{"}:
                continue
            if one.of or not others or one in self.defined(name, place):
                yield Span(place, place + len(name))

    @cached_property
    def words(self) -> dict[str, list[int]]:
        """Where each name stands, also in texts."""
        found: dict[str, list[int]] = defaultdict(list)
        for word in re.finditer(r"\$*([\w$]+)", self.text):
            found[word[1]].append(word.start(1))
        return found

    def calls_of(self, name: str) -> Iterator[int]:
        """The brackets with the arguments, wherever the code calls this function."""
        for found in re.compile(rf"(?<![\w$]){re.escape(name)}\s*\(").finditer(self.code):
            index = self.at(found.end() - 1)
            if index >= 0 and index not in self.functions.headers:
                yield index


class Rows:
    """The lines on which statements begin. How deep they stand says which of them always run one after the other."""

    def __init__(self, source: Source) -> None:
        self.source = source
        self.starts: list[int] = []
        widths: list[int] = []
        for line in re.finditer(r"^[ \t]*(?=\S)", source.code, re.M):
            index = source.around(line.end())
            if (index < 0 or source.is_block(index)) and not ONLY_BRACKETS.match(source.code, line.end()):
                self.starts.append(line.start())
                widths.append(len(line[0].expandtabs()))
        if not self.starts:  # a file of JSON
            self.starts, widths = [0], [0]
        count = len(widths)
        self.headers = [-1] * count  # the last row before that stands less deep, such as the `if` around it
        self.behind = [count] * count  # the next row that doesn't stand deeper
        above: list[int] = []
        for row, width in enumerate(widths):
            while above and widths[above[-1]] >= width:
                self.behind[above.pop()] = row
            self.headers[row] = above[-1] if above else -1
            above.append(row)
        self.is_branch = [bool(ANOTHER_BRANCH.match(source.code, start)) for start in self.starts]
        self.leaves = self.behind[:]  # the next row that stands less deep
        for row in reversed(range(count)):
            if (next_row := self.behind[row]) < count and widths[next_row] == widths[row]:
                self.leaves[row] = self.leaves[next_row]

    def of(self, place: int) -> int:
        """The row of the statement that holds this place."""
        source, index = self.source, self.source.around(place)
        while index >= 0 and not source.is_block(index):
            place, index = source.starts[index], source.outers[index]
        return max(0, bisect_right(self.starts, place) - 1)

    def is_on_a_condition(self, one: Definition) -> bool:
        """if (small) model = "gpt-4o-mini";"""
        start = self.starts[self.of(one.at)]
        return bool(ON_A_CONDITION.match(self.source.code, start, max(start, one.at)))

    def hold_at(self, known: list[Definition], place: int) -> list[Definition]:
        """What can have given the name its value: the last definition that always comes before, and those since."""
        before = bisect_left(known, place, key=lambda one: one.at)
        if not before:
            return known[:MOST_MEANINGS]
        row = self.of(place)
        found = []
        for one in reversed(known[max(0, before - MOST_MEANINGS) : before]):
            end = (self.behind if self.is_on_a_condition(one) else self.leaves)[self.of(one.at)]
            if self.reaches(end, row):
                found.append(one)
            if row < end:
                break
        return found[::-1]

    def reaches(self, end: int, row: int) -> bool:
        """Can what stands before the row `end` count in the other row? Not behind the `else` of the same `if`."""
        for _ in range(MOST_MEANINGS):
            if end > row:
                break
            if not self.is_branch[end]:
                end = self.leaves[end]
            elif row < self.behind[end]:
                return False
            else:
                end = self.behind[end]
        return True

    def hold_in_the_end(self, known: list[Definition]) -> list[Definition]:
        """What another function sees: all values that no later one replaces."""
        found = []
        first = len(self.starts)  # the blocks of the later ones begin behind this row
        for one in reversed(known[-MOST_MEANINGS:]):
            row = self.of(one.at)
            if first >= row:
                found.append(one)
            if not self.is_on_a_condition(one):
                first = min(first, self.headers[row])
        return found[::-1]

    def always_follows(self, place: int, one: Definition) -> bool:
        """Does the code here always run after this definition? Not if they stand behind an `if` and its `else`."""
        row = self.of(place)
        return self.headers[row] < self.of(one.at) and not ON_A_CONDITION.match(
            self.source.code, self.starts[row], max(self.starts[row], place)
        )


class Part(NamedTuple):
    """A function or a class."""

    span: Span
    header: int  # the brackets with the parameters, or -1
    name: str
    body: Span
    is_class: bool = False


class Spans:
    """Functions or classes, which can stand in each other."""

    def __init__(self, found: Iterable[Part]) -> None:
        self.parts = sorted(found, key=lambda part: (part.span.start, -part.span.end))
        self.starts = [part.span.start for part in self.parts]
        self.ends = [part.span.end for part in self.parts]
        self.headers = {part.header for part in self.parts}
        self.bodies = {part.body.start for part in self.parts}
        self.by_name: dict[str, list[int]] = defaultdict(list)
        for index, part in enumerate(self.parts):
            self.by_name[part.name].append(index)
        self.outers: list[int] = []
        still_open: list[int] = []
        for index, start in enumerate(self.starts):
            while still_open and self.ends[still_open[-1]] <= start:
                still_open.pop()
            self.outers.append(still_open[-1] if still_open else -1)
            still_open.append(index)

    def around(self, place: int) -> int:
        """The index of the innermost one that holds this place, or -1."""
        return innermost(bisect_right(self.starts, place) - 1, place, self.ends, self.outers)


def innermost(index: int, place: int, ends: list[int], outers: list[int]) -> int:
    while index >= 0 and ends[index] <= place:
        index = outers[index]
    return index
