"""What an app relies on in JSON answers: where a list or an object stands, and which fields are always there.

Nobody tells us the steps of an app. Requests count as one step if their old answers share most of their field names.
"""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from shiftlock.domain import Completion, TestCase, read_json
from shiftlock.values import content_of, is_nothing

USUAL = 0.95  # of the old answers. The app's code may never have met what is rarer
MIN_REQUESTS = 3  # with fewer, nobody can say that something is always there
MOST_STARTS = 100  # a text full of brackets isn't worth more tries to find JSON in it

Place = tuple[str, ...]
"""Where a value stands. All items of a list stand in one place: ("papers", ITEM, "score")."""
ITEM = "[]"
LIST, OBJECT, TEXT, NULL = "a list", "an object", "a text", "null"
CONTAINERS = {LIST, OBJECT}

EXAMPLE = re.compile(r'"([^"\n]{1,60})"\s*:[ \t]*(\[\s*)?("[^"\n]{0,300}"?|[\[{]|[<\w][^\n,}]{0,60})?')
SHOWS_LIST = re.compile(r"\b(array|list)\b|\[", re.IGNORECASE)
SHOWS_OBJECT = re.compile(r"\b(object|dict)\b|\{", re.IGNORECASE)
WHOLE_LIST = re.compile(r"\bjson (array|list)\b|\b(array|list) of (json )?objects\b", re.IGNORECASE)
WHOLE_OBJECT = re.compile(r"\bjson object\b", re.IGNORECASE)


@dataclass(frozen=True)
class Fault:
    """A total one hides the data from the app's code. If one field is gone, there may have been nothing to say."""

    problem: str
    total: bool


@dataclass(frozen=True)
class Layout:
    """How one answer is built."""

    kinds: set[tuple[Place, str]]
    fields: list[Place]  # those that all objects in the same place have
    empty: set[Place]


@dataclass(frozen=True)
class Structure:
    """What the old model's answers to one request share with those to the other requests of the same step."""

    requests: frozenset[str]  # all of the step
    always_json: bool
    kinds: dict[Place, set[str]]
    always: set[Place]  # the fields that the app can count on
    filled: dict[Place, list[Place]]  # by the place of the object: the fields that held something in this request
    held_something: bool

    def fault_in(self, answer: Completion) -> Fault | None:
        """What the app's code doesn't find where it always was."""
        found = json_in(answer)
        if found is None:
            return Fault("no JSON in the answer", total=True) if self.always_json else None
        faults = [fault for place, value in parts_of(found) if (fault := self.fault_at(place, value))]
        if not faults and self.held_something and holds_nothing(found):
            return Fault("there is nothing in the answer", total=False)
        return next((fault for fault in faults if fault.total), faults[0] if faults else None)

    def fault_at(self, place: Place, value: Any) -> Fault | None:
        kind, known = kind_of(value), self.kinds.get(place, set())
        if kind != NULL and known - {NULL} and kind not in known and CONTAINERS & {kind, *known}:
            return Fault(f"{in_words(place)} {kind} instead of {' or '.join(sorted(known))}", total=True)
        if not isinstance(value, dict):
            return None
        filled = self.filled.get(place, [])
        gone = [field for field in filled if field[-1] not in value]
        nothing_left = len(gone) == len(filled)
        if missing := [field for field in gone if nothing_left or field in self.always]:
            named = ", ".join(map(name_of, missing))
            return Fault(f"{named} {'is' if len(missing) == 1 else 'are'} missing", total=nothing_left)
        for field in filled:
            usual = self.kinds.get(field, set())
            if usual and usual <= CONTAINERS and value.get(field[-1], usual) is None:
                return Fault(f"{in_words(field)} null instead of {' or '.join(sorted(usual))}", total=False)
        return None


def structures(cases: Iterable[TestCase], old_answers: Mapping[str, list[Completion]]) -> dict[str, Structure]:
    """For each request, but not if its old answers hold no JSON or if its step has too few requests."""
    by_id = {case.id: case for case in cases}
    texts = {name: [one for one in answers if not one.tool_calls] for name, answers in old_answers.items()}
    found = {name: [value for one in answers if (value := json_in(one)) is not None] for name, answers in texts.items()}
    layouts = {name: [layout_of(value) for value in values] for name, values in found.items() if values}
    built = {}
    for step in steps({name: names_in(answers) for name, answers in layouts.items()}):
        if len(step) < MIN_REQUESTS:
            continue
        kinds, fields, always = common_to([layouts[name] for name in step])
        for name in step:
            said = words_of(by_id[name])
            has_schema = by_id[name].output_schema is not None  # it says better what may be missing
            built[name] = Structure(
                requests=frozenset(step),
                always_json=sum(len(found[one]) for one in step) >= USUAL * sum(len(texts[one]) for one in step),
                kinds={} if has_schema else accept_what_is_shown(kinds, said),
                always=set() if has_schema else asked_for(always, said),
                filled=filled_fields(layouts[name], fields),
                held_something=2 * sum(map(holds_nothing, found[name])) < len(found[name]),
            )
    return built


# One answer


def json_in(answer: Completion) -> dict[str, Any] | list[Any] | None:
    """The object or list in an answer, also if other words stand around it."""
    if content := content_of(answer):
        return content[1] if content[0] == "json" else None
    found = json_inside(answer.text or "")
    is_data = isinstance(found, dict) or (isinstance(found, list) and any(isinstance(item, dict) for item in found))
    return found if is_data else None  # [1] can be a footnote


def json_inside(text: str) -> Any:
    """The longest object or list in JSON that stands in a text, or None."""
    decoder = json.JSONDecoder()
    longest = ""
    for start in [match.start() for match in re.finditer(r"[\[{]", text)][:MOST_STARTS]:
        try:
            _, stop = decoder.raw_decode(text, start)
            read_json(text[start:stop])
        except (ValueError, RecursionError):
            continue
        longest = max(longest, text[start:stop], key=len)
    return read_json(longest) if longest else None


def layout_of(answer: Any) -> Layout:
    parts = list(parts_of(answer))
    names: dict[Place, list[str]] = {}
    for place, value in parts:
        if isinstance(value, dict):
            names[place] = [name for name in names.get(place, value) if name in value]
    return Layout(
        kinds={(place, kind_of(value)) for place, value in parts},
        fields=[(*place, name) for place, found in names.items() for name in found],
        empty={place for place, value in parts if is_empty(value)},
    )


def parts_of(value: Any, place: Place = ()) -> Iterator[tuple[Place, Any]]:
    """The value and everything in it, each with its place."""
    yield place, value
    if isinstance(value, dict):
        for name, item in value.items():
            yield from parts_of(item, (*place, name))
    elif isinstance(value, list):
        for item in value:
            yield from parts_of(item, (*place, ITEM))


def name_of(place: Place) -> str:
    return ".".join(name for name in place if name != ITEM) or "the answer"


def in_words(place: Place) -> str:
    return f"{name_of(place)} {'holds' if place[-1:] == (ITEM,) else 'is'}"


def kind_of(value: Any) -> str:
    match value:
        case None:
            return NULL
        case bool():
            return "true or false"
        case str():
            return TEXT
        case list():
            return LIST
        case dict():
            return OBJECT
    return "a number"


def is_empty(value: Any) -> bool:
    return is_nothing(value) or (isinstance(value, str) and not value.strip())


def holds_nothing(answer: Any) -> bool:
    return all(is_empty(value) or isinstance(value, dict | list) for _, value in parts_of(answer))


# What the old answers have in common


def names_in(answers: list[Layout]) -> frozenset[str]:
    """The names of all fields, at any depth, that at least half of the answers have."""
    counts = Counter(name for answer in answers for name in {field[-1] for field in answer.fields})
    return frozenset(name for name, count in counts.items() if 2 * count >= len(answers))


def steps(names: Mapping[str, frozenset[str]]) -> list[list[str]]:
    """The requests in groups. Two belong together if at least half of all their field names stand in both."""
    requests: dict[frozenset[str], list[str]] = defaultdict(list)
    for request, found in names.items():
        requests[found].append(request)
    groups: list[list[frozenset[str]]] = []
    for found in requests:
        near = [group for group in groups if any(2 * len(found & other) >= len(found | other) for other in group)]
        groups = [group for group in groups if group not in near] + [[found, *(one for group in near for one in group)]]
    return [[request for found in group for request in requests[found]] for group in groups]


def common_to(requests: list[list[Layout]]) -> tuple[dict[Place, set[str]], set[Place], set[Place]]:
    """What stands in each place, the fields that several requests have, and those that hardly any answer lacks."""
    answers = [layout for layouts in requests for layout in layouts]
    with_place = Counter(place for layout in answers for place in {place for place, _ in layout.kinds})
    with_kind = Counter(kind for layout in answers for kind in layout.kinds)
    with_field = Counter(field for layout in answers for field in layout.fields)
    places = in_enough_requests([[[place for place, _ in one.kinds] for one in layouts] for layouts in requests])
    kinds: dict[Place, set[str]] = defaultdict(set)
    for (place, kind), count in with_kind.items():
        if place in places and count >= (1 - USUAL) * with_place[place]:
            kinds[place].add(kind)
    fields = in_enough_requests([[one.fields for one in layouts] for layouts in requests])
    return kinds, fields, {one for one in fields if with_field[one] >= USUAL * with_kind[one[:-1], OBJECT]}


def in_enough_requests(requests: list[list[list[Place]]]) -> set[Place]:
    counts = Counter(place for answers in requests for place in {place for answer in answers for place in answer})
    return {place for place, count in counts.items() if count >= MIN_REQUESTS}


def filled_fields(answers: list[Layout], fields: Collection[Place]) -> dict[Place, list[Place]]:
    """Without those that no other request has: their names are data."""
    counts = Counter(field for answer in answers for field in answer.fields if field not in answer.empty)
    filled: dict[Place, list[Place]] = defaultdict(list)
    for field, count in counts.items():
        if field in fields and 2 * count > len(answers):
            filled[field[:-1]].append(field)
    return filled


# What the request itself says


def words_of(case: TestCase) -> str:
    contents = [message.get("content") for message in case.messages]
    parts = [part for content in contents for part in (content if isinstance(content, list) else [{"text": content}])]
    return "\n".join(part["text"] for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str))


def asked_for(fields: Collection[Place], said: str) -> set[Place]:
    """The fields that the request names. If it names none of an object, as with a fine-tuned model, all of them."""
    named = {one for one in fields if re.search(rf"(?<!\w){re.escape(one[-1])}(?!\w)", said, re.IGNORECASE)}
    objects = {field[:-1] for field in named}
    return named | {field for field in fields if field[:-1] not in objects}


def accept_what_is_shown(kinds: Mapping[Place, set[str]], said: str) -> dict[Place, set[str]]:
    """The code can read the form that the request asks for, also if the old model didn't keep to it.

    That is sure only if the request doesn't show the old form too: one of them can be data that the app sends.
    """
    shown = forms_shown(said)
    accepted = {}
    for place, known in kinds.items():
        asked = shown.get("".join(place[-2:] if place[-1:] == (ITEM,) else place[-1:]), set())
        accepted[place] = known if known & asked else known | asked
    return accepted


def forms_shown(said: str) -> dict[str, set[str]]:
    """By name, from examples such as `"tags": ["one"]`, `"tags": "list of tags"` or `"tags": string[]`."""
    shown: dict[str, set[str]] = defaultdict(set)
    for name, opens_list, value in EXAMPLE.findall(said):
        if opens_list:
            shown[name].add(LIST)
        if value:
            kind = LIST if SHOWS_LIST.search(value) else OBJECT if SHOWS_OBJECT.search(value) else TEXT
            shown[name + ITEM if opens_list else name].add(kind)
    if WHOLE_LIST.search(said):
        shown[""].add(LIST)
    if WHOLE_OBJECT.search(said):
        shown[""].add(OBJECT)
    return shown
