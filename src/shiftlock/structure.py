"""What an app relies on in JSON answers: where a list or an object stands, and which fields are always there.

Nobody tells us the steps of an app. Requests count as one step if their old answers share most of their field names.
"""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

from shiftlock.domain import Completion, TestCase, read_json
from shiftlock.instructions import Instructions, instructions, searchable
from shiftlock.values import content_of, is_nothing

USUAL = 0.95  # of the old answers. The app's code may never have met what is rarer
ROUNDING = 1e-9
MIN_REQUESTS = 3  # with fewer, nobody can say that something is always there
MOST_STARTS = 100  # a text full of brackets isn't worth more tries to find JSON in it

Place = tuple[str, ...]
"""Where a value stands. All items of a list stand in one place: ("papers", ITEM, "score")."""
ITEM = "[]"
LIST, OBJECT, TEXT, NULL = "a list", "an object", "a text", "null"
CONTAINERS = {LIST, OBJECT}

# They may overlap: in {"task": "Return {"title": "a text"}"}, one mark can end a value and begin the next name.
EXAMPLE = re.compile(r'(?="([^"\n]{1,60})"\s*:[ \t]*(\[\s*)?("[^"\n]{0,300}"?|[\[{]|[<\w][^\n,}]{0,60})?)')
SHOWS_LIST = re.compile(r"\b(array|list)\b|\[", re.IGNORECASE)
SHOWS_OBJECT = re.compile(r"\b(object|dict)\b|\{", re.IGNORECASE)
WHOLE_LIST = re.compile(r"\bjson (array|list)\b|\b(array|list) of (json )?objects\b", re.IGNORECASE)
WHOLE_OBJECT = re.compile(r"\bjson object\b", re.IGNORECASE)
MAY_BE_NULL = re.compile(r"^[^\n}]*(?<!\bno.)(?<!no[nt].)(?<!never.)\bnull\b", re.IGNORECASE)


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
class Form:
    """What the old answers to several requests have in common."""

    always_json: bool
    kinds: dict[Place, set[str]]
    fields: set[Place]  # that several requests have
    usual: list[Place]  # that most answers have
    always: set[Place]  # that hardly any answer lacks
    holds_something: bool
    data: list[str]  # the usual fields of a whole answer, without those that are always empty


@dataclass(frozen=True)
class Structure:
    """What the app's code finds in the old model's answers to one request and to those that were answered alike.

    An old answer has a fault wherever a new one would have it. So the slips of two equally good models even out.
    """

    requests: frozenset[str]  # all that are measured by the same form
    always_json: bool
    kinds: dict[Place, set[str]]
    always: set[Place]  # the fields that the app can count on
    usual: dict[Place, list[Place]]  # by the place of the object
    filled: dict[Place, list[Place]]  # those that held something in this request
    there: set[Place]  # what this request had, even if there was nothing in it
    holds_something: bool
    data: list[str]

    def fault_in(self, answer: Completion) -> Fault | None:
        """What the app's code doesn't find where it always was."""
        found = json_in(answer)
        if found is None:
            return Fault("no JSON in the answer", total=True) if self.always_json else None
        faults = [fault for place, value in parts_of(found) if (fault := self.fault_at(place, value))]
        if not faults and self.holds_something and self.finds_nothing(found):
            return Fault("there is nothing in the answer", total=False)
        return next((fault for fault in faults if fault.total), faults[0] if faults else None)

    def finds_nothing(self, found: Any) -> bool:
        """What the old model hardly ever wrote doesn't count: a new field can say why the others are empty."""
        if self.data and isinstance(found, dict):
            return all(holds_nothing(found.get(name)) for name in self.data)
        return holds_nothing(found)

    def fault_at(self, place: Place, value: Any) -> Fault | None:
        kind, known = kind_of(value), self.kinds.get(place, set())
        if kind != NULL and known - {NULL} and kind not in known and CONTAINERS & {kind, *known}:
            return Fault(f"{in_words(place)} {kind} instead of {' or '.join(sorted(known))}", total=True)
        if not isinstance(value, dict):
            return None
        usual, filled = self.usual.get(place, []), self.filled.get(place, [])
        nothing_left = bool(filled) and not any(field[-1] in value for field in filled)
        gone = [field for field in usual if field[-1] not in value]
        missing = filled if nothing_left else [one for one in gone if one in self.always or len(gone) == len(usual)]
        if missing:
            named = ", ".join(map(name_of, missing))
            return Fault(f"{named} {'is' if len(missing) == 1 else 'are'} missing", total=nothing_left)
        for field in [(*place, name) for name, held in value.items() if held is None]:
            known = self.kinds.get(field, set())
            if known and known <= CONTAINERS and field in self.there:
                return Fault(f"{in_words(field)} null instead of {' or '.join(sorted(known))}", total=False)
        return None


def structures(
    cases: Iterable[TestCase],
    old_answers: Mapping[str, list[Completion]],
    new_answers: Mapping[str, list[Completion]],
) -> dict[str, Structure]:
    """For each request, if enough requests were answered in the same form.

    That is the form of its own old answers. But if the new model gives what more requests with the same instructions
    got, and the old answers held nothing of it, then it was the old model that slipped.
    """
    log = Log(cases, old_answers)
    chosen = {name: found for name in log.old if (found := log.choose(name, new_answers.get(name, [])))}
    alike: dict[int, set[str]] = defaultdict(set)
    for name, (number, _) in chosen.items():
        alike[number].add(name)
    return {name: replace(one, requests=frozenset(alike[number])) for name, (number, one) in chosen.items()}


@dataclass(frozen=True)
class OldAnswers:
    """To one request, without the tool calls."""

    count: int
    data: list[Any]  # the JSON in them
    layouts: list[Layout]

    @property
    def hold_something(self) -> bool:
        return not all(map(holds_nothing, self.data))

    def hold_some_of(self, form: Form) -> bool:
        """Most of them. A text where its answers have a list is nothing that the app's code could read there."""
        return 2 * sum(holds_some_of(layout, form) for layout in self.layouts) > len(self.layouts)


def holds_some_of(layout: Layout, form: Form) -> bool:
    """A list or an object alone is nothing yet: there can be anything in it."""
    values = [(place, kind) for place, kind in layout.kinds if kind not in CONTAINERS and place not in layout.empty]
    return any(kind in form.kinds.get(place, ()) and field_of(place) in form.usual for place, kind in values)


def field_of(place: Place) -> Place:
    return field_of(place[:-1]) if place[-1:] == (ITEM,) else place


class Log:
    """The forms in which the old model answered. They have numbers."""

    def __init__(self, cases: Iterable[TestCase], answers: Mapping[str, list[Completion]]) -> None:
        self.cases = {case.id: case for case in cases}
        read = {name: read_answers(some) for name, some in answers.items()}
        self.old = {name: old for name, old in read.items() if old.count}
        groups = steps({name: names_in(old.layouts) for name, old in self.old.items() if old.data})
        self.own = {name: number for number, group in enumerate(groups) for name in group}
        self.forms = {
            number: common_to([self.old[name] for name in group])
            for number, group in enumerate(groups)
            if len(group) >= MIN_REQUESTS
        }

    @cached_property
    def said(self) -> dict[str, Instructions]:
        return instructions(self.cases.values())

    def choose(self, name: str, new_answers: list[Completion]) -> tuple[int, Structure] | None:
        """With the number of its form."""
        old, own = self.old[name], self.own.get(name)
        known = (own, self.structure(name, own, old.layouts)) if own is not None and own in self.forms else None
        if known and old.hold_something and all(known[1].fault_in(answer) is None for answer in new_answers):
            return known
        missed = {
            number: self.structure(name, number, [])
            for number, form in self.forms.items()
            if form.holds_something and not old.hold_some_of(form)
        }
        others = [
            number for number, one in missed.items() if any(one.fault_in(answer) is None for answer in new_answers)
        ]
        if not others:
            return known
        count = Counter(self.own.get(one) for one in self.with_the_same_instructions(name))
        best = max(others, key=lambda number: count[number])
        if own is not None and old.hold_something and (count[own], -own) > (count[best], -best):
            return known
        return (best, missed[best]) if count[best] else known

    def with_the_same_instructions(self, name: str) -> list[str]:
        """Or if they are too few, all with much the same."""
        same = [one for one, said in self.said.items() if said == self.said[name]]
        if len(same) >= MIN_REQUESTS:
            return same
        return [one for one, said in self.said.items() if said.likeness(self.said[name])]

    def structure(self, name: str, number: int, layouts: list[Layout]) -> Structure:
        """The layouts are those of the old answers to this request, unless they say nothing about what it holds."""
        case, form = self.cases[name], self.forms[number]
        said, empty = words_of(case), left_empty(layouts)
        has_schema = case.output_schema is not None  # it says better what may be missing
        return Structure(
            requests=frozenset(),
            always_json=form.always_json,
            kinds={} if has_schema else accept_what_is_shown(form.kinds, said),
            always=set() if has_schema else asked_for(form.always, said),
            usual=by_object(field for field in form.usual if field not in empty),
            filled=filled_fields(layouts, form.fields),
            there={place for layout in layouts for place, _ in layout.kinds},
            holds_something=form.holds_something,
            data=form.data,
        )


def read_answers(answers: list[Completion]) -> OldAnswers:
    texts = [one for one in answers if not one.tool_calls]
    data = [value for one in texts if (value := json_in(one)) is not None]
    return OldAnswers(len(texts), data, [layout_of(value) for value in data])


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
        groups = [group for group in groups if group not in near] + [[*(one for group in near for one in group), found]]
    return [[request for found in group for request in requests[found]] for group in groups]


def common_to(requests: list[OldAnswers]) -> Form:
    answers = [layout for old in requests for layout in old.layouts]
    with_place = Counter(place for layout in answers for place in {place for place, _ in layout.kinds})
    with_kind = Counter(kind for layout in answers for kind in layout.kinds)
    with_field = Counter(field for layout in answers for field in layout.fields)
    places = in_enough_requests([[[place for place, _ in one.kinds] for one in old.layouts] for old in requests])
    kinds: dict[Place, set[str]] = defaultdict(set)
    for (place, kind), count in with_kind.items():
        if place in places and not is_slip(count, with_place[place]):
            kinds[place].add(kind)
    fields = in_enough_requests([[one.fields for one in old.layouts] for old in requests])
    objects = {field: with_kind[field[:-1], OBJECT] for field in with_field if field in fields}
    usual = [field for field, count in objects.items() if 2 * with_field[field] > count]
    total, values = sum(old.count for old in requests), [value for old in requests for value in old.data]
    filled = {name for one in values if isinstance(one, dict) for name in one if not holds_nothing(one[name])}
    return Form(
        always_json=is_slip(total - len(answers), total),
        kinds=kinds,
        fields=fields,
        usual=usual,
        always={field for field, count in objects.items() if is_slip(count - with_field[field], count)},
        holds_something=not all(map(holds_nothing, values)),
        data=[field[0] for field in usual if len(field) == 1 and field[0] in filled],
    )


def is_slip(count: int, of: int) -> bool:
    return count <= (1 - USUAL) * of + ROUNDING


def in_enough_requests(requests: list[list[list[Place]]]) -> set[Place]:
    counts = Counter(place for answers in requests for place in {place for answer in answers for place in answer})
    return {place for place, count in counts.items() if count >= MIN_REQUESTS}


def filled_fields(answers: list[Layout], fields: Collection[Place]) -> dict[Place, list[Place]]:
    """Without those that no other request has: their names are data."""
    counts = Counter(field for answer in answers for field in answer.fields if field not in answer.empty)
    return by_object(field for field, count in counts.items() if field in fields and 2 * count > len(answers))


def left_empty(answers: list[Layout]) -> set[Place]:
    """Where the answers to this request have a field, but nothing in it."""
    counts = Counter(place for answer in answers for place in answer.empty)
    return {place for place, count in counts.items() if 2 * count >= len(answers)}


def by_object(fields: Iterable[Place]) -> dict[Place, list[Place]]:
    grouped: dict[Place, list[Place]] = defaultdict(list)
    for field in fields:
        grouped[field[:-1]].append(field)
    return grouped


# What the request itself says


def words_of(case: TestCase) -> str:
    contents = [message.get("content") for message in case.messages]
    parts = [part for content in contents for part in (content if isinstance(content, list) else [{"text": content}])]
    texts = [part["text"] for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str)]
    return searchable("\n".join(texts))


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
        accepted[place] = known | (asked & {NULL} if known & asked else asked)
    return accepted


def forms_shown(said: str) -> dict[str, set[str]]:
    """By name, from examples such as `"tags": ["one"]`, `"tags": "list of tags"` or `"tags": string[]`."""
    shown: dict[str, set[str]] = defaultdict(set)
    examples = list(EXAMPLE.finditer(said))
    stops = [*(one.start() for one in examples[1:]), len(said)]
    for example, stop in zip(examples, stops, strict=False):
        name, opens_list, value = example.groups()
        if MAY_BE_NULL.search(said[example.end(1) : stop]):
            shown[name].add(NULL)
        if opens_list:
            shown[name].add(LIST)
        if value and value.strip() != "null":
            kind = LIST if SHOWS_LIST.search(value) else OBJECT if SHOWS_OBJECT.search(value) else TEXT
            shown[name + ITEM if opens_list else name].add(kind)
    if WHOLE_LIST.search(said):
        shown[""].add(LIST)
    if WHOLE_OBJECT.search(said):
        shown[""].add(OBJECT)
    return shown
