"""Compares what JSON answers and tool calls say, value by value."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator
from itertools import chain
from typing import Any

from shiftlock.domain import Completion, read_json

CODE_FENCE = re.compile(r"\s*(?P<start>```\w*)\n(?P<inside>.*)\n\s*```\s*", re.DOTALL)
MAX_LABEL_WORDS = 3
# Thai, Lao, Burmese, Khmer, Japanese and Chinese put no spaces between words, so their letters are counted instead.
UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
MAX_UNSPACED_LETTERS = 12
MAX_SHOWN = 40
MAX_LONG_LABEL = 60
SENTENCE_ENDS = (".", "!", "?", ":", "…", "\u3002", "\uff01", "\uff1f")  # the last three: Chinese and Japanese
LEFT_OUT = object()

Content = tuple[str | tuple[str, ...], Any]
Label = tuple[str, str]
"""Where a text stands, such as `mail.topic`, and what it says."""


def content_of(answer: Completion) -> Content | None:
    """The values in an answer with their kind, so that like is compared with like. Plain text holds none."""
    if answer.tool_calls:
        arguments: dict[str, list[Any]] = {}
        for call in answer.tool_calls:
            if call.arguments is None:
                return None
            arguments.setdefault(call.name, []).append(call.arguments)
        by_tool = {
            name: found[0] if len(found) == 1 else sorted(found, key=json.dumps) for name, found in arguments.items()
        }
        return tuple(sorted(call.name for call in answer.tool_calls)), by_tool
    fenced = CODE_FENCE.fullmatch(answer.text or "")
    try:
        parsed = read_json(fenced["inside"] if fenced else answer.text or "")
    except ValueError:
        return None
    return ("json", parsed) if isinstance(parsed, dict | list) else None


def repeated_labels(requests: Iterable[list[Completion]]) -> set[Label]:
    """The texts that the old model gave to more than one request in the same place.

    A program may look them up in a list, however many words they have: "Billing and payment problems". A sentence that
    comes again, such as a greeting, is no label.
    """
    given = Counter(label for answers in requests for label in {one for answer in answers for one in texts_of(answer)})
    return {(place, text) for (place, text), count in given.items() if count > 1 and not is_sentence(text)}


def places_of_whole_numbers(requests: Iterable[list[Completion]]) -> set[str]:
    """Where the old model never wrote a decimal number, whatever the request. The code may rely on that."""
    seen: dict[str, set[type]] = defaultdict(set)
    for answers in requests:
        for place, number in chain.from_iterable(map(numbers_of, answers)):
            seen[place].add(type(number))
    return {place for place, kinds in seen.items() if kinds == {int}}


def with_decimals(answer: Completion, places: Collection[str]) -> dict[str, float]:
    """The first whole number in each of these places that is written with decimals now, such as 48.0."""
    found = [(place, value) for place, value in numbers_of(answer) if place in places and isinstance(value, float)]
    return {place: value for place, value in reversed(found) if value.is_integer()}


def numbers_of(answer: Completion) -> Iterator[tuple[str, int | float]]:
    """Every number with its place."""
    content = content_of(answer)
    for place, value in values_by_place("", content[1] if content else None):
        if isinstance(value, int | float):
            yield place, value


def texts_of(answer: Completion) -> Iterator[Label]:
    content = content_of(answer)
    yield from texts_by_place("", content[1] if content else answer.text)


def texts_by_place(place: str, value: Any) -> Iterator[Label]:
    return ((where, text.strip()) for where, text in values_by_place(place, value) if isinstance(text, str))


def values_by_place(place: str, value: Any) -> Iterator[tuple[str, Any]]:
    """All items of a list stand in the place of the list."""
    if isinstance(value, dict):
        for name, item in value.items():
            yield from values_by_place(f"{place}.{name}" if place else name, item)
    elif isinstance(value, list):
        for item in value:
            yield from values_by_place(place, item)
    else:
        yield place, value


def is_sentence(text: str) -> bool:
    return len(text) > MAX_LONG_LABEL or "\n" in text or text.endswith(SENTENCE_ENDS)


def compare_values(new: Any, old_answers: list[Any], labels: Collection[Label] = ()) -> tuple[list[str], bool]:
    """What the old model never said to this request, and whether longer texts differ: only a person can judge those.

    `labels` are the longer texts that a program can judge all the same, from `repeated_labels`.
    """
    changed: list[str] = []
    other_wording = False
    for path, value, known in differences("", new, old_answers):
        place = re.sub(r"\[\d+\]", "", path).lstrip(".")
        texts = chain.from_iterable(map(texts_in, (value, *known)))
        if is_other_wording(value, known) and not any((place, text.strip()) in labels for text in texts):
            other_wording = True
        else:
            usual = next((old for old in known if old is not LEFT_OUT), LEFT_OUT)
            changed.append(f"{path or 'answer'}: {shown(usual)} -> {shown(value)}")
    return changed, other_wording


def differences(path: str, new: Any, olds: list[Any]) -> Iterator[tuple[str, Any, list[Any]]]:
    """Every value that no old answer has in this place, with the old ones."""
    if any(same(new, old) for old in olds):
        return
    if isinstance(new, dict) and (known := [old for old in olds if isinstance(old, dict)]):
        for name in dict.fromkeys(chain(*known, new)):
            before = [old.get(name, LEFT_OUT) for old in known]
            yield from differences(f"{path}.{name}" if path else name, new.get(name, LEFT_OUT), before)
    elif holds_parts(new) and (equally_long := [old for old in olds if isinstance(old, list) and len(old) == len(new)]):
        for place, item in enumerate(new):
            yield from differences(f"{path}[{place}]", item, [old[place] for old in equally_long])
    else:
        yield path, new, olds


def holds_parts(value: Any) -> bool:
    return isinstance(value, list) and any(isinstance(item, dict | list) for item in value)


def same(one: Any, other: Any) -> bool:
    """Equal as JSON: 480 and 480.0 are, 1 and true are not."""
    if isinstance(one, bool) or isinstance(other, bool):
        return one is other
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(same, one, other))
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(same(one[name], other[name]) for name in one)
    return bool(one == other)


def is_other_wording(new: Any, olds: list[Any]) -> bool:
    """A longer text where the old model gave a text or nothing. In place of an object or a number it is a change."""
    texts = texts_in(new)
    return (
        bool(texts)
        and all(text.strip() for text in texts)
        and any(texts_in(old) or is_nothing(old) for old in olds)
        and any(map(is_prose, chain(texts, *map(texts_in, olds))))
    )


def is_nothing(value: Any) -> bool:
    return value is LEFT_OUT or value in (None, [], {})


def texts_in(value: Any) -> list[str]:
    """A text, or the texts of a list that holds nothing else."""
    items = value if isinstance(value, list) else [value]
    return items if all(isinstance(item, str) for item in items) else []


def is_prose(text: str) -> bool:
    """Longer than a label or a name, so two good answers can differ."""
    return len(text.split()) > MAX_LABEL_WORDS or len(UNSPACED.findall(text)) > MAX_UNSPACED_LETTERS


def shown(value: Any) -> str:
    if value is LEFT_OUT:
        return "(left out)"
    text = json.dumps(value, ensure_ascii=False).encode(errors="replace").decode()  # half an emoji can't be saved
    return text if len(text) <= MAX_SHOWN else text[: MAX_SHOWN - 3] + "..."
