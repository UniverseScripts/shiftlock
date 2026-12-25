"""Compares what JSON answers and tool calls say, value by value."""

import json
import re
from collections.abc import Iterator
from itertools import chain
from typing import Any

from shiftlock.domain import Completion

CODE_FENCE = re.compile(r"\s*```\w*\n(.*)\n\s*```\s*", re.DOTALL)
MAX_LABEL_WORDS = 3
# Thai, Lao, Burmese, Khmer, Japanese and Chinese put no spaces between words, so their letters are counted instead.
UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
MAX_UNSPACED_LETTERS = 12
MAX_SHOWN = 40
LEFT_OUT = object()

Content = tuple[str | tuple[str, ...], Any]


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
        parsed = json.loads(fenced[1] if fenced else answer.text or "")
    except (ValueError, RecursionError):
        return None
    return ("json", parsed) if isinstance(parsed, dict | list) else None


def compare_values(new: Any, old_answers: list[Any]) -> tuple[list[str], bool]:
    """What the old model never said to this request, and whether longer texts differ: only a person can judge those."""
    changed: list[str] = []
    other_wording = False
    for path, value, known in differences("", new, old_answers):
        if is_other_wording(value, known):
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
    texts = texts_in(new)
    return (
        bool(texts) and all(text.strip() for text in texts) and any(map(is_prose, chain(texts, *map(texts_in, olds))))
    )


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
