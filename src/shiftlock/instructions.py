"""What an app tells the model in all requests of a step.

The log doesn't name the steps, so this has to tell them apart. A name, a date or a long text in it makes no new step.
"""

import html
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise, takewhile
from typing import Any

from shiftlock.domain import TestCase

SEVERAL = 3  # what fewer requests have in common can be chance
FRAME = 50  # letters: with as many in common at the beginning and the end, it doesn't matter what stands between
MOST_WORDS = 300  # at the beginning and at the end of long instructions
MOST_SENTENCES = 10  # of a user's message that can be instructions
MOST_LAYERS = 3  # of codes: JSON in JSON in JSON
CODES = re.compile(r'(?:\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))+')

Words = tuple[str, ...]


@dataclass(frozen=True)
class Instructions:
    words: Words
    pairs: frozenset[tuple[str, str]]  # of words side by side that several requests have

    def likeness(self, other: "Instructions") -> float:
        """From 0, for the instructions of another step, to 1."""
        if self.words == other.words or letters_in_common(self.words, other.words) >= FRAME:
            return 1.0
        shared, all_pairs = len(self.pairs & other.pairs), len(self.pairs | other.pairs)
        return shared / all_pairs if shared and 2 * shared >= all_pairs else 0.0


def instructions(cases: Iterable[TestCase]) -> dict[str, Instructions]:
    """By request: the system prompt, and the sentences with which several different messages of the users begin."""
    asked = {case.id: (system_prompt(case), first_message(case)) for case in cases}
    systems = {text: sentences(text) for text in {system for system, _ in asked.values()}}
    firsts = {text: beginnings(text) for text in {first for _, first in asked.values()}}
    begin_alike = Counter(beginning for found in firsts.values() for beginning in found)
    words: dict[str, Words] = {}
    for name, (system, first) in asked.items():
        shared = max((one for one in firsts[first] if begin_alike[one] >= SEVERAL), key=len, default=())
        said = tuple(word for sentence in (*systems[system], *shared) for word in sentence)
        words[name] = said if len(said) <= 2 * MOST_WORDS else said[:MOST_WORDS] + said[-MOST_WORDS:]
    counts: Counter[tuple[str, str]] = Counter()
    different = Counter(words.values())
    for one, count in different.items():
        counts.update(dict.fromkeys(pairwise(one), count))
    read = {
        one: Instructions(one, frozenset(pair for pair in pairwise(one) if counts[pair] >= SEVERAL))
        for one in different
    }
    return {name: read[one] for name, one in words.items()}


def beginnings(text: str) -> list[tuple[Words, ...]]:
    """Its first sentence, its first two, and so on."""
    found = sentences(text)[:MOST_SENTENCES]
    return [tuple(found[:end]) for end in range(1, len(found) + 1)]


def sentences(text: str) -> list[Words]:
    """In words. Every number is the same one: "customer 7" and "customer 8" get the same instructions."""
    parts = re.split(r"[.?!:\n]+", re.sub(r"\d+", "0", text))
    return [words for part in parts if (words := tuple(re.findall(r"\w+", part.lower())))]


def system_prompt(case: TestCase) -> str:
    return "\n".join(message_text(message) for message in case.messages if message["role"] in ("system", "developer"))


def first_message(case: TestCase) -> str:
    others = (message for message in case.messages if message["role"] not in ("system", "developer"))
    return message_text(next(others, {}))


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(part["text"] for part in content if isinstance(part.get("text"), str))
    calls = (call.get("function", {}) for call in message.get("tool_calls") or [])
    return "\n".join([content or "", *(f"{call.get('name')}({call.get('arguments')})" for call in calls)]).strip()


def searchable(text: str) -> str:
    """The text, and below it what a model reads there. JSON or a web page in it has codes: \\n, \\u2019 or &#8217;."""
    layers = [text]
    while len(layers) <= MOST_LAYERS and (below := without_codes(layers[-1])) != layers[-1]:
        layers.append(below)
    return "\n".join(layers)


def without_codes(text: str) -> str:
    return html.unescape(CODES.sub(lambda codes: str(json.loads(f'"{codes[0]}"')), text))


def letters_in_common(one: Words, other: Words) -> int:
    """In the words with which both begin and those with which both end."""
    begin = same_words(one, other)
    end = same_words(reversed(one[len(begin) :]), reversed(other[len(begin) :]))
    return sum(map(len, begin + end))


def same_words(one: Iterable[str], other: Iterable[str]) -> list[str]:
    return [word for word, _ in takewhile(lambda pair: pair[0] == pair[1], zip(one, other, strict=False))]
