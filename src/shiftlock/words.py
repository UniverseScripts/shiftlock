"""Numbers and lists, written as people write them."""

from collections.abc import Iterable


def count(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def part(number: int, total: int, thing: str) -> str:
    return f"{number} of {count(total, thing)}"


def listed(names: Iterable[str]) -> str:
    *most, last = names
    return f"{', '.join(most)} and {last}" if most else last
