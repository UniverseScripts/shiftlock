from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from shiftlock.answers import SENDER, fingerprint, logged_answer
from shiftlock.command import shiftlock
from shiftlock.domain import TestCase
from shiftlock.errors import ConfigError
from shiftlock.fix import sends
from shiftlock.providers import unsent_settings
from shiftlock.security import WORKSPACE, write_private_file
from shiftlock.words import count

SUITES = WORKSPACE / "suites"


def without_copies(cases: list[TestCase]) -> list[TestCase]:
    """Each request once, with the model's answer if the log has it for one of the copies.

    The same request that went to another model, or that expects another call, is no copy.
    """
    kept: dict[tuple[str, str], TestCase] = {}
    for case in cases:
        expected = [(call.name, call.arguments) for call in case.expected_tool_calls or []]
        request = fingerprint(case), repr((case.logged_models[:1], expected))
        if request not in kept or (logged_answer(case) and not logged_answer(kept[request])):
            kept[request] = case
    return list(kept.values())


def save_suite(cases: list[TestCase], name: str) -> Path:
    path = SUITES / f"{name}.jsonl"
    write_private_file(path, "".join(case.model_dump_json() + "\n" for case in cases))
    return path


def load_suite(path: Path) -> list[TestCase]:
    if not path.exists():
        raise ConfigError(f"suite {path} not found. Run `{shiftlock('import')}` first.")
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
        cases = [TestCase.model_validate_json(line) for line in lines if line.strip()]
    except (UnicodeDecodeError, ValidationError):
        raise ConfigError(f"suite {path} is damaged. Run `{shiftlock('import')}` again.") from None
    if not cases:
        raise ConfigError(f"suite {path} is empty. Run `{shiftlock('import')}` again.")
    return cases


def lost_settings(case: TestCase, provider: str) -> set[str]:
    """What this provider doesn't get of a request, if it can change the answer."""
    lost = {name for name in unsent_settings(provider, case) if name not in case.settings or sends(case, name)}
    return lost - SENDER


def untested_settings(cases: list[TestCase], providers: Iterable[str] = ()) -> list[str]:
    """One line naming the logged settings that a run doesn't send, or nothing if it sends them all."""
    providers = list(providers)
    counts = Counter(
        name
        for case in cases
        for name in {*case.not_replayed, *(name for provider in providers for name in lost_settings(case, provider))}
    )
    if not counts:
        return []
    return [
        "not tested: " + ", ".join(f"{name} ({count(number, 'request')})" for name, number in sorted(counts.items()))
    ]
