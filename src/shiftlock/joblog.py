"""What a job's own log says about its AI calls. Many programs catch the error, and then the job ends well anyway."""

import io
import re
import zipfile
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, TextIO

from shiftlock.errors import ConfigError
from shiftlock.files import encoding
from shiftlock.log_words import (
    ASSIGNMENT,
    GITHUB_MODELS,
    GOES_ON,
    GOOGLE,
    GOOGLES_WORDS,
    WORKED,
    WORTH_A_LOOK,
    Cause,
    Refusal,
    ai_of_key,
    has_answer,
    names_an_ai,
    refusal,
)

LONGEST_LINE = 10_000  # a longer one is read in pieces
MAX_LETTERS = 300_000_000
LINES_TO_GO_ON = 3
LINES_TO_WORK = 15

# `gh run view --log` puts the job and the step before it.
GITHUB_TIME = re.compile(r"^(?:[^\t]{1,300}+\t[^\t]{1,300}+\t)?\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ")
COLOUR = re.compile(r"\x1b\[[0-9;]*m")
PACKED = (b"PK\x03\x04", b"PK\x05\x06", b"\x1f\x8b")
CONTROL = set(range(32)) - set(b"\b\t\n\f\r\x1b")


class State(StrEnum):
    REFUSED = "refused"
    NO_KEY = "no key"
    UNCLEAR = "unclear"
    ANSWERED = "answered"
    SILENT = "silent"
    NO_AI = "no AI"


@dataclass(frozen=True)
class LogReport:
    refusals: list[Refusal]
    answered: int
    empty_keys: list[str]
    filled_keys: list[str]
    worked: bool = False  # soon after the last refusal, the log says that an AI worked
    sign: int | None = None  # the first line, apart from the keys, that shows that the job uses an AI

    @property
    def state(self) -> State:
        if self.refusals:
            is_open = (
                self.answered or self.worked or all(one.goes_on or one.cause is Cause.REQUEST for one in self.refusals)
            )
            return State.UNCLEAR if is_open else State.REFUSED
        if self.answered:
            return State.ANSWERED
        if self.empty_keys and not self.filled_keys:
            return State.NO_KEY
        return State.SILENT if self.filled_keys or self.sign else State.NO_AI


def report_on(lines: Iterable[str]) -> LogReport:
    refusals: list[Refusal] = []
    goes_on: set[int] = set()
    keys: dict[str, bool] = {}
    answered, sign, worked_in = 0, None, 0
    in_script = is_google = False
    number, goes_on_there = 0, False
    for raw in lines:
        number += not goes_on_there
        goes_on_there = len(raw) == LONGEST_LINE and not raw.endswith("\n")
        line = GITHUB_TIME.sub("", raw).rstrip()
        if "\x1b" in line:
            line = COLOUR.sub("", line)
        in_script = line.startswith("##[group]Run ") or (in_script and not line.startswith("##[endgroup]"))
        if (setting := ASSIGNMENT.match(line)) and ai_of_key(setting["name"]):
            keys[setting["name"]] = bool(setting["value"].strip("\"' ")) or keys.get(setting["name"], False)
        if GITHUB_MODELS.search(line):
            keys["GITHUB_TOKEN"] = True
        is_google = is_google or bool(GOOGLE.search(line))
        if not sign and names_an_ai(line):
            sign = number
        if not in_script and WORTH_A_LOOK.search(line):
            answered += has_answer(line)
            refusals += filter(None, [refusal(number, line)])
        if refusals and refusals[-1].line >= number - LINES_TO_GO_ON and GOES_ON.search(line):
            goes_on.update(range(number - LINES_TO_GO_ON, number + 1))
        if refusals and refusals[-1].line >= number - LINES_TO_WORK and WORKED.search(line):
            worked_in = number
    empty = [name for name, filled in keys.items() if not filled]
    refusals = [one for one in refusals if is_google or one.said != GOOGLES_WORDS]
    return LogReport(
        refusals=[replace(one, goes_on=one.line in goes_on) for one in refusals],
        answered=answered,
        empty_keys=empty,
        filled_keys=[name for name in keys if name not in empty],
        worked=bool(refusals) and worked_in > refusals[-1].line,
        sign=sign,
    )


class NoLogError(Exception):
    pass


UNREADABLE = (NoLogError, zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError)


def is_pack(path: Path) -> bool:
    return zipfile.is_zipfile(path)


def report_on_pack(file: Path | BinaryIO) -> LogReport:
    with zipfile.ZipFile(file) as pack:
        return report_on(lines_of_pack(pack))


def read_log(path: Path) -> LogReport:
    try:
        if is_pack(path):
            return report_on_pack(path)
        with path.open("rb") as file:
            start = file.read(1000)
        if not is_text(start):
            raise NoLogError
        with path.open(encoding=encoding(start), errors="replace") as text:
            return report_on(pieces(text))
    except UNREADABLE as error:
        raise ConfigError(
            f"{path} holds no log that shiftlock can read. It reads text, and the zip that GitHub offers for a run."
        ) from error


def is_text(start: bytes) -> bool:
    strange = sum(byte in CONTROL for byte in start)
    return not start.startswith(PACKED) and (encoding(start) == "utf-16" or strange <= len(start) / 4)


def lines_of_pack(pack: zipfile.ZipFile) -> Iterator[str]:
    """GitHub packs one file for each job, and the same lines again in one folder for each job."""
    logs = [entry for entry in pack.infolist() if entry.filename.endswith(".txt")]
    top = min((entry.filename.count("/") for entry in logs), default=0)
    if not logs or any(entry.flag_bits & 1 for entry in logs):  # 1: it has a password
        raise NoLogError
    for entry in logs:
        if entry.filename.count("/") == top:
            with pack.open(entry) as file:
                yield from pieces(io.TextIOWrapper(file, encoding="utf-8", errors="replace"))


def pieces(file: TextIO) -> Iterator[str]:
    letters = 0
    while letters < MAX_LETTERS and (line := file.readline(LONGEST_LINE)):
        letters += len(line)
        yield line
