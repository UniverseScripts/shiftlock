"""The map of a project's AI steps: what asks a model, which fields come back, and what depends on them.

A coding assistant writes it, because following a value through someone's code takes reading. shiftlock looks up
every line that the map names, and refuses the ones that are wrong.
"""

import datetime as dt
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from shiftlock.command import shiftlock
from shiftlock.config import MAP_FILE, load_yaml
from shiftlock.scan import ENV_EXAMPLES, Found, Hit, find_models, provider_for, scan_path
from shiftlock.security import clean

DAYS_AHEAD = 90
MOVED_AT_MOST = 10  # lines; further away, the same word is probably another place
NOT_THE_APP = re.compile(
    r"(^|/)(__tests__|tests?|specs?|benchmarks?|fixtures|examples?)/|(^|/)(test_[^/]*|[^/]*(_test|\.test|\.spec)\.\w+):",
    re.IGNORECASE,
)
REFERENCE = re.compile(r"(?P<path>.+?):(?P<line>[1-9]\d*)(?:\s+(?P<word>.+))?")

HOW_TO = """\
Write shiftlock-map.yaml in this project's folder: a map of every step in which the code asks an AI model for
something, and of everything that depends on the answers. Read the code and follow each value. Don't guess.

```yaml
steps:
  - name: Sorts support tickets  # what the step does, in a few words
    call: app/triage.py:42 chat.completions.create
    model: gpt-4o
    model_at: app/config.py:7
    on_error:  # or, if nothing catches a failed call: "on_error: not caught"
      at: app/triage.py:51 return
      quiet: true  # does the app carry on as if nothing had happened?
      effect: files every ticket as normal
    fields:
      - name: priority
        asked_at: app/prompts.py:18
        saved_as: ticket_priority  # only if it has another name in the saved data
        uses:
          - at: app/queue.py:77
            effect: decides which ticket comes first
          - at: app/db.py:31 ticket_priority
            effect: saved with the ticket
```

- Every reference is `path:line word`, and the word must stand on that line as a whole word. Leave the word out if it
  is the name of the field or the model.
- call: the line of this step. If several steps share a helper, each step has its own line, not the one in the helper.
- fields: every single value that the prompt or the schema asks for, also those inside objects and lists, not the
  object itself. A plain-text answer is one field called text, without asked_at.
- uses: follow each value from the parsed answer on, into other files and under other names, to where it is saved,
  shown, sent or compared, or decides something. The most important places first, at most 6 for each field.
- effect: what a user or a later step would notice, in at most 12 words.
- on_error: what happens when the model is gone (HTTP 404) or the answer can't be read. Follow the error to the place
  that catches it. quiet is true if the app then goes on without stopping or telling anyone. A line in a log is not
  telling. If another model takes over, say so in the effect.
- model: if the name comes from a setting, give the default that stands in the code; without a default, the name of the
  setting. If a step tries several models, give the first. model_at is the line that sets the name or hands it to the
  call, not one that only reports it.
- Leave out tests, examples and code that nothing calls. More than 8 steps? Map the 8 whose answers matter most.
- Don't change the code.

"""
HOW_TO += f"Then run `{shiftlock('map')}`, or the tool check_ai_map, and correct every line that it refuses."


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Reference(Part):
    """A line in the code, written as `path:line word`."""

    path: str
    line: int
    word: str | None = None

    @model_validator(mode="before")
    @classmethod
    def parse(cls, value: Any) -> Any:
        match = REFERENCE.fullmatch(clean(value.strip())) if isinstance(value, str) else None
        if not match:
            raise ValueError("write it as path:line word, such as app/triage.py:42 create")
        return match.groupdict() | {"path": match["path"].replace("\\", "/")}


def with_word(reference: Reference) -> Reference:
    if not reference.word:
        raise ValueError(f"name a word that stands on that line, such as {reference.path}:{reference.line} create")
    return reference


def one_line(text: str) -> str:
    return clean(" ".join(text.split()))


NamedReference = Annotated[Reference, AfterValidator(with_word)]
Words = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160), AfterValidator(one_line)]


class Use(Part):
    at: Reference
    effect: Words


class AnswerField(Part):
    name: Words
    asked_at: Reference | None = None
    saved_as: Words | None = None
    uses: list[Use] = []


class OnError(Part):
    at: NamedReference
    quiet: bool
    effect: Words


class Step(Part):
    name: Words
    call: NamedReference
    model: Words
    model_at: Reference
    on_error: OnError | Literal["not caught"]
    fields: list[AnswerField] = Field(min_length=1)


class AiMap(Part):
    steps: list[Step] = Field(min_length=1)

    def places(self) -> Iterator[tuple[Reference, str]]:
        """Every line that the map names, with the word that must stand there."""
        for step in self.steps:
            yield step.call, step.call.word or ""
            yield step.model_at, step.model_at.word or step.model
            if isinstance(step.on_error, OnError):
                yield step.on_error.at, step.on_error.at.word or ""
            for item in step.fields:
                if item.asked_at:
                    yield item.asked_at, item.asked_at.word or item.name
                for use in item.uses:
                    yield use.at, use.at.word or item.name

    def saved_names(self) -> list[str]:
        """The fields as they are called in the app's saved data."""
        return list(dict.fromkeys(item.saved_as or item.name for step in self.steps for item in step.fields))


@dataclass(frozen=True)
class CheckedMap:
    ai_map: AiMap
    lines: dict[tuple[Reference, str], int]  # where each word stands now
    problems: list[str]
    models: list[Found]  # one for each step
    not_on_the_map: list[Found]

    @property
    def moved(self) -> list[str]:
        """The lines that stand somewhere else than the map says, such as `app/queue.py:2 to 5`."""
        moved = [(reference, line) for (reference, _), line in self.lines.items() if reference.line != line]
        return [f"{reference.path}:{reference.line} to {line}" for reference, line in moved]

    def place(self, reference: Reference, name: str = "") -> str:
        return f"{reference.path}:{self.lines[reference, reference.word or name]}"


class WrongLineError(Exception):
    pass


def load_map(path: Path = MAP_FILE) -> AiMap:
    return load_yaml(path, AiMap)


def check_map(ai_map: AiMap, folder: Path) -> CheckedMap:
    lines: dict[tuple[Reference, str], int] = {}
    problems = []
    for reference, word in ai_map.places():
        try:
            lines[reference, word] = find_line(folder, reference, word)
        except WrongLineError as error:
            problems.append(str(error))

    today = dt.date.today()
    in_code = find_models(scan_path(folder).hits, today, DAYS_AHEAD)
    models: list[Found] = []
    for step in ai_map.steps:
        name = step.model.rpartition("/")[2]
        line = lines.get((step.model_at, step.model_at.word or step.model), step.model_at.line)
        place = f"{step.model_at.path}:{line}"
        same_name = [item for item in in_code if item.model == name]
        same_place = [item for item in same_name if place in item.places]
        written = find_models([Hit(step.model_at.path, line, name, provider_for(name))], today, DAYS_AHEAD)
        models.append((same_place or same_name or written)[0])
    on_the_map = {item.model for item in models}
    in_app = [
        replace(item, places=[place for place in item.places if not NOT_THE_APP.search(place)]) for item in in_code
    ]
    missing = [item for item in in_app if item.places and item.model not in on_the_map]
    return CheckedMap(ai_map, lines, problems, models, missing)


def find_line(folder: Path, reference: Reference, word: str) -> int:
    """The line on which the word stands now. It may have moved a little."""
    # A map can come with someone else's project, and Windows contacts the server when it looks up \\server\share.
    if PureWindowsPath(reference.path).anchor or PurePosixPath(reference.path).anchor:
        raise WrongLineError(f"{reference.path} is outside this folder")
    file = (folder / reference.path).resolve()
    if not file.is_relative_to(folder.resolve()):
        raise WrongLineError(f"{reference.path} is outside this folder")
    names = {file.name.lower(), Path(reference.path).name.lower()}
    if any(name.startswith(".env") for name in names - ENV_EXAMPLES):
        raise WrongLineError(f"{reference.path}: shiftlock never opens .env files")
    if not file.is_file():
        raise WrongLineError(f"there is no file {reference.path}")

    code = file.read_text(encoding="utf-8", errors="ignore").splitlines()
    whole_word = re.compile(rf"(?:(?<!\w)|(?!\w)){re.escape(word)}(?:(?!\w)|(?<!\w))")
    found = [number for number, line in enumerate(code, 1) if whole_word.search(line)]
    found.sort(key=lambda number: abs(number - reference.line))
    if found and abs(found[0] - reference.line) <= MOVED_AT_MOST:
        return found[0]
    if reference.line > len(code):
        raise WrongLineError(f"{reference.path} has only {len(code)} lines")
    *others, last = [str(number) for number in sorted(found[:3])] or [""]
    elsewhere = f". It is on line {', '.join(others)}{' or ' if others else ''}{last}" if last else ""
    raise WrongLineError(f"{reference.path}:{reference.line} doesn't contain `{word}`{elsewhere}")
