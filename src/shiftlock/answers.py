"""The old model's answers, kept on disk because nobody can ask for them after its shutdown."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from shiftlock.config import ModelTarget
from shiftlock.domain import CaseResult, Completion, Outcome, TestCase, is_rejection
from shiftlock.errors import ConfigError
from shiftlock.retirements import days_left, has_ended
from shiftlock.security import WORKSPACE, append_private_line

ANSWERS = WORKSPACE / "answers"  # one file per run, because two runs at the same time would damage a shared one
REQUEST_FIELDS = {
    "messages",
    "tools",
    "tool_choice",
    "response_format",
    "temperature",
    "max_tokens",
    "max_tokens_field",
    "settings",
}
SENDER = {"user", "safety_identifier", "prompt_cache_key"}  # settings that say who asks, and not what


class SavedAnswer(BaseModel):
    provider: str
    model: str
    request: str
    saved_at: datetime
    completion: Completion


def fingerprint(case: TestCase) -> str:
    """The same for the same question, whoever asks it, whatever its case is called and whatever shiftlock's limits are.

    A later version has to find what an earlier one saved: nobody can ask a model again that is gone.
    """
    request = case.model_dump(include=REQUEST_FIELDS)
    request["settings"] = {name: value for name, value in case.settings.items() if name not in SENDER}
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def is_answer(case: TestCase, completion: Completion) -> bool:
    """A refused request counts: such a request never worked. A passing error doesn't.

    What the app's own token limit cuts off is all that the app gets. What shiftlock's limit cuts off is half a reply.
    """
    if completion.outcome is Outcome.ERROR:
        return is_rejection(completion)
    return completion.outcome is not Outcome.TRUNCATED or case.max_tokens is not None


def save_answer(file: Path, case: TestCase, result: CaseResult) -> None:
    if is_answer(case, result.completion):
        answer = SavedAnswer(
            provider=result.provider,
            model=result.model,
            request=fingerprint(case),
            saved_at=datetime.now(UTC),
            completion=result.completion,
        )
        append_private_line(file, answer.model_dump_json())


def read_answers(target: ModelTarget) -> Iterator[SavedAnswer]:
    for file in sorted(ANSWERS.glob("*.jsonl")):
        # Not splitlines(): an answer can hold characters such as U+2028, which splitlines() takes for a line end.
        for number, line in enumerate(file.read_text(encoding="utf-8").split("\n"), start=1):
            if not line:
                continue
            try:
                answer = SavedAnswer.model_validate_json(line)
            except ValidationError:
                raise ConfigError(f"{file}: line {number} is damaged. Delete that line and keep the others.") from None
            if (answer.provider, answer.model) == (target.provider, target.model):
                yield answer


def load_answers(target: ModelTarget) -> dict[str, list[Completion]]:
    """The saved answers of this model, by the fingerprint of the request. A refusal only counts without any answer."""
    answers: dict[str, list[Completion]] = defaultdict(list)
    for answer in read_answers(target):
        answers[answer.request].append(answer.completion)
    return {request: [one for one in given if not is_rejection(one)] or given for request, given in answers.items()}


def is_the_logged_model(case: TestCase, model: str) -> bool:
    """Whether the log names this model, or none at all. "gpt-4o" and "gpt-4o-2024-08-06" are the same one."""
    named = {name.rpartition("/")[2] for name in case.logged_models}
    return not named or model in {*named, *map(without_date, named)} or without_date(model) in named


def without_date(model: str) -> str:
    return re.sub(r"-(\d{4}-\d\d-\d\d|\d{8}|\d{4}|latest)$", "", model)


def came_from(answer: Completion, model: str) -> bool:
    """Whether the reply names this model. A short name such as "gpt-4o" stands for one with a date."""
    name = (answer.answered_by or "").rpartition("/")[2]
    return model.rpartition("/")[2] in {name, without_date(name)}


def stand_ins(results: list[CaseResult]) -> list[str]:
    """Models that answered for another one. No reason against a switch: an Azure deployment has a name of its own."""
    named = [(one.model, one.completion.answered_by) for one in results if one.completion.answered_by]
    calls = Counter(model for model, _ in named)
    return [
        f"{name} answered {count} of {calls[model]} calls to {model}. A gateway or the provider sent them there"
        for (model, name), count in sorted(Counter(named).items())
        if without_date(name.rpartition("/")[2]) != without_date(model.rpartition("/")[2])
    ]


def logged_answer(case: TestCase) -> Completion | None:
    """What the app got from the model in the log, if the imported file says so."""
    if case.logged or (case.expected_text is None and case.expected_tool_calls is None):
        return case.logged
    calls = case.expected_tool_calls or []
    return Completion(api="log", text=case.expected_text, tool_calls=calls, latency_ms=0, outcome=Outcome.COMPLETE)


def is_shut_down(result: CaseResult) -> bool:
    """A mistyped name gets a 404 too, so the provider or our list of shutdowns has to say that the model ended."""
    if result.completion.status_code != 404:
        return False
    error = result.completion.error or ""
    return "deprecated" in error or "retired" in error or has_ended(result.model) or days_left(result.model) == 0
