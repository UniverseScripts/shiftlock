"""The old model's answers, kept on disk because nobody can ask for them after its shutdown."""

import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime

from pydantic import BaseModel, ValidationError

from shiftlock.config import ModelTarget
from shiftlock.domain import REJECTED_REQUEST_CODES, CaseResult, Completion, Outcome, TestCase
from shiftlock.errors import ConfigError
from shiftlock.retirements import has_ended
from shiftlock.security import WORKSPACE, append_private_line

ANSWERS = WORKSPACE / "answers.jsonl"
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


class SavedAnswer(BaseModel):
    provider: str
    model: str
    request: str
    saved_at: datetime
    completion: Completion


def fingerprint(case: TestCase) -> str:
    """The same for the same logged request, whatever its case is called and whatever shiftlock's own limits are."""
    request = case.model_dump(include=REQUEST_FIELDS)
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def is_answer(completion: Completion) -> bool:
    """A refused request counts: the old model refuses it every time. A passing error or half a reply doesn't."""
    if completion.outcome is Outcome.ERROR:
        return completion.status_code in REJECTED_REQUEST_CODES
    return completion.outcome is not Outcome.TRUNCATED


def save_answer(case: TestCase, result: CaseResult) -> None:
    if is_answer(result.completion):
        answer = SavedAnswer(
            provider=result.provider,
            model=result.model,
            request=fingerprint(case),
            saved_at=datetime.now(UTC),
            completion=result.completion,
        )
        append_private_line(ANSWERS, answer.model_dump_json())


def load_answers(target: ModelTarget) -> dict[str, list[Completion]]:
    """The saved answers of this model, by the fingerprint of the request."""
    answers: dict[str, list[Completion]] = defaultdict(list)
    # Not splitlines(): an answer can hold characters such as U+2028, which splitlines() takes for a line end.
    lines = ANSWERS.read_text(encoding="utf-8").split("\n") if ANSWERS.exists() else []
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            answer = SavedAnswer.model_validate_json(line)
        except ValidationError:
            raise ConfigError(f"{ANSWERS}: line {number} is damaged. Delete that line and keep the others.") from None
        if (answer.provider, answer.model) == (target.provider, target.model):
            answers[answer.request].append(answer.completion)
    return answers


def logged_answer(case: TestCase) -> Completion | None:
    """What the app got from the old model, if the imported file says so."""
    if case.logged or (case.expected_text is None and case.expected_tool_calls is None):
        return case.logged
    calls = case.expected_tool_calls or []
    return Completion(api="log", text=case.expected_text, tool_calls=calls, latency_ms=0, outcome=Outcome.COMPLETE)


def is_shut_down(result: CaseResult) -> bool:
    """A mistyped name gets a 404 too, so the provider or our list of shutdowns has to say that the model ended."""
    if result.completion.status_code != 404:
        return False
    error = result.completion.error or ""
    return "deprecated" in error or "retired" in error or has_ended(result.model)
