"""The old model's answers: saved while it runs, used after the provider has shut it down."""

import datetime as dt
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from shiftlock import cli, compare
from shiftlock.answers import ANSWERS, fingerprint, read_answers
from shiftlock.config import load_config
from shiftlock.domain import Completion, Decision, Outcome, TestCase
from shiftlock.errors import ExitCode, MissingKeyError, ProviderError
from shiftlock.runner import Progress
from shiftlock.security import write_private_file
from shiftlock.suite import load_suite, save_suite
from tests.conftest import LOOKUP_TOOL, SCHEMA, FakeProvider, completion, tool_call

CONFIG = """
version: 1
suite: .shiftlock/suites/default.jsonl
baseline: {provider: openai, model: base-model}
candidate: {provider: openai, model: new-model}
samples_per_case: 2
concurrency: 1
thresholds: {min_cases: 1}
prices: prices.yaml
"""
PRICES = """
openai/base-model: {input_per_million: 2, output_per_million: 8, source: test, as_of: 2026-12-25}
openai/new-model: {input_per_million: 1, output_per_million: 4, source: test, as_of: 2026-12-25}
"""
SHUT_DOWN = "HTTP 404: The model `base-model` has been deprecated, learn more here: https://example.com"
MISTYPED = "HTTP 404: The model `base-model` does not exist or you do not have access to it."
GOOD, BROKEN = '{"intent": "refund"}', "Sure! Here is the JSON."


def refusal(message: str, status_code: int) -> ProviderError:
    return ProviderError(message, status_code=status_code, retryable=False)


class Models(FakeProvider):
    """Both models, before and after the old one is shut down."""

    def __init__(self) -> None:
        super().__init__(self.reply)
        self.old: str | ProviderError = GOOD
        self.new: str | ProviderError = GOOD

    def reply(self, case: TestCase, model: str) -> Completion | ProviderError:
        answer = self.new if model == "new-model" else self.old
        return answer if isinstance(answer, ProviderError) else completion(answer)

    def asked(self) -> list[str]:
        """The models that were asked since the last look, one entry per call."""
        models = [model for _, model in self.calls]
        self.calls.clear()
        return models


def request(case_id: str, **fields: object) -> TestCase:
    schema = {"type": "json_schema", "json_schema": {"name": "intent", "schema": SCHEMA}}
    messages = [{"role": "user", "content": f"Message {case_id}"}]
    values: dict[str, object] = {"messages": messages, "response_format": schema, "output_schema": SCHEMA}
    return TestCase.model_validate({"id": case_id} | values | fields)


@pytest.fixture
def models(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Models:
    Path("shiftlock.yaml").write_text(CONFIG, encoding="utf-8")
    Path("prices.yaml").write_text(PRICES, encoding="utf-8")
    save_suite([request("a"), request("b")], "default")
    provider = Models()
    monkeypatch.setattr(compare, "create_provider", lambda name: provider)
    return provider


def invoke(*arguments: str) -> Result:
    return CliRunner().invoke(cli.app, list(arguments))


def report(result: Result) -> Path:
    return Path(result.output.split("Report: ")[1].strip())


def saved_lines() -> list[str]:
    return [line for file in ANSWERS.glob("*.jsonl") for line in file.read_text(encoding="utf-8").splitlines()]


def regressions(result: Result) -> list[str]:
    decision = json.loads((report(result).parent / "decision.json").read_text(encoding="utf-8"))
    found: list[str] = decision["verdict"]["regressions"]
    return found


def sources(result: Result) -> set[str | None]:
    lines = (report(result).parent / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    return {line["source"] for line in map(json.loads, lines) if line["role"] == "baseline"}


def test_save_asks_only_the_old_model_and_only_once(models: Models) -> None:
    result = invoke("save", "--yes")
    assert result.exit_code == ExitCode.GO, result.output
    assert "Saved 4 answers from base-model" in result.output
    assert models.asked() == ["base-model"] * 4
    assert "already saved" in invoke("save", "--yes").output
    assert models.asked() == []


def test_save_names_the_cost_and_asks_first(models: Models) -> None:
    result = CliRunner().invoke(cli.app, ["save"], input="n\n")
    assert "2 requests, 4 calls" in result.output and "Worst-case cost: $" in result.output
    assert models.asked() == [] and not ANSWERS.exists()


def test_the_saved_answers_can_be_read_with_their_day(models: Models) -> None:
    invoke("save", "--yes")
    config = load_config(Path("shiftlock.yaml"))
    answers = list(read_answers(config.baseline))
    assert [answer.request for answer in answers].count(fingerprint(request("a"))) == 2 and len(answers) == 4
    assert {answer.saved_at.date() for answer in answers} == {dt.datetime.now(dt.UTC).date()}
    assert list(read_answers(config.candidate)) == []


def test_every_run_saves_into_a_file_of_its_own(models: Models) -> None:
    """Two runs at the same time would damage a file that they share."""
    save_suite([request("a")], "default")
    invoke("save", "--yes")
    save_suite([request("a"), request("b")], "default")
    invoke("save", "--yes")
    assert len(list(ANSWERS.glob("*.jsonl"))) == 2 and len(saved_lines()) == 4
    models.calls.clear()
    assert invoke("run", "--yes").exit_code == ExitCode.GO
    assert models.asked() == ["new-model"] * 4  # the answers of both files count


@pytest.mark.parametrize("command", ["save", "run"])
def test_the_first_file_brings_the_gitignore(models: Models, command: str) -> None:
    """In a fresh clone there may only be the test cases, which somebody added to Git on purpose."""
    ignored = Path(".shiftlock/.gitignore")
    ignored.unlink()
    invoke(command, "--yes")
    assert ignored.read_text(encoding="utf-8") == "*\n"
    ignored.write_text("answers/\n", encoding="utf-8")
    invoke("run", "--yes")
    assert ignored.read_text(encoding="utf-8") == "answers/\n"  # the user's own stays


def test_only_shiftlocks_own_folder_gets_a_gitignore(workspace: Path) -> None:
    write_private_file(Path("evals/cases.jsonl"), "")
    assert sorted(path.name for path in workspace.rglob("*")) == ["cases.jsonl", "evals"]


def test_save_reports_requests_without_an_answer(models: Models) -> None:
    models.old = refusal(SHUT_DOWN, 404)
    result = invoke("save", "--yes")
    assert result.exit_code == ExitCode.INCONCLUSIVE
    assert "Saved 0 answers" in result.output and "has been deprecated" in result.output


def test_a_second_run_asks_only_the_new_model(models: Models) -> None:
    assert invoke("run", "--yes").exit_code == ExitCode.GO
    assert sorted(models.asked()) == ["base-model"] * 4 + ["new-model"] * 4
    estimate = invoke("estimate").output
    assert "2 requests, 4 calls" in estimate and "Saved already and free: 4 answers from base-model" in estimate
    second = invoke("run", "--yes")
    assert second.exit_code == ExitCode.GO, second.output
    assert models.asked() == ["new-model"] * 4
    assert [json.loads(line)["model"] for line in saved_lines()] == ["base-model"] * 4


def test_only_a_changed_request_is_asked_again(models: Models) -> None:
    invoke("save", "--yes")
    save_suite([request("a", messages=[{"role": "user", "content": "New words"}]), request("b")], "default")
    models.calls.clear()
    invoke("save", "--yes")
    assert models.calls == [("a", "base-model")] * 2


def test_another_old_model_does_not_get_these_answers(models: Models) -> None:
    invoke("save", "--yes")
    models.calls.clear()
    Path("shiftlock.yaml").write_text(CONFIG.replace("base-model", "older-model"), encoding="utf-8")
    invoke("save", "--yes")
    assert models.asked() == ["older-model"] * 4


@pytest.mark.parametrize(("new_answer", "expected"), [(GOOD, ExitCode.GO), (BROKEN, ExitCode.NO_GO)])
def test_the_verdict_is_the_same_after_the_shutdown(models: Models, new_answer: str, expected: ExitCode) -> None:
    models.new = new_answer
    before = invoke("run", "--yes")
    models.old = refusal(SHUT_DOWN, 404)
    after = invoke("run", "--yes")
    assert before.exit_code == after.exit_code == expected, after.output
    assert regressions(before) == regressions(after)
    assert "base-model's answers: 4 saved earlier" in after.output and "answers:" not in before.output
    assert (sources(before), sources(after)) == ({"asked"}, {"saved"})


def test_a_request_that_the_old_model_refused_is_no_regression_after_the_shutdown(models: Models) -> None:
    models.old = models.new = refusal("HTTP 400: `temperature` is deprecated for this model.", 400)
    assert regressions(invoke("run", "--yes")) == []
    models.old = refusal(SHUT_DOWN, 404)
    assert regressions(invoke("run", "--yes")) == []


def test_after_the_shutdown_the_log_has_the_old_answers(models: Models) -> None:
    save_suite([request("a", expected_text=GOOD), request("b", expected_text=GOOD)], "default")
    models.old = refusal(SHUT_DOWN, 404)
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.GO, result.output
    assert "base-model's answers: 4 from your log" in result.output
    assert "latency are within limits" not in result.output  # the log says nothing about either
    models.new = BROKEN
    assert invoke("run", "--yes").exit_code == ExitCode.NO_GO


def test_the_new_model_is_not_blamed_for_what_the_log_already_shows(models: Models) -> None:
    save_suite([request("a", expected_text=BROKEN), request("b", expected_text=GOOD)], "default")
    models.old, models.new = refusal(SHUT_DOWN, 404), BROKEN
    assert {name.split(":")[0] for name in regressions(invoke("run", "--yes"))} == {"b"}


def test_without_any_old_answer_the_rules_still_count(models: Models) -> None:
    models.old = refusal(SHUT_DOWN, 404)
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.CONDITIONAL, result.output
    assert "2 of 2 requests got no answer from the old model" in result.output
    models.new = BROKEN
    broken = invoke("run", "--yes")
    assert broken.exit_code == ExitCode.NO_GO and "than with the old one" not in broken.output
    assert "No answer from the old model" in report(broken).read_text(encoding="utf-8")
    assert sources(broken) == {None}
    models.new = refusal("HTTP 400: Unsupported parameter", 400)
    rejected = invoke("run", "--yes")
    assert rejected.exit_code == ExitCode.NO_GO and "that the old model answered" not in rejected.output


def test_a_mistyped_old_model_is_not_taken_for_a_shutdown(models: Models) -> None:
    models.old = refusal(MISTYPED, 404)
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.INCONCLUSIVE and "does not exist" in result.output


def test_a_model_past_its_shutdown_date_counts_as_shut_down(models: Models) -> None:
    Path("shiftlock.yaml").write_text(CONFIG.replace("base-model", "gpt-4-turbo"), encoding="utf-8")
    Path("prices.yaml").write_text(PRICES.replace("base-model", "gpt-4-turbo"), encoding="utf-8")
    models.old = refusal(MISTYPED, 404)
    assert invoke("run", "--yes").exit_code == ExitCode.CONDITIONAL
    assert "gpt-4-turbo" in models.asked()  # the date in our list can be wrong, so the provider has the last word


def test_an_ended_model_without_a_price_does_not_block_the_cost_limit(models: Models) -> None:
    config = CONFIG.replace("base-model", "gpt-4-turbo") + "max_cost_usd: 1\n"
    Path("shiftlock.yaml").write_text(config, encoding="utf-8")
    save_suite([request("a", expected_text=GOOD), request("b")], "default")
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.CONDITIONAL, result.output or result.exception
    assert "gpt-4-turbo's answers: 2 from your log, 2 missing" in result.output
    assert models.asked() == ["new-model"] * 4
    save = invoke("save", "--yes")
    assert save.exit_code == ExitCode.INCONCLUSIVE and "gpt-4-turbo is shut down" in save.output


def test_a_running_model_without_a_price_still_blocks_the_cost_limit(models: Models) -> None:
    config = CONFIG.replace("base-model", "unpriced-model") + "max_cost_usd: 1\n"
    Path("shiftlock.yaml").write_text(config, encoding="utf-8")
    result = invoke("run", "--yes")
    assert "needs a price for openai/unpriced-model" in str(result.exception) and models.asked() == []


def test_a_stopped_run_keeps_the_answers_it_paid_for(models: Models) -> None:
    progress = Progress()

    def stop_after_the_first(case: TestCase, model: str) -> Completion:
        progress.stop = True
        return completion(GOOD)

    models.responder = stop_after_the_first
    result = compare.compare(compare.make_plan(load_config()), progress)
    assert result.decision is Decision.INCONCLUSIVE and models.asked() == ["base-model"]
    assert len(saved_lines()) == 1


def test_a_damaged_file_is_named(models: Models) -> None:
    invoke("save", "--yes")
    [file] = ANSWERS.glob("*.jsonl")
    file.write_text(file.read_text(encoding="utf-8") + "{broken\n", encoding="utf-8")
    result = invoke("run", "--yes")
    assert f"{file}: line 5 is damaged" in str(result.exception)


def test_line_separators_inside_a_message_survive(models: Models) -> None:
    text = "first\u2028second\u0085third"
    save_suite([request("a", messages=[{"role": "user", "content": text}])], "default")
    assert load_suite(Path(".shiftlock/suites/default.jsonl"))[0].messages[0]["content"] == text
    models.old = json.dumps({"intent": text}, ensure_ascii=False)
    invoke("save", "--yes")
    models.calls.clear()
    assert "already saved" in invoke("save", "--yes").output


def test_once_the_old_model_is_gone_it_is_not_asked_again_and_again(models: Models) -> None:
    models.old = refusal(SHUT_DOWN, 404)
    invoke("run", "--yes")
    assert models.asked().count("base-model") == 1


def test_a_part_without_an_old_answer_does_not_hide_the_rest(models: Models) -> None:
    save_suite([request("a")], "default")
    invoke("save", "--yes")
    save_suite([request("a"), request("b")], "default")
    models.old = refusal(SHUT_DOWN, 404)
    Path("prices.yaml").write_text(PRICES.replace("input_per_million: 1,", "input_per_million: 9,"), encoding="utf-8")
    result = invoke("run", "--yes")
    assert "base-model's answers: 2 saved earlier, 2 missing" in result.output
    assert "1 of 2 requests got no answer from the old model" in result.output
    assert "cost up" in result.output  # still compared for the request that has both answers


def test_after_the_shutdown_every_answer_is_there_once(models: Models) -> None:
    audio = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
    save_suite([request("a"), request("b", messages=[{"role": "user", "content": [audio]}])], "default")
    config = CONFIG.replace("candidate: {provider: openai", "candidate: {provider: anthropic")
    Path("shiftlock.yaml").write_text(config, encoding="utf-8")  # Claude can't get the second request at all
    models.old = refusal(SHUT_DOWN, 404)
    lines = (report(invoke("run", "--yes")).parent / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    there = [(line["role"], line["case_id"], line["sample"]) for line in map(json.loads, lines)]
    assert len(there) == len(set(there)) == 8


def test_the_retest_with_a_fix_uses_the_saved_answers_too(models: Models) -> None:
    invoke("save", "--yes")
    models.calls.clear()
    models.new = BROKEN
    Path("shiftlock.yaml").write_text(CONFIG + "fix: {set: {seed: 1}}\n", encoding="utf-8")
    result = invoke("run", "--yes")
    assert models.asked() == ["new-model"] * 8
    assert result.output.count("4 blocking checks failed more often with the new model than with the old one") == 2


def test_the_old_providers_key_is_not_needed_for_saved_answers(models: Models, monkeypatch: pytest.MonkeyPatch) -> None:
    config = CONFIG.replace("{provider: openai, model: base-model}", "{provider: anthropic, model: base-model}")
    Path("shiftlock.yaml").write_text(config, encoding="utf-8")
    Path("prices.yaml").write_text(PRICES.replace("openai/base-model", "anthropic/base-model"), encoding="utf-8")
    assert invoke("save", "--yes").exit_code == ExitCode.GO

    def without_the_old_key(name: str) -> Models:
        if name == "anthropic":
            raise MissingKeyError("ANTHROPIC_API_KEY is not set")
        return models

    monkeypatch.setattr(compare, "create_provider", without_the_old_key)
    assert invoke("run", "--yes").exit_code == ExitCode.GO


def test_shiftlocks_own_limit_does_not_make_the_answers_useless(models: Models) -> None:
    invoke("save", "--yes")
    Path("shiftlock.yaml").write_text(CONFIG + "max_tokens: 4000\n", encoding="utf-8")
    assert "already saved" in invoke("save", "--yes").output


def test_requests_that_the_old_model_refuses_are_no_failure(models: Models) -> None:
    models.responder = lambda case, model: (
        refusal("HTTP 400: Unsupported parameter", 400) if case.id == "a" else completion(GOOD)
    )
    result = invoke("save", "--yes")
    assert result.exit_code == ExitCode.GO, result.output
    assert "Saved 2 answers from base-model" in result.output
    assert "base-model refused 2 calls: HTTP 400: Unsupported parameter" in result.output
    models.calls.clear()
    assert invoke("save", "--yes").exit_code == ExitCode.GO
    assert models.calls == [("a", "base-model")] * 2  # as long as it runs, it has the last word


def test_half_an_answer_is_not_saved(models: Models) -> None:
    models.responder = lambda case, model: completion("{", outcome=Outcome.TRUNCATED)
    result = invoke("save", "--yes")
    assert result.exit_code == ExitCode.INCONCLUSIVE
    assert "Saved 0 answers" in result.output and "cut off at the token limit" in result.output


def test_an_answer_that_the_apps_own_limit_cuts_off_is_saved(models: Models) -> None:
    """The app never got more than that. After the shutdown only the saved answers can show it."""
    save_suite([request("a", max_tokens=100, response_format=None, output_schema=None)], "default")
    models.responder = lambda case, model: completion("Posit", outcome=Outcome.TRUNCATED)
    result = invoke("save", "--yes")
    assert result.exit_code == ExitCode.GO, result.output
    assert "Saved 2 answers" in result.output
    models.asked()
    assert invoke("save", "--yes").exit_code == ExitCode.GO
    assert models.asked() == []
    models.responder = lambda case, model: (
        refusal(SHUT_DOWN, 404) if model == "base-model" else completion("Posit", outcome=Outcome.TRUNCATED)
    )
    result = invoke("run", "--yes")
    assert result.exit_code == ExitCode.GO, result.output
    assert models.asked() == ["new-model"] * 2


def test_save_stops_at_the_cost_limit_and_goes_on_later(models: Models) -> None:
    Path("shiftlock.yaml").write_text(CONFIG + "max_tokens: 1000\nmax_cost_usd: 0.0115\n", encoding="utf-8")
    first = invoke("save", "--yes")
    assert first.exit_code == ExitCode.COST_CAP and "the cost limit was reached" in first.output
    asked = len(models.asked())
    assert 0 < asked < 4
    invoke("save", "--yes")
    assert models.asked() == ["base-model"] * (4 - asked)


@pytest.mark.parametrize(
    "change",
    [
        {"messages": [{"role": "user", "content": "Other words"}]},
        {"tools": [LOOKUP_TOOL]},
        {"tool_choice": "none"},
        {"response_format": None},
        {"temperature": 0},
        {"max_tokens": 50},
        {"max_tokens_field": "max_tokens"},
        {"settings": {"seed": 1}},
    ],
)
def test_every_part_of_a_request_counts(change: dict[str, object]) -> None:
    assert fingerprint(request("a").model_copy(update=change)) != fingerprint(request("a"))
    renamed = request("a").model_copy(update={"id": "b", "has_personal_data": True, "logged": completion(GOOD)})
    assert fingerprint(renamed) == fingerprint(request("a"))


@pytest.mark.parametrize("setting", ["user", "safety_identifier", "prompt_cache_key"])
def test_who_asks_makes_no_other_request(setting: str) -> None:
    assert fingerprint(request("a", settings={setting: "ann"})) == fingerprint(request("a"))


def test_a_later_version_finds_what_an_earlier_one_saved() -> None:
    """Nobody can ask a model again that is gone, so this number must never change."""
    assert fingerprint(request("a")) == "18dd4a1ba36f7c51fdb0605f4fb17c9d8040de21e65f5caec9509dbf6137e3ff"


def test_a_log_says_nothing_about_speed(models: Models) -> None:
    save_suite([request("a"), request("b", expected_text=GOOD)], "default")
    models.responder = lambda case, model: (
        completion(GOOD) if model == "new-model" or case.id == "a" else refusal(SHUT_DOWN, 404)
    )
    result = invoke("run", "--yes")
    assert "2 asked now, 2 from your log" in result.output
    assert result.exit_code == ExitCode.GO and "latency is within limits" in result.output, result.output


def test_a_missing_answer_is_not_compared_with_a_tool_call(models: Models) -> None:
    save_suite([request("a", tools=[LOOKUP_TOOL], response_format=None, output_schema=None)], "default")
    call = completion(tool_calls=[tool_call("lookup_order", order_id="A-1")])
    models.responder = lambda case, model: call if model == "new-model" else refusal(SHUT_DOWN, 404)
    assert "advisory" not in invoke("run", "--yes").output


def test_a_passing_error_is_not_kept_as_an_answer(models: Models) -> None:
    models.old = refusal("HTTP 503: overloaded", 503)
    first = invoke("save", "--yes")
    assert "Saved 0 answers" in first.output and "overloaded" in first.output
    models.old = GOOD
    assert "Saved 4 answers" in invoke("save", "--yes").output


@pytest.mark.parametrize(
    ("reply", "gone"),
    [
        (
            "The model `gpt-4-turbo` has been deprecated, learn more here: https://platform.openai.com/docs/deprecations",
            True,
        ),
        ("The model `gpt-made-up-9` does not exist or you do not have access to it.", False),
        ("model: claude-sonnet-4-5-20250929 was not found. It was retired on 2026-11-30.", True),
        ("model: claude-made-up-9", False),
    ],
)
def test_the_real_replies_of_both_providers_are_understood(models: Models, reply: str, gone: bool) -> None:
    models.old = refusal(f"HTTP 404: {reply}", 404)
    result = invoke("run", "--yes")
    assert ("of calls to the old model failed" in result.output) is not gone, (
        "a mistyped name is an error, a shutdown isn't"
    )
    assert result.exit_code == (ExitCode.CONDITIONAL if gone else ExitCode.INCONCLUSIVE)
