"""What a run may cost: the figures that shiftlock shows before it starts, and the limit that it keeps."""

import asyncio
import json
import signal
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shiftlock import cli, compare
from shiftlock.config import load_config
from shiftlock.domain import Completion, Outcome, Role, TestCase
from shiftlock.errors import ConfigError, ExitCode, ProviderError
from shiftlock.estimate import estimate_run, likely_input_tokens, most_input_tokens, planned_calls
from shiftlock.pricing import Price, cost_usd, load_prices, most_usd
from shiftlock.runner import Progress, RunOutcome, run_suite
from shiftlock.suite import save_suite
from tests.conftest import LOOKUP_TOOL, FakeProvider, completion, make_config

CONFIG = """
version: 1
suite: .shiftlock/suites/default.jsonl
baseline: {provider: openai, model: old}
candidate: {provider: openai, model: new}
prices: prices.yaml
samples_per_case: 1
concurrency: 1
max_tokens: 1000
thresholds: {min_cases: 1}
"""
PRICES = """
openai/old: {input_per_million: 0, output_per_million: 1, source: test, as_of: 2026-12-25}
openai/new: {input_per_million: 0, output_per_million: 1, source: test, as_of: 2026-12-25}
"""
EACH = 0.001  # 1,000 output tokens at $1 per million
BROKEN = ProviderError("HTTP 500: try again", status_code=500, retryable=True)
BUSY = ProviderError("HTTP 429: too many requests", status_code=429, retryable=True)
Responder = Callable[[TestCase, str], Completion | ProviderError]


def ask(case_id: str = "a", content: object = "Hi", **fields: object) -> TestCase:
    return TestCase.model_validate({"id": case_id, "messages": [{"role": "user", "content": content}]} | fields)


FIVE = [ask(f"c{number}", content=f"Hi {number}") for number in range(5)]


def price(**fields: object) -> Price:
    basis = {"input_per_million": 1, "output_per_million": 4, "source": "test", "as_of": "2026-12-25"}
    return Price.model_validate(basis | fields)


def picture(address: str) -> dict[str, object]:
    return {"type": "image_url", "image_url": {"url": address}}


# --- before the run ---


@pytest.mark.parametrize("text", ["12,34;" * 500, "日本語の文章" * 200, "🙂" * 300, "a b c " * 300, "half \ud83d"])
def test_no_text_has_more_tokens_than_bytes(text: str) -> None:
    assert (most_input_tokens(ask(content=text), "gpt-4o") or 0) >= len(text.encode("utf-8", "replace"))


@pytest.mark.parametrize(
    ("model", "most"),
    [
        ("gpt-4o-2024-08-06", 1_445),
        ("gpt-4o-mini", 48_169),
        ("gpt-4.1-mini", 6_636),
        ("claude-haiku-5-5", 4_784),
        ("some-new-model", 48_169),
    ],
)
def test_a_picture_counts_by_model_and_not_by_the_length_of_its_address(model: str, most: int) -> None:
    inside, by_link = picture("data:image/png;base64," + "A" * 100_000), picture("https://example.com/a.png")
    for part in (inside, by_link):
        one = most_input_tokens(ask(content=[part]), model) or 0
        two = most_input_tokens(ask(content=[part, part]), model) or 0
        assert most <= one < most + 200 and most <= two - one < most + 200


def test_claude_adds_a_prompt_for_tools_and_formats() -> None:
    plain = most_input_tokens(ask(), "claude-opus-5-5") or 0
    old_style = {"settings": {"functions": [LOOKUP_TOOL["function"]]}}
    for extra in ({"tools": [LOOKUP_TOOL]}, old_style, {"output_schema": {"type": "object"}}):
        size = len(json.dumps(list(extra.values())))
        assert (most_input_tokens(ask(**extra), "claude-opus-5-5") or 0) >= plain + 804 + size - 10


def test_long_prompts_cost_more() -> None:
    long = {"above": 1_000, "input_per_million": 2, "output_per_million": 6}
    assert cost_usd(price(long_prompt=long), 1_000, 100) == pytest.approx((1_000 * 1 + 100 * 4) / 1e6)
    assert cost_usd(price(long_prompt=long), 1_001, 100) == pytest.approx((1_001 * 2 + 100 * 6) / 1e6)


def test_the_price_list_holds_the_higher_prices_for_long_prompts() -> None:
    prices = load_prices()
    haiku = prices["anthropic/claude-haiku-5-5"].long_prompt
    assert haiku and (haiku.above, haiku.input_per_million, haiku.output_per_million) == (100_000, 0.5, 2.5)
    newer = [key for key in prices if key.startswith(("openai/gpt-6", "openai/gpt-5.6", "openai/gpt-5.5"))]
    assert len(newer) >= 8
    for key in [*newer, "openai/gpt-5.4"]:
        normal, long = prices[key], prices[key].long_prompt
        assert long and long.above == 272_000, key
        assert long.input_per_million == pytest.approx(2 * normal.input_per_million), key
        assert long.output_per_million == pytest.approx(1.5 * normal.output_per_million), key
        if "5.5" not in key and "5.4" not in key:
            for rates in (normal, long):
                assert rates.cache_write_per_million == pytest.approx(1.25 * rates.input_per_million), key


def test_at_most_counts_the_price_of_a_cache_write() -> None:
    writes = price(cache_write_per_million=1.25)
    assert most_usd(writes, 1_024, 0) == pytest.approx(1_024 * 1.25 / 1e6)
    assert most_usd(writes, 1_023, 0) == cost_usd(writes, 1_023, 0), "shorter prompts are never cached"
    assert most_usd(price(), 5_000, 7) == cost_usd(price(), 5_000, 7)
    assert most_usd(writes, None, 7) is None and most_usd(None, 5, 7) is None


def test_the_estimate_shows_a_likely_and_a_worst_figure() -> None:
    config, prices = make_config(max_tokens=100), {"openai/base-model": price(), "openai/new-model": price()}
    case = ask(content="Our shop is open again. " * 100)
    found = estimate_run(planned_calls([case], [], 1), config, prices)
    assert found.likely_cost_usd and found.max_cost_usd
    assert found.max_cost_usd == pytest.approx(2 * ((most_input_tokens(case, "new-model") or 0) + 100 * 4) / 1e6)
    assert found.likely_cost_usd == pytest.approx(2 * (likely_input_tokens(case, "new-model") + 100 * 4) / 1e6)
    assert found.likely_cost_usd < found.max_cost_usd / 2


# OpenAI's tokenizer never puts more than three digits, or a digit and a comma, into one token, and every word and every
# group of signs starts a new one: https://github.com/openai/tiktoken. The number for Chinese is a rule of thumb.
@pytest.mark.parametrize(
    ("words", "tokens"),
    [
        ("2026-11-03,41.27,5,8.1\n" * 100, 1_700),
        ("The refund was sent to your account today. " * 100, 900),
        ("我们已经退款了" * 100, 500),
        ('{"name": "Ana", "age": 31}\n' * 100, 1_100),
    ],
)
def test_the_likely_figure_fits_prose_tables_and_chinese(words: str, tokens: int) -> None:
    assert 0.9 * tokens <= likely_input_tokens(ask(content=words), "gpt-4o") <= 2 * tokens


# --- the limit ---


async def no_sleep(_: float) -> None:
    return None


def run(responder: Responder, cases: int, progress: Progress | None = None, **config: object) -> tuple[RunOutcome, int]:
    settings = make_config(**({"max_tokens": 1_000, "concurrency": 1} | config))
    calls = planned_calls([ask(f"c{number}") for number in range(cases)], [], 1)
    prices = {
        f"openai/{name}": price(input_per_million=0, output_per_million=1) for name in ("base-model", "new-model")
    }
    providers = {role: FakeProvider(responder) for role in Role}
    outcome = asyncio.run(run_suite(calls, settings, dict(providers), prices, no_sleep, progress))
    return outcome, sum(len(provider.calls) for provider in providers.values())


def test_every_try_counts() -> None:
    outcome, sent = run(lambda case, model: BROKEN, cases=10, max_cost_usd=6 * EACH, concurrency=4)
    assert sent == 6
    assert outcome.cost_cap_reached and outcome.spent_usd == pytest.approx(6 * EACH)


def test_a_try_that_was_turned_away_is_free() -> None:
    answers = iter([BUSY, BUSY, completion("ok", output_tokens=10), completion("ok", output_tokens=10)])
    outcome, _ = run(lambda case, model: next(answers), cases=1, max_cost_usd=2 * EACH)
    assert not outcome.cost_cap_reached and outcome.spent_usd == pytest.approx(20 / 1e6)


def test_a_call_that_the_limit_cuts_short_is_no_failure_of_the_model() -> None:
    outcome, _ = run(lambda case, model: BROKEN, cases=1, max_cost_usd=2 * EACH)
    assert outcome.results == [] and outcome.cost_cap_reached


def test_rounding_never_stops_the_last_call() -> None:
    uncounted = completion("ok").model_copy(update={"input_tokens": None, "output_tokens": None})
    outcome, _ = run(lambda case, model: uncounted, cases=333, max_cost_usd=sum([EACH] * 666))
    assert len(outcome.results) == 666 and not outcome.cost_cap_reached


def test_an_answer_that_shiftlock_cannot_read_ends_only_that_call() -> None:
    def answer(case: TestCase, model: str) -> Completion:
        if (case.id, model) == ("c1", "new-model"):
            raise AttributeError("private words from the answer")
        return completion("ok")

    outcome, _ = run(answer, cases=3)
    failed = [result.completion for result in outcome.results if result.completion.outcome is Outcome.ERROR]
    assert len(outcome.results) == 6 and len(failed) == 1
    assert "can't read this answer (AttributeError)" in (failed[0].error or "")
    assert "private words" not in str(outcome.results)


def test_nothing_is_sent_when_the_cost_is_unknown_and_there_is_a_limit() -> None:
    provider, config = FakeProvider(lambda case, model: completion("ok")), make_config(max_cost_usd=5)
    calls = planned_calls([ask()], [], 1)
    outcome = asyncio.run(run_suite(calls, config, {role: provider for role in Role}, {}, no_sleep))
    assert provider.calls == [] and outcome.cost_cap_reached and outcome.spent_usd is None


def test_what_a_run_cost_at_most_includes_the_cache() -> None:
    writes = price(input_per_million=1, output_per_million=0, cache_write_per_million=1.25)
    prices = {"openai/base-model": writes, "openai/new-model": writes}
    provider = FakeProvider(lambda case, model: completion("ok", input_tokens=2_000))
    calls = planned_calls([ask(content="x" * 9_000)], [], 1)
    outcome = asyncio.run(run_suite(calls, make_config(), {role: provider for role in Role}, prices, no_sleep))
    assert outcome.spent_usd == pytest.approx(2 * 2_000 * 1.25 / 1e6)
    assert [result.cost_usd for result in outcome.results] == [2_000 / 1e6] * 2, "the comparison uses plain prices"


def test_ctrl_c_after_the_last_answer_changes_nothing() -> None:
    config, provider = make_config(), FakeProvider(lambda case, model: completion("ok"))
    calls = planned_calls([ask()], [], 1)[::-1]  # the old model last, because `keep` is called for its answers
    providers = {role: provider for role in Role}

    def interrupt(*_: object) -> None:
        signal.raise_signal(signal.SIGINT)

    outcome = asyncio.run(run_suite(calls, config, providers, {}, no_sleep, keep=interrupt))
    assert len(outcome.results) == 2 and outcome.stopped is None


def test_a_stop_also_ends_the_retries() -> None:
    progress = Progress()

    def answer(case: TestCase, model: str) -> ProviderError:
        progress.stop = True
        return BROKEN

    outcome, sent = run(answer, 5, progress)
    assert sent == 1 and outcome.results == [] and progress.cut_short


# --- the commands ---

runner = CliRunner()


def set_up(
    monkeypatch: pytest.MonkeyPatch, responder: Responder, cases: list[TestCase], more: str = ""
) -> FakeProvider:
    Path("shiftlock.yaml").write_text(CONFIG + more, encoding="utf-8")
    Path("prices.yaml").write_text(PRICES, encoding="utf-8")
    save_suite(cases, "default")
    provider = FakeProvider(responder)
    monkeypatch.setattr(compare, "create_provider", lambda name: provider)
    monkeypatch.setattr("shiftlock.runner.MAX_BACKOFF_SECONDS", 0.0)
    return provider


def test_the_figure_that_the_user_agreed_to_is_the_limit(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = set_up(monkeypatch, lambda case, model: BROKEN, FIVE)
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert "Worst-case cost: $0.0100 (likely below $0.0100)" in result.output
    assert len(provider.calls) == 10 and "Cost: at most $0.0100" in result.output
    assert "Stopped early: the cost limit was reached after 2 of 10 calls" in result.output, result.output


@pytest.mark.parametrize(
    "fields",
    [
        {"content": [{"type": "file", "file": {"file_id": "file-123"}}]},
        {"content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
        {"settings": {"web_search_options": {}}},
        {"settings": {"modalities": ["text", "audio"], "audio": {"voice": "coral", "format": "wav"}}},
        {"settings": {"prediction": {"type": "content", "content": "x"}}},
    ],
)
def test_some_requests_have_no_known_cost(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, fields: dict[str, object]
) -> None:
    cases = [ask("a"), ask("odd-one", **fields)]
    provider = set_up(monkeypatch, lambda case, model: completion("ok"), cases, "max_cost_usd: 1\n")
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert isinstance(result.exception, ConfigError) and "odd-one" in str(result.exception)
    assert provider.calls == []
    Path("shiftlock.yaml").write_text(CONFIG, encoding="utf-8")
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert "Worst-case cost: unknown (1 request(s) with a file, audio, web search or predicted output: odd-one)" in (
        result.output
    )
    assert len(provider.calls) == 4 and "Cost: at most" not in result.output


def stop_at(number: int) -> Responder:
    asked: list[str] = []

    def answer(case: TestCase, model: str) -> Completion:
        asked.append(model)
        if len(asked) == number:
            signal.raise_signal(signal.SIGINT)  # what Ctrl+C does
        return completion("yes")

    return answer


def test_ctrl_c_keeps_what_was_paid_for(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    set_up(monkeypatch, stop_at(9), FIVE)
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert result.exit_code == ExitCode.CONDITIONAL, result.output or result.exception
    assert "Stopped early: you stopped it after 8 of 10 calls" in result.output
    assert "Cost: at most $0.00" in result.output
    kept = next(Path(".shiftlock/runs").glob("*/raw.jsonl")).read_text(encoding="utf-8").splitlines()
    assert sum(json.loads(line)["model"] == "new" for line in kept) == 4


def test_ctrl_c_while_saving_says_what_is_missing(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    set_up(monkeypatch, stop_at(3), FIVE)
    result = runner.invoke(cli.app, ["save", "--yes"])
    assert result.exit_code == ExitCode.INCONCLUSIVE, result.output or result.exception
    assert "Saved 2 answer(s) from old" in result.output
    assert "3 answer(s) are missing: you stopped it after 2 of 5 calls" in result.output


@pytest.mark.parametrize("amount", [".nan", ".inf", "0", "-1"])
def test_a_limit_must_be_a_real_amount(workspace: Path, amount: str) -> None:
    Path("shiftlock.yaml").write_text(CONFIG + f"max_cost_usd: {amount}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="max_cost_usd"):
        load_config()
