import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from shiftlock.answers import is_shut_down
from shiftlock.config import Config
from shiftlock.domain import CaseResult, Completion, Outcome, Role, Source, TestCase
from shiftlock.errors import ProviderError
from shiftlock.estimate import Call, worst_case_cost
from shiftlock.pricing import PriceTable, cost_usd, find_price, most_usd
from shiftlock.providers.base import Provider

MAX_ATTEMPTS = 4
MAX_BACKOFF_SECONDS = 30.0
# Turned away before the model started, so there is nothing to pay. Every other failed try may be billed: a provider
# can finish an answer that shiftlock no longer waits for.
FREE_FAILURES = {429, 529}
ROUNDING = 1 + 1e-9  # adding up small amounts must not push the last call over the limit

logger = logging.getLogger(__name__)
Sleep = Callable[[float], Awaitable[None]]


@dataclass
class RunOutcome:
    results: list[CaseResult] = field(default_factory=list)
    cost_cap_reached: bool = False
    spent_usd: float | None = None  # at most this much; None if nobody can tell
    shut_down: str | None = None  # the provider's words, if the old model is gone
    stopped: str | None = None  # why the run ended before every call was made


@dataclass
class Progress:
    """How far a run is. Another thread may read it, and set `stop` so that no further call starts."""

    done: int = 0
    stop: bool = False
    cut_short: bool = False
    tell: Callable[[], None] = lambda: None  # called after each call


class Budget:
    """Reserves the worst case before each try, so that calls that run side by side can't pass the limit."""

    def __init__(self, limit: float | None):
        self.limit = limit
        self.committed = 0.0
        self.reached = False

    def reserve(self, amount: float | None) -> bool:
        if self.limit is not None and (amount is None or self.committed + amount > self.limit * ROUNDING):
            self.reached = True
            return False
        self.committed += amount or 0.0
        return True

    def settle(self, reserved: float | None, actual: float | None) -> None:
        """Counts what a try did cost instead of what it could have cost, if that is known."""
        if actual is not None:
            self.committed += actual - (reserved or 0.0)


def case_result(
    call: Call, completion: Completion, config: Config, prices: PriceTable, source: Source | None = Source.ASKED
) -> CaseResult:
    target = config.target(call.role)
    price = find_price(prices, target.provider, target.model)
    return CaseResult(
        case_id=call.case.id,
        sample=call.sample,
        role=call.role,
        provider=target.provider,
        model=target.model,
        source=source,
        completion=completion,
        cost_usd=cost_usd(price, completion.input_tokens, completion.output_tokens),
    )


async def run_suite(
    calls: list[Call],
    config: Config,
    providers: dict[Role, Provider],
    prices: PriceTable,
    sleep: Sleep = asyncio.sleep,
    progress: Progress | None = None,
    keep: Callable[[TestCase, CaseResult], None] | None = None,
) -> RunOutcome:
    """Make the calls. `keep` gets every answer of the old model as soon as it is there.

    Ctrl+C ends a run like `progress.stop`: what was answered until then is paid for, so it is returned.
    """
    progress = progress or Progress()
    semaphore = asyncio.Semaphore(config.concurrency)
    budget = Budget(config.max_cost_usd)
    outcome = RunOutcome()
    dead_end: str | None = None  # the error that every other call would get too

    def is_the_first(role: Role) -> bool:
        """Nothing came back from this model or from the new one, so an error now costs no answer that isn't saved."""
        return not any(result.role is role or result.role is not Role.BASELINE for result in outcome.results)

    async def answer(call: Call, worst: float | None) -> Completion | None:
        """One answer in up to four tries. None if the run ended first."""
        nonlocal dead_end
        target, provider = config.target(call.role), providers[call.role]
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if progress.stop:
                progress.cut_short = True
                return None
            if dead_end or (call.role is Role.BASELINE and outcome.shut_down) or not budget.reserve(worst):
                return None
            try:
                completion = await provider.complete(call.case, target.model, config.max_tokens)
            except ProviderError as error:
                if error.status_code in FREE_FAILURES:
                    budget.settle(worst, 0.0)
                if error.retryable and attempt < MAX_ATTEMPTS:
                    await sleep(min(error.retry_after or 2.0**attempt, MAX_BACKOFF_SECONDS))
                    continue
                first = is_the_first(call.role)
                if error.concerns_the_account or (first and error.status_code is None):
                    dead_end = str(error)
                    if first:
                        raise
                    return None
                completion = failure(provider, str(error), error.status_code)
            except Exception as error:  # one answer of an odd form must not cost the others
                completion = failure(provider, f"shiftlock can't read this answer ({type(error).__name__})")
            else:
                price = find_price(prices, target.provider, target.model)
                budget.settle(worst, most_usd(price, completion.input_tokens, completion.output_tokens))
            return completion.model_copy(update={"attempts": attempt})
        raise AssertionError("unreachable")

    async def run_one(call: Call, worst: float | None) -> None:
        is_old = call.role is Role.BASELINE
        async with semaphore:
            completion = await answer(call, worst)
        if completion is None:
            return
        progress.done += 1
        progress.tell()
        result = case_result(call, completion, config, prices)
        logger.info("case %s sample %d %s: %s", call.case.id, call.sample, call.role.value, completion.outcome.value)
        if is_old and is_shut_down(result):
            outcome.shut_down = completion.error
            return
        outcome.results.append(result)
        if is_old and keep:
            keep(call.case, result)

    worst_cases = [worst_case_cost(call, config, prices) for call in calls]
    try:
        async with asyncio.TaskGroup() as group:
            for call, worst in zip(calls, worst_cases, strict=True):
                group.create_task(run_one(call, worst))
    except asyncio.CancelledError:
        progress.stop, progress.cut_short = True, progress.done < len(calls)
        if task := asyncio.current_task():
            task.uncancel()
    except ExceptionGroup as group_error:
        raise group_error.exceptions[0] from None

    outcome.cost_cap_reached = budget.reached
    if None not in worst_cases:
        outcome.spent_usd = budget.committed
    why = "the cost limit was reached" if budget.reached else None
    why = f"the provider turned your account away ({dead_end})" if dead_end else why
    why = "you stopped it" if progress.cut_short else why
    if why:
        outcome.stopped = f"{why} after {progress.done} of {len(calls)} calls"
    return outcome


def failure(provider: Provider, error: str, status_code: int | None = None) -> Completion:
    return Completion(api=provider.name, latency_ms=0, outcome=Outcome.ERROR, error=error, status_code=status_code)
