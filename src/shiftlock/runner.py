import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from shiftlock.answers import is_shut_down
from shiftlock.config import Config
from shiftlock.domain import CaseResult, Completion, Outcome, Role, Source, TestCase
from shiftlock.errors import ProviderError
from shiftlock.estimate import Call, worst_case_cost
from shiftlock.pricing import PriceTable, cost_usd, find_price
from shiftlock.providers.base import Provider

MAX_ATTEMPTS = 4
MAX_BACKOFF_SECONDS = 30.0

logger = logging.getLogger(__name__)
Sleep = Callable[[float], Awaitable[None]]


@dataclass
class RunOutcome:
    results: list[CaseResult] = field(default_factory=list)
    cost_cap_reached: bool = False
    spent_usd: float | None = None  # at most this much; None if a model has no price
    shut_down: str | None = None  # the provider's words, if the old model is gone


@dataclass
class Progress:
    """How far a run is. Another thread may read it, and set `stop` so that no further call starts."""

    done: int = 0
    stop: bool = False
    cut_short: bool = False


class Budget:
    """Reserves the worst-case cost before each call so concurrent calls cannot overshoot the cap."""

    def __init__(self, limit: float | None):
        self.limit = limit
        self.committed = 0.0
        self.reached = False

    def reserve(self, amount: float) -> bool:
        if self.limit is not None and self.committed + amount > self.limit:
            self.reached = True
            return False
        self.committed += amount
        return True

    def settle(self, reserved: float, actual: float | None) -> None:
        self.committed += (reserved if actual is None else actual) - reserved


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
    """Make the calls. `keep` gets every answer of the old model as soon as it is there."""
    progress = progress or Progress()
    semaphore = asyncio.Semaphore(config.concurrency)
    budget = Budget(config.max_cost_usd)
    outcome = RunOutcome()

    async def run_one(call: Call) -> None:
        target, is_old = config.target(call.role), call.role is Role.BASELINE
        async with semaphore:
            if progress.stop:
                progress.cut_short = True
                return
            if is_old and outcome.shut_down:
                return
            reserved = worst_case_cost(call, config, prices) or 0.0
            if not budget.reserve(reserved):
                return
            completion = await complete_with_retries(
                providers[call.role], call.case, target.model, config.max_tokens, sleep
            )
            result = case_result(call, completion, config, prices)
            budget.settle(reserved, result.cost_usd)
            progress.done += 1
        logger.info("case %s sample %d %s: %s", call.case.id, call.sample, call.role.value, completion.outcome.value)
        if is_old and is_shut_down(result):
            outcome.shut_down = completion.error
            return
        outcome.results.append(result)
        if is_old and keep:
            keep(call.case, result)

    try:
        async with asyncio.TaskGroup() as group:
            for call in calls:
                group.create_task(run_one(call))
    except ExceptionGroup as group_error:
        raise group_error.exceptions[0] from None

    outcome.cost_cap_reached = budget.reached
    if all(worst_case_cost(call, config, prices) is not None for call in calls):
        outcome.spent_usd = budget.committed
    return outcome


async def complete_with_retries(
    provider: Provider, case: TestCase, model: str, max_tokens: int, sleep: Sleep
) -> Completion:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            completion = await provider.complete(case, model, max_tokens)
            return completion.model_copy(update={"attempts": attempt})
        except ProviderError as error:
            if error.is_auth_failure:
                raise
            if not error.retryable or attempt == MAX_ATTEMPTS:
                return Completion(
                    api=provider.name,
                    latency_ms=0,
                    outcome=Outcome.ERROR,
                    error=str(error),
                    status_code=error.status_code,
                    attempts=attempt,
                )
            await sleep(min(error.retry_after or 2.0**attempt, MAX_BACKOFF_SECONDS))
    raise AssertionError("unreachable")
