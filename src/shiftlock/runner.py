import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from shiftlock.config import Config
from shiftlock.domain import CaseResult, Completion, Outcome, Role, TestCase
from shiftlock.errors import ProviderError
from shiftlock.estimate import worst_case_cost
from shiftlock.fix import apply_fix
from shiftlock.pricing import PriceTable, cost_usd, find_price
from shiftlock.providers.base import Provider

MAX_ATTEMPTS = 4
MAX_BACKOFF_SECONDS = 30.0

logger = logging.getLogger(__name__)
Sleep = Callable[[float], Awaitable[None]]


@dataclass
class RunOutcome:
    results: list[CaseResult]
    cost_cap_reached: bool
    spent_usd: float | None  # at most this much; None if a model has no price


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


async def run_suite(
    cases: list[TestCase],
    config: Config,
    providers: dict[Role, Provider],
    prices: PriceTable,
    sleep: Sleep = asyncio.sleep,
    progress: Progress | None = None,
) -> RunOutcome:
    progress = progress or Progress()
    semaphore = asyncio.Semaphore(config.concurrency)
    budget = Budget(config.max_cost_usd)
    results: list[CaseResult] = []

    async def run_one(case: TestCase, sample: int, role: Role) -> None:
        target = config.baseline if role is Role.BASELINE else config.candidate
        async with semaphore:
            if progress.stop:
                progress.cut_short = True
                return
            reserved = worst_case_cost(case, target.provider, target.model, config, prices) or 0.0
            if not budget.reserve(reserved):
                return
            completion = await complete_with_retries(providers[role], case, target.model, config.max_tokens, sleep)
            cost = cost_usd(
                find_price(prices, target.provider, target.model),
                completion.input_tokens,
                completion.output_tokens,
            )
            budget.settle(reserved, cost)
            progress.done += 1
        results.append(
            CaseResult(
                case_id=case.id,
                sample=sample,
                role=role,
                provider=target.provider,
                model=target.model,
                completion=completion,
                cost_usd=cost,
            )
        )
        logger.info("case %s sample %d %s: %s", case.id, sample, role.value, completion.outcome.value)

    try:
        async with asyncio.TaskGroup() as group:
            for case in cases:
                requests = {Role.BASELINE: case, Role.CANDIDATE: case}
                if config.fix:
                    requests[Role.CANDIDATE_WITH_FIX] = apply_fix(case, config.fix)
                for sample in range(config.samples_per_case):
                    for role, request in requests.items():
                        group.create_task(run_one(request, sample, role))
    except ExceptionGroup as group_error:
        raise group_error.exceptions[0] from None

    results.sort(key=lambda result: (result.case_id, result.sample, result.role.value))
    priced = all(find_price(prices, target.provider, target.model) for target in (config.baseline, config.candidate))
    return RunOutcome(results, budget.reached, budget.committed if priced else None)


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
