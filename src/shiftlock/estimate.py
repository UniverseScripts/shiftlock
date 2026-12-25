import json
from collections.abc import Iterable
from dataclasses import dataclass, field

from shiftlock.config import Config
from shiftlock.domain import Role, TestCase
from shiftlock.pricing import PriceTable, cost_usd, find_price, price_key

CHARACTERS_PER_TOKEN = 4


@dataclass(frozen=True)
class Call:
    """One request to one model. The case is as it will be sent, so with the fix when the role says so."""

    case: TestCase
    sample: int
    role: Role


@dataclass
class Estimate:
    calls: int = 0
    input_tokens: int = 0
    max_output_tokens: int = 0
    max_cost_usd: float | None = 0.0
    unpriced_models: list[str] = field(default_factory=list)


def estimate_input_tokens(case: TestCase) -> int:
    return len(json.dumps([case.messages, case.tools, case.output_schema, case.settings])) // CHARACTERS_PER_TOKEN + 1


def worst_case_cost(call: Call, config: Config, prices: PriceTable) -> float | None:
    target = config.target(call.role)
    price = find_price(prices, target.provider, target.model)
    return cost_usd(price, estimate_input_tokens(call.case), call.case.max_tokens or config.max_tokens)


def planned_calls(cases: list[TestCase], fixed_cases: list[TestCase], samples_per_case: int) -> list[Call]:
    """Every request of a check, in the order in which they are sent."""
    fixed = {case.id: case for case in fixed_cases}
    calls = []
    for case in cases:
        requests = {Role.BASELINE: case, Role.CANDIDATE: case}
        if case.id in fixed:
            requests[Role.CANDIDATE_WITH_FIX] = fixed[case.id]
        for sample in range(samples_per_case):
            calls += [Call(request, sample, role) for role, request in requests.items()]
    return calls


def estimate_run(calls: Iterable[Call], config: Config, prices: PriceTable) -> Estimate:
    """Rough upper bound: input tokens from text length, output tokens at the max_tokens limit."""
    estimate = Estimate()
    for call in calls:
        target = config.target(call.role)
        key = price_key(target.provider, target.model)
        if not find_price(prices, target.provider, target.model) and key not in estimate.unpriced_models:
            estimate.unpriced_models.append(key)
        estimate.calls += 1
        estimate.input_tokens += estimate_input_tokens(call.case)
        estimate.max_output_tokens += call.case.max_tokens or config.max_tokens
        cost = worst_case_cost(call, config, prices)
        if cost is None or estimate.max_cost_usd is None:
            estimate.max_cost_usd = None
        else:
            estimate.max_cost_usd += cost
    return estimate
