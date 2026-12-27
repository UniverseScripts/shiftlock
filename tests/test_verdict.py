import pytest

from shiftlock.checks import evaluate_all
from shiftlock.config import Thresholds
from shiftlock.domain import CaseResult, Completion, Decision, Outcome, Role, TestCase, Verdict
from shiftlock.verdict import candidate_errors, cut_off_by_candidate, decide
from tests.conftest import SCHEMA, completion, schema_case, tool_call, tool_case

GOOD = '{"intent": "refund"}'
BAD = "refund please"
CUT_OFF = completion('{"intent": "ref', outcome=Outcome.TRUNCATED)
ANSWERS = {
    "good": completion(GOOD),
    "bad": completion(BAD),
    "cut off": CUT_OFF,
    "refused": completion("I can't help with that.", outcome=Outcome.REFUSED),
    "rejected": Completion(api="fake", latency_ms=0, outcome=Outcome.ERROR, status_code=400, error="HTTP 400: no"),
    "server error": Completion(
        api="fake", latency_ms=0, outcome=Outcome.ERROR, status_code=500, error="HTTP 500: try again later"
    ),
    "missing": Completion(api="none", latency_ms=0, outcome=Outcome.MISSING),
}


def verdict_for(
    pairs: list[tuple[Completion, Completion]],
    thresholds: Thresholds | None = None,
    costs: tuple[float | None, float | None] = (0.01, 0.01),
) -> Verdict:
    cases: list[TestCase] = []
    results: list[CaseResult] = []
    for index, (baseline, candidate) in enumerate(pairs):
        case = schema_case(f"c{index}")
        cases.append(case)
        for role, value, cost in ((Role.BASELINE, baseline, costs[0]), (Role.CANDIDATE, candidate, costs[1])):
            results.append(
                CaseResult(
                    case_id=case.id, sample=0, role=role, provider="fake", model="m", completion=value, cost_usd=cost
                )
            )
    checks = evaluate_all(cases, results, [])
    return decide(cases, results, checks, thresholds or Thresholds(min_cases=2), samples_per_case=1)


def test_go_when_nothing_regresses() -> None:
    verdict = verdict_for([(completion(GOOD), completion(GOOD))] * 2)
    assert verdict.decision is Decision.GO
    assert verdict.regressions == []


def test_single_blocking_regression_is_no_go_even_with_few_cases() -> None:
    verdict = verdict_for([(completion(GOOD), completion(BAD))], thresholds=Thresholds(min_cases=20))
    assert verdict.decision is Decision.NO_GO
    assert verdict.regressions == ["c0: json_valid", "c0: schema_match"]


def test_failure_on_both_models_is_not_a_regression() -> None:
    verdict = verdict_for([(completion(BAD), completion(BAD)), (completion(GOOD), completion(GOOD))])
    assert verdict.decision is Decision.GO


def test_too_few_usable_cases_is_inconclusive() -> None:
    verdict = verdict_for([(completion(GOOD), completion(GOOD)), (CUT_OFF, completion(GOOD))])
    assert verdict.decision is Decision.INCONCLUSIVE
    assert verdict.usable_cases == 1


GO, LOOK, NO_GO = Decision.GO, Decision.CONDITIONAL, Decision.NO_GO
NEW = ("good", "bad", "cut off", "refused", "rejected", "server error")


@pytest.mark.parametrize(
    ("old", "expected"),
    [
        ("good", (GO, NO_GO, NO_GO, NO_GO, NO_GO, LOOK)),
        # What the old model got wrong already can't get worse, but a request that it accepted can still be rejected.
        ("bad", (GO, GO, GO, GO, NO_GO, LOOK)),
        ("cut off", (GO, GO, GO, GO, NO_GO, LOOK)),
        ("refused", (GO, GO, GO, GO, NO_GO, LOOK)),
        # The old model never answered this request, so there is nothing to lose.
        ("rejected", (GO, GO, GO, GO, GO, GO)),
        # Nobody knows what the old model would have said, so the new answer has to stand on its own.
        ("server error", (LOOK, NO_GO, NO_GO, NO_GO, NO_GO, LOOK)),
        ("missing", (LOOK, NO_GO, NO_GO, NO_GO, NO_GO, LOOK)),
    ],
)
def test_every_request_counts(old: str, expected: tuple[Decision, ...]) -> None:
    """One request among 30 good ones, with every combination of what the two models can do."""
    fine = [(completion(GOOD), completion(GOOD))] * 30
    found = {new: verdict_for([*fine, (ANSWERS[old], ANSWERS[new])], Thresholds()).decision for new in NEW}
    assert found == dict(zip(NEW, expected, strict=True))


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (["good"] * 3, ["bad", "server error", "good"], NO_GO),
        (["good"] * 3, ["good", "server error", "cut off"], NO_GO),
        (["good"] * 3, ["good", "server error", "good"], GO),
        (["good"] * 3, ["server error"] * 3, LOOK),
        (["good", "server error", "good"], ["rejected"] * 3, NO_GO),
        (["good", "server error", "good"], ["bad"] * 3, NO_GO),
        (["good", "server error", "good"], ["good"] * 3, GO),
        (["good"] * 3, [], LOOK),
        ([], [], LOOK),
        # One bad try of the old model excuses one of the new model, not all of them.
        (["good", "bad", "good"], ["bad"] * 3, NO_GO),
        (["good", "bad", "good"], ["bad", "good", "bad"], NO_GO),
        (["good", "bad", "good"], ["good", "good", "bad"], GO),
        (["good", "cut off", "good"], ["cut off"] * 3, NO_GO),
        (["bad", "bad", "good"], ["good"] * 3, GO),
        (["good"], ["good", "good", "bad"], NO_GO),
        (["bad"] * 3, ["bad"] * 3, GO),
    ],
)
def test_a_passing_error_hides_nothing(old: list[str], new: list[str], expected: Decision) -> None:
    cases = [schema_case(f"c{number}") for number in range(31)]
    tries = {case.id: (["good"] * 3, ["good"] * 3) for case in cases} | {"c0": (old, new)}
    results = [
        CaseResult(case_id=name, sample=sample, role=role, provider="fake", model="m", completion=ANSWERS[answer])
        for name, both in tries.items()
        for role, answers in zip((Role.BASELINE, Role.CANDIDATE), both, strict=True)
        for sample, answer in enumerate(answers)
    ]
    verdict = decide(cases, results, evaluate_all(cases, results, []), Thresholds(), samples_per_case=3)
    assert verdict.decision is expected


def test_the_reasons_say_what_happened_to_a_request() -> None:
    fine = [(completion(GOOD), completion(GOOD))] * 30
    cut_off = verdict_for([*fine, (completion(GOOD), CUT_OFF)], Thresholds())
    assert "c30 (json_valid)" in cut_off.reasons[0]
    failed = verdict_for([*fine, (completion(GOOD), ANSWERS["server error"])], Thresholds())
    assert failed.reasons == [
        "1 of 31 request(s) got no answer from the candidate (c30), e.g. HTTP 500: try again later"
    ]


@pytest.mark.parametrize("new", ["good", "bad", "cut off"])
@pytest.mark.parametrize("old", ["rejected", "cut off"])
def test_a_request_without_anything_to_compare_is_named(old: str, new: str) -> None:
    fine = [(completion(GOOD), completion(GOOD))] * 30
    verdict = verdict_for([*fine, (ANSWERS[old], ANSWERS[new])], Thresholds())
    assert verdict.decision is Decision.GO
    assert "not compared: 1 of 31 request(s) that the old model rejected or cut off (c30)" in verdict.reasons
    assert len(verdict.reasons) == 2
    assert not any("not compared" in reason for reason in verdict_for(fine, Thresholds()).reasons)


@pytest.mark.parametrize(
    ("old", "new", "expected", "reason"),
    [
        ("call", "call", Decision.GO, "no regressions"),
        ("call", "bad", Decision.NO_GO, "json_valid"),
        ("good", "call", Decision.CONDITIONAL, "2 of 2 request(s) got another value, label or tool call: c0, c1."),
    ],
)
def test_a_request_with_tools_and_a_json_format(old: str, new: str, expected: Decision, reason: str) -> None:
    answers = ANSWERS | {"call": completion(tool_calls=[tool_call("lookup_order", order_id="A")])}
    cases = [tool_case(f"c{index}").model_copy(update={"output_schema": SCHEMA}) for index in range(2)]
    results = [
        CaseResult(case_id=case.id, sample=0, role=role, provider="fake", model="m", completion=answers[answer])
        for case in cases
        for role, answer in ((Role.BASELINE, old), (Role.CANDIDATE, new))
    ]
    verdict = decide(cases, results, evaluate_all(cases, results, []), Thresholds(min_cases=2), samples_per_case=1)
    assert verdict.decision is expected
    assert reason in verdict.reasons[0]


def test_a_rejected_request_is_named_once() -> None:
    fine = [(completion(GOOD), completion(GOOD))] * 30
    [reason] = verdict_for([*fine, (completion(GOOD), ANSWERS["rejected"])], Thresholds()).reasons
    assert "rejected 1 of 31" in reason


@pytest.mark.parametrize("called", [True, False])
def test_cost_leaves_out_a_request_that_lost_a_try(called: bool) -> None:
    """Lost to a server error, or never called because the cost limit was reached."""
    cases = [schema_case("c0"), schema_case("c1")]
    results = [
        CaseResult(
            case_id=case.id,
            sample=sample,
            role=role,
            provider="fake",
            model="m",
            completion=ANSWERS["server error"] if lost else completion(GOOD),
            cost_usd=0 if lost else 0.01,
        )
        for case in cases
        for role in (Role.BASELINE, Role.CANDIDATE)
        for sample in range(3)
        for lost in [case.id == "c1" and role is Role.CANDIDATE and sample == 2]
        if called or not lost
    ]
    verdict = decide(cases, results, evaluate_all(cases, results, []), Thresholds(min_cases=1), samples_per_case=3)
    assert verdict.cost_change == 0


@pytest.mark.parametrize(
    ("old", "new", "expected"), [("good", "cut off", {"c0"}), ("cut off", "cut off", set()), ("cut off", "good", set())]
)
def test_the_limit_is_to_blame_only_if_the_old_answer_fitted(old: str, new: str, expected: set[str]) -> None:
    results = [
        CaseResult(case_id="c0", sample=0, role=role, provider="fake", model="m", completion=ANSWERS[answer])
        for role, answer in ((Role.BASELINE, old), (Role.CANDIDATE, new))
    ]
    assert cut_off_by_candidate([schema_case("c0")], results) == expected


def test_nothing_is_compared_if_both_models_cut_everything_off() -> None:
    assert verdict_for([(CUT_OFF, CUT_OFF)] * 30, Thresholds()).decision is Decision.INCONCLUSIVE


def test_high_error_rate_is_inconclusive() -> None:
    failed = Completion(api="fake", latency_ms=0, outcome=Outcome.ERROR, error="HTTP 500")
    pairs = [(completion(GOOD), completion(GOOD))] * 4 + [(completion(GOOD), failed)]
    verdict = verdict_for(pairs, thresholds=Thresholds(min_cases=2, max_error_rate=0.05))
    assert verdict.decision is Decision.INCONCLUSIVE


def test_cost_increase_is_conditional() -> None:
    verdict = verdict_for([(completion(GOOD), completion(GOOD))] * 2, costs=(0.010, 0.013))
    assert verdict.decision is Decision.CONDITIONAL
    assert verdict.cost_change is not None and round(verdict.cost_change, 2) == 0.30


def test_latency_increase_is_conditional() -> None:
    verdict = verdict_for([(completion(GOOD, latency_ms=1000), completion(GOOD, latency_ms=1500))] * 2)
    assert verdict.decision is Decision.CONDITIONAL


def test_unknown_cost_is_reported_not_guessed() -> None:
    verdict = verdict_for([(completion(GOOD), completion(GOOD))] * 2, costs=(None, None))
    assert verdict.cost_change is None
    assert verdict.decision is Decision.GO


def test_candidate_rejecting_a_request_the_baseline_accepted_is_no_go() -> None:
    rejected = Completion(
        api="fake", latency_ms=0, outcome=Outcome.ERROR, status_code=400, error="HTTP 400: temperature is not supported"
    )
    verdict = verdict_for([(completion(GOOD), rejected), (completion(GOOD), completion(GOOD))])
    assert verdict.decision is Decision.NO_GO
    assert verdict.regressions == ["c0: request_rejected"]
    assert "temperature is not supported" in verdict.reasons[0]


def test_server_errors_are_not_treated_as_rejections() -> None:
    failed = Completion(api="fake", latency_ms=0, outcome=Outcome.ERROR, status_code=500, error="HTTP 500")
    verdict = verdict_for([(completion(GOOD), failed), (completion(GOOD), completion(GOOD))])
    assert verdict.decision is Decision.INCONCLUSIVE


def test_reason_names_the_failing_case_and_how_many_tries_failed() -> None:
    case = schema_case("c0")
    results = [
        CaseResult(case_id="c0", sample=sample, role=role, provider="fake", model="m", completion=completion(text))
        for role, texts in ((Role.BASELINE, [GOOD] * 3), (Role.CANDIDATE, [GOOD, BAD, GOOD]))
        for sample, text in enumerate(texts)
    ]
    verdict = decide([case], results, evaluate_all([case], results, []), Thresholds(min_cases=1), samples_per_case=3)
    assert verdict.decision is Decision.NO_GO
    assert "c0 failed 1 of 3 tries (json_valid)" in " ".join(verdict.reasons)


def test_only_the_new_models_errors_lead_to_a_suggested_fix() -> None:
    failed = [
        CaseResult(
            case_id="c0",
            sample=0,
            role=role,
            provider="fake",
            model="m",
            completion=Completion(api="fake", latency_ms=0, outcome=Outcome.ERROR, error=f"HTTP 500 from {role}"),
        )
        for role in (Role.BASELINE, Role.CANDIDATE)
    ]
    assert candidate_errors(failed) == [f"HTTP 500 from {Role.CANDIDATE}"]


def three_tries(tries: dict[str, tuple[list[str], list[str]]], **fields: object) -> Verdict:
    """30 requests that are fine, and the given ones."""
    names = [*(f"c{number}" for number in range(30)), *tries]
    cases = [schema_case(name).model_copy(update=fields if name in tries else {}) for name in names]
    results = [
        CaseResult(case_id=case.id, sample=sample, role=role, provider="p", model="m", completion=ANSWERS[answer])
        for case in cases
        for role, answers in zip(
            (Role.BASELINE, Role.CANDIDATE), tries.get(case.id, (["good"] * 3, ["good"] * 3)), strict=True
        )
        for sample, answer in enumerate(answers)
    ]
    return decide(cases, results, evaluate_all(cases, results, []), Thresholds(), samples_per_case=3)


def test_the_reasons_name_the_tries_of_both_models() -> None:
    verdict = three_tries({"x": (["good", "bad", "good"], ["bad"] * 3), "y": (["good"] * 3, ["good", "bad", "good"])})
    assert "x failed 3 of 3 tries, the old model 1 of 3 (json_valid)" in verdict.reasons[0]
    assert "y failed 1 of 3 tries (json_valid)" in verdict.reasons[0]
    [reason] = three_tries({"x": (["good"], ["bad"])}).reasons
    assert "x (json_valid)" in reason
    [reason] = three_tries({"x": (["good", "bad"], ["bad"])}).reasons
    assert "x failed 1 of 1 tries, the old model 1 of 2 (json_valid)" in reason


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (["good"] * 3, ["cut off"] * 3),
        (["cut off"] * 3, ["good"] * 3),
        (["cut off"] * 3, ["cut off"] * 3),
        (["good", "cut off", "good"], ["good"] * 3),
        (["good"] * 3, ["good", "good", "cut off"]),
    ],
)
def test_shiftlocks_own_token_limit_is_nobodys_fault(old: list[str], new: list[str]) -> None:
    """The app sends no limit, so its answers are never cut off."""
    verdict = three_tries({"x": (old, new)}, max_tokens=None)
    assert verdict.decision is LOOK
    [reason] = verdict.reasons
    assert "1 of 31 request(s) set no token limit" in reason and "(x)" in reason
    assert "Raise `max_tokens` in shiftlock.yaml" in reason


def test_a_real_break_shows_even_if_another_try_hit_shiftlocks_limit() -> None:
    assert three_tries({"x": (["good"] * 3, ["cut off", "bad", "good"])}, max_tokens=None).decision is NO_GO
    assert three_tries({"x": (["cut off"] * 3, ["bad"] * 3)}, max_tokens=None).decision is NO_GO
    assert three_tries({"x": (["good"] * 3, ["rejected"] * 3)}, max_tokens=None).decision is NO_GO
    assert three_tries({"x": (["rejected"] * 3, ["cut off"] * 3)}, max_tokens=None).decision is GO


@pytest.mark.parametrize("old", [["cut off"] * 3, ["good", "cut off", "cut off"]])
def test_shiftlocks_limit_is_no_topic_for_a_request_that_the_new_model_refuses(old: list[str]) -> None:
    """The old model did answer it, and nothing at all was checked for it."""
    verdict = three_tries({"x": (old, ["rejected"] * 3)}, max_tokens=None)
    assert verdict.reasons == ["candidate rejected 1 of 31 request(s) the baseline accepted, e.g. HTTP 400: no"]


def test_a_refused_request_without_an_old_answer_is_told_once() -> None:
    [refused] = three_tries({"x": (["missing"] * 3, ["rejected"] * 3)}).reasons
    assert refused == "candidate rejected 1 of 31 request(s), e.g. HTTP 400: no"
    [refused, alone] = three_tries({"x": (["missing"], ["rejected"]), "y": (["missing"], ["good"])}).reasons
    assert refused == "candidate rejected 1 of 31 request(s), e.g. HTTP 400: no".replace("31", "32")
    assert alone.startswith("1 of 32 request(s) have no answer from the old model (y)")


def test_only_a_limit_of_the_app_can_be_too_low() -> None:
    results = [
        CaseResult(case_id="c0", sample=0, role=role, provider="fake", model="m", completion=ANSWERS[answer])
        for role, answer in ((Role.BASELINE, "good"), (Role.CANDIDATE, "cut off"))
    ]
    assert cut_off_by_candidate([schema_case("c0")], results) == {"c0"}
    assert cut_off_by_candidate([schema_case("c0").model_copy(update={"max_tokens": None})], results) == set()


def test_failing_calls_of_the_new_model_are_not_hidden_behind_the_old_one() -> None:
    lost = ["good", "server error", "good"]
    few = three_tries({f"x{number}": (["good"] * 3, lost) for number in range(3)})
    assert few.decision is GO
    assert "3 of 99 calls to the candidate failed, e.g. HTTP 500: try again later" in few.reasons
    many = three_tries({f"x{number}": (["good"] * 3, lost) for number in range(20)})
    assert many.decision is Decision.INCONCLUSIVE
    assert "13% of calls to the candidate failed (limit 10%), e.g. HTTP 500: try again later" in many.reasons
