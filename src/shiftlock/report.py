import json
import re
import secrets
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from shiftlock import __version__
from shiftlock.checks import unread_answers
from shiftlock.command import shiftlock
from shiftlock.config import Config
from shiftlock.domain import CaseResult, CheckResult, Decision, Role, Verdict
from shiftlock.fix import describe
from shiftlock.runner import RunOutcome
from shiftlock.security import WORKSPACE, write_private_file

RUNS = WORKSPACE / "runs"
TITLE_AS_SENT = "As you send it now"
MEANS = {
    Decision.GO: "Nothing got worse in your requests, so you can switch.",
    Decision.CONDITIONAL: "You can switch once you have looked at the points below.",
    Decision.NO_GO: "Don't switch yet: something that works today would stop working.",
    Decision.INCONCLUSIVE: "This check can't tell. The points below say what is missing.",
}
OLD_ANSWERS = {"asked": "asked now", "saved": "saved earlier", "log": "from your log", "missing": "missing"}


def title_with_fix(summary: str) -> str:
    return f"With your fix ({summary})"


def old_answers(decision: dict[str, Any]) -> str:
    """Where the old model's answers come from, or nothing if this run asked for all of them."""
    counts = decision.get("old_answers", {})
    if counts.keys() <= {"asked"}:
        return ""
    named = ", ".join(f"{counts[key]} {words}" for key, words in OLD_ANSWERS.items() if key in counts)
    return f"{decision['baseline']['model']}'s answers: {named}"


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def write_answers(run_id: str, results: list[CaseResult]) -> None:
    """Before anything is judged, so that no mistake after that can lose answers that were paid for."""
    write_private_file(RUNS / run_id / "raw.jsonl", "".join(result.model_dump_json() + "\n" for result in results))


def write_run(
    run_id: str,
    config: Config,
    outcome: RunOutcome,
    check_results: list[CheckResult],
    verdict: Verdict,
    checks_with_fix: list[CheckResult] | None = None,
    verdict_with_fix: Verdict | None = None,
) -> Path:
    directory, results = RUNS / run_id, outcome.results
    decision = {
        "run_id": run_id,
        "shiftlock_version": __version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "baseline": config.baseline.model_dump(),
        "candidate": config.candidate.model_dump(),
        "samples_per_case": config.samples_per_case,
        "cost_cap_reached": outcome.cost_cap_reached,
        "stopped": outcome.stopped,
        "spent_usd": outcome.spent_usd,
        "old_answers": Counter(result.source or "missing" for result in results if result.role is Role.BASELINE),
        "verdict": verdict.model_dump(mode="json"),
    }
    sections = [
        {
            "title": "",
            "verdict": verdict,
            "unanswered": unanswered(results, verdict, Role.CANDIDATE),
            "failures": failures(results, check_results, Role.CANDIDATE),
            "unread": unread_pairs(results, check_results, Role.CANDIDATE),
        }
    ]
    if config.fix and verdict_with_fix and checks_with_fix is not None:
        decision["fix"] = config.fix.model_dump()
        summary = decision["fix_summary"] = describe(config.fix)
        decision["verdict_with_fix"] = verdict_with_fix.model_dump(mode="json")
        fixed_checks = [check for check in checks_with_fix if check.role is Role.CANDIDATE_WITH_FIX]
        check_results = check_results + fixed_checks
        sections[0]["title"] = TITLE_AS_SENT
        sections.append(
            {
                "title": title_with_fix(summary),
                "verdict": verdict_with_fix,
                "unanswered": unanswered(results, verdict_with_fix, Role.CANDIDATE_WITH_FIX),
                "failures": failures(results, fixed_checks, Role.CANDIDATE_WITH_FIX),
                "unread": unread_pairs(results, fixed_checks, Role.CANDIDATE_WITH_FIX),
            }
        )
    write_private_file(directory / "scores.jsonl", "".join(check.model_dump_json() + "\n" for check in check_results))
    write_private_file(directory / "decision.json", json.dumps(decision, indent=2) + "\n")
    write_private_file(directory / "report.html", render_html(decision, sections))
    return directory


def render_html(decision: dict[str, Any], sections: list[dict[str, Any]]) -> str:
    return render(
        "report.html.j2", decision=decision, sections=sections, old_answers=old_answers(decision), means=MEANS
    )


def pieces(text: str) -> list[str]:
    """Words and code in turn: every second piece stood between backticks."""
    return re.split("`([^`]+)`", text)


def fields(text: str) -> list[str]:
    """An answer in JSON, cut between its fields: a line of the report may end there."""
    return re.split(r'(?<=,)(?=["{\[])', text)


def render(template: str, **content: Any) -> str:
    environment = Environment(
        loader=PackageLoader("shiftlock", "templates"), autoescape=select_autoescape(default=True)
    )
    environment.filters.update(pieces=pieces, fields=fields)
    return environment.get_template(template).render(**content)


def unread_pairs(results: list[CaseResult], check_results: list[CheckResult], role: Role) -> list[dict[str, Any]]:
    """The texts that no check reads, each next to the old model's answer."""
    old = {(result.case_id, result.sample): result.completion for result in results if result.role is Role.BASELINE}
    return [
        {"case_id": new.case_id, "baseline": old.get((new.case_id, new.sample)), "candidate": new.completion}
        for new in unread_answers(results, check_results, role)
    ]


def unanswered(results: list[CaseResult], verdict: Verdict, role: Role) -> list[dict[str, Any]]:
    """The requests without an answer. Each error stands there once, refusals first, then the most frequent ones."""
    errors = {
        result.case_id: result.completion.error
        for result in reversed(results)
        if result.role is role and result.completion.error
    }
    groups: dict[tuple[bool, str], list[str]] = defaultdict(list)
    for case_id, error in sorted(errors.items()):
        groups[f"{case_id}: request_rejected" in verdict.regressions, error].append(case_id)
    order = sorted(groups, key=lambda group: (not group[0], -len(groups[group])))
    return [{"refused": refused, "error": error, "requests": groups[refused, error]} for refused, error in order]


def failures(results: list[CaseResult], check_results: list[CheckResult], role: Role) -> list[dict[str, Any]]:
    """What went wrong in the answers. The same thing in several tries of a request stands there once."""
    outputs = {(result.case_id, result.sample, result.role): result.completion for result in results}
    groups: dict[tuple[str, str, str], list[CheckResult]] = defaultdict(list)
    for check in check_results:
        if check.role is role and not check.passed:
            groups[check.case_id, check.check, check.detail].append(check)
    return [
        {
            "case_id": case_id,
            "tries": len(checks),
            "check": name,
            "blocking": checks[0].blocking,
            "detail": detail,
            "baseline": outputs.get((case_id, checks[0].sample, Role.BASELINE)),
            "candidate": outputs.get((case_id, checks[0].sample, role)),
        }
        for (case_id, name, detail), checks in groups.items()
    ]


def load_decision(run_id: str | None) -> tuple[str, dict[str, Any]]:
    runs = sorted(path for path in RUNS.glob("*") if (path / "decision.json").exists()) if RUNS.exists() else []
    if not runs:
        raise FileNotFoundError(f"no runs found. Run `{shiftlock('run')}` first.")
    directory = RUNS / run_id if run_id else runs[-1]
    return directory.name, json.loads((directory / "decision.json").read_text(encoding="utf-8"))
