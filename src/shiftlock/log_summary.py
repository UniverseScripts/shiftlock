"""What `shiftlock health` says about the log of a job. It repeats only the words that shiftlock knows."""

import re
from collections.abc import Collection

from shiftlock.errors import ExitCode
from shiftlock.github import LastRun
from shiftlock.joblog import AI, HTTP, Cause, LogReport, Refusal, State
from shiftlock.retirements import Retirement, find_retirement, has_ended, replacements
from shiftlock.scan import is_for_chat
from shiftlock.security import API_KEY_VARIABLES
from shiftlock.summary import shorten

MOST_URGENT_FIRST = [State.REFUSED, State.UNCLEAR, State.NO_KEY, State.SILENT, State.ANSWERED]
MEANING = {
    Cause.SETTING: "The model doesn't take this setting. To find it in your code: shiftlock scan",
    Cause.KEY: "The provider got no key that it accepts",
    Cause.CREDIT: "The account has no credits left, or a limit of it is reached",
    Cause.REQUEST: "The log doesn't say why. Let your app print the whole error, which names the reason",
}
COMPARE = "Let your app print its errors, or compare what it saves: shiftlock health DATA"


def logs_exit_code(states: Collection[State | None]) -> ExitCode:
    """None stands for a log that is gone."""
    if State.REFUSED in states:
        return ExitCode.NO_GO
    nobody_can_tell = set(states) - {State.ANSWERED, State.NO_AI}
    return ExitCode.GO if State.ANSWERED in states and not nobody_can_tell else ExitCode.INCONCLUSIVE


def log_summary(name: str, report: LogReport, is_text: bool) -> str:
    lines = [f"{name}: {finding(report)}", *refused_calls(report, is_text)]
    return "\n".join([*lines, *paragraph(next_steps([report]))])


def runs_summary(runs: list[LastRun]) -> str:
    if not runs:
        return "GitHub shows no runs on the default branch, so there is no log to read."
    lines = []
    with_ai = [(item, item.report) for item in runs if item.report and item.report.state is not State.NO_AI]
    for item, report in sorted(with_ai, key=lambda pair: MOST_URGENT_FIRST.index(pair[1].state)):
        ended = "successful" if item.run.succeeded else "failed"
        lines += [
            "",
            f"{item.run.workflow}: {finding(report)}",
            *refused_calls(report, is_text=False),
            *since_when(item),
            f"  GitHub shows the last run as {ended}: {item.run.day}, {item.run.url}",
        ]
    without = [item.run.workflow for item in runs if item.report and item.report.state is State.NO_AI]
    gone = [f"{item.run.workflow} (last run on {item.run.day})" for item in runs if not item.report]
    others = [f"No sign of an AI in the last run: {shorten(without)}"] if without else []
    others += [f"No log any more: {shorten(gone)}"] if gone else []
    steps = next_steps([report for _, report in with_ai])
    if any(item.run.succeeded and report.state is State.REFUSED for item, report in with_ai):
        steps.append("Let a job fail when its AI is refused. Then GitHub shows it as failed")
    return "\n".join([*lines, *paragraph(others), *paragraph(steps)]).strip()


def paragraph(lines: list[str]) -> list[str]:
    return ["", *lines] if lines else []


def finding(report: LogReport) -> str:
    answered = "once" if report.answered == 1 else f"{report.answered} times"
    match report.state:
        case State.REFUSED:
            return "the AI is refused"
        case State.UNCLEAR if report.answered:
            return f"some calls are refused, and the AI answered {answered}"
        case State.UNCLEAR if any(one.goes_on for one in report.refusals):
            return "a call is refused, and the app goes on with another model"
        case State.UNCLEAR:
            return "at least one request is refused"
        case State.ANSWERED:
            return f"the AI answered {answered}, and no call was refused"
        case State.NO_KEY:
            keys = ", ".join(report.empty_keys)
            return f"the key for the AI is empty ({keys}). If the job needs it, its AI step doesn't work"
        case State.SILENT:
            keys = ", ".join(report.filled_keys)
            return f"the log doesn't say whether the AI answered. The job has a key for it ({keys})"
        case State.NO_AI:
            return "no sign of an AI"


def refused_calls(report: LogReport, is_text: bool) -> list[str]:
    groups: dict[tuple[Cause, str | None], list[Refusal]] = {}
    for one in report.refusals:
        groups.setdefault((one.cause, one.name), []).append(one)
    named = {cause for cause, name in groups if name}
    lines = []
    for (cause, name), found in groups.items():
        # The same error often stands there twice: as a bare HTTP status, and in the provider's words.
        if (not name and cause in named) or (cause is Cause.REQUEST and len(groups) > 1):
            continue
        said = min(found, key=lambda one: one.said.startswith(HTTP)).said
        places = [f"{len(found)} times"] if len(found) > 1 else []
        places += [f"first in line {found[0].line}" if len(found) > 1 else f"line {found[0].line}"] if is_text else []
        quote = said if said.startswith(HTTP) else f'"{said}"'
        lines += [f"  {quote}{f' ({", ".join(places)})' if places else ''}", f"    {MEANING.get(cause) or about(name)}"]
    families = {match[0] for key in report.filled_keys if (match := re.search(AI, key))}
    if report.state is State.REFUSED and len(families) > 1:
        lines.append(
            f"  The job has keys for more than one AI ({', '.join(report.filled_keys)}). If your app goes on with "
            "another one, only its first try fails"
        )
    return lines


def about(model: str | None) -> str:
    if not model:
        return "To see the models in your code and when they end: shiftlock scan"
    listed = find_retirement(model)
    if not listed:
        return "It isn't in shiftlock's list of shutdowns. Is the name right, and may your account use it?"
    if not is_shut_down(listed):
        return f"The provider lists it until {listed.date}. Is the name right, and may your account use it?"
    instead = " or ".join(replacements(model))
    return f"Shut down{f' on {listed.date}' if listed.date else ''}" + (
        f". The provider names {instead}" if instead else ""
    )


def is_shut_down(listed: Retirement) -> bool:
    return listed.date is None or has_ended(listed.model)


def since_when(item: LastRun) -> list[str]:
    if not item.first_refused:
        return []
    day = item.first_refused.day
    if item.last_without:
        before = "the same day" if item.last_without.day == day else str(item.last_without.day)
        return [f"  Refused since {day}. The run before, on {before}, had no refusal"]
    return [f"  Refused since {day} at the latest. There is no older log"]


def next_steps(reports: list[LogReport]) -> list[str]:
    refused = [one.name for report in reports for one in report.refusals if one.cause is Cause.MODEL and one.name]
    to_test = [
        model
        for model in refused
        if (listed := find_retirement(model)) and is_shut_down(listed)
        if listed.provider in API_KEY_VARIABLES and is_for_chat(model)
    ]
    steps = [f"Next: shiftlock init --from {to_test[0]}"] if to_test else []
    return steps + ([COMPARE] if any(report.state is State.SILENT for report in reports) else [])
