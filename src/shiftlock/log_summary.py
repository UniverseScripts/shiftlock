"""What `shiftlock health` says about the log of a job. It repeats only the words that shiftlock knows."""

from collections.abc import Collection

from shiftlock.command import shiftlock
from shiftlock.errors import ExitCode
from shiftlock.github import LastRun, is_quiet
from shiftlock.joblog import LogReport, State
from shiftlock.log_words import HTTP, Cause, Refusal, ai_of_key
from shiftlock.retirements import Retirement, find_retirement, has_ended, replacements
from shiftlock.scan import is_for_chat
from shiftlock.security import API_KEY_VARIABLES
from shiftlock.summary import shorten

MOST_URGENT_FIRST = [State.REFUSED, State.UNCLEAR, State.NO_KEY, State.SILENT, State.ANSWERED]
MEANING = {
    Cause.SETTING: f"The model doesn't take this setting. To find it in your code: {shiftlock('scan')}",
    Cause.KEY: "The provider got no key that it accepts, or the key may not do this",
    Cause.CREDIT: "The account has no credits left, or a limit of it is reached",
    Cause.LIBRARY: "Your version of the library no longer has this call. Update the code, or install the old version",
    Cause.REQUEST: "shiftlock doesn't know this reason. Look it up in the log",
}
NO_REASON = "The log doesn't say why. Let your app print the whole error, which names the reason"
COMPARE = f"Let your app print its errors, or compare what it saves: {shiftlock('health')} DATA"
SWITCHED_OFF = (
    "GitHub has switched this workflow off since then, as it does if nothing happens in a repository for 60 days"
)


def logs_exit_code(states: Collection[State | None]) -> ExitCode:
    """None stands for a log that is gone."""
    if State.REFUSED in states:
        return ExitCode.NO_GO
    nobody_can_tell = set(states) - {State.ANSWERED, State.NO_AI}
    return ExitCode.GO if State.ANSWERED in states and not nobody_can_tell else ExitCode.INCONCLUSIVE


def runs_exit_code(runs: list[LastRun]) -> ExitCode:
    """A workflow that never ran, or that you have switched off yourself, doesn't count."""
    states = {item.report.state if item.report else None for item in runs if item.run or item.problem}
    return logs_exit_code(states | ({None} if any(has_ai(item) and item.is_off for item in runs) else set()))


def has_ai(item: LastRun) -> bool:
    return item.report is not None and item.report.state is not State.NO_AI


def log_summary(name: str, report: LogReport, is_text: bool) -> str:
    lines = [f"{name}: {finding(report, is_text)}", *refused_calls(report, is_text)]
    return "\n".join([*lines, *paragraph(next_steps([report]))])


def runs_summary(runs: list[LastRun]) -> str:
    if not runs:
        return "GitHub shows no workflow in this repository, so there is no log to read."
    lines = []
    with_ai = [(item, item.run, item.report) for item in runs if item.run and item.report and has_ai(item)]
    for item, run, report in sorted(with_ai, key=lambda found: MOST_URGENT_FIRST.index(found[2].state)):
        lines += [
            "",
            f"{item.workflow}: {finding(report, is_text=False)}",
            *refused_calls(report, is_text=False),
            *since_when(item),
            f"  GitHub shows the run of {run.day} as {'successful' if run.succeeded else 'failed'}: {run.url}",
            *([f"  {SWITCHED_OFF}"] if item.is_off else []),
        ]
    steps = next_steps([report for *_, report in with_ai])
    if any(run.succeeded and report.state is State.REFUSED for _, run, report in with_ai):
        steps.append("Let a job fail when its AI is refused. Then GitHub shows it as failed")
    if any(item.is_off for item, *_ in with_ai):
        steps.append("To switch a workflow on again: gh workflow enable")
    return "\n".join([*lines, *paragraph(others(runs)), *paragraph(steps)]).strip()


def others(runs: list[LastRun]) -> list[str]:
    problems: dict[str, list[str]] = {}
    for item in runs:
        if item.problem:
            problems.setdefault(item.problem, []).append(item.workflow)
    rest = [item for item in runs if not item.problem]
    kinds = {
        "No sign of an AI in the last run": [item.workflow for item in rest if item.report and not has_ai(item)],
        "No log any more": [
            f"{item.workflow} (last run on {item.run.day}{', then switched off by GitHub' if item.is_off else ''})"
            for item in rest
            if item.run and not item.report
        ],
        "No run to read": [item.workflow for item in rest if not item.run and not item.is_off],
        "Switched off": [item.workflow for item in rest if not item.run and item.is_off],
    }
    return [f"Couldn't be read: {shorten(names)}. {problem}" for problem, names in problems.items()] + [
        f"{kind}: {shorten(names)}" for kind, names in kinds.items() if names
    ]


def paragraph(lines: list[str]) -> list[str]:
    return ["", *lines] if lines else []


def finding(report: LogReport, is_text: bool) -> str:
    answered = "once" if report.answered == 1 else f"{report.answered} times"
    match report.state:
        case State.REFUSED:
            return "the AI is refused"
        case State.UNCLEAR if report.answered:
            return f"some calls are refused, and the AI answered {answered}"
        case State.UNCLEAR if report.worked:
            return "a call is refused, but then another AI seems to have worked"
        case State.UNCLEAR if any(one.goes_on for one in report.refusals):
            return "a call is refused, and the app tries another way"
        case State.UNCLEAR:
            return "at least one request is refused"
        case State.ANSWERED:
            return f"the AI answered {answered}, and no call was refused"
        case State.NO_KEY:
            keys = ", ".join(report.empty_keys)
            return f"the key for the AI is empty ({keys}). If the job needs it, its AI step doesn't work"
        case State.SILENT if report.filled_keys:
            keys = ", ".join(report.filled_keys)
            return f"the log doesn't say whether the AI answered. The job has a key for it ({keys})"
        case State.SILENT:
            place = f" (line {report.sign})" if is_text else ""
            return f"the log doesn't say whether the AI answered. It names one{place}"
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
        is_bare = said.startswith(HTTP)
        meaning = NO_REASON if cause is Cause.REQUEST and is_bare else MEANING.get(cause) or about(name)
        quote = said if is_bare else f'"{said}"'
        lines += [f"  {quote}{f' ({", ".join(places)})' if places else ''}", f"    {meaning}"]
    families = {ai_of_key(key) for key in report.filled_keys} - {None}
    if report.state is State.REFUSED and len(families) > 1:
        lines.append(
            f"  The job has keys for more than one AI ({', '.join(report.filled_keys)}). If your app goes on with "
            "another one, only its first try fails"
        )
    return lines


def about(model: str | None) -> str:
    if not model:
        return (
            f"What the app asks for isn't there. To see the models in your code and when they end: {shiftlock('scan')}"
        )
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
    since = f"  Refused since {item.first_refused.day}"
    is_known = bool(item.before) and not is_quiet(item.before[0][1])
    if item.skips and not is_known:
        return [f"{since} or earlier. Not every run asks the AI, so the ones before don't tell"]
    if not item.before:
        return [f"{since} or earlier. shiftlock read no older log"]
    run, report = item.before[0]
    day = "the same day" if run.day == item.first_refused.day else str(run.day)
    if is_known:
        return [f"{since}. Before that, on {day}: {finding(report, is_text=False)}"]
    if len(item.before) == 1:
        return [f"{since}. The run before, on {day}, had no refusal"]
    return [f"{since}. The {len(item.before)} runs before, up to {day}, had no refusal"]


def next_steps(reports: list[LogReport]) -> list[str]:
    refused = [one.name for report in reports for one in report.refusals if one.cause is Cause.MODEL and one.name]
    to_test = [
        model
        for model in refused
        if (listed := find_retirement(model)) and is_shut_down(listed)
        if listed.provider in API_KEY_VARIABLES and is_for_chat(model)
    ]
    steps = [f"Next: {shiftlock('init')} --from {to_test[0]}"] if to_test else []
    return steps + ([COMPARE] if any(report.state is State.SILENT for report in reports) else [])
