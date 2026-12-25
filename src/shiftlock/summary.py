"""What shiftlock says in plain text. The terminal and AI assistants get the same words."""

from datetime import date
from typing import Any

from shiftlock.ai_map import CheckedMap, OnError, Step
from shiftlock.compare import Plan
from shiftlock.config import MAP_FILE
from shiftlock.estimate import UNKNOWN_COST
from shiftlock.health import MIN_RECORDS, WINDOW, Change, Comparison, Kind
from shiftlock.report import TITLE_AS_SENT, old_answers, render, title_with_fix
from shiftlock.retirements import load_retirements
from shiftlock.scan import Found, Scan, Status
from shiftlock.security import API_KEY_VARIABLES, clean
from shiftlock.verdict import name_some

SCAN_HEADINGS = {
    Status.ENDED: "Already shut down (these calls fail)",
    Status.REROUTED: "Answered by another model, without an error",
    Status.ENDING: "Shutting down within {days} days",
    Status.UNKNOWN: "On another host, which sets its own dates",
    Status.OK: "No announced shutdown within {days} days",
}
ACT_ON = {Status.ENDED, Status.REROUTED, Status.ENDING}
ON_THE_MAP = {Status.ENDED: "ended", Status.REROUTED: "ended", Status.ENDING: "ending"}
NAMES_SHOWN = 5
LIST_IS_OLD_AFTER_DAYS = 60
MAX_VALUE = 40
MAX_NOT_SENT = 5


def shorten(names: list[str], shown: int = NAMES_SHOWN) -> str:
    more = len(names) - shown
    return ", ".join(names[:shown]) + (f" and {more} more" if more > 0 else "")


def scan_summary(result: Scan, models: list[Found], today: date, days: int, places_shown: int = NAMES_SHOWN) -> str:
    lines = [f"Scanned {result.files} file(s): {len(models)} AI model(s) found"]
    for status, heading in SCAN_HEADINGS.items():
        group = [item for item in models if item.status is status]
        if group:
            lines.append(f"\n{heading.format(days=days)}:")
        for item in group:
            when = f"  {item.date}" if item.date else ""
            left = f" ({item.days_left} days left)" if status is Status.ENDING else ""
            instead = f"  ->  {item.replacement}" if item.replacement else ""
            host = f" on {item.provider}" if status is Status.UNKNOWN else ""
            lines += [f"  {item.model}{host}{when}{left}{instead}", f"    {shorten(item.places, places_shown)}"]

    lines.append("")
    if result.skipped:
        lines.append(f"Skipped (too large or not readable): {shorten(result.skipped)}")
    if result.env_files:
        lines.append(
            f"Skipped {result.env_files} .env file(s): shiftlock never opens them. Check the model names there."
        )
    checked = min(retirement.checked for retirement in load_retirements().values())
    lines.append(f"Dates are from the providers' own pages, checked on {checked}.")
    if (today - checked).days > LIST_IS_OLD_AFTER_DAYS:
        lines.append("That is a while ago: newer shutdowns may be missing. Update shiftlock.")
    to_test = next((item for item in models if item.status in ACT_ON and item.provider in API_KEY_VARIABLES), None)
    if to_test:
        lines.append(f"Next: shiftlock init --from {to_test.model}")
    return "\n".join(lines)


def map_summary(checked: CheckedMap) -> str:
    steps, lines = checked.ai_map.steps, len(list(checked.ai_map.places()))
    if checked.problems:
        verb = "is" if len(checked.problems) == 1 else "are"
        wrong = f"{len(checked.problems)} of {lines} lines in {MAP_FILE} {verb} wrong:"
        fix = "Correct the map, or let your coding assistant do it, and run this again."
        return "\n".join([wrong, *(f"  {problem}" for problem in checked.problems), fix])

    fields = [item for step in steps for item in step.fields]
    uses = sum(len(item.uses) for item in fields)
    counts = [count(len(steps), "AI step"), count(len(fields), "field"), count(uses, "use")]
    text = [f"{', '.join(counts)}. All {lines} lines that the map names are in the code."]
    if checked.moved:
        moved = "1 line has" if len(checked.moved) == 1 else f"{len(checked.moved)} lines have"
        text.append(
            f"{moved} moved ({shorten(checked.moved)}). You see the nearest line with the same word; "
            "let your coding assistant update the map."
        )
    for step, model in zip(steps, checked.models, strict=True):
        text.append(f"\n{step.name} ({checked.place(step.call)})")
        text.append(f"  Model: {step.model} ({checked.place(step.model_at, step.model)}){shutdown(model)}")
        text.append(f"  If the call fails: {on_error(checked, step)}")
        for item in step.fields:
            asked = f" ({checked.place(item.asked_at, item.name)})" if item.asked_at else ""
            text.append(f"  {item.name}{asked}{f', saved as {item.saved_as}' if item.saved_as else ''}")
            text += [f"    {checked.place(use.at, item.name)}  {use.effect}" for use in item.uses]
            if not item.uses:
                text.append("    nothing uses it")
    if checked.not_on_the_map:
        names = [f"{item.model} ({item.places[0]})" for item in checked.not_on_the_map]
        text.append(f"\nAlso in your code, but on no step: {shorten(names)}")
    text.append(
        "\nshiftlock checked that these lines exist and hold those words, not whether the explanations are right."
    )
    return "\n".join(text)


def count(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def shutdown(model: Found) -> str:
    instead = f"; the provider names {model.replacement}" if model.replacement else ""
    match model.status:
        case Status.ENDED:
            return f", shut down{f' on {model.date}' if model.date else ''}{instead}"
        case Status.REROUTED:
            return f", answered by another model{f' since {model.date}' if model.date else ''}{instead}"
        case Status.ENDING:
            return f", ends on {model.date} ({model.days_left} days left){instead}"
        case Status.UNKNOWN:
            return f", on {model.provider}, which sets its own dates"
        case _:
            return ""


def on_error(checked: CheckedMap, step: Step) -> str:
    if not isinstance(step.on_error, OnError):
        return "nothing catches the error"
    quiet = "the app carries on without an error and " if step.on_error.quiet else ""
    return f"{quiet}{step.on_error.effect} ({checked.place(step.on_error.at)})"


def map_picture(checked: CheckedMap) -> str:
    steps = [
        {
            "step": step,
            "state": ON_THE_MAP.get(model.status, "ok"),
            "shutdown": shutdown(model).removeprefix(", "),
            "on_error": on_error(checked, step),
        }
        for step, model in zip(checked.ai_map.steps, checked.models, strict=True)
    ]
    return render("map.html.j2", steps=steps, place=checked.place)


def estimate_summary(plan: Plan) -> str:
    estimate = plan.estimate
    if estimate.max_cost_usd is not None and estimate.likely_cost_usd is not None:
        cost = f"${estimate.max_cost_usd:.4f} (likely below ${estimate.likely_cost_usd:.4f})"
    elif estimate.unpriced_models:
        cost = "unknown (no price data for {})".format(", ".join(estimate.unpriced_models))
    else:
        requests = estimate.unknown_requests
        cost = f"unknown ({len(requests)} request(s) with {UNKNOWN_COST}: {name_some(requests)})"
    count, model = plan.saved_answers, plan.config.baseline.model
    saved = f"{count} answer(s) from {model} are saved already and cost nothing\n" if count else ""
    not_sent = ""
    for model, reasons in plan.not_sent.items():
        not_sent += f"\n{len(reasons)} request(s) can't be sent to {model} and stay untested there:"
        not_sent += "".join(f"\n  - {case_id}: {reason}" for case_id, reason in list(reasons.items())[:MAX_NOT_SENT])
        if (more := len(reasons) - MAX_NOT_SENT) > 0:
            not_sent += f"\n  - and {more} more"
    return (
        f"{len(plan.cases)} case(s), {estimate.calls} call(s)\n{saved}"
        f"~{estimate.input_tokens:,} input tokens, up to {estimate.max_output_tokens:,} output tokens\n"
        f"Worst-case cost: {cost}{not_sent}"
    )


def decision_summary(decision: dict[str, Any], heading: str = "Verdict") -> str:
    verdicts = [(heading, decision["verdict"])]
    if "verdict_with_fix" in decision:
        verdicts = [
            (TITLE_AS_SENT, decision["verdict"]),
            (title_with_fix(decision["fix_summary"]), decision["verdict_with_fix"]),
        ]
    lines = []
    for title, verdict in verdicts:
        lines += [f"{title}: {verdict['decision'].upper()}", *(f"  - {reason}" for reason in verdict["reasons"])]
    if where := old_answers(decision):
        lines.append(where)
    if stopped := decision.get("stopped"):
        lines.append(f"Stopped early: {stopped}, so not every request was tested.")
    if decision.get("spent_usd") is not None:
        lines.append(f"Cost: at most ${decision['spent_usd']:.4f}")
    return "\n".join(lines)


def health_summary(comparisons: list[Comparison], models: list[str], skipped: list[str], chosen: bool) -> str:
    """What changed in the saved records around one day."""
    since = comparisons[0].since
    because = f", the day on which {' and '.join(models)} ended" if models else ""
    lines = [f"Around {since}{because}:"]
    compared = [item for item in comparisons if item.enough]
    quiet = [item for item in compared if not (item.alarms or item.switches or item.shifts or item.new_fields)]
    if len(comparisons) == 1:
        quiet = []
    for item in compared:
        if item in quiet:
            continue
        title = clean(" ".join(filter(None, (item.table.files, item.table.name))))
        counts = f"{item.before} records before and {item.after} after, by {item.table.dated_by}"
        lines.append(f"\n{title}: {counts}" if title else f"\n{counts}")
        prefix = f"{item.table.name}." if item.table.name else ""
        lines += [f"  {clean(prefix + change.field)}: {describe(change)}" for change in item.alarms]
        lines += [
            f"  {clean(prefix + change.field)}: {describe(change)}. Fine if you switched to it."
            for change in item.switches
        ]
        if item.shifts:
            shifts = [f"{clean(prefix + change.field)} ({describe(change)})" for change in item.shifts]
            lines.append(f"  Also changed: {shorten(shifts)}")
        if not item.alarms:
            nothing = "Nothing else" if item.switches or item.shifts else "Nothing"
            lines.append(f"  {nothing} changed by 30 points or more in {item.fields} field(s).")
        if item.new_fields:
            lines.append(
                f"  New since then, usually a change to your app: {shorten(list(map(clean, item.new_fields)))}"
            )
    if quiet:
        lines.append(f"\nNothing changed by 30 points or more in {tables(quiet)}")
    if compared and (few := [item for item in comparisons if not item.enough and item.before + item.after]):
        lines.append(f"\nFewer than {MIN_RECORDS} records on one side: {tables(few)}")
    if not compared:
        best = max(comparisons, key=lambda item: (min(item.before, item.after), item.before))
        if best.after:
            lines.append(
                f"{best.after} record(s) since then and {best.before} before, by {best.table.dated_by}. "
                f"A comparison needs at least {MIN_RECORDS} on each side."
            )
        else:
            lines.append(
                f"Nothing was saved since then, after {best.before} record(s) in the {WINDOW.days} days before, "
                f"by {best.table.dated_by}. Does the job still run, and is this copy up to date?"
            )
    elif any(item.alarms for item in compared):
        lines.append(
            "\nA new version of your app can do this too. Look at a few records from before and after that day."
        )
        if not chosen:
            lines.append(
                "If your model doesn't write that field, name the ones it writes with --field, or let your coding "
                "assistant map them: shiftlock map"
            )
    else:
        lines.append("\nshiftlock looks for fields that go empty and values that take over. It doesn't read the texts.")
    if skipped:
        lines.append(f"\nNot readable, so left out: {shorten(list(map(clean, skipped)))}")
    return "\n".join(lines)


def tables(items: list[Comparison]) -> str:
    names = [" ".join(filter(None, (item.table.files, item.table.name))) or "the file itself" for item in items]
    counts = [
        f"{clean(name)} ({item.before} before, {item.after} after)" for name, item in zip(names, items, strict=True)
    ]
    return shorten(counts)


def describe(change: Change) -> str:
    shares, value = f"in {change.before:.0%} -> {change.after:.0%}", cut(change.value)
    match change.kind:
        case Kind.EMPTY:
            return f"empty {shares}"
        case Kind.VALUE:
            return f"{value} {shares}"
        case _:
            return f"{change.kind} {shares}, such as {value}"


def cut(value: str) -> str:
    value = clean(value)
    return value if len(value) <= MAX_VALUE else value[:MAX_VALUE] + "..."
