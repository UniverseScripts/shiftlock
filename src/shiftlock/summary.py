"""What shiftlock says in plain text. The terminal and AI assistants get the same words."""

from datetime import date
from typing import Any

from shiftlock.compare import Plan
from shiftlock.health import MIN_RECORDS, WINDOW, Change, Comparison, Kind
from shiftlock.report import TITLE_AS_SENT, old_answers, title_with_fix
from shiftlock.retirements import load_retirements
from shiftlock.scan import Found, Scan, Status
from shiftlock.security import API_KEY_VARIABLES

SCAN_HEADINGS = {
    Status.ENDED: "Already shut down (these calls fail)",
    Status.REROUTED: "Answered by another model, without an error",
    Status.ENDING: "Shutting down within {days} days",
    Status.UNKNOWN: "On another host, which sets its own dates",
    Status.OK: "No announced shutdown within {days} days",
}
ACT_ON = {Status.ENDED, Status.REROUTED, Status.ENDING}
NAMES_SHOWN = 5
LIST_IS_OLD_AFTER_DAYS = 60
MAX_VALUE = 40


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


def estimate_summary(plan: Plan) -> str:
    estimate = plan.estimate
    cost = "unknown (no price data for {})".format(", ".join(estimate.unpriced_models))
    if estimate.max_cost_usd is not None:
        cost = f"${estimate.max_cost_usd:.4f}"
    count, model = plan.saved_answers, plan.config.baseline.model
    saved = f"{count} answer(s) from {model} are saved already and cost nothing\n" if count else ""
    return (
        f"{len(plan.cases)} case(s), {estimate.calls} call(s)\n{saved}"
        f"~{estimate.input_tokens:,} input tokens, up to {estimate.max_output_tokens:,} output tokens\n"
        f"Worst-case cost: {cost}"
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
    if decision["cost_cap_reached"]:
        lines.append("Stopped early: the cost limit was reached, so not every request was tested.")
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
            lines.append("If your model doesn't write that field, name the ones it writes with --field.")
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


def clean(text: str) -> str:
    """Saved text can hold control characters that would change what the terminal shows."""
    return "".join(character if character.isprintable() else "?" for character in text)
