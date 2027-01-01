"""What shiftlock says in plain text. The terminal and AI assistants get the same words."""

from datetime import date
from typing import Any

from shiftlock.ai_map import CheckedMap, OnError, Step
from shiftlock.command import shiftlock
from shiftlock.compare import Plan
from shiftlock.config import MAP_FILE
from shiftlock.estimate import UNKNOWN_COST
from shiftlock.health import MIN_RECORDS, WINDOW, Change, Comparison, Kind, full_name
from shiftlock.refused import CallsRead, Refused, refused_settings
from shiftlock.report import TITLE_AS_SENT, old_answers, render, title_with_fix
from shiftlock.retirements import load_retirements
from shiftlock.scan import Found, Scan, Status, is_for_chat
from shiftlock.security import API_KEY_VARIABLES, clean
from shiftlock.verdict import name_some

SCAN_HEADINGS = {
    Status.ENDED: "Already shut down (these calls fail)",
    Status.REROUTED: "Answered by another model, without an error",
    Status.ENDING: "Shutting down within {days} days",
    Status.LATER: "Shutting down in more than {days} days",
    Status.UNKNOWN: "On another host, which sets its own dates",
    Status.NOT_LISTED: "Not on the providers' shutdown lists (a current model, or a name that shiftlock doesn't know)",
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
            listed = f" (listed as {item.listed_as})" if item.listed_as and item.listed_as != item.model else ""
            lines.append(f"  {item.model}{host}{when}{left}{listed}{instead}")
            lines.append(f"    {shorten(item.places, places_shown)}")
    calls = refused_settings(result.calls, result.in_code)
    lines += refused_lines(calls.refused, places_shown)

    lines.append("")
    lines += calls_read(result, calls, places_shown)
    if not models:
        lines.append("This is no proof: a name that your code puts together while it runs can't be found.")
    if result.skipped:
        lines.append(f"Skipped (too large or not readable): {shorten(result.skipped)}")
    if result.other_types:
        types = [f"{suffix} {number}" for suffix, number in result.other_types.items()]
        lines.append(f"Not opened: {count(sum(result.other_types.values()), 'file')} of other types ({shorten(types)})")
    if result.env_files:
        lines.append(
            f"Skipped {result.env_files} .env file(s): shiftlock never opens them. Check the model names there."
        )

    checked = min(retirement.checked for retirement in load_retirements().values())
    lines.append(f"Dates are from the providers' own pages, checked on {checked}.")
    if (today - checked).days > LIST_IS_OLD_AFTER_DAYS:
        lines.append("That is a while ago: newer shutdowns may be missing. Update shiftlock.")
    to_test = [item.model for item in models if item.status in ACT_ON and item.provider in API_KEY_VARIABLES]
    if chat := next((model for model in to_test if is_for_chat(model)), None):
        lines.append(f"Next: {shiftlock('init')} --from {chat}")
    return "\n".join(lines)


def calls_read(result: Scan, calls: CallsRead, places_shown: int) -> list[str]:
    """What the lines above are based on. If nothing was read, silence would look as if all were well."""
    lines = []
    if calls.refused:
        lines.append(
            "This may not be everything: shiftlock doesn't see settings that come from another file or from a library "
            "such as LangChain."
        )
    elif calls.read:
        lines.append(f"Read the settings of {count(calls.read, 'call')}. None that the new model is known to refuse.")
    elif not calls.open and any(hit.provider in API_KEY_VARIABLES and is_for_chat(hit.model) for hit in result.in_code):
        lines.append(
            "No call found whose settings shiftlock can read. It knows OpenAI's Chat Completions and Anthropic's "
            "Messages, sent as a plain web request or by their libraries for Python, JavaScript, Go, PHP and Ruby."
        )
    if calls.open:
        where = shorten(calls.open, places_shown)
        number = count(len(calls.open), "call")
        lines.append(f"The code leaves the model, the host or some settings of {number} open: {where}")
    return lines


def refused_lines(refused: list[Refused], places_shown: int) -> list[str]:
    """New models that refuse the same lines share a heading."""
    by_model: dict[str, list[Refused]] = {}
    for item in refused:
        by_model.setdefault(item.model, []).append(item)
    models_with: dict[str, list[str]] = {}
    for model, items in by_model.items():
        parts = [f"  {item.setting}\n    {shorten(item.places, places_shown)}" for item in items]
        if fixes := dict.fromkeys(item.fix for item in items if item.fix):
            parts.append(f"  What helps: {', '.join(fixes)}")
        parts += dict.fromkeys(f"  No setting makes it accept {item.no_fix}" for item in items if item.no_fix)
        if sources := dict.fromkeys(item.source for item in items if item.source):
            parts.append(f"  Documented here: {', '.join(sources)}")
        models_with.setdefault("\n".join(parts), []).append(model)
    lines = []
    for text, models in models_with.items():
        names = " and ".join(filter(None, [", ".join(models[:-1]), models[-1]]))
        lines += [f"\nSettings in your calls that {names} refuse{'s' if len(models) == 1 else ''}:", text]
    return lines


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
        case Status.LATER:
            return f", ends on {model.date}"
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


def health_summary(comparisons: list[Comparison], models: list[str], left_out: list[str], chosen: bool) -> str:
    """What changed in the saved records around one day."""
    compared = [item for item in comparisons if item.enough]
    usual = bool(compared) and all(item.days_before == item.days_after == WINDOW.days for item in compared)
    because = f", the day on which {' and '.join(models)} ended" if models else ""
    before = f"The {WINDOW.days} days before" if usual else "Before"
    lines = [f"{before} and after {comparisons[0].since}{because}:"]
    quiet = [item for item in compared if item.is_quiet] if len(comparisons) > 1 else []
    for item in compared:
        if item not in quiet:
            lines += ["", *what_changed(item)]
    if quiet:
        lines.append(f"\nNothing went empty or took over in {tables(quiet)}")
    alarms = [(item.table.files, full_name(item.table, change.field)) for item in compared for change in item.alarms]
    few = [
        item
        for item in comparisons
        if not item.enough and item.before + item.after
        # An alarm can say already that this list went empty, or the object that holds it.
        if not any(files == item.table.files and f"{item.table.name}.".startswith(f"{name}.") for files, name in alarms)
    ]
    if compared and few:
        lines.append(f"\nFewer than {MIN_RECORDS} records on one side: {tables(few)}")
    if not compared:
        best = max(comparisons, key=lambda item: (min(item.before, item.after), item.before))
        if best.after:
            lines.append(
                f"{best.after} record(s) since then and {best.before} before, by {best.table.dated_by}. "
                f"A comparison needs at least {MIN_RECORDS} on each side, within a year."
            )
        else:
            nothing, question = "Nothing", "Does the job still run, and is this copy up to date?"
            if best.repeats:
                nothing, question = "Nothing new", "Does the AI step still run?"
            lines.append(
                f"{nothing} was saved since then, after {best.before} record(s) in the {best.days_before} days before, "
                f"by {best.table.dated_by}. {question}"
            )
        lines += [line.strip() for line in missing(best)]
    elif any(item.alarms for item in compared):
        lines.append(
            "\nA new version of your app can do this too. Look at a few records from before and after that day."
        )
        if not chosen:
            lines.append(
                "If your model doesn't write that field, name the ones it writes with --field, or let your coding "
                f"assistant map them: {shiftlock('map')}"
            )
    else:
        lines.append(
            "\nshiftlock looks for fields that go empty and values that take over, by 30 points or more. "
            "It doesn't read the texts."
        )
    if left_out:
        lines.append(f"\nLeft out: {shorten(list(map(clean, left_out)))}")
    return "\n".join(lines)


def what_changed(item: Comparison) -> list[str]:
    """In one kind of records."""
    prefix = f"{item.table.name}." if item.table.name else ""
    named = [(clean(prefix + change.field), change) for change in item.alarms]
    lines = [f"  {name}: {describe(change)}" for name, change in named]
    named = [(clean(prefix + change.field), change) for change in item.switches]
    lines += [f"  {name}: {describe(change)}. Fine if you switched to it." for name, change in named]
    for title, changes in (("Also changed", item.shifts), ("Too few records to be sure", item.unsure)):
        if changes:
            shown = [f"{clean(prefix + change.field)} ({describe(change)})" for change in changes]
            lines.append(f"  {title}: {shorten(shown)}")
    if item.fields and not item.alarms:
        nothing = "Nothing else" if lines else "Nothing"
        lines.append(f"  {nothing} went empty or took over in {item.fields} field(s).")
    if item.dates:
        names = shorten([clean(prefix + name) for name in item.dates])
        lines.append(
            f"  {names} hold{'s' if len(item.dates) == 1 else ''} dates. Only missing ones would have been noticed."
        )
    elif not item.fields:
        lines.append("  Nothing to compare: every field is empty or holds a date.")
    if item.new_fields:
        lines.append(f"  New since then, usually a change to your app: {shorten(list(map(clean, item.new_fields)))}")

    days = [f"in the {number} days " for number in (item.days_before, item.days_after)]
    if item.days_before == item.days_after == WINDOW.days:
        days = ["", ""]
    counts = f"{item.before} records {days[0]}before and {item.after} {days[1]}after, up to {item.last}"
    counts += f", by {item.table.dated_by}"
    title = clean(" ".join(filter(None, (item.table.files, item.table.name))))
    return [f"{title}: {counts}" if title else counts, *lines, *missing(item)]


def missing(item: Comparison) -> list[str]:
    lines = []
    if item.table.undated:
        lines.append(f"  {item.table.undated} record(s) have no date, so they were left out.")
    if item.repeats:
        copies = f"{item.repeats} more since then had been saved on an earlier day{item.same}"
        lines.append(f"  {copies}, so they were left out.")
    if twice := sum(day >= item.since for day in item.table.copies):
        lines.append(f"  {twice} more since then stand in an earlier file too, so each counts once.")
    if item.too_much_left_out:
        lines.append("  This is no all-clear: a break could be in the records that were left out.")
    if item.has_far_fewer and item.per_day:
        before, after = item.per_day
        unit, times = ("day", 1) if before >= 1 else ("month", 30)
        was, now = (f"{number * times:,.{0 if number * times >= 10 else 1}f}" for number in (before, after))
        lines.append(
            f"  Only {now} records a {unit} since then, before that {was}. "
            "Does your app skip answers that it can't read?"
        )
    return lines


def tables(items: list[Comparison]) -> str:
    shown = []
    for item in items:
        name = clean(" ".join(filter(None, (item.table.files, item.table.name)))) or "the file itself"
        undated = f", {item.table.undated} without a date" if item.table.undated else ""
        repeats = f", {item.repeats} old ones saved again" if item.repeats else ""
        shown.append(f"{name} ({item.before} before, {item.after} after{undated}{repeats})")
    return shorten(shown)


def describe(change: Change) -> str:
    shares, value = f"in {change.before:.0%} -> {change.after:.0%}", cut(change.value)
    match change.kind:
        case Kind.EMPTY if not change.value:
            return f"empty {shares}"
        case Kind.VALUE:
            return f"{value} {shares}"
        case _:
            return f"{change.kind} {shares}, such as {value}"


def cut(value: str) -> str:
    value = clean(value)
    return value if len(value) <= MAX_VALUE else value[:MAX_VALUE] + "..."
