import errno
import io
import json
import logging
import os
import re
import secrets
import shutil
import sys
import traceback
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, TextIO

import typer

from shiftlock.ai_map import HOW_TO, check_map, load_map
from shiftlock.answers import ANSWERS, is_answer, logged_answer, stand_ins
from shiftlock.assistant import assistant_server
from shiftlock.command import shiftlock
from shiftlock.compare import ask, compare, make_plan, plan_to_save
from shiftlock.config import CONFIG_FILE, MAP_FILE, TEMPLATE, load_config
from shiftlock.domain import Decision, is_rejection
from shiftlock.errors import ConfigError, ExitCode, ShiftlockError, StoppedError, SuiteImportError
from shiftlock.github import last_runs
from shiftlock.health import compare_records, days_of_change, field_names, is_wanted
from shiftlock.importers.openai_jsonl import import_openai_jsonl
from shiftlock.joblog import is_pack, read_log
from shiftlock.log_summary import log_summary, logs_exit_code, runs_exit_code, runs_summary
from shiftlock.mcp import serve_stdio
from shiftlock.refused import refused_settings
from shiftlock.report import load_decision
from shiftlock.retirements import replacements
from shiftlock.runner import Progress
from shiftlock.saved_data import read_tables
from shiftlock.scan import find_models, provider_for, scan_path
from shiftlock.security import (
    API_KEY_VARIABLES,
    WORKSPACE,
    clean,
    clean_lines,
    configure_logging,
    ensure_workspace,
    redact,
    write_private_file,
)
from shiftlock.suite import save_suite, untested_settings, without_copies
from shiftlock.summary import (
    ACT_ON,
    decision_summary,
    estimate_summary,
    health_summary,
    map_picture,
    map_summary,
    scan_summary,
    shorten,
)
from shiftlock.verdict import name_some
from shiftlock.words import count, listed

app = typer.Typer(
    help="Check whether your own prompts still work before you switch LLM models.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
debug_enabled = False

DECISION_EXIT_CODES = {
    Decision.GO: ExitCode.GO,
    Decision.NO_GO: ExitCode.NO_GO,
    Decision.CONDITIONAL: ExitCode.CONDITIONAL,
    Decision.INCONCLUSIVE: ExitCode.INCONCLUSIVE,
}
ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="Path to shiftlock.yaml. The paths in it count from the current folder.")
]


def wrapped(line: str, width: int) -> str:
    """Ends each row between two words, because a terminal ends it in the middle of one. `Code` stays in one piece."""
    if len(line) <= width:
        return line
    indent = " " * (len(line) - len(line.lstrip(" -")))
    rows = [""]
    for piece in re.findall(r"\s*(?:`[^`]*`\S*|\S+)", line):
        fits = len(indent + piece.strip()) <= width
        for part in [piece] if fits else re.findall(r"\s*\S+", piece):
            if rows[-1].strip(" -") and len(rows[-1] + part) > width:
                rows.append(indent + part.lstrip())
            else:
                rows[-1] += part
    return "\n".join(rows)


def say(text: str = "", err: bool = False) -> None:
    """Names, paths and error texts come from files and providers, so they must not steer the terminal."""
    lines = clean_lines(text).split("\n")
    if (sys.stderr if err else sys.stdout).isatty():
        lines = [wrapped(line, shutil.get_terminal_size().columns - 1) for line in lines]
    typer.echo("\n".join(lines), err=err)


def agreed(question: str, option: str) -> bool:
    try:
        return typer.confirm(clean(question))
    except typer.Abort:  # Ctrl+C, or nobody is there, as in a CI job
        say(err=True)
        raise StoppedError(f"nobody answered, so nothing was done. Where nobody can, use {option}.") from None


def can_count() -> bool:
    """A bar that moves is for people who watch. In a log file it is noise, and --verbose reports each call itself."""
    return sys.stderr.isatty() and not logging.getLogger().isEnabledFor(logging.INFO)


@contextmanager
def counted(calls: int, label: str = "Asking the models") -> Iterator[Progress]:
    """Counts the calls in the terminal: a run can need minutes, and people stop a program that says nothing."""
    if not can_count():
        yield Progress()
        return
    with typer.progressbar(length=calls, label=label, show_pos=True, file=sys.stderr) as bar:
        yield Progress(tell=lambda: bar.update(1))


class PersonalData(StrEnum):
    ASK = "ask"
    KEEP = "keep"
    DROP = "drop"


@app.callback()
def options(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show progress logs.")] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Show debug logs and redacted tracebacks.")] = False,
) -> None:
    global debug_enabled
    debug_enabled = debug
    configure_logging(verbose, debug)


@app.command()
def scan(
    path: Annotated[Path, typer.Argument(exists=True, help="Project folder or file.")] = Path(),
    days: Annotated[int, typer.Option(min=1, help="How far ahead to look for shutdowns.")] = 90,
    as_json: Annotated[bool, typer.Option("--json", help="Print one JSON report instead.")] = False,
) -> None:
    """Find the AI models in your code, their shutdown dates and settings that the new model refuses. No API calls."""
    today = date.today()
    result = scan_path(path)
    models = find_models(result.hits, today, days)
    if as_json:
        calls = refused_settings(result.calls, result.in_code)
        report = {
            "today": today.isoformat(),
            "days": days,
            "files": result.files,
            "env_files": result.env_files,
            "skipped": result.skipped,
            "other_types": result.other_types,
            "models": [item.to_json() for item in models],
            "refused_settings": [item.to_json() for item in calls.refused],
            "calls": {"read": calls.read, "open": calls.open},
        }
        typer.echo(json.dumps(report, indent=2))
    else:
        say(scan_summary(result, models, today, days))
    raise typer.Exit(ExitCode.NO_GO if any(item.status in ACT_ON for item in models) else ExitCode.GO)


@app.command("map")
def map_steps() -> None:
    """Show what depends on your AI models. Your coding assistant writes the map; this checks it against the code."""
    if not MAP_FILE.exists():
        say(f"There is no {MAP_FILE} here yet. Give your coding assistant these instructions:\n")
        typer.echo(HOW_TO)  # not with say(): it holds code, whose lines must stay as they are
        raise typer.Exit(ExitCode.INCONCLUSIVE)
    checked = check_map(load_map(), Path())
    say(map_summary(checked))
    if checked.problems:
        raise typer.Exit(ExitCode.NO_GO)
    picture = WORKSPACE / "map.html"
    write_private_file(picture, map_picture(checked))
    say(f"Picture: {picture}")


@app.command()
def health(
    data: Annotated[
        Path | None,
        typer.Argument(exists=True, help="What your app saved: a JSON, JSONL, CSV or TSV file, or a folder."),
    ] = None,
    log: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Or the log of one run: a text file, or the zip from GitHub."),
    ] = None,
    github: Annotated[
        str | None,
        typer.Option(metavar="OWNER/REPOSITORY", help="Or the last run of each GitHub Actions workflow. Needs gh."),
    ] = None,
    since: Annotated[
        datetime | None, typer.Option(formats=["%Y-%m-%d"], help="The day on which the model changed.")
    ] = None,
    model: Annotated[str | None, typer.Option(help="The old model. The day of its shutdown counts.")] = None,
    fields: Annotated[
        list[str] | None,
        typer.Option(
            "--field", help="Compare only this field, list or object that your model writes. Can be repeated."
        ),
    ] = None,
    date_field: Annotated[str | None, typer.Option(help="The field with the day on which a record was saved.")] = None,
) -> None:
    """Did an AI step break without an error? Looks at what your app saved around the day on which its model ended,
    or at what its log says."""
    if [data, log, github].count(None) != 2:
        raise ConfigError("name one of these: what your app saved, the log of a run (--log) or a repository (--github)")
    if data is None:
        if since or model or fields or date_field:
            raise ConfigError("--since, --model, --field and --date-field are for saved data, not for a log")
        health_of_jobs(log, github)
        return
    days = {since.date(): [model] if model else []} if since else days_of_change(model, Path())
    tables, left_out = read_tables(data, date_field)
    names = {name for table in tables for name in field_names(table)}
    for wanted in fields or []:
        if not any(is_wanted(name, [wanted]) for name in names):
            raise ConfigError(f"no field {wanted} in {data}. It has {shorten(sorted(names), 20)}")
    if not fields and MAP_FILE.exists():
        on_the_map = load_map().saved_names()
        fields = [wanted for wanted in on_the_map if any(is_wanted(name, [wanted]) for name in names)]
        if fields:
            say(f"Compared only the fields on your map: {', '.join(fields)}")
            if not_saved := [wanted for wanted in on_the_map if wanted not in fields]:
                say(f"On your map, but not in this data: {', '.join(not_saved)}")
        else:
            say("None of the fields on your map is in this data, so all of its fields were compared.")
        say()
    tables = [table for table in tables if any(is_wanted(name, fields or []) for name in field_names(table))]
    comparisons = {day: [compare_records(table, day, fields or []) for table in tables] for day in days}
    say("\n\n".join(health_summary(comparisons[day], models, left_out, bool(fields)) for day, models in days.items()))
    everything = [item for group in comparisons.values() for item in group]
    if any(item.alarms for item in everything):
        raise typer.Exit(ExitCode.NO_GO)
    in_doubt = any(item.unsure or item.too_much_left_out or item.has_far_fewer for item in everything)
    compared = any(item.fields for item in everything)
    raise typer.Exit(ExitCode.GO if compared and not in_doubt else ExitCode.INCONCLUSIVE)


def health_of_jobs(log: Path | None, repository: str | None) -> None:
    if log:
        report = read_log(log)
        say(log_summary(log.name, report, is_text=not is_pack(log)))
        raise typer.Exit(logs_exit_code({report.state}))
    say(f"Reading the last runs of {repository} on GitHub. This can take half a minute.", err=True)
    runs = last_runs(repository or "")
    say(runs_summary(runs))
    raise typer.Exit(runs_exit_code(runs))


@app.command()
def init(
    old: Annotated[str | None, typer.Option("--from", help="The model you use now.")] = None,
    new: Annotated[str | None, typer.Option("--to", help="The model to switch to.")] = None,
) -> None:
    """Create shiftlock.yaml and the private .shiftlock workspace."""
    others: list[str] = []
    if old and not new and (named := replacements(old)):
        new, *others = named
    template = TEMPLATE
    for placeholder, model in (("replace-with-current-model-id", old), ("replace-with-replacement-model-id", new)):
        if model:
            provider = provider_for(model)
            if provider not in API_KEY_VARIABLES:
                raise ConfigError(f"shiftlock can't call {model}: it supports OpenAI and Anthropic models")
            template = template.replace(
                f"  provider: anthropic\n  model: {placeholder}", f"  provider: {provider}\n  model: {model}"
            )
    ensure_workspace()
    if CONFIG_FILE.exists():
        say(f"{CONFIG_FILE} already exists; left unchanged.")
        return
    CONFIG_FILE.write_text(template, encoding="utf-8")
    if old and new:
        say(f"Created {CONFIG_FILE}: {old} -> {new}")
        for other in others:
            say(f"The provider also names {other}. To test that one, write it under `new` in {CONFIG_FILE}.")
        say(f"Next: {shiftlock('import')} <your logged requests>.jsonl")
    else:
        missing = listed(f"the {side}" for side, model in (("old", old), ("new", new)) if not model)
        say(f"Created {CONFIG_FILE}. Write {missing} model into it next.")


@app.command("import")
def import_suite(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="OpenAI chat-completions JSONL.")],
    answers: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="The Batch API's result file for these requests.")
    ] = None,
    name: Annotated[str, typer.Option(help="Suite name.")] = "default",
    personal_data: Annotated[
        PersonalData, typer.Option(help="What to do with cases that look like they contain personal data.")
    ] = PersonalData.ASK,
) -> None:
    """Import test cases from a Batch-API or fine-tuning JSONL file. Nothing leaves your machine."""
    result = import_openai_jsonl(file, answers)
    for issue in result.issues:
        say(f"skipped {issue}", err=True)
    if not result.cases:
        raise SuiteImportError(f"no valid requests in {file}")
    models = Counter(case.logged_models[0] for case in result.cases if case.logged_models)
    read, result.cases = len(result.cases), without_copies(result.cases)
    copies = read - len(result.cases)
    cases = result.cases
    if result.flagged:
        names = name_some([case.id for case in result.flagged])
        keep = personal_data is PersonalData.KEEP or (
            personal_data is PersonalData.ASK
            and agreed(
                f"There seem to be emails or phone numbers in {count(len(result.flagged), 'request')}: {names}. "
                "Import anyway?",
                "--personal-data keep or --personal-data drop",
            )
        )
        if not keep:
            cases = [case for case in cases if not case.has_personal_data]
    if not cases:
        raise SuiteImportError(
            f"nothing is left to import: every request in {file} seems to hold emails or phone numbers. "
            "`--personal-data keep` imports them anyway."
        )
    path = save_suite(cases, name)
    dropped = len(result.cases) - len(cases)
    notes = [f"{count(len(result.issues), 'line')} skipped"] if result.issues else []
    notes += [f"{dropped} left out because of emails or phone numbers"] if dropped else []
    say(f"Imported {count(len(cases), 'request')} to {path}{f' ({", ".join(notes)})' if notes else ''}.")
    if copies:
        noun = "copy" if copies == 1 else "copies"
        say(f"  - {copies} {noun} of a request left out: asking the same twice costs more and proves nothing more")
    if models:
        named = ", ".join(f"{model} ({number})" for model, number in models.most_common())
        say(f"Models in the file: {named}.")
    if answered := sum(logged_answer(case) is not None for case in cases):
        say(f"Answers in the file: {answered}. They count as the old model's once it is shut down.")
    if unreadable := result.unreadable_answers:
        lost = (
            f"{count(len(unreadable), 'answer')} couldn't be read and {'counts' if len(unreadable) == 1 else 'count'}"
        )
        say(f"  - {lost} as missing. The first: {unreadable[0]}")
    for note in result.notes + untested_settings(cases):
        say(f"  - {note}")
    if name == "default" and CONFIG_FILE.exists():
        say(f"Next: {shiftlock('run')}")


@app.command()
def estimate(config_path: ConfigOption = CONFIG_FILE) -> None:
    """Estimate calls, tokens and worst-case cost without calling any API."""
    say(estimate_summary(make_plan(load_config(config_path))))


@app.command()
def save(
    config_path: ConfigOption = CONFIG_FILE,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the cost confirmation.")] = False,
) -> None:
    """Save the old model's answers now, so that you can still compare after its shutdown."""
    config = load_config(config_path)
    plan, model = plan_to_save(config), config.baseline.model
    if plan.old_is_gone and plan.saved_answers < len(plan.known):
        say(f"{model} is shut down, so it can't answer any more. Saved earlier: {count(plan.saved_answers, 'answer')}.")
        raise typer.Exit(ExitCode.INCONCLUSIVE)
    if not plan.calls:
        say(f"All answers from {model} are already saved in {ANSWERS}.")
        return
    plan.require_prices()
    say(estimate_summary(plan))
    if not yes and not agreed(f"Ask {model} now? This calls the provider API with your key", "--yes"):
        say("Nothing was sent.")
        raise typer.Exit(ExitCode.STOPPED)

    with counted(len(plan.calls)) as progress:
        outcome = ask(plan, progress)
    in_total = plan_to_save(config).saved_answers
    refused = [result.completion for result in outcome.results if is_rejection(result.completion)]
    left = len(plan.calls) + plan.saved_answers - in_total - len(refused)
    say(f"Saved {count(in_total - plan.saved_answers, 'answer')} from {model} in {ANSWERS}.")
    for note in stand_ins(outcome.results):
        say(note)
    if refused:
        say(f"{model} refused {count(len(refused), 'call')}: {refused[0].error}")
    if left:
        cases = {call.case.id: call.case for call in plan.calls}
        given = [(cases[result.case_id], result.completion) for result in outcome.results]
        incomplete = [completion for case, completion in given if not is_answer(case, completion)]
        why = outcome.shut_down or outcome.stopped
        why = why or next((item.error or "cut off at the token limit" for item in incomplete), "no answer")
        say(f"{count(left, 'answer')} missing: {why}")
    if left or not in_total:
        raise typer.Exit(ExitCode.COST_CAP if outcome.cost_cap_reached else ExitCode.INCONCLUSIVE)
    say("Keep that folder: after the shutdown nobody can make it again.")


def verdicts_in(names: str) -> set[Decision]:
    try:
        return {Decision(name.strip()) for name in names.split(",") if name.strip()}
    except ValueError:
        known = ", ".join(decision for decision in DECISION_EXIT_CODES if decision is not Decision.GO)
        raise ConfigError(f"--fail-on takes one or more of {known}, not {names!r}") from None


@app.command()
def run(
    config_path: ConfigOption = CONFIG_FILE,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the cost confirmation.")] = False,
    fail_on: Annotated[
        str, typer.Option(help="Comma-separated verdicts that return a non-zero exit code.")
    ] = "no-go,conditional,inconclusive",
) -> None:
    """Run the suite on both models, score the outputs and write a report."""
    failing = verdicts_in(fail_on)
    plan = make_plan(load_config(config_path))
    plan.require_prices()
    say(estimate_summary(plan))
    if not yes and not agreed("Run now? This calls the provider APIs with your keys", "--yes"):
        say("Nothing was sent.")
        raise typer.Exit(ExitCode.STOPPED)

    with counted(len(plan.calls)) as progress:
        result = compare(plan, progress)
    say("")
    say(decision_summary(load_decision(result.run_id)[1]))
    say(f"Report: {result.report}")

    if result.cost_cap_reached and result.decision is not Decision.NO_GO:
        raise typer.Exit(ExitCode.COST_CAP)
    raise typer.Exit(DECISION_EXIT_CODES[result.decision] if result.decision in failing else ExitCode.GO)


@app.command()
def report(run_id: Annotated[str | None, typer.Argument(help="Run ID; defaults to the latest run.")] = None) -> None:
    """Show the verdict of a previous run."""
    try:
        found_id, decision = load_decision(run_id)
    except (FileNotFoundError, OSError) as error:
        raise ConfigError(str(error)) from error
    say(decision_summary(decision, f"Run {found_id}"))
    say(f"Report: .shiftlock/runs/{found_id}/report.html")


@app.command()
def mcp(
    project: Annotated[
        Path,
        typer.Option(
            envvar="CLAUDE_PROJECT_DIR",
            exists=True,
            file_okay=False,
            help="Your project's folder, if the assistant starts elsewhere.",
        ),
    ] = Path(),
) -> None:
    """Let an AI assistant use shiftlock. The assistant starts this command itself."""
    os.chdir(project)
    if sys.stdin.isatty():
        say('Waiting for an AI assistant. See "Use it from your AI assistant" in the README.', err=True)
    serve_stdio(assistant_server())


def main() -> None:
    run_app(app)


def is_closed(pipe: TextIO) -> bool:
    """As in `shiftlock scan | head`, which stops reading after ten lines."""
    try:
        os.write(pipe.fileno(), b"\n")
    except OSError as error:
        if error.errno in (errno.EPIPE, errno.EINVAL):  # Linux and macOS, Windows
            os.dup2(os.open(os.devnull, os.O_WRONLY), pipe.fileno())  # Python writes the rest when it ends
            return True
    return False


def run_app(app: typer.Typer) -> None:
    """Ends with one of our exit codes and a message without secrets, whatever happens."""
    stdout = sys.stdout
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # on Windows, a pipe gets an old code page that lacks most letters
            stream.reconfigure(encoding="utf-8")
    try:
        code = app(standalone_mode=False)
        stdout.flush()
    except typer.TyperException as error:  # a wrong option or value, which would end with 2, our "conditional"
        if message := error.format_message():
            say(f"error: {redact(message)}", err=True)
        raise SystemExit(ExitCode.CONFIG_ERROR) from None
    except ShiftlockError as error:
        say(f"error: {redact(str(error))}", err=True)
        raise SystemExit(error.exit_code) from None
    except SystemExit:
        if sys.stdout is not stdout and is_closed(stdout):  # Typer would end with 1, our "no-go"
            raise SystemExit(ExitCode.STOPPED) from None
        raise
    except Exception as error:
        if isinstance(error, OSError) and is_closed(stdout):
            raise SystemExit(ExitCode.STOPPED) from None
        error_id = secrets.token_hex(4)
        say(f"unexpected error [{error_id}]: {type(error).__name__}: {redact(str(error))[:300]}", err=True)
        if debug_enabled:
            say(redact(traceback.format_exc()), err=True)
        raise SystemExit(ExitCode.UNEXPECTED_ERROR) from None
    raise SystemExit(code)
