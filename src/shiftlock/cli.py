import asyncio
import json
import secrets
import traceback
from collections.abc import Iterable
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from shiftlock.checks import evaluate_all
from shiftlock.config import CONFIG_FILE, TEMPLATE, Config, load_config
from shiftlock.domain import CaseResult, CheckResult, Decision, Role, TestCase, Verdict
from shiftlock.errors import ConfigError, ExitCode, ShiftlockError, SuiteImportError
from shiftlock.estimate import estimate_run
from shiftlock.fix import apply_fix_to_suite, suggest_fix
from shiftlock.importers.openai_jsonl import import_openai_jsonl
from shiftlock.pricing import PriceTable, load_prices
from shiftlock.providers import create_provider
from shiftlock.providers.base import Provider
from shiftlock.report import TITLE_AS_SENT, load_decision, new_run_id, title_with_fix, write_run
from shiftlock.retirements import load_retirements, replacements
from shiftlock.runner import run_suite
from shiftlock.scan import Found, Scan, Status, find_models, provider_for, scan_path
from shiftlock.security import API_KEY_VARIABLES, configure_logging, ensure_workspace, redact
from shiftlock.suite import load_suite, save_suite, untested_settings
from shiftlock.verdict import decide, rejection_errors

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
ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Path to shiftlock.yaml.")]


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
    """Find the AI models in your code and their shutdown dates. Makes no API calls."""
    today = date.today()
    result = scan_path(path)
    models = find_models(result.hits, today, days)
    if as_json:
        report = {
            "today": today.isoformat(),
            "days": days,
            "files": result.files,
            "env_files": result.env_files,
            "skipped": result.skipped,
            "models": [item.to_json() for item in models],
        }
        typer.echo(json.dumps(report, indent=2))
    else:
        print_scan(result, models, today, days)
    raise typer.Exit(ExitCode.NO_GO if any(item.status in ACT_ON for item in models) else ExitCode.GO)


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


def shorten(names: list[str]) -> str:
    more = len(names) - NAMES_SHOWN
    return ", ".join(names[:NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")


def print_scan(result: Scan, models: list[Found], today: date, days: int) -> None:
    typer.echo(f"Scanned {result.files} file(s): {len(models)} AI model(s) found")
    for status, heading in SCAN_HEADINGS.items():
        group = [item for item in models if item.status is status]
        if group:
            typer.echo(f"\n{heading.format(days=days)}:")
        for item in group:
            when = f"  {item.date}" if item.date else ""
            left = f" ({item.days_left} days left)" if status is Status.ENDING else ""
            instead = f"  ->  {item.replacement}" if item.replacement else ""
            host = f" on {item.provider}" if status is Status.UNKNOWN else ""
            typer.echo(f"  {item.model}{host}{when}{left}{instead}")
            typer.echo(f"    {shorten(item.places)}")

    typer.echo("")
    if result.skipped:
        typer.echo(f"Skipped (too large or not readable): {shorten(result.skipped)}")
    if result.env_files:
        typer.echo(f"Skipped {result.env_files} .env file(s): shiftlock never opens them. Check the model names there.")
    checked = min(retirement.checked for retirement in load_retirements().values())
    typer.echo(f"Dates are from the providers' own pages, checked on {checked}.")
    if (today - checked).days > LIST_IS_OLD_AFTER_DAYS:
        typer.echo("That is a while ago: newer shutdowns may be missing. Update shiftlock.")
    to_test = next((item for item in models if item.status in ACT_ON and item.provider in API_KEY_VARIABLES), None)
    if to_test:
        typer.echo(f"Next: shiftlock init --from {to_test.model}")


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
        typer.echo(f"{CONFIG_FILE} already exists; left unchanged.")
        return
    CONFIG_FILE.write_text(template, encoding="utf-8")
    if old and new:
        typer.echo(f"Created {CONFIG_FILE}: {old} -> {new}")
        for other in others:
            typer.echo(f"The provider also names {other}. To test that one, make it the candidate in {CONFIG_FILE}.")
        typer.echo("Next: shiftlock import <your logged requests>.jsonl")
    else:
        missing = " and ".join(side for side, model in (("baseline", old), ("candidate", new)) if not model)
        typer.echo(f"Created {CONFIG_FILE}. Set the {missing} model ID next.")


@app.command("import")
def import_suite(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="OpenAI chat-completions JSONL.")],
    name: Annotated[str, typer.Option(help="Suite name.")] = "default",
    personal_data: Annotated[
        PersonalData, typer.Option(help="What to do with cases that look like they contain personal data.")
    ] = PersonalData.ASK,
) -> None:
    """Import test cases from a Batch-API or fine-tuning JSONL file. Nothing leaves your machine."""
    result = import_openai_jsonl(file)
    for issue in result.issues:
        typer.echo(f"skipped {issue}", err=True)
    if not result.cases:
        raise SuiteImportError(f"no valid cases in {file}")
    cases = result.cases
    if result.flagged:
        keep = personal_data is PersonalData.KEEP or (
            personal_data is PersonalData.ASK
            and typer.confirm(
                f"{len(result.flagged)} case(s) look like they contain emails or phone numbers. Keep them?"
            )
        )
        if not keep:
            cases = [case for case in cases if not case.has_personal_data]
    ensure_workspace()
    path = save_suite(cases, name)
    typer.echo(f"Imported {len(cases)} case(s) to {path} ({len(result.issues)} skipped).")
    for note in untested_settings(cases):
        typer.echo(f"  - {note}")


@app.command()
def estimate(config_path: ConfigOption = CONFIG_FILE) -> None:
    """Estimate calls, tokens and worst-case cost without calling any API."""
    config = load_config(config_path)
    cases = load_suite(config.suite)
    if config.fix:
        apply_fix_to_suite(cases, config.fix)
    print_estimate(config, cases, load_prices(config.prices))


def print_estimate(config: Config, cases: list[TestCase], prices: PriceTable) -> None:
    result = estimate_run(cases, config, prices)
    typer.echo(f"{len(cases)} case(s), {result.calls} call(s)")
    typer.echo(f"~{result.input_tokens:,} input tokens, up to {result.max_output_tokens:,} output tokens")
    if result.max_cost_usd is None:
        typer.echo(f"Worst-case cost: unknown (no price data for {', '.join(result.unpriced_models)})")
    else:
        typer.echo(f"Worst-case cost: ${result.max_cost_usd:.4f}")


@app.command()
def run(
    config_path: ConfigOption = CONFIG_FILE,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the cost confirmation.")] = False,
    fail_on: Annotated[
        str, typer.Option(help="Comma-separated verdicts that return a non-zero exit code.")
    ] = "no-go,conditional,inconclusive",
) -> None:
    """Run the suite on both models, score the outputs and write a report."""
    config = load_config(config_path)
    cases = load_suite(config.suite)
    fixed_cases = apply_fix_to_suite(cases, config.fix) if config.fix else []
    prices = load_prices(config.prices)
    failing = {Decision(value.strip()) for value in fail_on.split(",") if value.strip()}
    unpriced = estimate_run(cases, config, prices).unpriced_models
    if config.max_cost_usd is not None and unpriced:
        raise ConfigError(f"max_cost_usd needs prices for {', '.join(unpriced)}; add them under `prices:`")

    print_estimate(config, cases, prices)
    if not yes and not typer.confirm("Run now? This calls the provider APIs with your keys"):
        raise typer.Exit(ExitCode.GO)

    providers: dict[str, Provider] = {}
    for target in (config.baseline, config.candidate):
        providers.setdefault(target.provider, create_provider(target.provider))
    by_role = {Role.BASELINE: providers[config.baseline.provider], Role.CANDIDATE: providers[config.candidate.provider]}

    if config.fix:
        candidate = by_role[Role.CANDIDATE_WITH_FIX] = by_role[Role.CANDIDATE]
        unsent = {name for case in fixed_cases for name in candidate.unsent_settings(case)} & config.fix.set.keys()
        if unsent:
            raise ConfigError(f"fix: shiftlock can't send {', '.join(sorted(unsent))} to {config.candidate.provider}")

    outcome = asyncio.run(run_suite(cases, config, by_role, prices))
    as_sent = [result for result in outcome.results if result.role is not Role.CANDIDATE_WITH_FIX]
    check_results, verdict = judge(cases, as_sent, config, providers.values())
    checks_with_fix, verdict_with_fix = None, None
    if config.fix:
        checks_with_fix, verdict_with_fix = judge(
            fixed_cases, with_fix_as_candidate(outcome.results), config, providers.values()
        )
        checks_with_fix = [
            check.model_copy(update={"role": Role.CANDIDATE_WITH_FIX}) if check.role is Role.CANDIDATE else check
            for check in checks_with_fix
        ]
        errors = rejection_errors(with_fix_as_candidate(outcome.results))
        if suggestion := suggest_fix(config.candidate.model, errors, fixed_cases, config.fix):
            verdict_with_fix.reasons.append(str(suggestion))
    elif suggestion := suggest_fix(config.candidate.model, rejection_errors(as_sent), cases):
        verdict.reasons.append(str(suggestion))
    directory = write_run(
        new_run_id(),
        config,
        outcome.results,
        check_results,
        verdict,
        outcome.cost_cap_reached,
        checks_with_fix,
        verdict_with_fix,
    )

    typer.echo("")
    print_verdicts(load_decision(directory.name)[1], "Verdict")
    if outcome.cost_cap_reached:
        typer.echo(f"  - stopped early: max_cost_usd ${config.max_cost_usd} reached")
    typer.echo(f"Report: {directory / 'report.html'}")

    if outcome.cost_cap_reached and verdict.decision is not Decision.NO_GO:
        raise typer.Exit(ExitCode.COST_CAP)
    raise typer.Exit(DECISION_EXIT_CODES[verdict.decision] if verdict.decision in failing else ExitCode.GO)


def judge(
    cases: list[TestCase], results: list[CaseResult], config: Config, providers: Iterable[Provider]
) -> tuple[list[CheckResult], Verdict]:
    check_results = evaluate_all(cases, results, config.checks)
    verdict = decide(cases, results, check_results, config.thresholds, config.samples_per_case)
    verdict.reasons.extend(untested_settings(cases, providers))
    return check_results, verdict


def with_fix_as_candidate(results: list[CaseResult]) -> list[CaseResult]:
    """The old model's answers next to the retested ones, so the same rules judge both rounds."""
    return [
        result.model_copy(update={"role": Role.CANDIDATE}) if result.role is Role.CANDIDATE_WITH_FIX else result
        for result in results
        if result.role is not Role.CANDIDATE
    ]


def print_verdicts(decision: dict[str, Any], heading: str) -> None:
    verdicts = [(heading, decision["verdict"])]
    if "verdict_with_fix" in decision:
        verdicts = [
            (TITLE_AS_SENT, decision["verdict"]),
            (title_with_fix(decision["fix_summary"]), decision["verdict_with_fix"]),
        ]
    for title, verdict in verdicts:
        typer.echo(f"{title}: {verdict['decision'].upper()}")
        for reason in verdict["reasons"]:
            typer.echo(f"  - {reason}")


@app.command()
def report(run_id: Annotated[str | None, typer.Argument(help="Run ID; defaults to the latest run.")] = None) -> None:
    """Show the verdict of a previous run."""
    try:
        found_id, decision = load_decision(run_id)
    except (FileNotFoundError, OSError) as error:
        raise ConfigError(str(error)) from error
    print_verdicts(decision, f"Run {found_id}")
    typer.echo(f"Report: .shiftlock/runs/{found_id}/report.html")


def main() -> None:
    try:
        app()
    except ShiftlockError as error:
        typer.echo(f"error: {redact(str(error))}", err=True)
        raise SystemExit(error.exit_code) from None
    except Exception as error:
        error_id = secrets.token_hex(4)
        typer.echo(f"unexpected error [{error_id}]: {type(error).__name__}: {redact(str(error))[:300]}", err=True)
        if debug_enabled:
            typer.echo(redact(traceback.format_exc()), err=True)
        raise SystemExit(ExitCode.UNEXPECTED_ERROR) from None
