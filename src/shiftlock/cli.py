import json
import secrets
import traceback
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
import yaml

from shiftlock.checkrun import CheckRun, config_for, load_cases, run_check, summarize
from shiftlock.config import CONFIG_FILE, TEMPLATE, Config, load_config
from shiftlock.domain import Decision, TestCase
from shiftlock.errors import ConfigError, ExitCode, ShiftlockError, SuiteImportError
from shiftlock.estimate import estimate_run
from shiftlock.importers.openai_jsonl import import_openai_jsonl
from shiftlock.pricing import PriceTable, load_prices
from shiftlock.report import load_decision
from shiftlock.scan import scan_path
from shiftlock.security import WORKSPACE, configure_logging, ensure_workspace, redact, write_private_file
from shiftlock.suite import load_suite, save_suite
from shiftlock.watch import find_alerts, watch_report

WATCH_DIR = WORKSPACE / "watch"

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
def init() -> None:
    """Create shiftlock.yaml and the private .shiftlock workspace."""
    ensure_workspace()
    if CONFIG_FILE.exists():
        typer.echo(f"{CONFIG_FILE} already exists; left unchanged.")
    else:
        CONFIG_FILE.write_text(TEMPLATE, encoding="utf-8")
        typer.echo(f"Created {CONFIG_FILE}. Set the baseline and candidate model IDs next.")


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


@app.command()
def estimate(config_path: ConfigOption = CONFIG_FILE) -> None:
    """Estimate calls, tokens and worst-case cost without calling any API."""
    config = load_config(config_path)
    print_estimate(config, load_suite(config.suite), load_prices(config.prices))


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
    prices = load_prices(config.prices)
    failing = {Decision(value.strip()) for value in fail_on.split(",") if value.strip()}
    unpriced = estimate_run(cases, config, prices).unpriced_models
    if config.max_cost_usd is not None and unpriced:
        raise ConfigError(f"max_cost_usd needs prices for {', '.join(unpriced)}; add them under `prices:`")

    print_estimate(config, cases, prices)
    if not yes and not typer.confirm("Run now? This calls the provider APIs with your keys"):
        raise typer.Exit(ExitCode.GO)

    result = run_check(config, cases, prices)
    print_verdict(result)
    if result.cost_cap_reached and result.verdict.decision is not Decision.NO_GO:
        raise typer.Exit(ExitCode.COST_CAP)
    decision = result.verdict.decision
    raise typer.Exit(DECISION_EXIT_CODES[decision] if decision in failing else ExitCode.GO)


def print_verdict(result: CheckRun) -> None:
    typer.echo(f"\nVerdict: {result.verdict.decision.value.upper()}")
    for reason in result.verdict.reasons:
        typer.echo(f"  - {reason}")
    if result.cost_cap_reached:
        typer.echo(f"  - stopped early: max_cost_usd ${result.config.max_cost_usd} reached")
    typer.echo(f"Report: {(result.directory / 'report.html').as_posix()}")


@app.command()
def scan(
    path: Annotated[Path, typer.Argument(exists=True, help="File or folder to scan.")] = Path("."),
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Find model IDs in .py/.ts/.js/.yaml/.json and .env.example files. Never opens .env."""
    files_scanned, hits = scan_path(path)
    if as_json:
        typer.echo(
            json.dumps({"root": path.as_posix(), "files_scanned": files_scanned, "hits": [h.to_json() for h in hits]})
        )
        return
    typer.echo(f"Scanned {files_scanned} file(s) in {path.as_posix()}: {len(hits)} model reference(s)")
    for hit in hits:
        typer.echo(f"  {hit.path}:{hit.line}  {hit.model}  ({hit.provider})")


SEVERITY = [Decision.NO_GO, Decision.INCONCLUSIVE, Decision.CONDITIONAL, Decision.GO]


@app.command()
def watch(
    path: Annotated[Path, typer.Argument(exists=True, help="File or folder to scan.")] = Path("."),
    days: Annotated[int, typer.Option(min=0, help="Flag models shutting down within this many days.")] = 60,
    run_checks: Annotated[
        bool, typer.Option("--run", help="Check each retiring model against its replacement.")
    ] = False,
    model: Annotated[list[str] | None, typer.Option(help="With --run, only check these models.")] = None,
    suite: Annotated[Path, typer.Option(help="Suite for --run: a saved suite or OpenAI JSONL.")] = Path(
        ".shiftlock/suites/default.jsonl"
    ),
    max_cost_usd: Annotated[float, typer.Option(min=0.01, help="Spend cap per check with --run.")] = 1.0,
    as_json: Annotated[bool, typer.Option("--json", help="Print one JSON report.")] = False,
    out: Annotated[Path | None, typer.Option(help="Also write the JSON report to this file (UTF-8).")] = None,
) -> None:
    """Flag scanned models that shut down soon; with --run, test their replacement on your suite."""
    today = date.today()
    files_scanned, hits = scan_path(path)
    alerts = find_alerts(hits, today, days)

    def say(text: str) -> None:
        if not as_json:
            typer.echo(text)

    say(f"Scanned {files_scanned} file(s): {len(hits)} model reference(s)")
    if not alerts:
        say(f"Nothing shuts down within {days} days.")
    else:
        say(f"Shutting down within {days} days:")
    for alert in alerts:
        target = f"-> {alert.replacement}" if alert.replacement else "(no replacement listed)"
        say(f"  {alert.model}  shuts down {alert.shutdown_date} ({alert.days_left} days)  {target}  [{alert.source}]")
        say(f"     used at {', '.join(alert.locations)}")

    runs: list[dict[str, object]] = []
    decisions: list[Decision] = []
    if run_checks and alerts:
        cases = load_cases(suite)
        prices = load_prices()
        for alert in alerts:
            if model and alert.model not in model:
                continue
            if alert.replacement is None or alert.provider not in ("openai", "anthropic"):
                say(f"  skipped {alert.model}: no supported replacement to test")
                continue
            config = config_for(alert.provider, alert.model, alert.replacement, suite, len(cases), max_cost_usd)
            ensure_workspace()
            write_private_file(
                WATCH_DIR / f"{alert.model}.yaml", yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
            )
            say(f"\nChecking {alert.model} -> {alert.replacement} on {len(cases)} case(s)...")
            result = run_check(config, cases, prices)
            if not as_json:
                print_verdict(result)
            runs.append(summarize(result))
            decisions.append(result.verdict.decision)

    if as_json or out:
        report = json.dumps(watch_report(path.as_posix(), files_scanned, hits, alerts, today, days, runs), indent=2)
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report + "\n", encoding="utf-8")
            say(f"\nJSON report: {out.as_posix()}")
        if as_json:
            typer.echo(report)
    if decisions:
        worst = min(decisions, key=SEVERITY.index)
        raise typer.Exit(DECISION_EXIT_CODES[worst])
    raise typer.Exit(ExitCode.NO_GO if alerts else ExitCode.GO)


@app.command()
def report(run_id: Annotated[str | None, typer.Argument(help="Run ID; defaults to the latest run.")] = None) -> None:
    """Show the verdict of a previous run."""
    try:
        found_id, decision = load_decision(run_id)
    except (FileNotFoundError, OSError) as error:
        raise ConfigError(str(error)) from error
    verdict = decision["verdict"]
    typer.echo(f"Run {found_id}: {verdict['decision'].upper()}")
    for reason in verdict["reasons"]:
        typer.echo(f"  - {reason}")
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
