import io
import json
import os
import re
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner, Result

from shiftlock import cli, compare
from shiftlock.domain import CaseResult, Completion, Decision, Outcome, Role, TestCase
from shiftlock.errors import ExitCode, ProviderError
from shiftlock.report import MEANS
from tests.conftest import LOOKUP_TOOL, FakeProvider, completion, make_config, openai_with_fake_api, tool_call

EXAMPLE = Path(__file__).parent.parent / "examples" / "sample.jsonl"
FAKE_KEY = "sk-test-DO-NOT-LEAK-1234567890abcdef"
runner = CliRunner()


def answer(case: TestCase, model: str) -> Completion | ProviderError:
    if case.tools:
        order_id = "B-7731" if case.id.startswith("line") else "A-1042"
        return completion(tool_calls=[tool_call("lookup_order", order_id=order_id)])
    intent = "refund" if "money back" in json.dumps(case.messages) else "shipping"
    if model == "new-model" and intent == "shipping":
        return completion(f"<script>alert(1)</script> It is {intent}")
    return completion(json.dumps({"intent": intent}))


def prepare(workspace: Path, monkeypatch: pytest.MonkeyPatch, responder: object = answer) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setattr(compare, "create_provider", lambda name: FakeProvider(responder))  # type: ignore[arg-type]
    assert runner.invoke(cli.app, ["init"]).exit_code == 0
    config = Path("shiftlock.yaml").read_text(encoding="utf-8")
    config = config.replace("provider: anthropic", "provider: openai")
    config = config.replace("replace-with-current-model-id", "base-model").replace(
        "replace-with-replacement-model-id", "new-model"
    )
    config = re.sub("max_cost_usd:.*\n", "", config).replace("min_cases: 20", "min_cases: 2")
    Path("shiftlock.yaml").write_text(config, encoding="utf-8")
    result = runner.invoke(cli.app, ["import", str(EXAMPLE)])
    assert result.exit_code == 0, result.output


def test_end_to_end_no_go_with_escaped_report(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "NO-GO" in result.output
    run_directory = next(Path(".shiftlock/runs").iterdir())
    decision = json.loads((run_directory / "decision.json").read_text(encoding="utf-8"))
    assert decision["verdict"]["regressions"] == ["intent-shipping: json_valid", "intent-shipping: schema_match"]
    assert decision["spent_usd"] is None and "Cost:" not in result.output  # these models have no price
    html = (run_directory / "report.html").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert (Path(".shiftlock") / ".gitignore").read_text() == "*\n"


def test_the_report_speaks_of_the_old_and_the_new_model(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    runner.invoke(cli.app, ["run", "--yes"])
    html = next(Path(".shiftlock/runs").glob("*/report.html")).read_text(encoding="utf-8")
    assert not re.search("(?i)baseline|candidate|regression|usable", html)
    assert "something that works today would stop working" in html and "<dd>4 of 4</dd>" in html


def test_what_happens_in_every_try_stands_in_the_report_once(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def moody(case: TestCase, model: str) -> Completion | ProviderError:
        if model == "base-model" or case.tools:
            return answer(case, "base-model")
        asked.append(case.id)
        return completion("It is shipping" if asked.count(case.id) < 3 else '{"intent": "no idea"}')

    prepare(workspace, monkeypatch, moody)
    runner.invoke(cli.app, ["run", "--yes"])
    html = next(Path(".shiftlock/runs").glob("*/report.html")).read_text(encoding="utf-8")
    table = html.split("What went wrong")[1]
    assert table.count("json_valid</code>") == 2, "once for each of the two requests"
    assert table.count("schema_match</code>") == 4, "no JSON in two tries, a wrong value in the third"
    assert table.count("2 of 3 tries") == table.count("It is shipping") == 4
    assert table.count("1 of 3 tries") == table.count("no idea&#34;}") == 4, "not in the schema, and not as before"


def test_an_error_text_from_a_provider_is_only_text_in_the_report(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    told = "HTTP 400: `<b>temperature</b>` is <i>deprecated</i>"

    def refuse(case: TestCase, model: str) -> Completion | ProviderError:
        return completion("yes") if model == "base-model" else ProviderError(told, status_code=400, retryable=False)

    prepare(workspace, monkeypatch, refuse)
    runner.invoke(cli.app, ["run", "--yes"])
    html = next(Path(".shiftlock/runs").glob("*/report.html")).read_text(encoding="utf-8")
    escaped = "<code>&lt;b&gt;temperature&lt;/b&gt;</code> is &lt;i&gt;deprecated&lt;/i&gt;"
    assert html.count(escaped) == 2, "in the reasons and under what went wrong"


@pytest.mark.parametrize("decision", list(Decision))
def test_the_report_says_what_each_verdict_means(decision: Decision) -> None:
    assert MEANS[decision].endswith(".")


def test_fail_on_controls_exit_code(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    assert runner.invoke(cli.app, ["run", "--yes", "--fail-on", "inconclusive"]).exit_code == ExitCode.GO


def test_estimate_and_report_commands(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    estimate = runner.invoke(cli.app, ["estimate"])
    assert "4 requests, 24 calls" in estimate.output  # 2 models, 3 tries each
    assert "unknown" in estimate.output
    runner.invoke(cli.app, ["run", "--yes"])
    assert "NO-GO" in runner.invoke(cli.app, ["report"]).output


def test_cost_cap_requires_prices(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    Path("shiftlock.yaml").write_text(Path("shiftlock.yaml").read_text() + "max_cost_usd: 1\n", encoding="utf-8")
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert isinstance(result.exception, cli.ConfigError)


def test_api_key_never_leaks(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch, lambda case, model: completion(""))
    leaky = openai_with_fake_api(lambda body: f"Incorrect API key provided: {FAKE_KEY}")
    monkeypatch.setattr(compare, "create_provider", lambda name: leaky)
    result = runner.invoke(cli.app, ["--debug", "run", "--yes"])
    stored = "".join(path.read_text(encoding="utf-8") for path in Path(".shiftlock").rglob("*") if path.is_file())
    assert "[REDACTED]" in stored
    assert FAKE_KEY not in result.output + stored


def test_unexpected_error_is_redacted(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prepare(workspace, monkeypatch)

    async def explode(*_: object, **__: object) -> None:
        raise RuntimeError(f"boom Authorization: Bearer {FAKE_KEY}")

    monkeypatch.setattr(compare, "run_suite", explode)
    monkeypatch.setattr(sys, "argv", ["shiftlock", "--debug", "run", "--yes"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    captured = capsys.readouterr()
    assert exit_info.value.code == ExitCode.UNEXPECTED_ERROR
    assert "unexpected error [" in captured.err
    assert FAKE_KEY not in captured.out + captured.err


@pytest.mark.parametrize("lines", [1, 5000])
def test_a_reader_that_stops_early_ends_the_program_quietly(
    lines: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """As in `shiftlock scan | head`. On Linux that is a "broken pipe", on Windows an "invalid argument"."""
    app = typer.Typer()

    @app.command()
    def talk() -> None:
        for number in range(lines):
            print(number)

    reader, writer = os.pipe()
    os.close(reader)
    monkeypatch.setattr(sys, "argv", ["shiftlock"])
    with os.fdopen(writer, "w", encoding="utf-8") as pipe:
        monkeypatch.setattr(sys, "stdout", pipe)
        with pytest.raises(SystemExit) as exit_info:
            cli.run_app(app)
    assert exit_info.value.code == ExitCode.STOPPED
    assert capsys.readouterr().err == ""


def test_another_error_of_the_system_is_still_told(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    app = typer.Typer()

    @app.command()
    def talk() -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(sys, "argv", ["shiftlock"])
    with pytest.raises(SystemExit) as exit_info:
        cli.run_app(app)
    assert exit_info.value.code == ExitCode.UNEXPECTED_ERROR
    assert "No space left on device" in capsys.readouterr().err


def test_missing_key_is_a_clear_error(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from shiftlock.errors import MissingKeyError
    from shiftlock.security import read_api_key

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingKeyError, match="ANTHROPIC_API_KEY is not set"):
        read_api_key("anthropic")


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits are not enforced on Windows")
def test_outputs_are_private(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    runner.invoke(cli.app, ["run", "--yes"])
    for path in Path(".shiftlock").rglob("*"):
        assert path.stat().st_mode & 0o077 == 0, path


def run_against_strict_model(workspace: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, object]) -> Result:
    """Two requests with the given settings; the new model has gpt-6-luna's documented and reported limits."""

    def reject(body: dict[str, Any]) -> str | None:
        if body["model"] != "new-model":
            return None
        for name in ("stop", "max_tokens"):
            if name in body:
                return f"Unsupported parameter: '{name}'"
        if "tools" in body and body.get("reasoning_effort") != "none":
            return "Function tools need reasoning_effort 'none'"
        return None

    prepare(workspace, monkeypatch)
    monkeypatch.setattr(compare, "create_provider", lambda name: openai_with_fake_api(reject))
    lines = [
        {"custom_id": str(number), "body": {"messages": [{"role": "user", "content": f"hi {number}"}], **settings}}
        for number in range(2)
    ]
    Path("log.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    config = Path("shiftlock.yaml").read_text(encoding="utf-8")
    config = config.replace("max_latency_increase: 0.20", "max_latency_increase: 1000")
    Path("shiftlock.yaml").write_text(config, encoding="utf-8")
    imported = runner.invoke(cli.app, ["import", "log.jsonl"])
    assert imported.exit_code == 0, imported.output
    return runner.invoke(cli.app, ["run", "--yes"])


@pytest.mark.parametrize("settings", [{"stop": ["END"]}, {"max_tokens": 200}])
def test_setting_the_new_model_rejects_is_a_no_go(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, object]
) -> None:
    result = run_against_strict_model(workspace, monkeypatch, settings)
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "Unsupported parameter" in result.output


def test_fix_already_in_the_request_is_a_go(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings: dict[str, object] = {"tools": [LOOKUP_TOOL], "reasoning_effort": "none"}
    result = run_against_strict_model(workspace, monkeypatch, settings)
    assert result.exit_code == ExitCode.GO, result.output


def test_verdict_names_settings_that_were_not_tested(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_against_strict_model(workspace, monkeypatch, {"stream": True})
    assert result.exit_code == ExitCode.GO, result.output
    assert "not tested: stream (2 requests)" in result.output
    assert "not tested: stream (2 requests)" in runner.invoke(cli.app, ["report"]).output


FIX = "fix:\n  set: {reasoning_effort: none}\n"


def run_with_fix(workspace: Path, monkeypatch: pytest.MonkeyPatch, fix: str, candidate: str = "new-model") -> Result:
    """Two tool requests. The new model needs reasoning_effort 'none'; the old one rejects that setting."""

    def reject(body: dict[str, Any]) -> str | None:
        if body["model"] == "base-model":
            return "Unrecognized request argument supplied: reasoning_effort" if "reasoning_effort" in body else None
        if body.get("reasoning_effort") != "none":
            return "Function tools conflict with the default 'reasoning_effort'"
        return None

    prepare(workspace, monkeypatch)
    monkeypatch.setattr(compare, "create_provider", lambda name: openai_with_fake_api(reject))
    lines = [
        {
            "custom_id": str(number),
            "body": {"messages": [{"role": "user", "content": f"hi {number}"}], "tools": [LOOKUP_TOOL]},
        }
        for number in range(2)
    ]
    Path("log.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    config = Path("shiftlock.yaml").read_text(encoding="utf-8").replace("new-model", candidate)
    config = config.replace("max_latency_increase: 0.20", "max_latency_increase: 1000")
    Path("shiftlock.yaml").write_text(config + fix, encoding="utf-8")
    assert runner.invoke(cli.app, ["import", "log.jsonl"]).exit_code == 0
    return runner.invoke(cli.app, ["run", "--yes"])


def test_run_with_a_fix_gives_two_verdicts_and_todays_decides_the_exit_code(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = run_with_fix(workspace, monkeypatch, FIX)
    assert result.exit_code == ExitCode.NO_GO, result.output
    for output in (result.output, runner.invoke(cli.app, ["report"]).output):
        assert "As you send it now: NO-GO" in output
        assert "With your fix (set reasoning_effort=none): GO" in output

    run_directory = next(Path(".shiftlock/runs").iterdir())
    decision = json.loads((run_directory / "decision.json").read_text(encoding="utf-8"))
    assert decision["verdict"]["decision"] == "no-go"
    assert decision["verdict_with_fix"]["decision"] == "go"
    assert decision["fix"] == {"set": {"reasoning_effort": "none"}, "remove": []}
    html = (run_directory / "report.html").read_text(encoding="utf-8")
    today, with_fix = html.split("With your fix")
    assert "As you send it now" in today
    for name in ("0", "1"):
        assert today.count(f"<code>{name}</code>") == 1, "each refused request is listed once, not once per try"
    assert today.count("request_rejected") == 1, "both were refused for the same reason"
    assert "request_rejected" not in with_fix


def test_run_without_a_fix_suggests_the_documented_one(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_with_fix(workspace, monkeypatch, "", candidate="gpt-6-luna")
    assert "Verdict: NO-GO" in result.output
    assert "fix to try: add `fix: " in result.output and "It covers tools. Documented here: https://" in result.output
    assert "set: {reasoning_effort: none}" in result.output


def test_run_with_a_fix_that_is_not_enough_suggests_the_rest(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_with_fix(workspace, monkeypatch, "fix: {set: {verbosity: low}}", candidate="gpt-6-luna")
    today, with_fix = result.output.split("With your fix")
    assert "fix to try" not in today
    assert "change it to `fix: {set: {reasoning_effort: none, verbosity: low}}`" in with_fix


def run_with_limits(workspace: Path, monkeypatch: pytest.MonkeyPatch, needed: int, config: str) -> Result:
    """Two requests with room for 5 tokens. The new model needs more for the same word."""

    def answer(case: TestCase, model: str) -> Completion:
        if model != "base-model" and (case.max_tokens or 0) < needed:
            return completion("Posit", outcome=Outcome.TRUNCATED)
        return completion("Positive")

    prepare(workspace, monkeypatch)
    monkeypatch.setattr(compare, "create_provider", lambda name: FakeProvider(answer))
    lines = [
        {"custom_id": str(number), "body": {"messages": [{"role": "user", "content": f"hi {number}"}], "max_tokens": 5}}
        for number in range(2)
    ]
    Path("log.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    settings = Path("shiftlock.yaml").read_text(encoding="utf-8")
    Path("shiftlock.yaml").write_text(settings + config, encoding="utf-8")
    assert runner.invoke(cli.app, ["import", "log.jsonl"]).exit_code == 0
    return runner.invoke(cli.app, ["run", "--yes"])


def test_run_suggests_a_higher_token_limit_and_it_helps(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = run_with_limits(workspace, monkeypatch, 8, "")
    assert "Verdict: NO-GO" in first.output
    suggested = "fix: {set: {max_tokens: 2048}}"
    assert f"fix to try: add `{suggested}` to shiftlock.yaml" in first.output

    today, with_fix = run_with_limits(workspace, monkeypatch, 8, suggested).output.split("With your fix")
    assert "NO-GO" in today
    assert ": GO" in with_fix
    assert "fix to try" not in with_fix


def test_the_suggested_limit_is_not_below_the_one_in_shiftlock_yaml() -> None:
    case = TestCase(id="c0", messages=[], max_tokens=5, max_tokens_field="max_tokens")
    cut_off = completion("Posit", outcome=Outcome.TRUNCATED)
    result = CaseResult(case_id="c0", sample=0, role=Role.CANDIDATE, provider="fake", model="m", completion=cut_off)
    [line] = compare.suggested(make_config(max_tokens=3000), [case], [result])
    assert "{max_tokens: 3000}" in line


def test_a_planned_limit_that_is_still_too_low_is_doubled(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_with_limits(workspace, monkeypatch, 5000, "fix: {set: {max_tokens: 2000}}")
    assert "change it to `fix: {set: {max_tokens: 4000}}`" in result.output.split("With your fix")[1]


def test_connections_are_closed_after_a_run(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A client that stays open prints "Event loop is closed" as soon as a second check runs in the same process."""
    prepare(workspace, monkeypatch)
    provider = FakeProvider(answer)
    monkeypatch.setattr(compare, "create_provider", lambda name: provider)
    assert runner.invoke(cli.app, ["run", "--yes"]).exit_code == ExitCode.NO_GO
    assert provider.closed == 1


def test_run_says_when_no_setting_helps(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_with_fix(workspace, monkeypatch, "", candidate="gpt-6.2-sol")
    assert result.exit_code == ExitCode.NO_GO, result.output
    assert "- no setting makes gpt-6.2-sol accept function tools" in result.output
    assert "fix to try" not in result.output


def test_a_known_server_error_gets_the_fix_too(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAI's documented change makes gpt-6-luna answer HTTP 500 to every request with a penalty."""

    def responder(case: TestCase, model: str) -> Completion | ProviderError:
        if model == "gpt-6-luna" and case.settings.get("reasoning_effort") == "none":
            return ProviderError("HTTP 500: The server had an error", status_code=500, retryable=False)
        return (
            completion("ok")
            if model == "base-model"
            else ProviderError("HTTP 400: no", status_code=400, retryable=False)
        )

    prepare(workspace, monkeypatch, responder)
    body = {"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 0.5}
    Path("log.jsonl").write_text(json.dumps({"custom_id": "1", "body": body}), encoding="utf-8")
    config = Path("shiftlock.yaml").read_text(encoding="utf-8").replace("new-model", "gpt-6-luna")
    Path("shiftlock.yaml").write_text(config + FIX, encoding="utf-8")
    assert runner.invoke(cli.app, ["import", "log.jsonl"]).exit_code == 0
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert "change it to `fix: {remove: [presence_penalty], set: {reasoning_effort: none}}`" in result.output


def test_fix_the_provider_adapter_cannot_send_is_an_error(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    config = Path("shiftlock.yaml").read_text(encoding="utf-8") + FIX
    to_anthropic = config.replace("openai\n  model: new-model", "anthropic\n  model: new-model")
    assert to_anthropic != config
    Path("shiftlock.yaml").write_text(to_anthropic, encoding="utf-8")
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert isinstance(result.exception, cli.ConfigError)
    assert "can't send reasoning_effort to anthropic" in str(result.exception)


def test_estimate_refuses_a_fix_that_changes_nothing(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    Path("shiftlock.yaml").write_text(Path("shiftlock.yaml").read_text() + "fix: {remove: [stopp]}\n", encoding="utf-8")
    assert isinstance(runner.invoke(cli.app, ["estimate"]).exception, cli.ConfigError)


def test_wrong_answer_with_the_fix_is_stored_and_shown_under_the_fix(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def worse_with_fix(case: TestCase, model: str) -> Completion | ProviderError:
        return completion("BROKEN-BY-THE-FIX") if case.settings else answer(case, "base-model")

    prepare(workspace, monkeypatch, worse_with_fix)
    Path("shiftlock.yaml").write_text(Path("shiftlock.yaml").read_text() + FIX, encoding="utf-8")
    result = runner.invoke(cli.app, ["run", "--yes"])
    assert result.exit_code == ExitCode.GO, result.output
    assert "As you send it now: GO" in result.output
    assert "With your fix (set reasoning_effort=none): NO-GO" in result.output
    assert "failed 3 of 3 tries" in result.output

    run_directory = next(Path(".shiftlock/runs").iterdir())
    html = (run_directory / "report.html").read_text(encoding="utf-8")
    today, with_fix = html.split("With your fix")
    assert "BROKEN-BY-THE-FIX" not in today
    assert "BROKEN-BY-THE-FIX" in with_fix
    scores = [json.loads(line) for line in (run_directory / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {score["role"] for score in scores if not score["passed"]} == {"candidate_with_fix"}


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def in_a_terminal(monkeypatch: pytest.MonkeyPatch, command: Callable[..., None]) -> str:
    monkeypatch.setattr(sys, "stderr", terminal := Terminal())
    with suppress(typer.Exit):
        command(yes=True)
    return terminal.getvalue()


def test_a_run_counts_its_calls_in_the_terminal(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run can need minutes, and people stop a program that says nothing."""
    prepare(workspace, monkeypatch)
    seen = in_a_terminal(monkeypatch, cli.run)
    assert all(f"  {done}/24" in seen for done in (1, 12, 24))


def test_saving_counts_its_calls_too(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    assert "  12/12" in in_a_terminal(monkeypatch, cli.save)


def test_a_log_file_gets_no_moving_bar(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    output = runner.invoke(cli.app, ["run", "--yes"]).output
    assert "\r" not in output and "/24" not in output


def test_verbose_reports_each_call_itself(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(workspace, monkeypatch)
    cli.options(verbose=True)
    try:
        seen = in_a_terminal(monkeypatch, cli.run)
    finally:
        cli.options()
    assert "/24" not in seen
