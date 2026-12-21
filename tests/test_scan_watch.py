import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shiftlock import checkrun, cli
from shiftlock.errors import ExitCode
from shiftlock.scan import is_scannable, scan_path, scan_text
from shiftlock.watch import find_alerts
from tests.conftest import FakeProvider
from tests.test_cli import EXAMPLE, answer

TODAY = date(2026, 12, 21)


def models(text: str) -> list[str]:
    return [hit.model for hit in scan_text("f", text)]


def test_finds_quoted_and_unquoted_ids() -> None:
    assert models('MODEL = "gpt-4.1"') == ["gpt-4.1"]
    assert models("classifier: gpt-4.1\nfallback: gpt-4o-mini") == ["gpt-4.1", "gpt-4o-mini"]
    assert models("OPENAI_MODEL=gpt-4.1-2025-04-14") == ["gpt-4.1-2025-04-14"]
    assert models('model="claude-opus-4-5-20251101"') == ["claude-opus-4-5-20251101"]
    assert models("model: 'gemini-2.5-pro'") == ["gemini-2.5-pro"]


def test_ignores_package_names_and_bare_o_series() -> None:
    assert models('"@anthropic-ai/claude-code": "1.0.0"') == []
    assert models("see o3 for details") == []
    assert models('model: "o3"') == ["o3"]
    assert models("Upgrade to gpt-4.1.") == ["gpt-4.1"]


def test_never_scans_env_files(tmp_path: Path) -> None:
    assert not is_scannable(".env")
    assert not is_scannable(".env.local")
    assert is_scannable(".env.example")
    (tmp_path / ".env").write_text("OPENAI_MODEL=gpt-4.1\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text('m = "gpt-4.1"\n', encoding="utf-8")
    (tmp_path / "app.py").write_text('MODEL = "gpt-4.1"\n', encoding="utf-8")
    count, hits = scan_path(tmp_path)
    assert count == 1
    assert [(hit.path, hit.line, hit.provider) for hit in hits] == [("app.py", 1, "openai")]


def test_watch_flags_only_models_inside_the_window() -> None:
    hits = scan_text("app.py", 'a = "gpt-4.1"\nb = "claude-haiku-5-5"')
    alerts = find_alerts(hits, TODAY, 60)
    assert [(a.model, a.days_left, a.replacement) for a in alerts] == [("gpt-4.1", 24, "gpt-6-luna")]
    assert alerts[0].locations == ["app.py:1"]
    assert alerts[0].source.startswith("https://developers.openai.com/")
    assert find_alerts(hits, TODAY, 10) == []


class FixedDate(date):
    @classmethod
    def today(cls) -> "FixedDate":
        return cls(2026, 12, 21)


def test_watch_run_writes_report_with_telemetry(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checkrun, "create_provider", lambda name: FakeProvider(answer))  # type: ignore[arg-type]
    monkeypatch.setattr(cli, "date", FixedDate)
    (workspace / "app.py").write_text('MODEL = "gpt-4.1"\n', encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["watch", "app.py", "--run", "--suite", str(EXAMPLE), "--json"])
    report = json.loads(result.output)
    assert report["today"] == "2026-12-21"
    assert [alert["model"] for alert in report["alerts"]] == ["gpt-4.1"]
    run = report["runs"][0]
    assert run["baseline"]["model"] == "gpt-4.1"
    assert run["candidate"]["model"] == "gpt-6-luna"
    stats = run["telemetry"]["by_role"]
    assert stats["baseline"]["calls"] == stats["candidate"]["calls"] == run["cases"]
    assert len(run["telemetry"]["calls"]) == 2 * run["cases"]
    assert (workspace / run["report"]).exists()
    assert (workspace / ".shiftlock" / "watch" / "gpt-4.1.yaml").exists()
    assert result.exit_code in {code.value for code in ExitCode}


def test_watch_without_alerts_exits_zero(workspace: Path) -> None:
    (workspace / "app.py").write_text('MODEL = "claude-haiku-5-5"\n', encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["watch", "app.py"])
    assert result.exit_code == ExitCode.GO
    assert "Nothing shuts down" in result.output
