import io
import json
import time
from collections.abc import Iterator
from pathlib import Path
from threading import Event, Timer

import pytest

from shiftlock import assistant, compare, mcp
from shiftlock.assistant import Assistant
from shiftlock.config import Config
from shiftlock.domain import Completion, TestCase
from shiftlock.errors import ConfigError, MissingKeyError, ProviderError
from shiftlock.mcp import Server
from shiftlock.providers import create_provider
from tests.conftest import FakeProvider, completion

CONFIG = """
version: 1
suite: .shiftlock/suites/default.jsonl
baseline: {provider: openai, model: gpt-4.1}
candidate: {provider: openai, model: gpt-6-luna}
samples_per_case: 1
thresholds: {min_cases: 1}
max_cost_usd: 5
prices: prices.yaml
"""
PRICES = """
openai/gpt-4.1: {input_per_million: 2, output_per_million: 8, source: test, as_of: 2026-12-25}
openai/gpt-6-luna: {input_per_million: 0.1, output_per_million: 0.5, source: test, as_of: 2026-12-25}
"""


def same_answer(case: TestCase, model: str) -> Completion | ProviderError:
    return completion("ok")


@pytest.fixture
def helper(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Assistant]:
    Path("shiftlock.yaml").write_text(CONFIG, encoding="utf-8")
    Path("prices.yaml").write_text(PRICES, encoding="utf-8")
    case = {"id": "case-1", "messages": [{"role": "user", "content": "Hi"}]}
    suite = Path(".shiftlock/suites/default.jsonl")
    suite.parent.mkdir(parents=True)
    suite.write_text("".join(json.dumps(case | {"id": f"case-{i}"}) + "\n" for i in range(3)), encoding="utf-8")
    monkeypatch.setattr(compare, "create_provider", lambda name: FakeProvider(same_answer))
    monkeypatch.setattr(assistant, "WAIT_SECONDS", 10)
    yield (made := Assistant())
    if made.check:
        made.check.progress.stop = True
        made.check.thread.join(10)


def block_until(event: Event, monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    def answer(case: TestCase, model: str) -> Completion | ProviderError:
        event.wait(10)
        return completion("ok")

    provider = FakeProvider(answer)
    monkeypatch.setattr(compare, "create_provider", lambda name: provider)
    monkeypatch.setattr(assistant, "WAIT_SECONDS", 0.05)
    return provider


def test_finds_retiring_models_in_the_project(helper: Assistant) -> None:
    Path("app.py").write_text('MODEL = "gpt-4o"\n' * 8, encoding="utf-8")
    text = helper.find_retiring_models()
    assert str(Path.cwd()) in text
    assert "gpt-4o" in text and "gpt-6-luna" in text
    assert "app.py:8" in text  # more places than in the terminal, so that the assistant can fix them


@pytest.mark.parametrize("folder", ["home", "above home", "root"])
def test_refuses_to_search_a_whole_computer(helper: Assistant, monkeypatch: pytest.MonkeyPatch, folder: str) -> None:
    searched: list[Path] = []
    monkeypatch.setattr(assistant, "scan_path", lambda path: searched.append(path))
    here = Path.cwd()
    folders = {"home": here, "above home": here.parent, "root": Path(here.anchor)}
    monkeypatch.setattr(Path, "cwd", lambda: folders[folder])
    monkeypatch.setattr(Path, "home", lambda: here)
    with pytest.raises(ConfigError, match="--project"):
        helper.find_retiring_models()
    with pytest.raises(ConfigError, match="--project"):
        helper.check_ai_map()
    assert not searched


def test_estimate_names_the_models_the_cost_and_the_next_step(helper: Assistant) -> None:
    text = helper.estimate_check()
    assert "gpt-4.1 -> gpt-6-luna" in text
    assert "3 case(s), 6 call(s)" in text and "Worst-case cost: $0." in text
    assert "limit in shiftlock.yaml: $5" in text and "run_check" in text


def test_a_project_without_a_setup_gets_the_steps(helper: Assistant) -> None:
    Path("shiftlock.yaml").unlink()
    for tool in (helper.estimate_check, lambda: helper.run_check(1)):
        with pytest.raises(ConfigError, match=r"shiftlock init(.|\n)*shiftlock import"):
            tool()


def test_a_check_returns_the_verdict_and_the_report(helper: Assistant) -> None:
    text = helper.run_check(1)
    assert "gpt-4.1 -> gpt-6-luna" in text and "Verdict: GO" in text
    assert "Cost: at most $0.0011" in text  # 3 cases, both models, 100 tokens in and 20 out
    assert Path(text.rsplit("Report: ", 1)[1]).is_file()
    assert Assistant().get_check() == text  # still there after a restart


@pytest.mark.parametrize(("agreed", "cap"), [(0.5, 0.5), (50, 5)])
def test_the_lower_of_both_limits_counts(helper: Assistant, agreed: float, cap: float) -> None:
    helper.run_check(agreed)
    assert helper.check and helper.check.plan.config.max_cost_usd == cap


def test_no_price_means_no_run(helper: Assistant, monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path("shiftlock.yaml")
    text = path.read_text(encoding="utf-8").replace("gpt-6-luna", "gpt-99").replace("max_cost_usd: 5\n", "")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="gpt-99"):
        helper.run_check(1)
    assert helper.check is None


def test_a_long_check_reports_its_progress_and_runs_only_once(
    helper: Assistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    released = Event()
    provider = block_until(released, monkeypatch)
    assert "Still running: 0 of 6 calls" in helper.run_check(1)
    assert "Still running" in helper.run_check(1)
    assert "Still running" in helper.get_check()
    released.set()
    monkeypatch.setattr(assistant, "WAIT_SECONDS", 10)
    assert "Verdict: GO" in helper.get_check()
    assert len(provider.calls) == 6


def test_a_stopped_check_sends_nothing_more(helper: Assistant, monkeypatch: pytest.MonkeyPatch) -> None:
    Path("shiftlock.yaml").write_text(CONFIG + "concurrency: 1\n", encoding="utf-8")
    released = Event()
    provider = block_until(released, monkeypatch)
    helper.run_check(1)
    assert "Stopping" in helper.stop_check()
    released.set()
    monkeypatch.setattr(assistant, "WAIT_SECONDS", 10)
    text = helper.get_check()
    assert "you stopped it after 1 of 6 calls" in text and "at most $0.0004" in text
    assert "Verdict: INCONCLUSIVE" in text
    assert len(provider.calls) == 1
    assert "no check is running" in helper.stop_check().lower()


def cancel(reason: str) -> dict[str, object]:
    return {"method": "notifications/cancelled", "params": {"requestId": 1, "reason": reason}}


RUN = {"name": "run_check", "arguments": {"max_cost_usd": 1}}


@pytest.mark.parametrize(
    ("tool", "reason", "calls"),
    [
        (RUN, "AbortError: This operation was aborted", 1),
        (RUN, "", 1),
        (RUN, "Request timed out", 6),
        ({"name": "get_check"}, "AbortError: This operation was aborted", 1),
        ({"name": "find_retiring_models"}, "AbortError: This operation was aborted", 6),
    ],
)
def test_a_user_who_interrupts_the_assistant_also_stops_the_paid_check(
    helper: Assistant, monkeypatch: pytest.MonkeyPatch, tool: dict[str, object], reason: str, calls: int
) -> None:
    """A client says the same when it only gave up waiting. Then the check goes on."""
    Path("shiftlock.yaml").write_text(CONFIG + "concurrency: 1\n", encoding="utf-8")
    released = Event()
    provider = block_until(released, monkeypatch)
    if tool is not RUN:
        helper.run_check(1)
    monkeypatch.setattr(assistant, "WAIT_SECONDS", 10)
    server = Server(helper.tools(), "")

    def client() -> Iterator[str]:
        yield json.dumps({"id": 1, "method": "tools/call", "params": tool})
        while not provider.calls:
            time.sleep(0.001)
        yield json.dumps(cancel(reason))
        released.set()
        assert helper.check
        helper.check.thread.join(10)

    server.serve(client(), target := io.StringIO())  # type: ignore[arg-type]
    assert len(provider.calls) == calls
    assert target.getvalue() == "" or tool["name"] == "find_retiring_models"


def test_an_interruption_during_the_set_up_is_not_lost(helper: Assistant, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading the requests and the prices takes a moment, and the check must not start as if nothing had happened."""
    Path("shiftlock.yaml").write_text(CONFIG + "concurrency: 1\n", encoding="utf-8")
    released, setting_up, make_plan = Event(), Event(), assistant.make_plan
    provider = block_until(released, monkeypatch)

    def slow_plan(config: Config) -> object:
        setting_up.set()
        time.sleep(0.2)
        return make_plan(config)

    monkeypatch.setattr(assistant, "make_plan", slow_plan)

    def client() -> Iterator[str]:
        yield json.dumps({"id": 1, "method": "tools/call", "params": RUN})
        assert setting_up.wait(10)
        yield json.dumps(cancel(""))
        released.set()
        assert helper.check
        helper.check.thread.join(10)

    Server(helper.tools(), "").serve(client(), io.StringIO())  # type: ignore[arg-type]
    assert len(provider.calls) <= 1


def test_nor_is_one_that_comes_before_the_set_up(helper: Assistant, monkeypatch: pytest.MonkeyPatch) -> None:
    released, checking, interrupted = Event(), Event(), Event()
    provider = block_until(released, monkeypatch)
    released.set()

    def slow_validate(*args: object) -> None:
        checking.set()
        interrupted.wait(10)

    monkeypatch.setattr(mcp.jsonschema, "validate", slow_validate)

    def client() -> Iterator[str]:
        yield json.dumps({"id": 1, "method": "tools/call", "params": RUN})
        assert checking.wait(10)
        yield json.dumps(cancel(""))
        interrupted.set()

    Server(helper.tools(), "").serve(client(), io.StringIO())  # type: ignore[arg-type]
    assert not provider.calls


@pytest.mark.parametrize("is_setting_up", [True, False])
def test_a_client_that_leaves_before_the_first_call_pays_nothing(
    helper: Assistant, monkeypatch: pytest.MonkeyPatch, is_setting_up: bool
) -> None:
    """Otherwise the check would go on for some seconds with nobody there to see the result."""
    provider, setting_up, make_plan = FakeProvider(same_answer), Event(), assistant.make_plan
    monkeypatch.setattr(compare, "create_provider", lambda name: provider)

    def slow_plan(config: Config) -> object:
        setting_up.set()
        time.sleep(0.2)
        return make_plan(config)

    monkeypatch.setattr(assistant, "make_plan", slow_plan)

    def client() -> Iterator[str]:
        yield json.dumps({"id": 1, "method": "tools/call", "params": RUN})
        assert not is_setting_up or setting_up.wait(10)

    Server(helper.tools(), "", helper.close).serve(client(), io.StringIO())  # type: ignore[arg-type]
    assert not provider.calls


def test_a_cancel_that_comes_too_late_stops_nothing(helper: Assistant, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool has already answered with the progress, and the check goes on in the background."""
    Path("shiftlock.yaml").write_text(CONFIG + "concurrency: 1\n", encoding="utf-8")
    released = Event()
    provider = block_until(released, monkeypatch)
    server, target = Server(helper.tools(), ""), io.StringIO()

    def client() -> Iterator[str]:
        yield json.dumps({"id": 1, "method": "tools/call", "params": RUN})
        while "calls" not in target.getvalue():
            time.sleep(0.001)
        yield json.dumps(cancel("AbortError: This operation was aborted"))
        released.set()
        assert helper.check
        helper.check.thread.join(10)

    server.serve(client(), target)  # type: ignore[arg-type]
    assert len(provider.calls) == 6


def test_a_client_that_leaves_ends_the_check_and_its_answers_are_kept(
    helper: Assistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    Path("shiftlock.yaml").write_text(CONFIG + "concurrency: 1\n", encoding="utf-8")
    released = Event()
    provider = block_until(released, monkeypatch)
    helper.run_check(1)
    Timer(0.1, released.set).start()
    Server(helper.tools(), "", helper.close).serve(io.StringIO(""), io.StringIO())
    assert len(provider.calls) == 1
    assert "you stopped it after 1 of 6 calls" in assistant.stored_check()


def test_a_new_check_can_follow_a_finished_one(helper: Assistant) -> None:
    helper.run_check(1)
    first = helper.check
    assert "Verdict: GO" in helper.run_check(1)
    assert helper.check is not first


def test_a_missing_key_is_explained_without_asking_for_it_in_the_chat(
    helper: Assistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare, "create_provider", create_provider)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingKeyError, match=r"OPENAI_API_KEY(.|\n)*never in the chat"):
        helper.run_check(1)


def test_nothing_to_show_yet(helper: Assistant) -> None:
    with pytest.raises(ConfigError, match="run_check"):
        helper.get_check()


def test_only_the_paid_tool_is_marked_as_such(helper: Assistant) -> None:
    tools = {tool.name: tool for tool in helper.tools()}
    assert [name for name, tool in tools.items() if tool.open_world] == ["run_check"]
    assert [name for name, tool in tools.items() if not tool.read_only] == ["run_check", "stop_check"]
    assert tools["run_check"].required == ("max_cost_usd",)
    assert all("path" not in name for tool in tools.values() for name in tool.parameters)
