"""`uvx shiftlock` installs nothing, so afterwards there is no `shiftlock`: every hint then has to name uvx too."""

import ast
import json
import re
import sys
from pathlib import Path

import pytest

from shiftlock import cli
from tests.test_answers import invoke

COMMANDS = {command.name or getattr(command.callback, "__name__", "") for command in cli.app.registered_commands}


def put_program_in(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder.mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(folder))


@pytest.fixture
def from_uvx(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path_factory.mktemp("uv")
    (cache / "CACHEDIR.TAG").touch()
    put_program_in(cache / "archive-v0" / "7cxnpWeNpQudoNtd", monkeypatch)


def log_and_code() -> None:
    Path("app.py").write_text('MODEL = "gpt-4o"\n', encoding="utf-8")
    record = {"body": {"model": "gpt-4o", "messages": [{"role": "user", "content": "Order 1?"}]}}
    Path("log.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")


@pytest.mark.usefixtures("workspace", "from_uvx")
def test_each_step_from_uvx_names_a_next_one_that_works() -> None:
    log_and_code()
    assert "Run `uvx shiftlock init` first." in str(invoke("run", "--yes").exception)
    assert "\nNext: uvx shiftlock init --from gpt-4o\n" in invoke("scan").output
    assert "\nNext: uvx shiftlock import <your logged requests>.jsonl\n" in invoke("init", "--from", "gpt-4o").output
    assert "Run `uvx shiftlock import` first." in str(invoke("run", "--yes").exception)
    assert invoke("import", "log.jsonl").output.endswith("\nNext: uvx shiftlock run\n")
    assert "Run `uvx shiftlock run` first." in str(invoke("report").exception)


@pytest.mark.usefixtures("workspace")
@pytest.mark.parametrize("home", ["uv/tools/shiftlock", "project/.venv", "project/archive-v0/env"])
def test_an_installed_program_has_its_own_name(home: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    put_program_in(tmp_path / home, monkeypatch)
    log_and_code()
    assert "\nNext: shiftlock init --from gpt-4o\n" in invoke("scan").output


def texts_of(tree: ast.Module) -> list[str]:
    """What the program can print: every text in the code but the explanations for developers and the help texts."""
    explained = [node for node in ast.walk(tree) if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)]
    explanations = {id(node.body[0].value) for node in explained if node.body and isinstance(node.body[0], ast.Expr)}
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in explanations
    ]


def test_no_hint_names_a_command_by_hand() -> None:
    folder = Path(cli.__file__).parent
    by_hand = [
        f"{file.name}: {text[:90]}"
        for file in sorted(folder.rglob("*.py"))
        for text in texts_of(ast.parse(file.read_text(encoding="utf-8")))
        if COMMANDS & set(re.findall(r"\bshiftlock (\w+)", text))
    ]
    assert not by_hand, "write shiftlock('run') from shiftlock.command instead"
