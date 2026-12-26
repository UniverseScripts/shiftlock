"""How fast a command starts. The providers' libraries take seconds to load, and most commands ask no model."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

COMMAND = """
import sys
from shiftlock.cli import main
try:
    main()
finally:
    print("loaded:", sorted({"openai", "anthropic"} & set(sys.modules)), file=sys.stderr)
"""


@pytest.mark.parametrize("arguments", [["scan"], ["init", "--from", "gpt-4o"], ["mcp"]])
def test_a_command_that_asks_no_model_loads_no_library_of_a_provider(arguments: list[str], tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text('MODEL = "gpt-4o"\n', encoding="utf-8")
    environment = os.environ | {"CLAUDE_PROJECT_DIR": str(tmp_path)}
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", COMMAND, *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
    )
    assert "loaded: []" in done.stderr, done.stderr
    assert "error" not in done.stderr
