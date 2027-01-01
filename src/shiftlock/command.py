"""How a hint names a command of this program, so that it works where people type it."""

import re
import sys
from pathlib import Path


def shiftlock(rest: str) -> str:
    """`uvx shiftlock` installs nothing: afterwards a plain `shiftlock` isn't found."""
    return f"uvx shiftlock {rest}" if runs_from_uvx() else f"shiftlock {rest}"


def runs_from_uvx() -> bool:
    """uvx puts the program into uv's cache. An installed one, or one in a project, is never there."""
    return any(
        re.fullmatch(r"(archive|environments)-v\d+", folder.name) and (folder.parent / "CACHEDIR.TAG").exists()
        for folder in Path(sys.prefix).parents
    )
