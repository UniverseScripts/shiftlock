import codecs
from pathlib import Path


def encoding_of(path: Path) -> str:
    """UTF-8, or UTF-16 as `>` in Windows PowerShell writes it. Both can start with a byte order mark."""
    with path.open("rb") as file:
        return "utf-16" if file.read(2) in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-8-sig"
