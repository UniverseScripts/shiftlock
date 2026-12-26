import codecs
from pathlib import Path


def encoding(content: bytes) -> str:
    """UTF-8, or UTF-16 as `>` in Windows PowerShell writes it. Both can start with a byte order mark."""
    return "utf-16" if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"


def encoding_of(path: Path) -> str:
    with path.open("rb") as file:
        return encoding(file.read(2))
