"""Find hosted-model IDs in source files. Reads files only; never opens `.env` secrets files."""

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".yaml", ".yml", ".json"}
EXTRA_NAMES = {".env.example"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "dist", "build", ".next", ".shiftlock", "__pycache__"}
MAX_FILE_BYTES = 1_000_000
MAX_TEXT = 160

# An ID must stand alone: not part of a longer word, path or package name (e.g. `@x/claude-code`).
_EDGE_BEFORE = r"(?<![\w./@-])"
_EDGE_AFTER = r"(?![\w/@-]|\.\w)"
MODEL_PATTERN = re.compile(
    _EDGE_BEFORE
    + r"(?P<id>"
    + r"gpt-\d[\w.-]*"
    + r"|chatgpt-[\w.-]*\d[\w.-]*"
    + r"|o[1-9](?:-mini|-pro|-deep-research)?(?:-\d{4}-\d{2}-\d{2})?"
    + r"|claude-(?:opus|sonnet|haiku|instant|\d)[\w.-]*\d[\w.-]*"
    + r"|gemini-\d[\w.-]*"
    + r")"
    + _EDGE_AFTER
)
# Bare o-series IDs ("o3") are too ambiguous outside quotes.
_QUOTED_ONLY = re.compile(r"o[1-9]")


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    model: str
    provider: str
    text: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def provider_for(model: str) -> str:
    if model.startswith(("gpt-", "chatgpt-")) or re.fullmatch(r"o[1-9].*", model):
        return "openai"
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gemini-"):
        return "google"
    return "unknown"


def is_scannable(name: str) -> bool:
    if name == ".env" or (name.startswith(".env.") and name not in EXTRA_NAMES):
        return False
    return name in EXTRA_NAMES or Path(name).suffix.lower() in SUFFIXES


def scan_text(path: str, content: str) -> list[Hit]:
    hits: list[Hit] = []
    for number, line in enumerate(content.splitlines(), start=1):
        for match in MODEL_PATTERN.finditer(line):
            model = match.group("id").rstrip(".-")
            if _QUOTED_ONLY.fullmatch(model.split("-")[0]) and not _quoted(line, match.start(), match.end()):
                continue
            hits.append(Hit(path, number, model, provider_for(model), line.strip()[:MAX_TEXT]))
    return hits


def _quoted(line: str, start: int, end: int) -> bool:
    return start > 0 and end < len(line) and line[start - 1] in "\"'`" and line[end] == line[start - 1]


def iter_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
            continue
        if path.is_file() and is_scannable(path.name):
            yield path


def scan_path(root: Path) -> tuple[int, list[Hit]]:
    """Return (files scanned, hits) for a file or directory."""
    count = 0
    hits: list[Hit] = []
    base = root if root.is_dir() else root.parent
    for path in iter_files(root):
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        count += 1
        content = path.read_text(encoding="utf-8", errors="ignore")
        hits.extend(scan_text(path.relative_to(base).as_posix(), content))
    return count, hits


def scan_files(files: Iterable[tuple[str, str]]) -> tuple[int, list[Hit]]:
    """Scan in-memory (path, content) pairs, e.g. from the web demo."""
    count = 0
    hits: list[Hit] = []
    for path, content in files:
        if not is_scannable(Path(path).name):
            continue
        count += 1
        hits.extend(scan_text(path, content))
    return count, hits
