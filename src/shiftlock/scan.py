"""Find hosted-model IDs in a project and say which ones shut down soon. Never opens `.env` files."""

import datetime as dt
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

from shiftlock.config import CONFIG_FILE, MAP_FILE
from shiftlock.retirements import final_replacement, find_retirement, load_retirements

CODE = {".py", ".ipynb", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte", ".go", ".rs", ".rb", ".php"}
MORE_CODE = {".java", ".kt", ".cs", ".swift", ".sh"}
SETTINGS = {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf", ".tf"}
SUFFIXES = CODE | MORE_CODE | SETTINGS
ENV_EXAMPLES = {".env.example", ".env.sample", ".env.template"}
SKIP_FILES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    CONFIG_FILE.name,
    MAP_FILE.name,
}  # ours name the old model on purpose
DEPENDENCIES = {"node_modules", "vendor", "site-packages", ".tox"}
BUILD_OUTPUT = {"dist", "build", "target", ".next", ".nuxt", "__pycache__", ".mypy_cache"}
SKIP_DIRS = DEPENDENCIES | BUILD_OUTPUT | {".git", ".hg", ".shiftlock"}
MAX_FILE_BYTES = 1_000_000
QUOTES = {'"', "'", "`"}

FAMILY = re.compile(
    r"gpt-\d(?:[a-z0-9-]|\.\d)*"
    r"|chatgpt-[a-z0-9-]*\d[a-z0-9-]*"
    r"|o[1-9]-[a-z][a-z0-9-]*"
    r"|claude-(?:opus|sonnet|haiku|fable|mythos)-\d(?:[a-z0-9-]|\.\d)*"
    r"|claude-\d\.\d-(?:opus|sonnet|haiku)[a-z0-9-]*"
    r"|gemini-\d(?:[a-z0-9-]|\.\d)*"
)
# "openai/gpt-4o" names a model; "images/gpt-4o" is just a path.
ROUTES = {"openai", "anthropic", "google", "gemini", "models"}
# These hosts keep their own shutdown dates, so the providers' dates don't apply.
OTHER_HOSTS = {"azure", "bedrock", "openrouter", "vertex_ai"}


class Status(StrEnum):
    ENDED = "ended"
    REROUTED = "rerouted"
    ENDING = "ending"
    UNKNOWN = "unknown"
    OK = "ok"


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    model: str
    provider: str


@dataclass(frozen=True)
class Scan:
    files: int
    env_files: int
    skipped: list[str]  # too large, or not readable
    hits: list[Hit]


@dataclass(frozen=True)
class Found:
    model: str
    provider: str
    status: Status
    places: list[str]
    date: dt.date | None = None
    days_left: int | None = None
    replacement: str | None = None
    source: str | None = None

    def to_json(self) -> dict[str, Any]:
        return vars(self) | {"date": self.date and self.date.isoformat()}


@cache
def name_pattern() -> re.Pattern[str]:
    """Anything that starts like a model ID. Trying all listed IDs at every character is 10 times slower."""
    starts = {"gpt", "chatgpt", "claude", "gemini"} | {model.split("-")[0] for model in load_retirements()}
    names = [f"{start}-[a-z0-9][a-z0-9.-]*" for start in sorted(starts) if not re.fullmatch(r"o\d", start)]
    return re.compile("|".join([*names, r"o[1-9](?:-[a-z0-9-]+)?"]))


def model_ids(line: str) -> Iterator[tuple[str, str, str]]:
    """Each model ID in the line, with the text before and after it."""
    for match in name_pattern().finditer(line):
        model = match.group().rstrip(".-")
        before, after = line[: match.start()], line[match.start() + len(model) :]
        if re.search(r"(?<!anthropic)[.]$|[\w@-]$", before) or re.match(r"[\w/@-]|\.\w", after):
            continue  # part of a longer name, a path or a package
        if find_retirement(model) or FAMILY.fullmatch(model):
            yield model, before, after


def is_gateway_name(model: str) -> bool:
    """Anthropic writes claude-opus-4-5; gateways write claude-opus-4.5. Its oldest IDs do have a dot."""
    return model.startswith("claude-") and "." in model and model not in load_retirements()


def provider_for(model: str) -> str:
    listed = load_retirements().get(model)
    if listed:
        return listed.provider
    for provider, prefixes in {"anthropic": ("claude-",), "google": ("gemini-",)}.items():
        if model.startswith(prefixes):
            return provider
    return "openai"


def scan_text(path: str, text: str) -> list[Hit]:
    hits = []
    for number, line in enumerate(text.splitlines(), start=1):
        for model, before, after in model_ids(line):
            if re.fullmatch(r"o\d", model) and (
                before[-1:] not in QUOTES | {"/"} or after[:1] not in QUOTES or "startswith" in line.lower()
            ):
                continue  # "o3" in a sentence or a prefix test is not a model ID
            route = re.search(r"([\w-]+)/$", before)
            if before.endswith("/") and (route is None or route[1] not in ROUTES | OTHER_HOSTS):
                continue
            host = route[1] if route and route[1] in OTHER_HOSTS else provider_for(model)
            if before.endswith("anthropic."):
                host = "bedrock"
            elif re.search(r"openrouter/([\w-]+/)?$", before) or is_gateway_name(model):
                host = "openrouter"
            hits.append(Hit(path, number, model, host))
    return hits


def project_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for directory, subdirectories, names in os.walk(root):
        if "pyvenv.cfg" in names:  # a Python environment, whatever its name
            subdirectories.clear()
            continue
        subdirectories[:] = sorted(name for name in subdirectories if name not in SKIP_DIRS)
        yield from (Path(directory, name) for name in sorted(names))


def scan_path(root: Path) -> Scan:
    base = root if root.is_dir() else root.parent
    count = env_files = 0
    hits: list[Hit] = []
    skipped: list[str] = []
    for path in project_files(root):
        name = path.relative_to(base).as_posix()
        if path.name.startswith(".env") and path.name not in ENV_EXAMPLES:
            env_files += 1
        elif path.name in ENV_EXAMPLES or (path.suffix.lower() in SUFFIXES and path.name not in SKIP_FILES):
            try:
                text = (
                    path.read_text(encoding="utf-8", errors="ignore") if path.stat().st_size <= MAX_FILE_BYTES else None
                )
            except OSError:
                text = None
            if text is None:
                skipped.append(name)
                continue
            count += 1
            hits += scan_text(name, text)
    return Scan(count, env_files, skipped, hits)


def find_models(hits: Iterable[Hit], today: dt.date, days: int) -> list[Found]:
    """One entry per model and host, the most urgent first."""
    places: dict[tuple[str, str], list[str]] = {}
    for hit in hits:
        place = f"{hit.path}:{hit.line}"
        if place not in (known := places.setdefault((hit.model, hit.provider), [])):
            known.append(place)
    listed = load_retirements()
    found = []
    for (model, provider), used_at in places.items():
        if provider in OTHER_HOSTS:
            found.append(Found(model, provider, Status.UNKNOWN, used_at))
            continue
        retirement = find_retirement(model)
        if retirement is None:
            found.append(Found(model, provider, Status.OK, used_at))
            continue
        days_left = (retirement.date - today).days if retirement.date else None
        if days_left is None or days_left < 0:
            status = Status.REROUTED if retirement.rerouted else Status.ENDED
        else:
            status = Status.ENDING if days_left <= days else Status.OK
        found.append(
            Found(
                model=model,
                provider=provider,
                status=status,
                places=used_at,
                date=retirement.date,
                days_left=days_left,
                replacement=final_replacement(retirement, listed),
                source=retirement.source,
            )
        )
    order = list(Status)
    return sorted(found, key=lambda item: (order.index(item.status), item.date or today, item.model))
