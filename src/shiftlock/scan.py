"""Find hosted-model IDs in a project and say which ones shut down soon. Never opens `.env` files."""

import datetime as dt
import os
import re
import stat
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

from shiftlock.calls import Call, calls_in
from shiftlock.config import CONFIG_FILE, MAP_FILE
from shiftlock.files import encoding
from shiftlock.retirements import final_replacement, find_retirement, last_versions, load_retirements
from shiftlock.source import without_comments

WEB = {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts", ".vue", ".svelte", ".astro", ".html", ".php"}
CODE = {
    ".py",
    ".ipynb",
    ".go",
    ".rs",
    ".rb",
    ".java",
    ".kt",
    ".kts",
    ".scala",
    ".groovy",
    ".cs",
    ".fs",
    ".vb",
    ".swift",
}
MORE_CODE = {".dart", ".ex", ".exs", ".clj", ".lua", ".r", ".jl", ".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".pl"}
SCRIPTS = {".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd", ".gradle", ".dockerfile"}
SETTINGS = {".yaml", ".yml", ".json", ".jsonc", ".json5", ".toml", ".ini", ".cfg", ".conf", ".properties", ".xml"}
MORE_SETTINGS = {".tf", ".tfvars", ".hcl", ".prompty"}
SUFFIXES = WEB | CODE | MORE_CODE | SCRIPTS | SETTINGS | MORE_SETTINGS
WITHOUT_SUFFIX = {"dockerfile", "makefile", "justfile", "procfile", "jenkinsfile"}
ENV_EXAMPLES = {f".env.{word}" for word in ("example", "sample", "template", "dist")} | {
    f"{word}.env" for word in ("example", "sample", "template")
}
SKIP_FILES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    CONFIG_FILE.name,
    MAP_FILE.name,
}  # ours name the old model on purpose
PICTURES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp", ".avif", ".bmp", ".pdf"}
MEDIA = PICTURES | {".mp3", ".wav", ".mp4", ".mov", ".webm", ".woff", ".woff2", ".ttf", ".otf", ".eot"}
NOT_WORTH_NAMING = MEDIA | {".lock", ".sum", ".map", ".pyc"}
DEPENDENCIES = {"node_modules", "vendor", "site-packages", ".tox"}
BUILD_OUTPUT = {"dist", "build", "target", ".next", ".nuxt", "__pycache__", ".mypy_cache"}
SKIP_DIRS = DEPENDENCIES | BUILD_OUTPUT | {".git", ".hg", ".shiftlock"}
MAX_FILE_BYTES = 1_000_000
OTHER_KINDS = re.compile(
    r"tts|whisper|transcribe|audio|realtime|live|image|dall-e|sora|moderation|embedding|similarity|search|research"
    r"|code|computer|davinci|babbage|curie|-ada-|instruct|completions|-pro"
)

LONGEST_NAME = 80
AROUND = 100  # letters before and after a name that say what it is
NEARBY = 3  # lines
QUOTES = {'"', "'", "`"}
FAMILY = re.compile(
    r"(?:gpt|gemini)-\d(?:[a-z0-9-]|\.\d)*"
    r"|chatgpt-[a-z0-9-]*\d[a-z0-9-]*"
    r"|o[1-9]-[a-z][a-z0-9-]*"
    r"|claude-(?:opus|sonnet|haiku|fable|mythos)-\d(?:[a-z0-9-]|\.\d)*"
    r"|claude-\d(?:[.-]\d)?-(?:opus|sonnet|haiku)[a-z0-9-]*"
    r"|claude-(?:instant-)?v\d"
)
SETTING = re.compile(r"model[\w-]*[\"'\s:=\[\](]+$", re.IGNORECASE)  # model: o3
SIGN_OF_AI = re.compile(r"openai|gpt-?\d|o\d-(?:mini|pro|preview|deep)|claude|gemini", re.IGNORECASE)
PART_OF_NAME = re.compile(r"startswith|includes\([\"']$", re.IGNORECASE)  # name.includes("o1")
# ChatModel.GPT_4O, openai.ChatModelGPT4o, anthropic.ModelClaudeOpus4_5
CONSTANT = re.compile(r"\b(\w*Model(?:Name|s|ID)?(?:\.|::)?|(?:openai|anthropic)\.)(?!\w*Model)([A-Z]\w*)")

# sashabaranov/go-openai: GPT4Turbo0125 = "gpt-4-0125-preview"
GO_NAMES = {f"gpt4turbo{version}": f"gpt4{version}preview" for version in ("0125", "1106")}

PROVIDERS = {"openai", "anthropic", "google"}
STARTS = {"claude": "anthropic", "gemini": "google"}
# "openai/gpt-4o" names a model; "images/gpt-4o" is just a path.
ROUTES = PROVIDERS | {"gemini", "models"}
# These keep their own shutdown dates, so the providers' dates don't apply.
HOST = re.compile(
    r"(?:google-)?(?:azure|bedrock|vertex|openrouter|vercel|github|databricks|replicate|perplexity|deepinfra|together"
    r"|snowflake|aihubmix|opencode)[\w-]*"
)
# anthropic.claude-opus-4-1, us.openai.gpt-5.6-sol. Without the region, "openai.gpt-4.1" is some app's own name.
BEDROCK = re.compile(r"anthropic\.$|\b(?:us|us-gov|eu|ap|apac|jp|au|ca|global)\.openai\.$")
# AZURE_OPENAI_DEPLOYMENT=gpt-4o, AzureChatOpenAI(temperature=0, model="gpt-4o")
HOST_IN_SETTING = re.compile(
    r"(azure|bedrock|openrouter|vertex)[\w.-]*[\"']?\s*(?:\([^()]*)?[:=(]\s*[\"']?$", re.IGNORECASE
)


class Status(StrEnum):
    ENDED = "ended"
    REROUTED = "rerouted"
    ENDING = "ending"
    LATER = "later"
    UNKNOWN = "unknown"
    NOT_LISTED = "not_listed"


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
    other_types: dict[str, int]  # files that weren't opened, by the end of their name
    hits: list[Hit]
    in_code: list[Hit]  # the same without comments, to tell which model a call uses
    calls: list[Call]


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
    listed_as: str | None = None

    def to_json(self) -> dict[str, Any]:
        return vars(self) | {"date": self.date and self.date.isoformat()}


@cache
def name_pattern() -> re.Pattern[str]:
    """Anything that starts like a model ID. Trying all listed IDs at every character is 10 times slower."""
    starts = {"gpt", "chatgpt", "claude", "gemini"} | {model.split("-")[0] for model in load_retirements()}
    names = [f"{start}-[a-z0-9]" for start in sorted(starts) if not re.fullmatch(r"o\d", start)]
    return re.compile(rf"(?:{'|'.join(names)})[a-z0-9.-]{{0,{LONGEST_NAME}}}|o[1-9](?:-[a-z0-9-]{{1,{LONGEST_NAME}}})?")


def is_model(name: str, before: str, after: str, near: str) -> bool:
    if re.search(r"[\w@]$|(?<!databricks)-$|(?<!anthropic)(?<!openai)\.$", before):
        return False  # the end of a longer name
    if re.match(r"[\w/-]|\.\w|@(?!\d{8}|latest|default)", after):
        return False  # a longer name, a path or a package
    if re.fullmatch(r"o\d", name):
        return is_short_name(name, before, after, near)
    return bool(find_retirement(name) or FAMILY.fullmatch(name))


def is_short_name(name: str, before: str, after: str, near: str) -> bool:
    """A bare o1 is a model, but also an ID in people's tests: it needs a model setting, or signs of AI nearby."""
    if name not in load_retirements() or PART_OF_NAME.search(before) or "startswith" in after.lower():
        return False
    is_quoted = before[-1:] in QUOTES | {"/", ":"} and after[:1] in QUOTES
    return bool(SETTING.search(before)) or (is_quoted and bool(SIGN_OF_AI.search(near)))


def is_gateway_name(model: str) -> bool:
    """Anthropic writes claude-opus-4-5; gateways write claude-opus-4.5. Its oldest IDs do have a dot."""
    return model.startswith("claude-") and "." in model and find_retirement(model) is None


def host_of(model: str, before: str, after: str) -> str | None:
    """Who serves the model, or None if the text is a path and not a model."""
    route = re.split(r"[^\w.@:/-]", before)[-1]
    parts = [part.lower() for part in re.split("[/:]", route) if part]
    if other := next(filter(HOST.fullmatch, parts), None):
        return other
    if "publishers" in parts or (after.startswith("@") and model.startswith("claude-")):
        return "vertex_ai"
    if BEDROCK.search(route):
        return "bedrock"
    if named := HOST_IN_SETTING.search(before):
        return "vertex_ai" if named[1].lower() == "vertex" else named[1].lower()
    if is_gateway_name(model):
        return "openrouter"
    if not route.endswith("/"):
        return provider_for(model)
    if re.split(r"[^\w-]", route.lower())[-2] in ROUTES or parts[-2:] == ["openai", "responses"]:
        return provider_for(model)
    is_setting = "//" not in route and SETTING.search(before.removesuffix(route))
    return parts[0] if parts and is_setting else None  # model="our-proxy/gpt-4o"


def provider_for(model: str) -> str:
    listed = find_retirement(model)
    if listed:
        return listed.provider
    return next((provider for start, provider in STARTS.items() if model.startswith(start)), "openai")


def squeeze(name: str) -> str:
    """What gpt-3.5-turbo, GPT_3_5_TURBO, GPT3_5Turbo and GPT3Dot5Turbo have in common."""
    return re.sub(r"[^a-z0-9]|dot", "", name.lower())


@cache
def listed_constants() -> Mapping[str, str]:
    """The listed models by what is left of them in a constant."""
    listed, undated = load_retirements(), last_versions()
    latest = {squeeze(name) + "latest": f"{name}-latest" for name in undated if name.startswith("claude-")}
    short = {squeeze(name.removeprefix("chat")): name for name in listed if name.startswith("chatgpt-")}
    return latest | short | {squeeze(name): name for name in [*undated, *listed]}


def model_of(constant: str) -> str | None:
    """The model ID, or the constant itself if it looks like a model that isn't on our list."""
    squeezed = squeeze(constant)
    without_date = re.sub(r"\d{8}$", "", squeezed)
    without_family = re.sub(r"^(?:gpt3|codex)", "", squeezed)  # GPT3TextDavinci003 in a Go library
    for name in (squeezed, without_date, without_family):
        if model := listed_constants().get(GO_NAMES.get(name, name)):
            return model
    return constant if re.match(r"(?:chat)?gpt\d|claude\w*\d|gemini\d|o\d", squeezed) else None


def models_in(lines: list[str], index: int) -> Iterator[tuple[str, str]]:
    """Each model that this line names, and who serves it."""
    line = lines[index]
    for match in name_pattern().finditer(line):
        name = match.group().rstrip(".-")
        start, end = match.start(), match.start() + len(name)
        before, after = line[max(0, start - AROUND) : start], line[end : end + AROUND]
        nearby = (other[:AROUND] for other in lines[max(0, index - NEARBY) : index + NEARBY + 1])
        if is_model(name, before, after, "\n".join([before, after, *nearby])) and (
            host := host_of(name, before, after)
        ):
            yield name, host
    if "Model" not in line and "openai." not in line and "anthropic." not in line:
        return
    for match in CONSTANT.finditer(line):
        model = model_of(match[2])
        if model and (len(model) > 2 or re.search("chat|openai", match[1], re.IGNORECASE)):  # O3 can also be ozone
            yield model, provider_for(model.lower())


def is_for_chat(model: str) -> bool:
    """Can shiftlock test it? Not if it's for speech, pictures or embeddings, or only for OpenAI's other interfaces."""
    return not OTHER_KINDS.search(model)


def scan_text(path: str, text: str) -> list[Hit]:
    lines = text.split("\n")
    return [Hit(path, index + 1, *found) for index in range(len(lines)) for found in models_in(lines, index)]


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


def is_env_file(name: str) -> bool:
    return (name.startswith(".env") or name.endswith(".env")) and name not in ENV_EXAMPLES


def is_code_or_settings(path: Path) -> bool:
    starts_like = path.name.lower().split(".")[0]
    return path.name in ENV_EXAMPLES or path.suffix.lower() in SUFFIXES or starts_like in WITHOUT_SUFFIX


def read(path: Path) -> str | None:
    """The text, or None if the file is too large, not readable or no file at all, such as a pipe."""
    try:
        about = path.stat()
        if not stat.S_ISREG(about.st_mode) or about.st_size > MAX_FILE_BYTES:
            return None
        content = path.read_bytes()
    except OSError:
        return None
    return content.decode(encoding(content), errors="ignore").replace("\r\n", "\n").replace("\r", "\n")


def scan_path(root: Path) -> Scan:
    base = root if root.is_dir() else root.parent
    count = env_files = 0
    hits: list[Hit] = []
    in_code: list[Hit] = []
    calls: list[Call] = []
    skipped: list[str] = []
    other_types: Counter[str] = Counter()
    for path in project_files(root):
        if is_env_file(path.name):
            env_files += 1
        elif path.name in SKIP_FILES or path.suffix.lower() in NOT_WORTH_NAMING:
            continue
        elif path != root and not is_code_or_settings(path):
            other_types[path.suffix.lower() or "no ending"] += 1
        elif (text := read(path)) is None:
            skipped.append(path.relative_to(base).as_posix())
        else:
            count += 1
            name = path.relative_to(base).as_posix()
            if found := scan_text(name, text):
                hits += found
                in_code += scan_text(name, without_comments(name, text))
            calls += calls_in(name, text)
    most_first = dict(sorted(other_types.items(), key=lambda item: (-item[1], item[0])))
    return Scan(count, env_files, skipped, most_first, hits, in_code, calls)


def look_up(model: str, provider: str, places: list[str], today: dt.date, days: int) -> Found:
    if provider not in PROVIDERS:
        return Found(model, provider, Status.UNKNOWN, places)
    retirement = find_retirement(model)
    if retirement is None:
        return Found(model, provider, Status.NOT_LISTED, places)
    days_left = (retirement.date - today).days if retirement.date else None
    if days_left is None or days_left < 0:
        status = Status.REROUTED if retirement.rerouted else Status.ENDED
    else:
        status = Status.ENDING if days_left <= days else Status.LATER
    return Found(
        model=model,
        provider=provider,
        status=status,
        places=places,
        date=retirement.date,
        days_left=days_left,
        replacement=final_replacement(retirement, load_retirements()),
        source=retirement.source,
        listed_as=retirement.model,
    )


def find_models(hits: Iterable[Hit], today: dt.date, days: int) -> list[Found]:
    """One entry per model and host, the most urgent first."""
    places: dict[tuple[str, str], list[str]] = {}
    for hit in hits:
        known = places.setdefault((hit.model, hit.provider), [])
        place = f"{hit.path}:{hit.line}"
        if known[-1:] != [place]:  # the hits come in order
            known.append(place)
    found = [look_up(model, provider, used_at, today, days) for (model, provider), used_at in places.items()]
    order = list(Status)
    return sorted(found, key=lambda item: (order.index(item.status), item.date or today, item.model))
