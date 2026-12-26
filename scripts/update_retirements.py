"""Rebuild src/shiftlock/data/retirements.yaml from the providers' own pages.

    uv run python scripts/update_retirements.py

Read the diff before committing it: the pages are written for people and their layout can change.
"""

import calendar
import re
import sys
from collections.abc import Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import yaml
from anthropic.resources.messages.messages import DEPRECATED_MODELS

OUTPUT = Path(__file__).parent.parent / "src" / "shiftlock" / "data" / "retirements.yaml"
HEADER = """\
# Announced model shutdowns, copied from the providers' own pages by scripts/update_retirements.py.
# `rerouted` means that the provider answers requests for the old model with the replacement.
"""
CODE = re.compile(r"`([^`]+)`")
# An ID needs a hyphen: "ada" or "davinci" alone would match ordinary words in people's code.
MODEL_ID = re.compile(r"[a-z0-9.]+(?:-[a-z0-9.]+)+|o[1-9]")
MONTHS = {name: number for number, name in enumerate(calendar.month_abbr) if name}
WITHOUT_DATE = {"", "N/A", "No shutdown date announced"}
LIBRARY = "https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/resources/messages/messages.py"

Row = dict[str, Any]


class UnreadableRowError(ValueError):
    """A model with a date that we can't read. Leaving it out would say that the model stays."""


def markdown_tables(text: str) -> Iterator[dict[str, str]]:
    header: list[str] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            header = []
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not header:
            header = cells
        elif not all(set(cell) <= set(":- ") for cell in cells):
            yield dict(zip(header, cells, strict=False))


def html_tables(text: str) -> Iterator[dict[str, str]]:
    header: list[str] = []
    for row in re.findall(r"<tr.*?</tr>", text, re.DOTALL):
        cells = [
            " ".join(re.sub(r"<[^>]+>", " ", cell).split()) for cell in re.findall(r"<t[dh].*?</t[dh]>", row, re.DOTALL)
        ]
        if "Shutdown date" in cells:  # body rows use <th> cells too, so the tag says nothing
            header = cells
        else:
            yield dict(zip(header, cells, strict=False))


def parse_date(text: str, models: list[str]) -> date | None:
    if text.strip("* ") in WITHOUT_DATE:
        return None
    try:
        if iso := re.search(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(iso[0])
        month, day, year = re.findall(r"\b([A-Z][a-z]{2})[a-z]*\.? (\d{1,2})[a-z]*, (\d{4})", text)[0]
        return date(int(year), MONTHS[month], int(day))
    except (ValueError, LookupError):
        raise UnreadableRowError(f"can't read the date of {', '.join(models)}: {text}") from None


def entry(models: str, replacement: str, when: str, rerouted: bool = False) -> Row | None:
    ids = [name for name in CODE.findall(models) if MODEL_ID.fullmatch(name)]
    day = parse_date(when, ids) if ids else None
    if not ids or not (day or rerouted):
        return None
    row: Row = {"date": day} if day else {}
    if CODE.search(replacement):
        row["replacement"] = replacement.replace("`", "")
    if rerouted:
        row["rerouted"] = True
    return row | {"models": ids}


def parse_openai(text: str) -> list[Row]:
    rows = (
        entry(
            row.get("Affected model") or row.get("Affected model or feature") or "",
            row.get("Recommended replacement") or row.get("Listed replacement") or "",
            row.get("Shutdown date", ""),
        )
        for row in markdown_tables(text)
    )
    return [row for row in rows if row]


def parse_anthropic(text: str) -> list[Row]:
    rows = (
        entry(
            row.get("Deprecated model", ""),
            row.get("Recommended replacement", ""),
            row.get("Retirement date", ""),
        )
        for row in markdown_tables(text)
    )
    found = [row for row in rows if row]
    for alias in re.findall(r"This retirement includes `([^`]+)`", text):
        for row in found:
            if any(re.fullmatch(re.escape(alias) + r"-\d{8}", model) for model in row["models"]):
                row["models"].append(alias)
    return found


def parse_google(text: str) -> list[Row]:
    rows = []
    for row in html_tables(text):
        name, _, detail = row.get("Recommended replacement", "").partition("(")
        rerouted = re.search(r"\broutes?\b", detail) is not None
        rows.append(entry(row.get("Model", ""), name.strip(), row.get("Shutdown date", ""), rerouted))
    return [row for row in rows if row]


def add_from_library(rows: list[Row], library: Mapping[str, str]) -> None:
    """Anthropic's page leaves out a few names, such as claude-opus-4-0 for claude-opus-4-20250514."""
    known = {model: row for row in rows for model in row["models"]}
    for model in (name for name in library if name not in known):
        dated = re.compile(re.escape(re.sub(r"-(?:0|latest)$", "", model)) + r"-\d{8}")
        same = next((row for name, row in known.items() if dated.fullmatch(name)), None)
        if same:
            same["models"].append(model)
        else:
            rows.append({"date": parse_date(library[model], [model]), "source": LIBRARY, "models": [model]})


def no_longer_listed(old: list[Row], new: list[Row]) -> list[Row]:
    """What a provider has removed from its page. The models are still gone."""
    known = {model for row in new for model in row["models"]}
    left = [row | {"models": [model for model in row["models"] if model not in known]} for row in old]
    return [row for row in left if row["models"]]


def merge(rows: list[Row]) -> list[Row]:
    """One row per date, replacement and source, so a changed page gives a short diff."""
    merged: dict[tuple[Any, ...], Row] = {}
    for row in rows:
        key = (row.get("date"), row.get("replacement"), row.get("rerouted"), row.get("source"))
        if key in merged:
            merged[key]["models"].extend(row["models"])
        else:
            merged[key] = row
    return list(merged.values())


PAGES = {
    "openai": (
        "https://developers.openai.com/api/docs/deprecations",
        "https://developers.openai.com/api/docs/deprecations.md",
        parse_openai,
    ),
    "anthropic": (
        "https://platform.claude.com/docs/en/about-claude/model-deprecations",
        "https://platform.claude.com/docs/en/about-claude/model-deprecations.md",
        parse_anthropic,
    ),
    "google": (
        "https://ai.google.dev/gemini-api/docs/deprecations",
        "https://aistudio.google.com/docs/deprecations.md",
        parse_google,
    ),
}


def main() -> None:
    document: dict[str, Any] = {}
    before = yaml.safe_load(OUTPUT.read_text(encoding="utf-8"))
    for provider, (source, page, parse) in PAGES.items():
        request = Request(page, headers={"User-Agent": "shiftlock"})  # noqa: S310 - fixed https URLs above
        with urlopen(request, timeout=60) as response:  # noqa: S310
            rows = parse(response.read().decode("utf-8"))
        if len(rows) < 10:
            sys.exit(f"only {len(rows)} rows read from {page}; its layout has probably changed")
        if provider == "anthropic":
            add_from_library(rows, DEPRECATED_MODELS)
        if kept := no_longer_listed(before[provider]["shutdowns"], rows):
            print(f"{provider}: no longer on the page, kept:", *(model for row in kept for model in row["models"]))
        shutdowns = merge(rows + kept)
        document[provider] = {"source": source, "checked": date.today(), "shutdowns": shutdowns}
        print(f"{provider}: {len(shutdowns)} rows, {sum(len(row['models']) for row in shutdowns)} model IDs")
    body = yaml.safe_dump(document, sort_keys=False, width=110, default_flow_style=None)
    OUTPUT.write_text(HEADER + body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
