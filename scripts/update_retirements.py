"""Rebuild src/shiftlock/data/retirements.yaml from the providers' own pages.

    uv run python scripts/update_retirements.py

Read the diff before committing it: the pages are written for people and their layout can change.
"""

import re
import sys
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import yaml

OUTPUT = Path(__file__).parent.parent / "src" / "shiftlock" / "data" / "retirements.yaml"
HEADER = """\
# Announced model shutdowns, copied from the providers' own pages by scripts/update_retirements.py.
# `rerouted` means that the provider answers requests for the old model with the replacement.
"""
CODE = re.compile(r"`([^`]+)`")
# An ID needs a hyphen: "ada" or "davinci" alone would match ordinary words in people's code.
MODEL_ID = re.compile(r"[a-z0-9.]+(?:-[a-z0-9.]+)+|o[1-9]")

Row = dict[str, Any]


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


def parse_date(text: str) -> date | None:
    text = text.strip("* ")
    for style in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, style).date()
        except ValueError:
            continue
    return None


def entry(models: str, replacement: str, day: date | None, rerouted: bool = False) -> Row | None:
    ids = [name for name in CODE.findall(models) if MODEL_ID.fullmatch(name)]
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
            parse_date(row.get("Shutdown date", "")),
        )
        for row in markdown_tables(text)
    )
    return [row for row in rows if row]


def parse_anthropic(text: str) -> list[Row]:
    rows = (
        entry(
            row.get("Deprecated model", ""),
            row.get("Recommended replacement", ""),
            parse_date(row.get("Retirement date", "")),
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
        rows.append(entry(row.get("Model", ""), name.strip(), parse_date(row.get("Shutdown date", "")), rerouted))
    return [row for row in rows if row]


def merge(rows: list[Row]) -> list[Row]:
    """One row per date and replacement, so a changed page gives a short diff."""
    merged: dict[tuple[Any, ...], Row] = {}
    for row in rows:
        key = (row.get("date"), row.get("replacement"), row.get("rerouted"))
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
    for provider, (source, page, parse) in PAGES.items():
        request = Request(page, headers={"User-Agent": "shiftlock"})  # noqa: S310 - fixed https URLs above
        with urlopen(request, timeout=60) as response:  # noqa: S310
            shutdowns = merge(parse(response.read().decode("utf-8")))
        if len(shutdowns) < 10:
            sys.exit(f"only {len(shutdowns)} rows read from {page}; its layout has probably changed")
        document[provider] = {"source": source, "checked": date.today(), "shutdowns": shutdowns}
        print(f"{provider}: {len(shutdowns)} rows, {sum(len(row['models']) for row in shutdowns)} model IDs")
    body = yaml.safe_dump(document, sort_keys=False, width=110, default_flow_style=None)
    OUTPUT.write_text(HEADER + body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
