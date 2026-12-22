"""Flag scanned models that are scheduled to shut down soon, using hand-kept official dates."""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
from importlib.resources import files
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from shiftlock.errors import ConfigError
from shiftlock.scan import Hit


class Retirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    provider: str
    shutdown_date: date
    source: str
    checked: date


class Replacement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    replacement: str
    source: str
    checked: date


@dataclass
class Alert:
    model: str
    provider: str
    shutdown_date: str
    days_left: int
    replacement: str | None
    source: str
    checked: str
    locations: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _data(name: str) -> Any:
    return yaml.safe_load(files("shiftlock").joinpath(f"data/{name}").read_text(encoding="utf-8"))


def load_retirements() -> dict[str, Retirement]:
    try:
        entries = [Retirement.model_validate(entry) for entry in _data("retirements.yaml") or []]
    except ValidationError as error:
        raise ConfigError(f"invalid retirements.yaml entry: {error}") from error
    return {entry.model: entry for entry in entries}


def load_replacements() -> dict[str, Replacement]:
    try:
        return {model: Replacement.model_validate(value) for model, value in (_data("replacements.yaml") or {}).items()}
    except ValidationError as error:
        raise ConfigError(f"invalid replacements.yaml entry: {error}") from error


def find_alerts(hits: list[Hit], today: date, days: int) -> list[Alert]:
    """Models in `hits` that shut down within `days` of `today` (or already have)."""
    retirements = load_retirements()
    replacements = load_replacements()
    locations: dict[str, list[str]] = defaultdict(list)
    for hit in hits:
        locations[hit.model].append(f"{hit.path}:{hit.line}")
    alerts: list[Alert] = []
    for model, places in locations.items():
        retirement = retirements.get(model)
        if retirement is None:
            continue
        days_left = (retirement.shutdown_date - today).days
        if days_left > days:
            continue
        replacement = replacements.get(model)
        alerts.append(
            Alert(
                model=model,
                provider=retirement.provider,
                shutdown_date=retirement.shutdown_date.isoformat(),
                days_left=days_left,
                replacement=replacement.replacement if replacement else None,
                source=retirement.source,
                checked=retirement.checked.isoformat(),
                locations=places,
            )
        )
    return sorted(alerts, key=lambda alert: (alert.shutdown_date, alert.model))


def watch_report(
    root: str,
    files_scanned: int,
    hits: list[Hit],
    alerts: list[Alert],
    today: date,
    days: int,
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """The `WatchReport` JSON (types in web/src/lib/contract.ts)."""
    from datetime import UTC, datetime

    from shiftlock import __version__

    return {
        "shiftlock_version": __version__,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "today": today.isoformat(),
        "days": days,
        "scan": {"root": root, "files_scanned": files_scanned, "hits": [hit.to_json() for hit in hits]},
        "alerts": [alert.to_json() for alert in alerts],
        "runs": runs,
    }
