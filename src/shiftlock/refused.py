"""Which settings in the code does the new model refuse? Found by reading the calls, without an API key."""

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from shiftlock.calls import UNKNOWN, Call, Setting
from shiftlock.config import FixConfig
from shiftlock.fix import FORCED_CALL, HARMLESS, KNOWN_REFUSALS, KnownRefusal, describe
from shiftlock.retirements import replacements
from shiftlock.scan import Hit, is_for_chat

IN_THE_CODE = {"tools": ("tools", "functions"), FORCED_CALL: ("tool_choice",)}
FORCES_A_TOOL = re.compile(r"[\"']?type[\"']?\s*:\s*[\"'](?:tool|any)[\"']")


@dataclass(frozen=True)
class Refused:
    model: str
    setting: str  # in words, such as "temperature other than 1"
    places: list[str]
    fix: str | None
    no_fix: str | None  # what to do instead, if no setting helps
    source: str | None  # the provider's page on this. None if we only saw it in our own test

    def to_json(self) -> dict[str, Any]:
        return dict(vars(self))


def refused_settings(calls: Iterable[Call], hits: list[Hit]) -> list[Refused]:
    """One entry for each new model and setting, with every line that sends it."""
    hits_in: dict[str, list[Hit]] = defaultdict(list)
    for hit in hits:
        hits_in[hit.path].append(hit)
    reasons: dict[tuple[str, str], list[KnownRefusal]] = defaultdict(list)
    places: dict[tuple[str, str], list[str]] = defaultdict(list)
    for call in calls:
        for model in new_models(call, hits_in[call.path], hits):
            for known in KNOWN_REFUSALS:
                if known.concerns(model) and (sent := sent_setting(call, known)):
                    words, setting = sent
                    if known not in reasons[model, words]:
                        reasons[model, words].append(known)
                    if (place := f"{call.path}:{setting.line}") not in places[model, words]:
                        places[model, words].append(place)
    return [
        to_refused(model, words, places[model, words], reasons[model, words])
        for model, words in sorted(reasons, key=lambda key: (key[0], KNOWN_REFUSALS.index(reasons[key][0])))
    ]


def to_refused(model: str, words: str, places: list[str], reasons: list[KnownRefusal]) -> Refused:
    fixes = [known.fix for known in reasons if known.fix]
    set_ = {name: value for fix in fixes for name, value in fix.set.items()}
    remove = list(dict.fromkeys(name for fix in fixes for name in fix.remove))
    return Refused(
        model=model,
        setting=words,
        places=places,
        fix=describe(FixConfig(set=set_, remove=remove)) if len(fixes) == len(reasons) else None,
        no_fix=next((known.dead_end for known in reasons if not known.fix), None),
        source=next((known.source for known in reasons if known.source), None),
    )


def new_models(call: Call, in_file: list[Hit], in_project: list[Hit]) -> list[str]:
    """What this call will ask for: the replacement of the model in the call, or else of the models in its file.

    If the file names none, a model elsewhere in the project counts, but only if there is no other to choose from.
    """
    lines = range(call.model_line, call.model_line + call.model.count("\n") + 1)
    on_line = [hit for hit in in_file if hit.line in lines]
    if in_call := [hit for hit in on_line if hit.model in call.model] or on_line:
        return [model for model in replacements_of(in_call, call.provider) if refuses_something(model)]
    if re.fullmatch(r"([\"'`])[^\"'`]*\1", call.model):
        return []  # a model that shiftlock doesn't know
    models = replacements_of(in_file, call.provider)
    if not models and len(models := replacements_of(in_project, call.provider)) > 1:
        return []
    return [model for model in models if refuses_something(model)]


def replacements_of(hits: list[Hit], provider: str) -> list[str]:
    """The new chat models for these old ones. A current model stays."""
    old = {hit.model for hit in hits if hit.provider == provider and is_for_chat(hit.model)}
    return sorted({next(iter(replacements(model)), model) for model in old})


def refuses_something(model: str) -> bool:
    return any(known.concerns(model) for known in KNOWN_REFUSALS)


def sent_setting(call: Call, known: KnownRefusal) -> tuple[str, Setting] | None:
    """The refused setting in this call, in words, and where it stands."""
    needs = known.fix.set if known.fix else {}
    if needs and all(call.settings.get(name, NOTHING).value in (value, UNKNOWN) for name, value in needs.items()):
        return None  # the code does already what helps, or at least it may
    for name in IN_THE_CODE.get(known.setting, (known.setting,)):
        setting = call.settings.get(name)
        if setting and setting.value != HARMLESS.get(name):
            words = in_words(name, setting, known)
            return (words, setting) if words else None
    return None


NOTHING = Setting(0, None)


def in_words(name: str, setting: Setting, known: KnownRefusal) -> str | None:
    """None if the new model takes this value after all."""
    if known.setting == FORCED_CALL:
        return "tool_choice that forces a tool" if FORCES_A_TOOL.search(str(setting.value)) else None
    if name == "reasoning_effort":
        return "reasoning_effort none" if setting.value == "none" else None
    if name in HARMLESS:
        return name if HARMLESS[name] is False else f"{name} other than {HARMLESS[name]}"
    return f"{name} without reasoning_effort none" if known.fix and known.fix.set else name
