"""Which settings in the code does the new model refuse? Found by reading the calls, without an API key."""

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from shiftlock.calls import UNKNOWN, Call, Piece, Setting
from shiftlock.config import FixConfig
from shiftlock.fix import FORCED_CALL, HARMLESS, KNOWN_REFUSALS, KnownRefusal, describe
from shiftlock.retirements import replacements
from shiftlock.scan import Hit, is_for_chat, squeeze

IN_THE_CODE = {"tools": ("tools", "functions"), FORCED_CALL: ("tool_choice",)}
FORCES_A_TOOL = re.compile(
    r"\btype[\"']?\s*(?:=>|[:=])\s*[:\"'](?:tool|any)\b"
    r"|\bToolChoice(?:Tool|Any)(?:Param)?\b|\bOf(?:Tool|Any)\s*:"  # in the libraries for Python, C# and Go
)
IN_QUOTES = re.compile(r"([\"'`])([\w./:@+-]+)\1")
IS_A_KEY = re.compile(r"(?:\w[(\[]|[=!]=)\s*$")  # getenv("MODEL"), settings["model"], size == "small"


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


@dataclass(frozen=True)
class CallsRead:
    refused: list[Refused]
    read: int  # calls whose new model and settings we know
    open: list[str]  # where the code leaves the model, the host or some settings of a call open


def refused_settings(calls: Iterable[Call], hits: list[Hit]) -> CallsRead:
    """One entry for each new model and setting, with every line that sends it."""
    read, left_open = 0, []
    hits_in: dict[str, list[Hit]] = defaultdict(list)
    for hit in hits:
        hits_in[hit.path].append(hit)
    reasons: dict[tuple[str, str], list[KnownRefusal]] = defaultdict(list)
    places: dict[tuple[str, str], list[str]] = defaultdict(list)
    for call in calls:
        models = new_models(call, hits_in[call.path], hits)
        if models is None or (models and call.is_open):
            left_open.append(f"{call.path}:{call.models[0].line}")
        else:
            read += bool(models)
        for model in models or ():
            for known in KNOWN_REFUSALS:
                if known.concerns(model) and (sent := sent_setting(call, known)):
                    words, setting = sent
                    if known not in reasons[model, words]:
                        reasons[model, words].append(known)
                    if (place := f"{call.path}:{setting.line}") not in places[model, words]:
                        places[model, words].append(place)
    refused = [
        to_refused(model, words, places[model, words], reasons[model, words])
        for model, words in sorted(reasons, key=lambda key: (key[0], KNOWN_REFUSALS.index(reasons[key][0])))
    ]
    return CallsRead(refused, read, left_open)


def to_refused(model: str, words: str, places: list[str], reasons: list[KnownRefusal]) -> Refused:
    without_it = [known for known in reasons if known.fix and not known.fix.set]
    reasons = without_it or reasons  # a setting that is no longer sent needs no other step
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


def new_models(call: Call, in_file: list[Hit], in_project: list[Hit]) -> list[str] | None:
    """What this call will ask for: the replacements of its models. An empty list if it asks for somebody else's.

    If the code doesn't say, a model elsewhere in the file counts, or else in the project, but only if there is no other
    to choose from. Otherwise None.
    """
    named = [hit for piece in call.models for hit in hits_of(piece, in_file)]
    if ours := replacements_of(named, call.provider):
        return ours
    if named or any(names_another_model(piece.text) for piece in call.models):
        return []
    models = replacements_of(in_file, call.provider)
    if not models and call.provider:
        models = replacements_of(in_project, call.provider)
    return models if len(models) == 1 else None


def hits_of(piece: Piece, in_file: list[Hit]) -> list[Hit]:
    """The models that this piece of code names, as a text or as a constant such as ChatModelGPT4oMini."""
    lines = range(piece.line, piece.line + piece.text.count("\n") + 1)
    names = [squeeze(name) for name in re.findall(r"[\w.-]+", piece.text)]
    return [hit for hit in in_file if hit.line in lines and any(name.endswith(squeeze(hit.model)) for name in names)]


def names_another_model(text: str) -> bool:
    """An ID that isn't on our list, such as "llama-3.3-70b"."""
    return any(
        not found[2].isupper() and not IS_A_KEY.search(text, 0, found.start()) for found in IN_QUOTES.finditer(text)
    )


def replacements_of(hits: list[Hit], provider: str | None) -> list[str]:
    """The new chat models for these old ones. A current model stays."""
    ours = {provider} if provider else {"openai", "anthropic"}
    old = {hit.model for hit in hits if hit.provider in ours and is_for_chat(hit.model)}
    return sorted({next(iter(replacements(model)), model) for model in old})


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
