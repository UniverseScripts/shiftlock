import os

from shiftlock.domain import TestCase
from shiftlock.errors import UntranslatableError
from shiftlock.providers.base import Provider


def create_provider(name: str) -> Provider:
    from shiftlock.security import read_api_key

    if name == "openai":
        from shiftlock.providers.openai_chat import OpenAIChat

        return OpenAIChat(read_api_key("openai"))
    if name == "anthropic":
        from shiftlock.providers.anthropic_messages import AnthropicMessages

        return AnthropicMessages(read_api_key("anthropic"), os.environ.get("ANTHROPIC_WORKSPACE_ID") or None)
    raise ValueError(f"unknown provider {name!r}")


def unsendable(name: str, case: TestCase) -> str | None:
    """Why this provider can't get the request, or None if it can. Needs no key."""
    if name != "anthropic":
        return None
    from shiftlock.providers.anthropic_messages import translate

    try:
        translate(case)
    except UntranslatableError as error:
        return str(error)
    except (AttributeError, KeyError, TypeError) as error:
        return f"shiftlock can't read a part of it ({type(error).__name__})"
    return None


def unsent_settings(name: str, case: TestCase) -> list[str]:
    """What this provider has no equivalent for, although it gets the rest of the request. Needs no key."""
    if name != "anthropic":
        return []
    from shiftlock.providers.anthropic_messages import without_equivalent

    return sorted(without_equivalent(case))
