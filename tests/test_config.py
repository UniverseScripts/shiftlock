"""A mistake in shiftlock.yaml is named before the first call is paid for."""

from pathlib import Path

import pytest

from shiftlock.config import TEMPLATE, load_config
from shiftlock.errors import ConfigError

CONFIG = """\
version: 1
suite: suite.jsonl
old: {provider: openai, model: old-model}
new: {provider: openai, model: new-model}
"""


def problem_with(rule: str, tmp_path: Path) -> str:
    path = tmp_path / "shiftlock.yaml"
    path.write_text(CONFIG + f"checks: [{{{rule}}}]\n", encoding="utf-8")
    try:
        load_config(path)
    except ConfigError as error:
        return str(error)
    return ""


@pytest.mark.parametrize("kind", ["contains", "not_contains", "regex"])
@pytest.mark.parametrize("value", ["2023", "1.50", "yes", "12:30", "2023-12-10", "null", "[a]"])
def test_yaml_must_not_change_the_text_of_a_rule(kind: str, value: str, tmp_path: Path) -> None:
    assert "needs its value in quotes, such as value: " in problem_with(f"kind: {kind}, value: {value}", tmp_path)
    assert problem_with(f"kind: {kind}, value: '{value}'", tmp_path) == ""


@pytest.mark.parametrize("kind", ["contains", "not_contains", "regex"])
def test_a_text_rule_needs_a_text(kind: str, tmp_path: Path) -> None:
    assert "needs a text to look for" in problem_with(f"kind: {kind}, value: ''", tmp_path)


def test_a_broken_pattern_is_found_before_the_first_call(tmp_path: Path) -> None:
    problem = problem_with("kind: regex, value: '(order'", tmp_path)
    assert "checks.0" in problem and "regex can't read this pattern: missing )" in problem


@pytest.mark.parametrize("kind", ["max_latency_ms", "max_cost_usd"])
@pytest.mark.parametrize("value", ["2s", "yes", ".nan", "0", "-1", "'500'"])
def test_a_limit_needs_a_number(kind: str, value: str, tmp_path: Path) -> None:
    assert f"{kind} needs a number above 0" in problem_with(f"kind: {kind}, value: {value}", tmp_path)
    assert problem_with(f"kind: {kind}, value: 0.5", tmp_path) == ""


@pytest.mark.parametrize("encoding", ["utf-16", "cp1252"])
def test_a_file_in_another_encoding_is_named(encoding: str, tmp_path: Path) -> None:
    path = tmp_path / "shiftlock.yaml"
    path.write_text(CONFIG + "# für später\n", encoding=encoding)
    with pytest.raises(ConfigError, match=r"shiftlock\.yaml is not saved as UTF-8"):
        load_config(path)
    path.write_text(CONFIG + "# für später\n", encoding="utf-8-sig")
    assert load_config(path).baseline.model == "old-model"


def test_the_file_says_old_and_new_and_so_does_an_error_in_it(tmp_path: Path) -> None:
    path = tmp_path / "shiftlock.yaml"
    assert "\nold:\n" in TEMPLATE and "\nnew:\n" in TEMPLATE
    path.write_text(CONFIG.replace("new: {", "next: {"), encoding="utf-8")
    with pytest.raises(ConfigError, match="new: Field required"):
        load_config(path)


def test_a_file_with_the_earlier_names_still_works(tmp_path: Path) -> None:
    path = tmp_path / "shiftlock.yaml"
    path.write_text(CONFIG.replace("old: {", "baseline: {").replace("new: {", "candidate: {"), encoding="utf-8")
    config = load_config(path)
    assert (config.baseline.model, config.candidate.model) == ("old-model", "new-model")


def test_long_answers_fit_into_the_limit_for_requests_that_set_none(tmp_path: Path) -> None:
    """The app gets them whole. Whatever shiftlock cuts off, it can't compare."""
    path = tmp_path / "shiftlock.yaml"
    for text in (CONFIG, TEMPLATE):
        path.write_text(text, encoding="utf-8")
        assert load_config(path).max_tokens == 2048
