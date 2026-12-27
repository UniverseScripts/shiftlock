"""How requests in OpenAI's notation reach Claude. What its API accepts was tried live on 2026-12-25."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from shiftlock.domain import Completion, TestCase
from shiftlock.providers import unsendable, unsent_settings
from shiftlock.suite import SUITES, save_suite, untested_settings
from tests.conftest import LOOKUP_TOOL, claude_with_fake_api, completion
from tests.test_answers import GOOD, Models, invoke, models, refusal, report, request  # noqa: F401

NEW = "claude-sonnet-5-6"
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBO"}}
AUDIO = {"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}}
PDF = {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBE"}}
SHOP_TOOL = {"type": "function", "function": {"name": "find_shop", "parameters": {"type": "object", "properties": {}}}}


def user(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def call(call_id: str, arguments: str = '{"order_id": "A-1"}') -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "lookup_order", "arguments": arguments}}


def ask(**fields: Any) -> TestCase:
    return TestCase.model_validate({"id": "a", "messages": [user("Where is A-1?")]} | fields)


def sent_to_claude(case: TestCase) -> dict[str, Any]:
    adapter, sent = claude_with_fake_api()
    asyncio.run(adapter.complete(case, NEW, 100))
    return sent[0]


def test_pictures_and_pdfs_reach_claude() -> None:
    by_url = {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "auto"}}
    sloppy = {"type": "image_url", "image_url": {"url": "data:image/jpg;base64,/9j/"}}
    parts = [{"type": "text", "text": "What is the total?"}, PICTURE, by_url, sloppy, PDF]
    assert sent_to_claude(ask(messages=[user(parts)]))["messages"][0]["content"] == [
        {"type": "text", "text": "What is the total?"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}},
        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}},
    ]


def test_calls_in_a_conversation_keep_their_results() -> None:
    """Some providers use the same ID in every turn, but Claude wants each of them once."""
    turn = [{"role": "assistant", "content": None, "tool_calls": [call("call_0")]}]
    first, second = ({"role": "tool", "tool_call_id": "call_0", "content": text} for text in ("Hanoi", "Hue"))
    messages = sent_to_claude(ask(messages=[user("A-1?"), *turn, first, user("Now?"), *turn, second]))["messages"]
    assert messages == [
        {"role": "user", "content": [{"type": "text", "text": "A-1?"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "call_1", "name": "lookup_order", "input": {"order_id": "A-1"}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "Hanoi"}]},
                {"type": "text", "text": "Now?"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "call_2", "name": "lookup_order", "input": {"order_id": "A-1"}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call_2", "content": [{"type": "text", "text": "Hue"}]}],
        },
    ]


def test_old_style_functions_reach_claude() -> None:
    old_call = {"role": "assistant", "content": None, "function_call": call("")["function"]}
    result = {"role": "function", "name": "lookup_order", "content": "Hanoi"}
    settings = {"functions": [LOOKUP_TOOL["function"]], "function_call": {"name": "lookup_order"}}
    sent = sent_to_claude(ask(messages=[user("A-1?"), old_call, result], settings=settings))
    assert [tool["name"] for tool in sent["tools"]] == ["lookup_order"]
    assert sent["tool_choice"] == {"type": "tool", "name": "lookup_order"}
    asked, got = sent["messages"][1]["content"][0], sent["messages"][2]["content"][0]
    assert (asked["type"], got["type"]) == ("tool_use", "tool_result")
    assert asked["id"] == got["tool_use_id"]
    assert unsent_settings("anthropic", ask(settings=settings)) == []


def test_strict_tools_stay_strict() -> None:
    strict = {"type": "function", "function": LOOKUP_TOOL["function"] | {"strict": True}}
    first, second = sent_to_claude(ask(tools=[strict, SHOP_TOOL]))["tools"]
    assert first["strict"] is True
    assert "strict" not in second


@pytest.mark.parametrize(
    ("mode", "settings", "expected"),
    [
        ("auto", {}, None),
        ("required", {}, {"type": "any"}),
        ("none", {}, {"type": "none"}),
        ("none", {"parallel_tool_calls": False}, {"type": "none"}),
        ("auto", {"parallel_tool_calls": True}, None),
        (None, {"parallel_tool_calls": False}, {"type": "auto", "disable_parallel_tool_use": True}),
        ("required", {"parallel_tool_calls": False}, {"type": "any", "disable_parallel_tool_use": True}),
    ],
)
def test_how_claude_may_call_tools(mode: str | None, settings: dict[str, Any], expected: Any) -> None:
    case = ask(tools=[LOOKUP_TOOL], tool_choice=mode, settings=settings)
    assert sent_to_claude(case).get("tool_choice") == expected
    assert unsent_settings("anthropic", case) == []


@pytest.mark.parametrize(("mode", "expected"), [("auto", None), ("required", {"type": "any"})])
def test_only_the_allowed_tools_are_offered(mode: str, expected: Any) -> None:
    names = [{"type": "function", "function": {"name": "find_shop"}}]
    allowed = {"type": "allowed_tools", "allowed_tools": {"mode": mode, "tools": names}}
    sent = sent_to_claude(ask(tools=[LOOKUP_TOOL, SHOP_TOOL], tool_choice=allowed))
    assert [tool["name"] for tool in sent["tools"]] == ["find_shop"]
    assert sent.get("tool_choice") == expected


def test_the_system_prompt_reaches_claude() -> None:
    parts = [{"type": "text", "text": "Be "}, {"type": "text", "text": "kind."}]
    prompts = [{"role": "system", "content": "Be brief."}, {"role": "developer", "content": parts}]
    sent = sent_to_claude(ask(messages=[*prompts, user("Hi")]))
    assert sent["system"] == "Be brief.\n\nBe kind."
    assert [message["role"] for message in sent["messages"]] == ["user"]


def test_a_system_prompt_alone_becomes_the_question() -> None:
    sent = sent_to_claude(ask(messages=[{"role": "system", "content": "Write a haiku."}]))
    assert "system" not in sent
    assert sent["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Write a haiku."}]}]


def test_a_refusal_in_a_conversation_stays() -> None:
    refused = {"role": "assistant", "content": None, "refusal": "I can't help with that."}
    parts = {"role": "assistant", "content": [{"type": "refusal", "refusal": "No."}, {"type": "text", "text": ""}]}
    messages = sent_to_claude(ask(messages=[user("a"), refused, user("b"), parts, user("c")]))["messages"]
    assert messages[1]["content"] == [{"type": "text", "text": "I can't help with that."}]
    assert messages[3]["content"] == [{"type": "text", "text": "No."}]


def test_what_claude_has_no_field_for_is_named() -> None:
    detail = {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "low"}}
    case = ask(messages=[user("Hi") | {"name": "ann"}, user([detail])], settings={"seed": 1})
    assert unsent_settings("anthropic", case) == ["detail of an image", "name in a message", "seed"]
    assert unsent_settings("openai", case) == []


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"messages": [user([AUDIO])]}, "input_audio"),
        ({"messages": [user([{"type": "file", "file": {"file_id": "file-1"}}])]}, "only stored at OpenAI"),
        ({"messages": [user([{"type": "file", "file": {"file_data": "data:text/csv;base64,YQ=="}}])]}, "not text/csv"),
        ({"messages": [user([{"type": "file", "file": {"file_data": "JVBE"}}])]}, "`data:` address"),
        ({"messages": [user([{"type": "image_url", "image_url": {"url": "data:image/svg+xml,<svg/>"}}])]}, "base64"),
        ({"messages": [{"role": "system", "content": [PICTURE]}, user("Hi")]}, "system"),
        ({"messages": [user("a"), {"role": "assistant", "tool_calls": [call("x", '{"a": 1')]}]}, "lookup_order"),
        ({"messages": [user("a"), {"role": "assistant", "tool_calls": [call("x", "[1]")]}]}, "lookup_order"),
        ({"tools": [LOOKUP_TOOL], "tool_choice": {"type": "custom", "custom": {"name": "x"}}}, "tool_choice"),
        ({"tools": [LOOKUP_TOOL, {"type": "custom", "custom": {"name": "x"}}]}, "a tool of the type custom"),
        ({"messages": [user("a"), {"role": "assistant", "audio": {"id": "audio_1"}}, user("b")]}, "audio"),
        ({"messages": [user(["just words"])]}, "can't read"),
        (
            {"messages": [user([{"type": "image_url", "image_url": "https://example.com/a.png"}])]},
            "can't translate a part of the type image_url",
        ),
    ],
)
def test_a_request_that_cannot_be_translated_says_why(fields: dict[str, Any], reason: str) -> None:
    problem = unsendable("anthropic", ask(**fields))
    assert problem and reason in problem
    assert unsendable("openai", ask(**fields)) is None


def test_nothing_is_named_that_claude_gets() -> None:
    picture = {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "auto"}}
    history = [user([picture]), {"role": "assistant", "tool_calls": [call("x")]}]
    history += [{"role": "tool", "tool_call_id": "x", "name": "lookup_order", "content": "Hanoi"}]
    assert unsent_settings("anthropic", ask(messages=history, response_format={"type": "text"})) == []


def test_odd_requests_do_not_stop_the_list_of_what_is_not_tested() -> None:
    odd = [user(["just words"]), user([{"type": "image_url", "image_url": "https://example.com/a.png"}]), user([None])]
    assert unsent_settings("anthropic", ask(messages=odd)) == []


def test_other_fields_of_a_message_are_named() -> None:
    answer = {"role": "assistant", "content": "a", "annotations": [], "refusal": None, "reasoning_content": "Hm."}
    case = ask(messages=[user("a"), answer | {"weight": 1}, user("b")])
    assert unsent_settings("anthropic", case) == ["reasoning_content in a message"]


def test_empty_messages_are_left_out() -> None:
    """OpenAI takes them, but Claude wants something in each message."""
    empty = {"role": "assistant", "content": ""}
    sent = sent_to_claude(ask(messages=[user("a"), empty, user([{"type": "text", "text": ""}]), user("b")]))
    assert sent["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
    ]


def test_a_tool_may_answer_with_nothing() -> None:
    history = [
        user("a"),
        {"role": "assistant", "tool_calls": [call("x")]},
        {"role": "tool", "tool_call_id": "x", "content": ""},
    ]
    result = sent_to_claude(ask(messages=history))["messages"][2]["content"][0]
    assert (result["type"], result["tool_use_id"], result["content"]) == ("tool_result", "call_1", [])


def test_requests_that_can_be_translated_have_no_problem() -> None:
    assert unsendable("anthropic", ask(messages=[user([PICTURE, PDF])], tools=[LOOKUP_TOOL])) is None


@pytest.fixture
def to_claude(models: Models) -> Models:  # noqa: F811
    """A project that moves from an OpenAI model to Claude."""
    config = Path("shiftlock.yaml").read_text(encoding="utf-8")
    config = config.replace(
        "candidate: {provider: openai, model: new-model}", f"candidate: {{provider: anthropic, model: {NEW}}}"
    )
    assert NEW in config
    Path("shiftlock.yaml").write_text(config.replace("samples_per_case: 2", "samples_per_case: 1"), encoding="utf-8")
    prices = Path("prices.yaml").read_text(encoding="utf-8").replace("openai/new-model", f"anthropic/{NEW}")
    Path("prices.yaml").write_text(prices, encoding="utf-8")
    return models


def test_one_request_that_cannot_be_translated_does_not_stop_the_run(to_claude: Models) -> None:
    broken = {"role": "assistant", "tool_calls": [call("x", '{"a": 1')]}
    history = [user("Refund 7"), broken, {"role": "tool", "tool_call_id": "x", "content": "invalid"}, user("Again")]
    save_suite(
        [request("fine"), request("voice", messages=[user([AUDIO])]), request("old", messages=history)], "default"
    )
    to_claude.responder = lambda case, model: completion("ham")
    result = invoke("run", "--yes")
    assert result.exit_code == 2, result.output
    assert to_claude.asked().count(NEW) == 1
    assert "2 of 3 request(s) got no answer from the candidate (old, voice)" in result.output
    page = report(result).read_text(encoding="utf-8")
    assert "input_audio" in page and "lookup_order" in page


def test_the_estimate_leaves_out_what_is_not_sent(to_claude: Models) -> None:
    save_suite([request("fine"), request("voice", messages=[user([AUDIO])])], "default")
    output = invoke("estimate").output
    assert "2 case(s), 3 call(s)" in output
    assert (
        f"1 request(s) can't be sent to {NEW} and stay untested there:\n  - voice: shiftlock can't translate" in output
    )


def test_a_long_list_of_requests_that_cannot_be_sent_is_cut(to_claude: Models) -> None:
    save_suite([request(f"voice-{number}", messages=[user([AUDIO])]) for number in range(8)], "default")
    output = invoke("estimate").output
    assert f"8 request(s) can't be sent to {NEW}" in output
    assert "voice-4" in output and "voice-5" not in output.split("stay untested there")[1]
    assert "  - and 3 more" in output


def test_a_run_in_which_nothing_can_be_sent_has_no_verdict(to_claude: Models) -> None:
    save_suite([request(f"voice-{number}", messages=[user([AUDIO])]) for number in range(3)], "default")
    result = invoke("run", "--yes")
    assert to_claude.asked().count(NEW) == 0
    assert result.exit_code == 3, result.output


def test_saving_the_old_answers_has_nothing_to_do_with_claude(to_claude: Models) -> None:
    save_suite([request("fine"), request("voice", messages=[user([AUDIO])])], "default")
    result = invoke("save", "--yes")
    assert result.exit_code == 0, result.output
    assert to_claude.asked() == ["base-model"] * 2
    assert "Saved 2 answer(s) from base-model" in result.output
    assert "shut down, so" not in result.output and NEW not in result.output
    assert "All 2 answer(s) from base-model are already saved" in invoke("save", "--yes").output


@pytest.fixture
def from_claude(models: Models) -> Models:  # noqa: F811
    """A project that leaves Claude for an OpenAI model."""
    for name, old in (("shiftlock.yaml", "{provider: openai, model: base"), ("prices.yaml", "openai/base")):
        text = Path(name).read_text(encoding="utf-8")
        assert old in text
        Path(name).write_text(text.replace(old, old.replace("openai", "anthropic")), encoding="utf-8")
    return models


def test_what_cannot_be_sent_to_the_old_model_is_not_saved(from_claude: Models) -> None:
    save_suite([request("fine"), request("voice", messages=[user([AUDIO])])], "default")
    result = invoke("save", "--yes")
    assert result.exit_code == 0, result.output
    assert {case_id for case_id, _ in from_claude.calls} == {"fine"}
    assert "1 request(s) can't be sent to base-model" in result.output
    assert "shut down, so" not in result.output


def test_the_report_says_why_the_old_answer_is_missing(from_claude: Models) -> None:
    save_suite([request("voice", messages=[user([AUDIO])])], "default")
    result = invoke("run", "--yes")
    assert (
        "1 of 1 request(s) have no answer from the old model (voice), e.g. not sent: shiftlock can't" in result.output
    )
    page = report(result).read_text(encoding="utf-8")
    assert "e.g. not sent: shiftlock can" in page


def test_the_old_models_column_says_why_it_is_empty(from_claude: Models) -> None:
    save_suite([request("voice", messages=[user([AUDIO])], response_format=None, output_schema=None)], "default")
    from_claude.responder = lambda case, model: completion("She says that the parcel never came, and she is angry.")
    table = report(invoke("run", "--yes")).read_text(encoding="utf-8").split("Answers to read yourself")[1]
    assert "not sent: shiftlock can" in table
    assert "No answer from the old model" not in table


def test_the_report_lists_refusals_before_requests_that_were_not_sent(to_claude: Models) -> None:
    save_suite([request("a-voice", messages=[user([AUDIO])]), request("z-refused")], "default")
    to_claude.responder = lambda case, model: completion("ham") if model == "base-model" else refusal("no", 400)
    failures = report(invoke("run", "--yes")).read_text(encoding="utf-8").split("Candidate failures")[1]
    assert failures.index("z-refused") < failures.index("request_rejected")
    assert failures.index("request_rejected") < failures.index("a-voice") < failures.index("no_answer")
    assert failures.count("request_rejected") == 1


def test_a_logged_answer_is_never_taken_for_claudes(to_claude: Models) -> None:
    logged = {"logged": completion(GOOD), "logged_models": ["base-model"]}
    save_suite([request("voice", messages=[user([AUDIO])], **logged)], "default")
    assert invoke("run", "--yes").exit_code == 3


def test_the_logged_answer_stands_in_for_one_that_claude_cannot_give(from_claude: Models) -> None:
    logged = {"logged": completion(GOOD), "logged_models": ["base-model"]}
    save_suite([request("voice", messages=[user([AUDIO])], **logged)], "default")
    result = invoke("run", "--yes")
    assert from_claude.asked() == ["new-model"] * 2
    assert "base-model's answers: 2 from your log" in result.output
    assert "can't be sent" not in result.output


@pytest.mark.parametrize(
    ("fields", "error", "advice"),
    [
        (
            {"tools": [LOOKUP_TOOL], "tool_choice": "required"},
            'HTTP 400: tool_choice: type "tool" and "any" are not supported for this model.',
            "a forced tool call",
        ),
        (
            {"messages": [user("Colour of the sky?"), {"role": "assistant", "content": "The sky is"}]},
            "HTTP 400: This model does not support assistant message prefill. The conversation must end with a user "
            "message.",
            "a user message",
        ),
    ],
)
def test_no_setting_helps_against_these_refusals(
    to_claude: Models, fields: dict[str, Any], error: str, advice: str
) -> None:
    save_suite([request("a", **fields)], "default")

    def reply(case: TestCase, model: str) -> Completion | Exception:
        return completion("ok") if model == "base-model" else refusal(error, 400)

    to_claude.responder = reply
    result = invoke("run", "--yes")
    assert result.exit_code == 1
    assert f"no setting makes {NEW} accept" in result.output and advice in result.output


def test_haiku_accepts_a_forced_call() -> None:
    from shiftlock.fix import suggest_fix

    case = ask(tools=[LOOKUP_TOOL], tool_choice="required", temperature=0.2)
    suggestion = suggest_fix("claude-haiku-5-5", ["`temperature` is deprecated for this model"], [case])
    assert suggestion and suggestion.fix and not suggestion.dead_ends


def test_the_suite_file_is_left_as_it_is(to_claude: Models) -> None:
    case = request("voice", messages=[user([AUDIO])])
    save_suite([case], "default")
    before = (SUITES / "default.jsonl").read_bytes()
    invoke("run", "--yes")
    assert (SUITES / "default.jsonl").read_bytes() == before


def test_only_settings_that_can_change_an_answer_are_named() -> None:
    who_asked = {"user": "u-1", "safety_identifier": "s-1", "prompt_cache_key": "k"}
    as_usual = {"presence_penalty": 0, "frequency_penalty": 0, "logprobs": False}
    messages = [{"role": "user", "content": "Hi."}]
    cases = [TestCase(id="a", messages=messages, settings=who_asked | as_usual)]
    assert untested_settings(cases, ["anthropic"]) == []
    cases.append(TestCase(id="b", messages=messages, settings=who_asked | {"seed": 0, "presence_penalty": 0.5}))
    assert untested_settings(cases, ["anthropic"]) == ["not tested: presence_penalty (1 case(s)), seed (1 case(s))"]
    assert untested_settings(cases, ["openai"]) == []
    json_mode = TestCase(id="c", messages=messages, response_format={"type": "json_object"})
    assert untested_settings([json_mode], ["anthropic"]) == ["not tested: JSON mode (1 case(s))"]
