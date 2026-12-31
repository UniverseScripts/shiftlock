import json
import time
from pathlib import Path

import pytest

from shiftlock.domain import Outcome
from shiftlock.errors import SuiteImportError
from shiftlock.importers.openai_jsonl import contains_personal_data, import_openai_jsonl
from tests.conftest import LOOKUP_TOOL, SCHEMA


def write_lines(path: Path, records: list[object]) -> Path:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_batch_shape_keeps_request_settings(tmp_path: Path) -> None:
    record = {
        "custom_id": "ticket-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "any",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [LOOKUP_TOOL],
            "tool_choice": "required",
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}},
            "temperature": 0,
            "max_completion_tokens": 300,
        },
    }
    result = import_openai_jsonl(write_lines(tmp_path / "batch.jsonl", [record]))
    case = result.cases[0]
    assert result.issues == []
    assert case.id == "ticket-1"
    assert case.output_schema == SCHEMA
    assert case.tool_choice == "required"
    assert (case.temperature, case.max_tokens) == (0, 300)
    assert case.expected_tool_calls is None


def test_fine_tune_shape_uses_final_assistant_message_as_expectation(tmp_path: Path) -> None:
    record = {
        "messages": [
            {"role": "user", "content": "Where is order A-100?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {"name": "lookup_order", "arguments": '{"order_id": "A-100"}'},
                    }
                ],
            },
        ],
        "tools": [LOOKUP_TOOL],
    }
    case = import_openai_jsonl(write_lines(tmp_path / "tune.jsonl", [record])).cases[0]
    assert [message["role"] for message in case.messages] == ["user"]
    assert case.expected_tool_calls is not None
    assert case.expected_tool_calls[0].arguments == {"order_id": "A-100"}


def test_bad_lines_are_reported_with_line_numbers(tmp_path: Path) -> None:
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        '{"messages": [{"role": "user", "content": "ok"}]}\n'
        "not json\n"
        '{"messages": []}\n'
        '{"messages": [{"role": "robot", "content": "x"}]}\n',
        encoding="utf-8",
    )
    result = import_openai_jsonl(path)
    assert len(result.cases) == 1
    assert [issue.split(":")[0] for issue in result.issues] == ["line 2", "line 3", "line 4"]


def test_invalid_schema_and_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    bad_schema = {
        "messages": [{"role": "user", "content": "x"}],
        "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": 5}}},
    }
    duplicate = {"custom_id": "a", "body": {"messages": [{"role": "user", "content": "x"}]}}
    result = import_openai_jsonl(write_lines(tmp_path / "x.jsonl", [bad_schema, duplicate, duplicate]))
    assert len(result.cases) == 1
    assert "invalid JSON schema" in result.issues[0]
    assert "duplicate id" in result.issues[1]


def test_personal_data_is_flagged(tmp_path: Path) -> None:
    records = [
        {"messages": [{"role": "user", "content": "email me at jane.doe@example.com"}]},
        {"messages": [{"role": "user", "content": "call +1 (555) 010-9999"}]},
        {"messages": [{"role": "user", "content": "order 12345 please"}]},
    ]
    result = import_openai_jsonl(write_lines(tmp_path / "pii.jsonl", records))
    assert [case.has_personal_data for case in result.cases] == [True, True, False]


def batch_record(**body: object) -> dict[str, object]:
    return {"custom_id": "a", "body": {"model": "any", "messages": [{"role": "user", "content": "hi"}], **body}}


def test_batch_shape_keeps_every_other_setting(tmp_path: Path) -> None:
    settings = {"stop": ["END"], "top_p": 0.9, "reasoning_effort": "none", "setting_from_the_future": 1}
    case = import_openai_jsonl(write_lines(tmp_path / "x.jsonl", [batch_record(**settings)])).cases[0]
    assert case.settings == settings
    assert case.not_replayed == []


@pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens"])
def test_token_limit_keeps_the_name_the_request_used(tmp_path: Path, name: str) -> None:
    case = import_openai_jsonl(write_lines(tmp_path / "x.jsonl", [batch_record(**{name: 200})])).cases[0]
    assert (case.max_tokens, case.max_tokens_field) == (200, name)


def test_settings_that_cannot_be_replayed_are_named(tmp_path: Path) -> None:
    changed = batch_record(stream=True, n=3, service_tier="flex", metadata={"team": "x"})
    defaults = {**batch_record(stream=False, n=1, metadata=None, stop=None), "custom_id": "b"}
    cases = import_openai_jsonl(write_lines(tmp_path / "x.jsonl", [changed, defaults])).cases
    assert cases[0].not_replayed == ["metadata", "n", "service_tier", "stream"]
    assert [case.settings for case in cases] == [{}, {}]
    assert cases[1].not_replayed == []


def test_flat_shape_replays_known_settings_and_names_unknown_keys(tmp_path: Path) -> None:
    record = {"messages": [{"role": "user", "content": "hi"}], "parallel_tool_calls": False, "source": "crm"}
    case = import_openai_jsonl(write_lines(tmp_path / "x.jsonl", [record])).cases[0]
    assert case.settings == {"parallel_tool_calls": False}
    assert case.not_replayed == ["source"]


def test_personal_data_in_settings_is_flagged(tmp_path: Path) -> None:
    case = import_openai_jsonl(write_lines(tmp_path / "x.jsonl", [batch_record(user="jane.doe@example.com")])).cases[0]
    assert case.has_personal_data


@pytest.mark.parametrize(("name", "count"), [("sample", 4), ("support-bot", 20)])
def test_the_examples_import_completely(name: str, count: int) -> None:
    result = import_openai_jsonl(Path(__file__).parents[1] / "examples" / f"{name}.jsonl")
    assert len(result.cases) == count


ANSWER = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-2024-08-06",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello Ana"}}],
    "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
}
BODY = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Greet Ana"}], "temperature": 0}


@pytest.mark.parametrize("response", [ANSWER, {"status_code": 200, "request_id": "r", "body": ANSWER}])
def test_a_logged_answer_is_kept_as_the_old_models_answer(tmp_path: Path, response: dict[str, object]) -> None:
    record = {"custom_id": "greet", "body": BODY, "response": response}
    case = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [record])).cases[0]
    assert case.logged and case.logged.text == "Hello Ana"
    assert (case.logged.input_tokens, case.logged.output_tokens) == (9, 3)
    assert case.temperature == 0
    assert case.expected_text is None  # an old answer, not the only right one


def test_a_logged_tool_call_is_not_an_exact_expectation(tmp_path: Path) -> None:
    call = {"id": "c", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "A-1"}'}}
    choice = {"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [call]}}
    record = {"body": BODY | {"tools": [LOOKUP_TOOL]}, "response": ANSWER | {"choices": [choice]}}
    case = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [record])).cases[0]
    assert case.logged and case.logged.tool_calls[0].arguments == {"order_id": "A-1"}
    assert case.expected_tool_calls is None


@pytest.mark.parametrize("response", [None, {"status_code": 500, "body": {"error": {"message": "x"}}}, {"choices": []}])
def test_a_failed_response_in_the_log_is_no_answer(tmp_path: Path, response: object) -> None:
    result = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [{"body": BODY, "response": response}]))
    assert result.cases[0].logged is None and not result.issues


def test_personal_data_in_a_logged_answer_is_flagged(tmp_path: Path) -> None:
    message = {"role": "assistant", "content": "Write to ana@example.com"}
    response = ANSWER | {"choices": [{"index": 0, "finish_reason": "stop", "message": message}]}
    result = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [{"body": BODY, "response": response}]))
    assert len(result.flagged) == 1


def test_the_answers_can_come_from_the_batch_apis_result_file(tmp_path: Path) -> None:
    requests = write_lines(tmp_path / "in.jsonl", [{"custom_id": "a", "body": BODY}, {"custom_id": "b", "body": BODY}])
    result = {"id": "batch_req_1", "custom_id": "a", "response": {"status_code": 200, "body": ANSWER}, "error": None}
    cases = import_openai_jsonl(requests, write_lines(tmp_path / "out.jsonl", [result])).cases
    assert cases[0].logged and cases[0].logged.text == "Hello Ana"
    assert cases[1].logged is None


@pytest.mark.parametrize("line", ["{broken", "[]", '{"response": {}}'])
def test_another_file_is_not_taken_for_batch_results(tmp_path: Path, line: str) -> None:
    requests = write_lines(tmp_path / "in.jsonl", [{"custom_id": "a", "body": BODY}])
    (tmp_path / "out.jsonl").write_text(line + "\n", encoding="utf-8")
    with pytest.raises(SuiteImportError, match="line 1"):
        import_openai_jsonl(requests, tmp_path / "out.jsonl")


def test_personal_data_in_the_final_answer_and_in_tool_calls_is_flagged(tmp_path: Path) -> None:
    question = {"role": "user", "content": "Hi"}
    call = {"id": "call_12345678901", "type": "function", "function": {"name": "mail", "arguments": '{"to": "a@b.io"}'}}
    quiet = {"id": "call_12345678901", "type": "function", "function": {"name": "mail", "arguments": "{}"}}
    records = [
        {"messages": [question, {"role": "assistant", "content": "Write to ana@example.com"}]},
        {"messages": [question, {"role": "assistant", "tool_calls": [call]}, question]},
        {"messages": [question, {"role": "assistant", "tool_calls": [quiet]}, question]},
    ]
    result = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", records))
    assert [case.has_personal_data for case in result.cases] == [True, True, False]


def test_token_counts_next_to_each_other_are_no_phone_number(tmp_path: Path) -> None:
    usage = {"prompt_tokens": 12000, "completion_tokens": 3500, "total_tokens": 15500}
    record = {"custom_id": "a", "body": {**BODY, "max_tokens": 4096, "seed": 1}, "response": {**ANSWER, "usage": usage}}
    assert not import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [record])).cases[0].has_personal_data


def test_a_phone_number_split_over_a_line_is_still_found(tmp_path: Path) -> None:
    question = {"role": "user", "content": "Call me:\n+84 90 123\n4567"}
    assert (
        import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [{"messages": [question]}])).cases[0].has_personal_data
    )


GOOD_LINE = json.dumps({"messages": [{"role": "user", "content": "Hello"}]}).encode()
ODD_LINES = {
    "a byte that is not UTF-8": GOOD_LINE.replace(b"Hello", b"caf\xe9"),
    "a tool without a function": json.dumps(
        {"body": BODY | {"tools": [{"type": "function", "function": None}]}}
    ).encode(),
    "a schema that is a text": json.dumps(
        {"body": BODY | {"response_format": {"type": "json_schema", "json_schema": "x"}}}
    ).encode(),
    "an old-style function without a name": json.dumps({"body": BODY | {"functions": [{}]}}).encode(),
    "lists in lists in lists": b"[" * 100_000,
    "a number that isn't JSON": b'{"messages": [{"role": "user", "content": "x"}], "temperature": NaN}',
    "a text as the token limit": json.dumps({"body": BODY | {"max_tokens": "my secret"}}).encode(),
}


@pytest.mark.parametrize("odd", ODD_LINES.values(), ids=ODD_LINES.keys())
def test_an_odd_line_costs_that_line_and_is_named(tmp_path: Path, odd: bytes) -> None:
    path = tmp_path / "log.jsonl"
    path.write_bytes(b"\n".join([GOOD_LINE, odd, GOOD_LINE]) + b"\n")
    result = import_openai_jsonl(path)
    assert [case.id for case in result.cases] == ["line-1", "line-3"]
    [issue] = result.issues
    assert issue.startswith("line 2: ") and "\n" not in issue and "my secret" not in issue
    assert ("not saved as UTF-8" in issue) is (b"\xe9" in odd)


def test_the_import_says_why_a_line_is_not_read(tmp_path: Path) -> None:
    (tmp_path / "log.jsonl").write_bytes(b"\n".join([GOOD_LINE, b"[" * 100_000 + b"]" * 100_000, b"[NaN]"]))
    result = import_openai_jsonl(tmp_path / "log.jsonl")
    assert result.issues == ["line 2: nested too deeply", "line 3: NaN is not JSON"]


@pytest.mark.parametrize("body", [{"response_format": {"type": "json_schema", "json_schema": None}}, {"metadata": "a"}])
def test_an_odd_setting_is_left_to_the_api(tmp_path: Path, body: dict[str, object]) -> None:
    result = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [{"body": BODY | body}, BODY | body]))
    assert len(result.cases) == 2 and not result.issues


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_files_from_windows_programs_are_read_whole(tmp_path: Path, encoding: str) -> None:
    path = tmp_path / "log.jsonl"
    path.write_text((GOOD_LINE.decode() + "\r\n") * 2, encoding=encoding, newline="")
    assert [case.id for case in import_openai_jsonl(path).cases] == ["line-1", "line-2"]


def test_half_an_emoji_can_be_stored_and_sent(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    call = {"name": "note", "arguments": json.dumps({"text": "\ud83d"})}
    record = {"body": {"messages": [{"role": "user", "content": "So happy \ud83d"}]}, "response": "Great \ud83d"}
    record["body"]["messages"].append({"role": "assistant", "content": None, "function_call": call})
    [case] = import_openai_jsonl(write_lines(path, [record])).cases
    assert case.messages[0]["content"] == "So happy \ufffd"
    assert case.logged and case.logged.text == "Great \ufffd"
    assert case.model_dump_json().encode()


REPLY_SHAPES = {
    "a text column": json.dumps(ANSWER),
    "a text column in a batch result": {"status_code": 200, "body": json.dumps(ANSWER)},
    "without the fields that nobody needs": {"choices": [{"message": {"content": "Hello Ana"}}]},
    "only the message": {"role": "assistant", "content": "Hello Ana"},
    "only the words": "Hello Ana",
    "no finish reason": ANSWER
    | {"choices": [{"index": 0, "finish_reason": None, "message": {"role": "assistant", "content": "Hello Ana"}}]},
}


@pytest.mark.parametrize("response", REPLY_SHAPES.values(), ids=REPLY_SHAPES.keys())
@pytest.mark.parametrize("is_batch", [True, False])
def test_every_usual_shape_of_a_logged_answer_is_read(tmp_path: Path, response: object, is_batch: bool) -> None:
    record = {"body": BODY, "response": response} if is_batch else BODY | {"response": response}
    result = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [record]))
    [case] = result.cases
    assert case.logged and case.logged.text == "Hello Ana" and case.logged.outcome is Outcome.COMPLETE
    assert not case.not_replayed and not result.unreadable_answers


def test_a_json_answer_in_a_text_column_stays_the_answer(tmp_path: Path) -> None:
    [case] = import_openai_jsonl(
        write_lines(tmp_path / "log.jsonl", [{"body": BODY, "response": '{"label": "ham"}'}])
    ).cases
    assert case.logged and case.logged.text == '{"label": "ham"}'


@pytest.mark.parametrize("response", [["Hello"], {"output": []}, 5, {"choices": [{"message": {"content": 5}}]}])
def test_an_answer_that_cannot_be_read_is_named(tmp_path: Path, response: object) -> None:
    result = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [{"body": BODY, "response": response}]))
    assert result.cases[0].logged is None and not result.issues
    [problem] = result.unreadable_answers
    assert problem.startswith("line 1: ") and "\n" not in problem


def test_an_answer_that_a_filter_broke_off_is_no_whole_answer(tmp_path: Path) -> None:
    choice = {"index": 0, "finish_reason": "content_filter", "message": {"role": "assistant", "content": "The first"}}
    record = {"body": BODY, "response": ANSWER | {"choices": [choice]}}
    [case] = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [record])).cases
    assert case.logged and case.logged.outcome is Outcome.REFUSED


def test_results_of_another_batch_are_not_taken_for_these_requests(tmp_path: Path) -> None:
    requests = write_lines(tmp_path / "in.jsonl", [{"custom_id": "a", "body": BODY}, {"custom_id": "b", "body": BODY}])
    other = [{"custom_id": name, "response": {"status_code": 200, "body": ANSWER}} for name in ("x", "y")]
    with pytest.raises(SuiteImportError, match="none of the 2 request"):
        import_openai_jsonl(requests, write_lines(tmp_path / "out.jsonl", other))
    partly = [other[0], {"custom_id": "a", "response": {"status_code": 200, "body": ANSWER}}]
    [note] = import_openai_jsonl(requests, write_lines(tmp_path / "out.jsonl", partly)).notes
    assert "1 of 2 answers" in note


CALL = {"name": "lookup_order", "arguments": '{"order_id": "A-1"}'}
OLD_STYLE = {
    "messages": [
        {"role": "user", "content": "Where is A-0?"},
        {"role": "assistant", "content": None, "function_call": CALL},
        {"role": "function", "name": "lookup_order", "content": "On its way"},
        {"role": "user", "content": "And A-1?"},
    ],
    "functions": [LOOKUP_TOOL["function"]],
    "function_call": {"name": "lookup_order"},
}


def test_old_style_functions_are_sent_as_logged_and_understood_as_tools(tmp_path: Path) -> None:
    message = {"role": "assistant", "content": None, "function_call": CALL}
    answer = ANSWER | {"choices": [{"index": 0, "finish_reason": "function_call", "message": message}]}
    [case] = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", [{"body": OLD_STYLE, "response": answer}])).cases
    assert case.messages == OLD_STYLE["messages"]
    assert case.settings == {"functions": OLD_STYLE["functions"], "function_call": {"name": "lookup_order"}}
    assert case.offered_tools == [LOOKUP_TOOL]
    assert case.wanted_tool == {"type": "function", "function": {"name": "lookup_order"}}
    assert case.logged and case.logged.tool_calls[0].arguments == {"order_id": "A-1"}


def test_an_old_style_call_at_the_end_is_the_expected_answer(tmp_path: Path) -> None:
    messages = [OLD_STYLE["messages"][0], {"role": "assistant", "content": None, "function_call": CALL}]
    [case] = import_openai_jsonl(write_lines(tmp_path / "tune.jsonl", [OLD_STYLE | {"messages": messages}])).cases
    assert case.expected_tool_calls and case.expected_tool_calls[0].name == "lookup_order"


@pytest.mark.parametrize(
    "text",
    [
        "Is 2026-12-25 a holiday?",
        "Meet on 2026-12-25 10:30, or 25.12.2026",
        "Open 09.00 - 17.30",
        "from 2026-12-25 to 2026-12-31",
        "Add these: 12 7 9 31 4 5 88 23 11",
        "3.14 2.71 1.41 1.73",
        "created 1766620800",
        "created 1766620800123",
        "pi is 3.14159265358979",
        "2023\n2024\n2025\n2026\n",
        "3012 4500 1999 2022 1200 88",
        "data:image/png;base64,0123456789012345",
    ],
)
def test_dates_and_numbers_are_no_phone_numbers(text: str) -> None:
    assert not contains_personal_data([{"role": "user", "content": text}])


@pytest.mark.parametrize(
    "text",
    [
        "+84 90 123 4567",
        "0912 345 678",
        "0912.345.678",
        "(555) 010-9999",
        "1-800-555-0199",
        "06 12 34 56 78",
        "06.12.34.56.78",
        "+33 6 12 34 56 78",
        "13812345678",
        "4111 1111 1111 1111",
        "on 2026-12-25 call 0912345678",
        "ana.maria+shop@mail.example.com",
        "<ana@example.com>",
    ],
)
def test_phone_numbers_and_emails_are_still_found(text: str) -> None:
    assert contains_personal_data([{"role": "user", "content": text}])


def test_a_picture_in_the_log_does_not_block_the_import() -> None:
    white = "data:image/png;base64," + "A" * 300_000
    started = time.perf_counter()
    assert not contains_personal_data([{"type": "image_url", "image_url": {"url": white}}, "a" * 300_000])
    assert time.perf_counter() - started < 5


def test_the_models_in_the_log_are_kept(tmp_path: Path) -> None:
    records = [{"body": BODY, "response": ANSWER}, {"messages": BODY["messages"]}]
    logged, unnamed = import_openai_jsonl(write_lines(tmp_path / "log.jsonl", records)).cases
    assert logged.logged_models == ["gpt-4o", "gpt-4o-2024-08-06"] and unnamed.logged_models == []
