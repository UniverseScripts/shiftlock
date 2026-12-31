"""Requests with the same instructions belong to the same step of an app. A log doesn't name the steps."""

import json
from typing import Any

import pytest

from shiftlock.domain import TestCase
from shiftlock.instructions import (
    FRAME,
    MOST_WORDS,
    Instructions,
    first_message,
    instructions,
    letters_in_common,
    message_text,
    searchable,
    system_prompt,
)

MAILS = ("My parcel is late.", "Where can I see it?", "Please cancel the order!", "The lamp doesn't work")
NAMES = ("Ann", "Bob", "Cid", "Dee", "Eva", "Flo")
POLICY = "You work for a shop that sells lamps and chairs. Be polite, never promise a date and never name a rival. "


def said(*requests: tuple[str, str]) -> list[Instructions]:
    """The instructions in requests with these system prompts and messages of a user."""
    cases = [
        TestCase(id=f"r{n}", messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        for n, (system, user) in enumerate(requests)
    ]
    found = instructions(cases)
    assert list(found) == [case.id for case in cases]
    return list(found.values())


def test_what_the_users_send_is_no_instruction() -> None:
    [one] = set(said(*[("Sort the mail.", mail) for mail in MAILS]))
    assert one.words == ("sort", "the", "mail")


def test_the_sentences_with_which_several_messages_begin_are_instructions() -> None:
    tasks = ("Sort this mail into spam or ham", "Write a friendly reply")
    found = said(*[("You help.", f"{task}: {mail}") for task in tasks for mail in MAILS])
    assert [len(set(some)) for some in (found[:4], found[4:], found)] == [1, 1, 2]
    assert found[0].words == ("you", "help", "sort", "this", "mail", "into", "spam", "or", "ham")
    two = said(*[("You help.", f"Sort it. {mail}") for mail in MAILS[:2]])
    assert two[0].words == ("you", "help"), "two that begin alike can be chance"
    same = said(*[("You help.", "Sort it. My parcel is late.")] * 3)
    assert same[0].words == ("you", "help"), "a message that comes back is no instruction"


def test_two_tasks_can_begin_alike() -> None:
    tasks = ("Read the mail. Sort it into spam or ham", "Read the mail. Write a friendly reply")
    found = said(*[("You help.", f"{task}: {mail}") for task in tasks for mail in MAILS])
    assert [len(set(some)) for some in (found[:4], found[4:], found)] == [1, 1, 2]


def test_a_number_makes_no_difference() -> None:
    assert len(set(said(*[(f"Customer {n}, 0{n} Dec 2026. Sort it.", mail) for n, mail in enumerate(MAILS)]))) == 1


@pytest.mark.parametrize("prompt", ["You help {}. Sort the mail, please.", "{}\nSort the mail, please, and say why."])
def test_a_name_makes_little_difference(prompt: str) -> None:
    found = said(*[(prompt.format(name), MAILS[0]) for name in NAMES])
    assert len(set(found)) == 6
    assert all(one.likeness(other) >= 0.5 for one in found for other in found)


def test_a_few_other_words_make_a_small_difference() -> None:
    prompts = [f"Sort the mail into spam or {other}. Be polite." for other in ("ham", "junk")]
    found = said(*[(prompt, mail) for prompt in prompts for mail in MAILS])
    assert found[0].likeness(found[4]) == 0.6, "6 of 10 pairs of words"


def test_whatever_stands_in_the_middle_makes_no_difference() -> None:
    begin, end = "Answer the questions of the customers. ", " Never guess and never name a rival."
    letters = sum(map(len, f"{begin}{end}".replace(".", "").split()))
    assert letters >= FRAME
    texts = [" ".join(f"{word}{n}{word}" for n in range(50)) for word in ("lamp", "chair")]
    one, other = said(*[(f"{begin}{text}{end}", "Hello") for text in texts])
    assert one.likeness(other) == 1
    short, long = said(("Answer them. A B C D E F G. Bye", "Hello"), ("Answer them. H I J K L M N. Bye", "Hello"))
    assert short.likeness(long) == 0
    again = ("very", "good") * 2
    assert letters_in_common(again, (*again, "very", "good")) == 16, "no word counts twice"


def test_short_tasks_are_two_steps_even_if_they_share_a_phrase() -> None:
    found = said(*[(f"{task} Answer with JSON.", mail) for task in ("Sort the mail.", "Decide now.") for mail in MAILS])
    assert (found[0].likeness(found[3]), found[0].likeness(found[4])) == (1, 0)
    assert said(("Sort it.", "Hi"), ("Sort it.", "Ho"))[0].likeness(said(("Decide it.", "Hi"))[0]) == 0


def test_what_only_one_request_says_does_not_count() -> None:
    """Otherwise a few words about each customer would hide that the rest is the same."""
    prompts = [f"{name} asks. Answer {name}, sort the mail for {name}, greet {name}." for name in NAMES]
    found = said(*[(prompt, MAILS[0]) for prompt in prompts])
    assert found[0].likeness(found[1]) == 1


def test_requests_without_any_instructions_are_alike() -> None:
    one, other = said(("", MAILS[0]), ("", MAILS[1]))
    assert one.words == () and one.likeness(other) == 1


def test_long_instructions_count_by_their_beginning_and_their_end() -> None:
    letters = "abcdefghijklmnopqrstuvwxyz"
    long = " ".join([f"word{one}{two}" for one in letters for two in letters] * 2)
    [one] = said((long, "Hi"))
    assert one.words == tuple(long.split()[:MOST_WORDS] + long.split()[-MOST_WORDS:])


def test_the_text_of_a_message() -> None:
    parts: list[Any] = [{"type": "text", "text": "Look:"}, {"type": "image_url", "image_url": {"url": "https://a.b/c"}}]
    call = {"id": "1", "type": "function", "function": {"name": "find", "arguments": '{"id": 5}'}}
    assert message_text({"role": "user", "content": [*parts, {"type": "text", "text": "What is it?"}]}) == (
        "Look:\nWhat is it?"
    )
    assert message_text({"role": "assistant", "content": None, "tool_calls": [call]}) == 'find({"id": 5})'
    talk = [
        {"role": "developer", "content": "Help."},
        {"role": "user", "content": "Hi"},
        {"role": "user", "content": "Ho"},
    ]
    assert system_prompt(TestCase(id="r", messages=talk)) == "Help."
    assert first_message(TestCase(id="r", messages=talk)) == "Hi"
    assert first_message(TestCase(id="r", messages=talk[:1])) == ""


@pytest.mark.parametrize("text", ["Kestrel\u2019s mail", "C:\\Users", "R&D; 5 < 6", "a\\", ""])
def test_a_text_without_codes_stays_as_it_is(text: str) -> None:
    assert searchable(text) == text


def test_what_a_model_reads_in_a_text_with_codes_can_be_found() -> None:
    assert searchable("Kestrel&#8217;s R&amp;D") == "Kestrel&#8217;s R&amp;D\nKestrel\u2019s R&D"
    assert searchable(r"one\ntwo \"three\" 1\/2 \ud83d\ude00").split("\n", 1)[1] == 'one\ntwo "three" 1/2 \U0001f600'
    text = "Kestrel\u2019s"
    for _ in range(3):
        text = json.dumps(text)
    assert "Kestrel\u2019s" in searchable(text), "JSON in JSON in JSON"


def test_a_text_full_of_codes_takes_no_time() -> None:
    assert searchable("&" + "amp;" * 100_000).count("\n") == 3
