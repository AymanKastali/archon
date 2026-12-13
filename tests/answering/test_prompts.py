import re

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from archon.answering.answer import GENERAL_KNOWLEDGE_HEADING, ChatTurn
from archon.answering.prompts import (
    ASSISTANT_TURN_CHARACTER_LIMIT,
    answer_messages,
    condense_messages,
)
from archon.answering.sources import Source
from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location

HEADING_LINE = f"## {GENERAL_KNOWLEDGE_HEADING}"


def make_source(number: int) -> Source:
    first_page = 10 * number
    location = Location(
        book_title="DDIA",
        page_start=first_page,
        page_end=first_page + 2,
        printed_page_start=str(first_page),
        printed_page_end=str(first_page + 2),
        chapter=f"{number}. Chapter {number}",
    )
    chunk = Chunk(
        text=f"Passage {number}.", heading_path=location.heading_path(), location=location
    )
    return Source(number=number, chunk=chunk)


def texts(messages: list[BaseMessage]) -> tuple[str, str]:
    system, human = messages
    return str(system.content), str(human.content)


def test_answer_prompt_numbers_sources_and_names_heading() -> None:
    sources = [make_source(1), make_source(2)]

    system, human = texts(answer_messages("How does Raft elect?", sources))

    first = f"[1] {sources[0].chunk.heading_path}\n{sources[0].chunk.text}"
    second = f"[2] {sources[1].chunk.heading_path}\n{sources[1].chunk.text}"
    assert human == f"Passages:\n\n{first}\n\n{second}\n\nQuestion: How does Raft elect?"
    assert HEADING_LINE in system


def test_answer_prompt_with_no_sources_requests_general_section_only() -> None:
    system, human = texts(answer_messages("What is Paxos?", []))

    assert human == (
        "Passages: none — the books have nothing on this question.\n\nQuestion: What is Paxos?"
    )
    assert re.search(r"\[\d+\]", human) is None
    assert "If there are no passages, write only that section." in system


def test_answer_prompt_uses_source_numbers_not_positions() -> None:
    _, human = texts(answer_messages("Q?", [make_source(2), make_source(5)]))

    assert "[2] " in human
    assert "[5] " in human
    assert "[1] " not in human


def test_answer_prompt_forbids_titles_and_grouped_citations() -> None:
    system, _ = texts(answer_messages("Q?", [make_source(1)]))

    assert "Never write book titles, chapter names or page numbers" in system
    assert "[1][3], never [1, 3]" in system


def test_question_comes_after_the_sources() -> None:
    _, human = texts(answer_messages("How does Raft elect?", [make_source(1)]))

    assert human.endswith("Question: How does Raft elect?")
    assert human.index("[1] ") < human.index("Question:")


def test_condense_prompt_includes_history_turns() -> None:
    history = [
        ChatTurn(role="user", content="What is Raft?"),
        ChatTurn(role="assistant", content="A consensus algorithm [1]."),
    ]

    _, human = texts(condense_messages("How does it elect?", history))

    assert human == (
        "Conversation:\n\nUser: What is Raft?\n\nAssistant: A consensus algorithm [1]."
        "\n\nFollow-up question: How does it elect?"
    )


def test_long_assistant_turn_is_cut() -> None:
    long_text = "x" * 5000
    history = [
        ChatTurn(role="user", content=long_text),
        ChatTurn(role="assistant", content=long_text),
    ]

    _, human = texts(condense_messages("And then?", history))

    assert f"User: {long_text}\n" in human
    assert f"Assistant: {'x' * ASSISTANT_TURN_CHARACTER_LIMIT}…\n" in human


def test_short_assistant_turn_is_kept_whole() -> None:
    turn = "y" * ASSISTANT_TURN_CHARACTER_LIMIT
    history = [ChatTurn(role="assistant", content=turn)]

    _, human = texts(condense_messages("And then?", history))

    assert f"Assistant: {turn}\n" in human
    assert "…" not in human


def test_condense_prompt_without_history_has_no_transcript() -> None:
    _, human = texts(condense_messages("What is Raft?", []))

    assert human == "Follow-up question: What is Raft?"


@pytest.mark.parametrize(
    "messages",
    [answer_messages("Q?", []), condense_messages("Q?", [])],
    ids=["answer", "condense"],
)
def test_messages_are_system_then_human(messages: list[BaseMessage]) -> None:
    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
