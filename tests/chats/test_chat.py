from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from archon.answering.answer import Answer, ChatTurn, Coverage
from archon.chats.chat import (
    QUESTION_TITLE_MAX_CHARACTERS,
    Chat,
    Exchange,
    NewChatTitle,
    shorten_to_title,
)

ASKED_AT = datetime(2026, 12, 13, 9, 30, tzinfo=UTC)


def make_exchange(question: str, answer_text: str) -> Exchange:
    answer = Answer(text=answer_text, references=[], coverage=Coverage.NOT_COVERED)
    return Exchange(question=question, answer=answer, asked_at=ASKED_AT)


def test_short_question_is_its_own_title() -> None:
    assert shorten_to_title("What is a leader?") == "What is a leader?"


def test_long_question_is_cut_at_a_word_with_ellipsis() -> None:
    question = "How does single-leader replication handle failover " * 3

    title = shorten_to_title(question)

    assert len(title) <= QUESTION_TITLE_MAX_CHARACTERS
    assert title.endswith("…")
    assert question.startswith(title.removesuffix("…"))
    assert question[len(title.removesuffix("…"))] == " "  # cut between words


def test_title_collapses_whitespace() -> None:
    assert shorten_to_title("  What is\n a   leader? ") == "What is a leader?"


def test_rename_strips_title() -> None:
    assert NewChatTitle(title="  Replication  ").title == "Replication"


@pytest.mark.parametrize("title", ["", "   ", "x" * 121], ids=["empty", "blank", "too_long"])
def test_rename_rejects_blank_or_too_long_title(title: str) -> None:
    with pytest.raises(ValidationError):
        NewChatTitle(title=title)


def test_chat_history_alternates_question_and_answer() -> None:
    chat = Chat(
        id=1,
        title="Leaders",
        updated_at=ASKED_AT,
        exchanges=(make_exchange("What is a leader?", "A replica [1]."),),
    )

    assert chat.history() == (
        ChatTurn(role="user", content="What is a leader?"),
        ChatTurn(role="assistant", content="A replica [1]."),
    )


def test_title_of_one_long_word_stays_within_limit() -> None:
    title = shorten_to_title("https://example.com/" + "a" * 100)

    assert len(title) == QUESTION_TITLE_MAX_CHARACTERS
    assert title.endswith("…")
