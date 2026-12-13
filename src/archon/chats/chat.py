"""A saved chat and what the API takes and returns about one: its exchanges, its title, a
question asked in it and a new title from the owner."""

from datetime import datetime  # noqa: TC003 (Pydantic needs it at runtime)
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from archon.answering.answer import Answer, ChatTurn

# A chat title made from a question is at most this long, ellipsis included.
QUESTION_TITLE_MAX_CHARACTERS = 60
ELLIPSIS = "…"
WORD_SEPARATOR = " "
OWNER_TITLE_MAX_CHARACTERS = 120

type OwnerChatTitle = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=OWNER_TITLE_MAX_CHARACTERS),
]


class ChatSummary(BaseModel):
    """A chat as the sidebar lists it."""

    model_config = ConfigDict(frozen=True)

    id: int
    title: str | None  # None until the first exchange is saved
    updated_at: datetime  # when the chat was created or its last exchange saved


class Chat(ChatSummary):
    """A chat with its exchanges, oldest first."""

    exchanges: tuple[Exchange, ...]

    def history(self) -> tuple[ChatTurn, ...]:
        """The chat turns a follow-up question is asked with: each question, then its answer."""
        chat_turns: list[ChatTurn] = []
        for exchange in self.exchanges:
            chat_turns.append(ChatTurn(role="user", content=exchange.question))
            chat_turns.append(ChatTurn(role="assistant", content=exchange.answer.text))
        return tuple(chat_turns)


class Exchange(BaseModel):
    """One question asked in a chat, with its final answer."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: Answer
    asked_at: datetime


class ChatQuestion(BaseModel):
    """A question asked in a saved chat, optionally from some books only."""

    model_config = ConfigDict(frozen=True)

    chat_id: int
    question: str = Field(min_length=1)
    books: tuple[str, ...] | None = None  # None: every book in the library


class NewChatTitle(BaseModel):
    """The title the owner gives a chat in place of the one made from its first question."""

    model_config = ConfigDict(frozen=True)

    title: OwnerChatTitle


def shorten_to_title(question: str) -> str:
    """The question on one line, cut at a word and marked with an ellipsis when it is too long."""
    one_line_question = WORD_SEPARATOR.join(question.split())
    fits_as_is = len(one_line_question) <= QUESTION_TITLE_MAX_CHARACTERS
    if fits_as_is:
        return one_line_question
    room_for_words = QUESTION_TITLE_MAX_CHARACTERS - len(ELLIPSIS)
    # One character more, so a word that ends exactly at the limit is kept whole.
    text_around_the_cut = one_line_question[: room_for_words + 1]
    last_word_break = text_around_the_cut.rfind(WORD_SEPARATOR)
    has_word_break = last_word_break > 0
    cut_position = last_word_break if has_word_break else room_for_words  # one long word
    return one_line_question[:cut_position] + ELLIPSIS
