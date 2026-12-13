"""What the owner asks and what they receive: the asked question with the chat turns sent along,
and the answer as text with citations, its references and its coverage."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from archon.library.books.locations import Location  # noqa: TC001 (Pydantic needs it at runtime)

# The heading of the general-knowledge section. Prompts ask for it and assembly finds it, so both
# take it from here.
GENERAL_KNOWLEDGE_HEADING = "General knowledge — not from your books"
# The heading as an answer's text carries it, on a line of its own.
GENERAL_KNOWLEDGE_HEADING_LINE = f"## {GENERAL_KNOWLEDGE_HEADING}"
LINE_BREAK = "\n"
PARAGRAPH_BREAK = "\n\n"


class AskedQuestion(BaseModel):
    """A question, the conversation so far, and optionally the books to answer from."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(min_length=1)
    history: tuple[ChatTurn, ...] = ()
    books: tuple[str, ...] | None = None  # None: every book in the library


class ChatTurn(BaseModel):
    """One earlier message in the conversation, sent along with a follow-up question."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str


class Answer(BaseModel):
    """The finished answer: every citation in `text` has its reference."""

    model_config = ConfigDict(frozen=True)

    text: str
    references: list[Reference]
    coverage: Coverage

    @property
    def book_part(self) -> str:
        """The text above the general-knowledge section: all of it when there is none."""
        book_part, _ = self._parts()
        return book_part

    @property
    def general_knowledge_part(self) -> str | None:
        """The general-knowledge section without its heading, or None when there is none."""
        _, general_knowledge_part = self._parts()
        return general_knowledge_part

    def _parts(self) -> tuple[str, str | None]:
        """The two parts `join_answer_parts` wrote: it puts the heading on a line of its own,
        once, so the first such line splits them."""
        # A line break in front lets a heading on the text's first line match as well.
        text_after_a_line_break = LINE_BREAK + self.text
        book_part, heading, general_part = text_after_a_line_break.partition(
            LINE_BREAK + GENERAL_KNOWLEDGE_HEADING_LINE + LINE_BREAK
        )
        has_general_knowledge = bool(heading)
        if not has_general_knowledge:
            return self.text, None
        return book_part.strip(), general_part.strip()


def join_answer_parts(book_part: str, general_knowledge_part: str) -> str:
    """An answer's text: the book part, then the general-knowledge part under its heading;
    either may be empty. `Answer.book_part` and `Answer.general_knowledge_part` read it back."""
    parts = [book_part] if book_part else []
    if general_knowledge_part:
        parts += [GENERAL_KNOWLEDGE_HEADING_LINE, general_knowledge_part]
    return PARAGRAPH_BREAK.join(parts)


class Reference(BaseModel):
    """One entry in the list under an answer, built from the location of the source it cites."""

    model_config = ConfigDict(frozen=True)

    number: int  # the source number the answer cites as [number]
    location: Location

    @computed_field
    @property
    def label(self) -> str:
        """The location's reference label, as the reference list shows it."""
        return self.location.label()


class Coverage(StrEnum):
    """How much of the question the sources cover."""

    COVERED = "covered"
    PARTIALLY_COVERED = "partially covered"
    NOT_COVERED = "not covered"
