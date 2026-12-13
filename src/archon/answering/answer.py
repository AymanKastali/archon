"""What the owner asks and what they receive: the asked question with the chat turns sent along,
and the answer as text with citations, its references and its coverage."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from archon.library.locations import Location  # noqa: TC001 (Pydantic needs it at runtime)

# The heading of the general-knowledge section. Prompts ask for it and assembly finds it, so both
# take it from here.
GENERAL_KNOWLEDGE_HEADING = "General knowledge — not from your books"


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
