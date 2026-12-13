"""What answering a question streams: progress stages, answer text as it is written, then the
finished answer or one error. Each event names its kind, so a client can read it back."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from archon.answering.answer import Answer  # noqa: TC001 (Pydantic needs it at runtime)

type Stage = Literal["condensing", "searching", "reranking", "writing"]


class StageEvent(BaseModel):
    """A step of answering has started."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["stage"] = "stage"
    stage: Stage


class TokenEvent(BaseModel):
    """The next piece of answer text, as the chat model writes it."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["token"] = "token"
    text: str


class FinalEvent(BaseModel):
    """The assembled answer; the stream ends after it."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["final"] = "final"
    answer: Answer


class ErrorEvent(BaseModel):
    """Why the answer could not be finished, in a sentence; the stream ends after it."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["error"] = "error"
    message: str


type AnswerEvent = Annotated[
    StageEvent | TokenEvent | FinalEvent | ErrorEvent, Field(discriminator="kind")
]
