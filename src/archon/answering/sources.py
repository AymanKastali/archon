"""The sources an answer may cite: reranked chunks, numbered for the chat model."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from archon.library.books.chunks import Chunk


@dataclass(frozen=True)
class Source:
    """A reranked chunk handed to the chat model as source `number`."""

    number: int  # what the model cites as [number]; 1, 2, ... in rank order
    chunk: Chunk
