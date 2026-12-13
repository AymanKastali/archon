"""What ingestion and answering need from an embedding model: the text embedder interface. Each
model library's implementation lives in its own module (e.g. `sentence_transformer_embedder`)."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence


class TextEmbedder(Protocol):
    """Turns chunks and questions into normalized vectors in one space, so a question's vector
    lies near the vectors of the chunks that answer it."""

    @property
    def dimension(self) -> int:
        """How many numbers each vector holds; the library store sizes its index with it."""
        ...

    def embed_chunks(self, contextualized_texts: Sequence[str]) -> list[list[float]]:
        """One vector per chunk's contextualized text, in input order."""
        ...

    def embed_question(self, question: str) -> list[float]:
        """The question's vector, encoded the way the model expects queries."""
        ...
