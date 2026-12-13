"""What ingestion and answering need from wherever the books' chunks are kept: the library store
interface, the candidates its search returns, and its errors. Each database's implementation
lives in its own module (e.g. `qdrant_store`)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.books.chunks import Chunk
    from archon.settings import SearchMode


class LibraryUnreachableError(Exception):
    """The database holding the library did not answer, e.g. because it is not running; the
    message says where and what to do, and is shown to the owner."""


class IncompatibleLibraryError(Exception):
    """The stored library was not built by Archon for the configured embedding model (another
    vector size, distance or model, or missing search indexes), so it can be neither searched nor
    added to. Raised when a store is connected for ingestion, which checks the stored library
    first; the message says what differs and what to do."""


@dataclass(frozen=True)
class Candidate:
    """A chunk found by search, scored by the last stage that ordered it."""

    chunk: Chunk
    # Higher is better. From search: RRF (hybrid) or cosine (dense); after reranking: the
    # reranker's score from 0 to 1. Compare scores only within one stage of one question.
    score: float


class LibraryStore(Protocol):
    """Every indexed book's chunks, searchable by meaning and by keywords. Every method raises
    LibraryUnreachableError when the database does not answer."""

    def indexed_books(self) -> dict[str, str]:
        """Title -> fingerprint of every book whose chunks are all stored; empty before the first
        ingestion."""
        ...

    def stored_titles(self) -> set[str]:
        """The title of every book with at least one chunk stored, complete or not: a run
        interrupted mid-book leaves a title here that `indexed_books` leaves out."""
        ...

    def replace_book(
        self,
        book_title: str,
        fingerprint: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[list[float]],
    ) -> None:
        """Store a book's chunks in place of whatever was stored under its title, after checking
        them with `require_storable_book`."""
        ...

    def search(
        self,
        question: str,
        question_vector: list[float],
        limit: int,
        mode: SearchMode,
        books: Sequence[str] | None = None,
    ) -> list[Candidate]:
        """Up to `limit` candidates, best first, from the given books, or from all books when none
        are given; none before the first ingestion. "dense" searches by meaning only; "hybrid"
        also by the question's keywords."""
        ...

    def book_chunks(self, book_title: str) -> list[Chunk]:
        """Every chunk stored under the title, in page order; none for a title not stored."""
        ...

    def remove_book(self, book_title: str) -> None:
        """Delete every chunk stored under the title; a title not stored is not an error."""
        ...


def require_storable_book(
    book_title: str, chunks: Sequence[Chunk], vectors: Sequence[list[float]]
) -> None:
    """Raise ValueError unless the book has chunks, all of this book, and one vector each."""
    if not chunks:
        message = f"{book_title}: no chunks to store; a book without text cannot be indexed"
        raise ValueError(message)
    chunk_titles = {chunk.location.book_title for chunk in chunks}
    other_titles = chunk_titles - {book_title}
    if other_titles:
        # Deleting under one title and storing under another would orphan the stored chunks.
        message = f"{book_title}: given chunks of {sorted(other_titles)}"
        raise ValueError(message)
    chunk_count = len(chunks)
    vector_count = len(vectors)
    has_a_vector_per_chunk = chunk_count == vector_count
    if not has_a_vector_per_chunk:
        message = f"{book_title}: {chunk_count} chunks but {vector_count} vectors"
        raise ValueError(message)
