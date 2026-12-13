"""Chunks and a store of them, shared by the golden-set drafting tests."""

from typing import TYPE_CHECKING

from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

CONTENT_SENTENCE = "Replication keeps a copy of the data on several machines. "
CONTENT_REPEATS = 20


def make_chunk(
    book_title: str = "DDIA",
    page: int = 1,
    text: str | None = None,
    chapter: str | None = "5. Replication",
) -> Chunk:
    """A content chunk by default, with text of its own so each page's chunk differs."""
    if text is None:
        text = f"Page {page}. " + CONTENT_SENTENCE * CONTENT_REPEATS
    location = Location(
        book_title=book_title,
        page_start=page,
        page_end=page + 2,
        printed_page_start=str(page + 100),
        printed_page_end=str(page + 102),
        chapter=chapter,
    )
    return Chunk(text=text, heading_path=location.heading_path(), location=location)


class FakeStore:
    def __init__(self, chunks_by_book: Mapping[str, Sequence[Chunk]]) -> None:
        self._chunks_by_book = chunks_by_book

    def indexed_books(self) -> dict[str, str]:
        return {title: f"fingerprint-{title}" for title in self._chunks_by_book}

    def book_chunks(self, book_title: str) -> list[Chunk]:
        return list(self._chunks_by_book.get(book_title, []))


def content_chunks(book_title: str, count: int) -> list[Chunk]:
    return [make_chunk(book_title, page) for page in range(1, count + 1)]
