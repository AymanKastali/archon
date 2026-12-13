"""A chunk of a book: its text, its heading path and where it sits in the book."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from archon.library.books.locations import locate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.books.locations import BookStructure, Location


def build_chunk(
    book_title: str,
    text: str,
    headings: Sequence[str],
    pages: Sequence[int],
    structure: BookStructure,
) -> Chunk:
    """The chunk of `text` on `pages`, located in the book and headed by its chapter and section."""
    location = locate(book_title, pages, headings, structure)
    heading_path = location.heading_path()
    return Chunk(text=text, heading_path=heading_path, location=location)


@dataclass(frozen=True)
class Chunk:
    """A passage of one book, cut along the book's own structure, with where it sits."""

    text: str
    heading_path: str  # e.g. "DDIA › 5. Replication › Leaders and Followers"
    location: Location

    @property
    def contextualized_text(self) -> str:
        """What is embedded and keyword-indexed, so a passage is found by the topic it is under."""
        return f"{self.heading_path}\n\n{self.text}"
