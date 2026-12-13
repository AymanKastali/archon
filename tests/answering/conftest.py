from typing import TYPE_CHECKING, Any

from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location
from archon.library.store import Candidate

if TYPE_CHECKING:
    from collections.abc import Sequence


def make_candidate(number: int) -> Candidate:
    location = Location(
        book_title="DDIA",
        page_start=number,
        page_end=number,
        printed_page_start=str(number),
        printed_page_end=str(number),
        chapter=f"{number}. Chapter",
    )
    chunk = Chunk(
        text=f"Passage {number}.", heading_path=location.heading_path(), location=location
    )
    return Candidate(chunk=chunk, score=1.0 / number)


CANDIDATES = [make_candidate(number) for number in range(1, 5)]


class FakeStore:
    def __init__(
        self, candidates: Sequence[Candidate] = CANDIDATES, error: Exception | None = None
    ) -> None:
        self._candidates = list(candidates)
        self._error = error
        self.searches: list[dict[str, Any]] = []

    def search(
        self,
        question: str,
        question_vector: list[float],
        limit: int,
        mode: str,
        books: Sequence[str] | None = None,
    ) -> list[Candidate]:
        del question_vector  # the fake's results do not depend on it
        self.searches.append({"question": question, "limit": limit, "mode": mode, "books": books})
        if self._error is not None:
            raise self._error
        return self._candidates[:limit]
