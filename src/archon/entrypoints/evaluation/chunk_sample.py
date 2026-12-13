"""Sampling content chunks of each book: the passages worth drafting a golden question from."""

import random
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from archon.library.books.chunks import Chunk
    from archon.library.store import LibraryStore

# About 200 tokens: shorter passages rarely hold a whole answer.
MIN_CONTENT_CHARACTERS = 800
# Anchored at the start of the chapter title, so "Secondary Indexes" stays content; the word
# boundary keeps chapters such as "Indexing" and "Referenced Data" content too.
NON_CONTENT_CHAPTER = re.compile(
    r"^\s*(?:contents|preface|foreword|acknowledg\w*|index|glossary|bibliography|references"
    r"|about the author)\b",
    re.IGNORECASE,
)


def sample_chunks(
    store: LibraryStore, book_titles: Iterable[str], per_book: int, seed: int
) -> list[Chunk]:
    """Up to `per_book` content chunks of each book, in title order. Each book is sampled with
    its own generator seeded alike, so adding a book leaves the others' samples as they were."""
    sample: list[Chunk] = []
    for book_title in sorted(book_titles):
        book_content = [chunk for chunk in store.book_chunks(book_title) if is_content_chunk(chunk)]
        sample_size = min(per_book, len(book_content))
        # A reproducible sample, not security.
        book_sampler = random.Random(seed)  # noqa: S311  # nosec B311
        sample.extend(book_sampler.sample(book_content, sample_size))
    return sample


def is_content_chunk(chunk: Chunk) -> bool:
    """Long enough to hold an answer, in a chapter that is not front or back matter; a chunk
    with no known chapter cannot be told apart from front matter, so it is not content."""
    chapter = chunk.location.chapter
    if chapter is None:
        return False
    is_long_enough = len(chunk.text) >= MIN_CONTENT_CHARACTERS
    is_front_or_back_matter = NON_CONTENT_CHAPTER.match(chapter) is not None
    return is_long_enough and not is_front_or_back_matter
