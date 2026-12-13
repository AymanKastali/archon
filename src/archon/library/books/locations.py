"""Where a chunk sits in its book: chapter, section and pages, and the reference label for it;
and the book's outline of chapters and sections, cleaned from its PDF bookmarks."""

import re
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Protocol

from archon.library.books.text import collapse_whitespace

if TYPE_CHECKING:
    from collections.abc import Sequence

CHAPTER_LEVEL = 1  # level 1 entries are chapters; deeper levels (2, 3, ...) are sections
TOP_LEVEL_DEPTH = 0  # bookmark depth of the PDF's outermost bookmarks
PART_TITLE_PATTERN = re.compile(r"part\b", re.IGNORECASE)  # matches "Part II", not "Partitioning"
HEADING_SEPARATOR = " › "
BOOK_SEPARATOR = " — "  # between the book title and the heading in a reference label


def locate(
    book_title: str, pages: Sequence[int], headings: Sequence[str], structure: BookStructure
) -> Location:
    """Where the chunk on `pages` sits, named from the book's outline, else from its `headings`."""
    if not pages:
        message = "A chunk's location needs at least one page"
        raise ChunkWithoutPagesError(message)
    page_start = min(pages)
    page_end = max(pages)
    chapter, section = _chapter_and_section(page_start, headings, structure.outline)
    return Location(
        book_title=book_title,
        page_start=page_start,
        page_end=page_end,
        printed_page_start=structure.printed_page_number(page_start),
        printed_page_end=structure.printed_page_number(page_end),
        chapter=chapter,
        section=section,
    )


def _chapter_and_section(
    page: int, headings: Sequence[str], outline: Sequence[OutlineEntry]
) -> _ChapterAndSection:
    """The chapter and deepest section open on `page`, from the outline when a chapter starts by
    then, else from the chunk's own headings."""
    chapters = _chapters_of(outline)
    started_chapters = [chapter for chapter in chapters if chapter.page <= page]
    if not started_chapters:
        return _chapter_and_section_from_headings(headings)
    chapter = _last_to_start(started_chapters)
    started_sections = [section for section in chapter.sections if section.page <= page]
    if not started_sections:
        return chapter.title, None
    section = _last_to_start(started_sections)
    return chapter.title, section.title


def _chapters_of(outline: Sequence[OutlineEntry]) -> list[_Chapter]:
    """The outline's chapters, each with the entries between it and the next chapter."""
    chapters: list[_Chapter] = []
    for entry in outline:
        is_chapter = entry.level == CHAPTER_LEVEL
        if is_chapter:
            chapters.append(_Chapter(title=entry.title, page=entry.page, sections=[]))
            continue
        is_before_first_chapter = not chapters
        if is_before_first_chapter:
            continue  # such an entry belongs to no chapter
        current_chapter = chapters[-1]
        current_chapter.sections.append(entry)
    return chapters


def _chapter_and_section_from_headings(headings: Sequence[str]) -> _ChapterAndSection:
    """The outermost heading as chapter, the innermost as section."""
    if not headings:
        return None, None
    chapter = headings[0]
    innermost_heading = headings[-1]
    has_section_heading = len(headings) > 1
    section = innermost_heading if has_section_heading else None
    return chapter, section


def _last_to_start[Entry: _StartsOnPage](entries: Sequence[Entry]) -> Entry:
    """The entry starting on the highest page; on a tie, the one later in the outline."""
    # max() returns the first of equal entries, so searching from the end finds the later one.
    last_to_start = max(reversed(entries), key=lambda entry: entry.page)
    return last_to_start


def build_outline(bookmarks: Sequence[Bookmark]) -> tuple[OutlineEntry, ...]:
    """The book's chapters and sections from its bookmarks in reading order.

    Drops what is not a chapter or section: a single root wrapping the whole book, Parts that
    group chapters, and bookmarks without a page or title. Their children move up a level.
    """
    cleaned = [_with_clean_title(bookmark) for bookmark in bookmarks]
    top_level_bookmarks = [bookmark for bookmark in cleaned if bookmark.is_top_level]
    has_single_root = len(top_level_bookmarks) == 1
    kept_ancestor_depths: list[int] = []  # depths of the kept bookmarks enclosing the current one
    outline: list[OutlineEntry] = []
    has_children_per_bookmark = _have_children(cleaned)
    for bookmark, has_children in zip(cleaned, has_children_per_bookmark, strict=True):
        kept_ancestor_depths = [depth for depth in kept_ancestor_depths if depth < bookmark.depth]
        if bookmark.page is None:
            continue
        is_chapter_or_section = _is_chapter_or_section(
            bookmark, has_children=has_children, has_single_root=has_single_root
        )
        if not is_chapter_or_section:
            continue
        nesting_depth = len(kept_ancestor_depths)
        level = CHAPTER_LEVEL + nesting_depth
        outline.append(OutlineEntry(level, bookmark.title, bookmark.page))
        kept_ancestor_depths.append(bookmark.depth)
    return tuple(outline)


def _with_clean_title(bookmark: Bookmark) -> Bookmark:
    """The bookmark with runs of whitespace in its title collapsed to single spaces."""
    clean_title = collapse_whitespace(bookmark.title)
    return replace(bookmark, title=clean_title)


def _have_children(bookmarks: Sequence[Bookmark]) -> list[bool]:
    """For each bookmark, whether it has children: whether the bookmark after it is deeper."""
    has_children = [following.depth > bookmark.depth for bookmark, following in pairwise(bookmarks)]
    if bookmarks:
        has_children.append(False)  # nothing follows the last bookmark
    return has_children


def _is_chapter_or_section(
    bookmark: Bookmark, *, has_children: bool, has_single_root: bool
) -> bool:
    """Whether a bookmark with a page is a chapter or section: it has a title, and does not group
    chapters as the single root wrapping the whole book or as a Part does."""
    if not bookmark.title:
        return False
    is_wrapper_root = has_single_root and bookmark.is_top_level
    is_part = PART_TITLE_PATTERN.match(bookmark.title) is not None
    groups_chapters = has_children and (is_wrapper_root or is_part)
    return not groups_chapters


@dataclass(frozen=True)
class Location:
    book_title: str
    page_start: int  # page positions, for ordering and matching
    page_end: int
    printed_page_start: str  # printed page numbers, for what references show
    printed_page_end: str
    chapter: str | None = None
    section: str | None = None

    def label(self) -> str:
        """The reference text, e.g. `DDIA — 5. Replication › Leaders and Followers, pp. 151–153`."""
        return f"{self._book_and_heading()}, {self._pages()}"

    def heading_path(self) -> str:
        """`Book › Chapter › Section`, leaving out the parts that are not known."""
        known_parts = [self.book_title, *self._known_headings()]
        return HEADING_SEPARATOR.join(known_parts)

    def _book_and_heading(self) -> str:
        known_headings = self._known_headings()
        if not known_headings:
            return self.book_title
        heading = HEADING_SEPARATOR.join(known_headings)
        return f"{self.book_title}{BOOK_SEPARATOR}{heading}"

    def _known_headings(self) -> list[str]:
        """The chapter and section, leaving out whichever is not known."""
        return [heading for heading in (self.chapter, self.section) if heading]

    def _pages(self) -> str:
        is_single_page = self.printed_page_start == self.printed_page_end
        if is_single_page:
            return f"p. {self.printed_page_start}"
        return f"pp. {self.printed_page_start}–{self.printed_page_end}"


@dataclass(frozen=True)
class BookStructure:
    outline: tuple[OutlineEntry, ...]  # in reading order of the book's bookmarks
    printed_page_numbers: tuple[str, ...]  # index i holds the printed number of position i + 1

    def printed_page_number(self, page_position: int) -> str:
        """The number printed on that page; the page position itself when the book gives none."""
        page_count = len(self.printed_page_numbers)
        is_within_book = 1 <= page_position <= page_count
        if not is_within_book:
            return str(page_position)
        page_index = page_position - 1
        return self.printed_page_numbers[page_index]


@dataclass(frozen=True)
class OutlineEntry:
    level: int  # 1 is a chapter, 2 and deeper are sections
    title: str
    page: int  # page position the entry points at


@dataclass(frozen=True)
class Bookmark:
    """A bookmark as the PDF stores it, before it is cleaned into an outline entry."""

    depth: int  # 0 is top level
    title: str
    page: int | None  # page position; None when the bookmark points nowhere usable

    @property
    def is_top_level(self) -> bool:
        """Whether the bookmark is one of the PDF's outermost bookmarks."""
        return self.depth == TOP_LEVEL_DEPTH


class ChunkWithoutPagesError(ValueError):
    """A chunk came with no pages, so it has no place in its book to cite."""


type _ChapterAndSection = tuple[str | None, str | None]


@dataclass
class _Chapter:
    """A chapter with the section entries under it; filled in as the outline is read."""

    title: str
    page: int  # page position the chapter starts on
    sections: list[OutlineEntry]


class _StartsOnPage(Protocol):
    """An outline entry or a chapter: anything with the page position it starts on."""

    @property
    def page(self) -> int: ...
