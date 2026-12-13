"""Reading a book's structure as its PDF records it: bookmarks and printed page numbers (via
pypdfium2). The `BookStructure` it returns, and the outline built from the bookmarks, live in
`locations`, beside the locations they are used to find."""

from typing import TYPE_CHECKING

import pypdfium2
import pypdfium2_raw

from archon.library.books.files import UnreadableBookError
from archon.library.books.locations import Bookmark, BookStructure, build_outline
from archon.logs import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from pypdfium2 import PdfBookmark, PdfDocument

NO_PAGE_INDEX = -1  # what PDFium returns for a destination without a page

_log = get_logger(__name__)


def read_book_structure(pdf_path: Path) -> BookStructure:
    """The book's chapters and sections, and the number printed on each of its pages."""
    with _open_pdf(pdf_path) as document:
        bookmarks = _bookmarks(document)
        outline = build_outline(bookmarks)
        labels = _pdf_page_labels(document)
        printed_page_numbers = _printed_page_numbers(labels)
        has_printed_page_numbers = any(labels)
        _log.debug(
            "book_structure_read",
            file=pdf_path.name,
            pages=len(printed_page_numbers),
            bookmarks=len(bookmarks),
            has_printed_page_numbers=has_printed_page_numbers,
        )
        return BookStructure(outline, printed_page_numbers)


def _open_pdf(pdf_path: Path) -> PdfDocument:
    try:
        return pypdfium2.PdfDocument(pdf_path)
    except pypdfium2.PdfiumError as error:
        message = f"{pdf_path.name}: PDFium could not open this PDF ({error})"
        raise UnreadableBookError(message) from error


def _bookmarks(document: PdfDocument) -> list[Bookmark]:
    """The PDF's bookmarks in reading order, each with the page position it opens."""
    return [
        Bookmark(
            depth=pdf_bookmark.level,
            title=pdf_bookmark.get_title(),
            page=_bookmark_page(document, pdf_bookmark),
        )
        for pdf_bookmark in document.get_toc()
    ]


def _bookmark_page(document: PdfDocument, bookmark: PdfBookmark) -> int | None:
    """The page position a bookmark opens; None when it points at no page in this book."""
    destination = _bookmark_destination(document, bookmark)
    if destination is None:
        return None
    page_index = pypdfium2_raw.FPDFDest_GetDestPageIndex(document, destination)
    points_at_no_page = page_index == NO_PAGE_INDEX
    if points_at_no_page:
        return None
    return _page_position(page_index)


def _bookmark_destination(document: PdfDocument, bookmark: PdfBookmark) -> object | None:
    """Where a bookmark leads: set on the bookmark itself, or else through its action."""
    own_destination = pypdfium2_raw.FPDFBookmark_GetDest(document, bookmark)
    if own_destination:
        return own_destination
    return _action_destination(document, bookmark)


def _action_destination(document: PdfDocument, bookmark: PdfBookmark) -> object | None:
    """Where the bookmark's "go to" action leads in this book; None for any other action, as a
    link into another file points at pages of another document."""
    action = pypdfium2_raw.FPDFBookmark_GetAction(bookmark)
    if not action:
        return None
    is_go_to_action = pypdfium2_raw.FPDFAction_GetType(action) == pypdfium2_raw.PDFACTION_GOTO
    if not is_go_to_action:
        return None
    destination = pypdfium2_raw.FPDFAction_GetDest(document, action)
    if not destination:  # PDFium returns a null pointer when the action has no destination
        return None
    return destination


def _page_position(page_index: int) -> int:
    """The page position (from 1) of a PDFium page index (from 0)."""
    return page_index + 1


def _pdf_page_labels(document: PdfDocument) -> tuple[str, ...]:
    """Each page's label as the PDF records it (PDF's own term), in page order; empty for a page
    the PDF gives none."""
    page_count = len(document)
    return tuple(document.get_page_label(index) for index in range(page_count))


def _printed_page_numbers(labels: tuple[str, ...]) -> tuple[str, ...]:
    """The printed page number of each page, in page order."""
    return tuple(_printed_page_number(label, index) for index, label in enumerate(labels))


def _printed_page_number(label: str, page_index: int) -> str:
    """The page's label in the PDF; its page position where the PDF gives none."""
    if label:
        return label
    page_position = _page_position(page_index)
    return str(page_position)
