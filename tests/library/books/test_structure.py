import ctypes
from typing import TYPE_CHECKING

import pypdfium2_raw
import pytest
from structlog.testing import capture_logs

from archon.library.books.files import UnreadableBookError
from archon.library.books.locations import OutlineEntry
from archon.library.books.structure import read_book_structure

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import PdfMaker

THREE_PAGES = ("a", "b", "c")
CHAPTERS_AND_SECTION = ((1, "Ch1", 1), (2, "Sec", 2), (1, "Ch2", 3))
EXPECTED_OUTLINE = (OutlineEntry(1, "Ch1", 1), OutlineEntry(2, "Sec", 2), OutlineEntry(1, "Ch2", 3))
# what the raw pdfium calls return for "nothing there": falsy, but not None
NULL_POINTER = ctypes.POINTER(ctypes.c_void_p)()


def test_read_outline_from_generated_pdf(tmp_path: Path, make_pdf: PdfMaker) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, CHAPTERS_AND_SECTION)
    assert read_book_structure(pdf).outline == EXPECTED_OUTLINE


def test_read_structure_without_bookmarks_has_empty_outline(
    tmp_path: Path, make_pdf: PdfMaker
) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES)
    assert read_book_structure(pdf).outline == ()


def test_read_printed_page_numbers(tmp_path: Path, make_pdf: PdfMaker) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, page_label_styles={1: "r", 3: "D"})
    assert read_book_structure(pdf).printed_page_numbers == ("i", "ii", "1")


def test_pdf_without_page_labels_uses_positions(tmp_path: Path, make_pdf: PdfMaker) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES)
    assert read_book_structure(pdf).printed_page_numbers == ("1", "2", "3")


def route_bookmarks_through_actions(monkeypatch: pytest.MonkeyPatch, action_type: int) -> None:
    """Makes every bookmark lack a direct destination and point through an action of
    `action_type` whose destination is the bookmark's real one."""
    real_destination = pypdfium2_raw.FPDFBookmark_GetDest
    bookmark_of_action: dict[int, object] = {}  # keeps each bookmark alive, so its id stays unique

    def action_of(bookmark: object) -> int:
        bookmark_of_action[id(bookmark)] = bookmark
        return id(bookmark)

    def destination_of_action(document: object, action: int) -> object:
        return real_destination(document, bookmark_of_action[action])

    raw = pypdfium2_raw
    monkeypatch.setattr(raw, "FPDFBookmark_GetDest", lambda _document, _bookmark: NULL_POINTER)
    monkeypatch.setattr(raw, "FPDFBookmark_GetAction", action_of)
    monkeypatch.setattr(raw, "FPDFAction_GetType", lambda _action: action_type)
    monkeypatch.setattr(raw, "FPDFAction_GetDest", destination_of_action)


def test_bookmark_through_goto_action_is_resolved(
    tmp_path: Path, make_pdf: PdfMaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, CHAPTERS_AND_SECTION)
    route_bookmarks_through_actions(monkeypatch, pypdfium2_raw.PDFACTION_GOTO)
    assert read_book_structure(pdf).outline == EXPECTED_OUTLINE


def test_bookmark_linking_to_another_file_is_dropped(
    tmp_path: Path, make_pdf: PdfMaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, CHAPTERS_AND_SECTION)
    route_bookmarks_through_actions(monkeypatch, pypdfium2_raw.PDFACTION_REMOTEGOTO)
    assert read_book_structure(pdf).outline == ()


def test_unresolvable_bookmark_is_dropped(
    tmp_path: Path, make_pdf: PdfMaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, CHAPTERS_AND_SECTION)
    raw = pypdfium2_raw
    monkeypatch.setattr(raw, "FPDFBookmark_GetDest", lambda _document, _bookmark: NULL_POINTER)
    monkeypatch.setattr(raw, "FPDFBookmark_GetAction", lambda _bookmark: NULL_POINTER)
    assert read_book_structure(pdf).outline == ()


def test_goto_action_without_destination_is_dropped(
    tmp_path: Path, make_pdf: PdfMaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, CHAPTERS_AND_SECTION)
    route_bookmarks_through_actions(monkeypatch, pypdfium2_raw.PDFACTION_GOTO)
    monkeypatch.setattr(
        pypdfium2_raw, "FPDFAction_GetDest", lambda _document, _action: NULL_POINTER
    )
    assert read_book_structure(pdf).outline == ()


def test_destination_without_a_page_is_dropped(
    tmp_path: Path, make_pdf: PdfMaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, CHAPTERS_AND_SECTION)
    no_page_index = -1  # what PDFium returns for a destination without a page
    monkeypatch.setattr(
        pypdfium2_raw, "FPDFDest_GetDestPageIndex", lambda _document, _destination: no_page_index
    )
    assert read_book_structure(pdf).outline == ()


def test_pdf_pdfium_cannot_open_is_unreadable(tmp_path: Path) -> None:
    damaged = tmp_path / "damaged.pdf"
    damaged.write_bytes(b"%PDF-1.4 not really a pdf")
    with pytest.raises(UnreadableBookError, match=r"damaged\.pdf"):
        read_book_structure(damaged)


def test_read_book_structure_logs_what_the_pdf_records(tmp_path: Path, make_pdf: PdfMaker) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, CHAPTERS_AND_SECTION)
    with capture_logs() as events:
        read_book_structure(pdf)
    [structure_read] = events
    assert structure_read == {
        "event": "book_structure_read",
        "log_level": "debug",
        "file": "book.pdf",
        "pages": 3,
        "bookmarks": 3,
        "has_printed_page_numbers": False,
    }


def test_book_structure_read_says_when_the_pdf_has_printed_page_numbers(
    tmp_path: Path, make_pdf: PdfMaker
) -> None:
    pdf = make_pdf(tmp_path / "book.pdf", THREE_PAGES, page_label_styles={1: "r", 3: "D"})
    with capture_logs() as events:
        read_book_structure(pdf)
    assert events[0]["has_printed_page_numbers"] is True
