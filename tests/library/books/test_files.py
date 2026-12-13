import hashlib
import os
import unicodedata
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from archon.library.books.files import (
    BooksFolderNotFoundError,
    DuplicateBookTitleError,
    book_title,
    find_books,
    fingerprint,
)

TINY_PDF = b"%PDF-1.7 tiny"


def write_file(folder: Path, name: str, content: bytes = TINY_PDF) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_find_books_lists_only_pdfs_sorted_by_title(tmp_path: Path) -> None:
    for ignored in ("notes.txt", ".gitkeep", ".~lock.x.pdf", ".pdf", "old/inside.pdf"):
        write_file(tmp_path, ignored)
    write_file(tmp_path, "Notes.PDF")
    write_file(tmp_path, "designing_data-intensive.pdf")
    assert [book.title for book in find_books(tmp_path)] == ["designing data intensive", "Notes"]


@pytest.mark.parametrize(
    ("file_name", "title"),
    [
        ("designing_data-intensive.pdf", "designing data intensive"),
        ("Release It! 2nd ed.PDF", "Release It! 2nd ed"),
        ("  Site__Reliability--Engineering .pdf", "Site Reliability Engineering"),
    ],
)
def test_book_title_cleans_the_file_name(file_name: str, title: str) -> None:
    assert book_title(Path(file_name)) == title


def test_empty_title_is_rejected(tmp_path: Path) -> None:
    write_file(tmp_path, "-.pdf")
    with pytest.raises(ValueError, match=r"-\.pdf"):
        find_books(tmp_path)


def test_titles_that_collide_are_rejected(tmp_path: Path) -> None:
    write_file(tmp_path, "a_b.pdf")
    write_file(tmp_path, "a-b.pdf")
    with pytest.raises(DuplicateBookTitleError) as error:
        find_books(tmp_path)
    for expected in ("a b", "a_b.pdf", "a-b.pdf"):
        assert expected in str(error.value)


def test_titles_differing_only_in_case_collide(tmp_path: Path) -> None:
    write_file(tmp_path, "DDIA.pdf")
    write_file(tmp_path, "ddia.pdf")
    with pytest.raises(DuplicateBookTitleError):
        find_books(tmp_path)


def test_missing_books_folder_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(BooksFolderNotFoundError) as error:
        find_books(Path("missing"))
    assert str(tmp_path / "missing") in str(error.value)
    assert "ARCHON_BOOKS_DIR" in str(error.value)


def test_books_path_that_is_a_file_is_an_error(tmp_path: Path) -> None:
    not_a_folder = write_file(tmp_path, "books")
    with pytest.raises(BooksFolderNotFoundError):
        find_books(not_a_folder)


def test_empty_books_folder_has_no_books(tmp_path: Path) -> None:
    assert find_books(tmp_path) == []


def test_fingerprint_is_sha256_of_content(tmp_path: Path) -> None:
    book = write_file(tmp_path, "book.pdf", b"some bytes")
    assert fingerprint(book) == hashlib.sha256(b"some bytes").hexdigest()


def test_fingerprint_changes_when_content_changes(tmp_path: Path) -> None:
    book = write_file(tmp_path, "book.pdf", b"version 1")
    before = fingerprint(book)
    book.write_bytes(b"version 2")
    assert fingerprint(book) != before


def test_fingerprint_ignores_name_and_modification_time(tmp_path: Path) -> None:
    original = write_file(tmp_path, "original.pdf")
    copy = write_file(tmp_path, "renamed copy.pdf", original.read_bytes())
    os.utime(copy, (0, 0))
    assert fingerprint(copy) == fingerprint(original)


def test_find_books_fingerprints_each_book(tmp_path: Path) -> None:
    write_file(tmp_path, "first.pdf", b"one")
    write_file(tmp_path, "second.pdf", b"two")
    books = find_books(tmp_path)
    assert [book.title for book in books] == ["first", "second"]
    for book in books:
        assert book.fingerprint == fingerprint(book.path)


def test_folder_named_like_a_pdf_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "old.pdf").mkdir()
    assert find_books(tmp_path) == []


def test_symlink_to_a_pdf_is_a_book(tmp_path: Path) -> None:
    books = tmp_path / "books"
    books.mkdir()
    target = write_file(tmp_path, "real.pdf")
    (books / "linked.pdf").symlink_to(target)
    [book] = find_books(books)
    assert book.title == "linked"
    assert book.fingerprint == fingerprint(target)


def test_broken_symlink_is_not_silently_skipped(tmp_path: Path) -> None:
    (tmp_path / "gone.pdf").symlink_to(tmp_path / "moved-away.pdf")
    with pytest.raises(FileNotFoundError, match=r"gone\.pdf"):
        find_books(tmp_path)


def test_titles_are_unicode_normalized(tmp_path: Path) -> None:
    # macOS and some sync tools store names decomposed (NFD); the title must not change.
    write_file(tmp_path, unicodedata.normalize("NFD", "Café.pdf"))
    [book] = find_books(tmp_path)
    assert book.title == unicodedata.normalize("NFC", "Café")


def test_same_title_in_two_unicode_forms_collides(tmp_path: Path) -> None:
    write_file(tmp_path, unicodedata.normalize("NFC", "Café.pdf"))
    write_file(tmp_path, unicodedata.normalize("NFD", "Café.pdf"))
    with pytest.raises(DuplicateBookTitleError):
        find_books(tmp_path)


def test_named_pipe_is_not_a_book(tmp_path: Path) -> None:
    # Opening a FIFO blocks forever; it must never reach fingerprinting.
    os.mkfifo(tmp_path / "pipe.pdf")
    assert find_books(tmp_path) == []


def test_find_books_logs_the_scan_with_its_count_and_time(tmp_path: Path) -> None:
    write_file(tmp_path, "DDIA.pdf")
    write_file(tmp_path, "Kafka.pdf")
    with capture_logs() as events:
        find_books(tmp_path)
    [scanned] = events
    assert scanned["event"] == "books_folder_scanned"
    assert scanned["log_level"] == "debug"
    assert scanned["books_dir"] == str(tmp_path)
    assert scanned["books_found"] == 2
    assert scanned["seconds"] >= 0.0
