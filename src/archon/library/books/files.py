"""The books on disk: which PDFs are in the books folder, their titles and fingerprints."""

import hashlib
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

from archon.library.books.text import collapse_whitespace
from archon.logs import Stopwatch, get_logger

if TYPE_CHECKING:
    from pathlib import Path

BOOK_SUFFIX = ".pdf"  # compared ignoring case

_log = get_logger(__name__)


def find_books(books_dir: Path) -> list[BookFile]:
    """One BookFile per PDF directly inside `books_dir`, in alphabetical order of title."""
    stopwatch = Stopwatch()
    _require_books_folder(books_dir)
    title_by_path = {path: book_title(path) for path in _book_paths(books_dir)}
    _reject_title_collisions(title_by_path)  # before hashing, which is the slow part
    books = [
        BookFile(title=title, path=path, fingerprint=fingerprint(path))
        for path, title in title_by_path.items()
    ]
    books_by_title = sorted(books, key=lambda book: _title_key(book.title))
    _log.debug(
        "books_folder_scanned",
        books_dir=str(books_dir),
        books_found=len(books_by_title),
        seconds=stopwatch.elapsed_seconds(),
    )
    return books_by_title


def _require_books_folder(books_dir: Path) -> None:
    if not books_dir.is_dir():
        message = (
            f"Books folder not found: {books_dir.resolve()}. "
            "Set ARCHON_BOOKS_DIR to the folder that holds your PDFs."
        )
        raise BooksFolderNotFoundError(message)


def _book_paths(books_dir: Path) -> list[Path]:
    # Not recursive: backup folders would otherwise become duplicate books.
    return [entry for entry in books_dir.iterdir() if _is_book_file(entry)]


def _is_book_file(entry: Path) -> bool:
    is_pdf = entry.suffix.lower() == BOOK_SUFFIX
    is_hidden = entry.name.startswith(".")
    if is_hidden or not is_pdf:
        return False
    # A broken symlink is kept, so hashing it fails loudly instead of the book silently
    # vanishing from the library. Pipes and devices are dropped: opening a pipe blocks.
    is_regular_file = entry.is_file()
    is_broken_symlink = _is_broken_symlink(entry)
    return is_regular_file or is_broken_symlink


def _is_broken_symlink(entry: Path) -> bool:
    return entry.is_symlink() and not entry.exists()


def book_title(path: Path) -> str:
    """The title a reader sees: the file name with `_` and `-` read as spaces."""
    # NFC, because macOS and some sync tools store the same name decomposed (NFD).
    stem = unicodedata.normalize("NFC", path.stem)
    spaced_stem = stem.replace("_", " ").replace("-", " ")
    title = collapse_whitespace(spaced_stem)
    if not title:
        message = f"{path.name}: the file name leaves no book title; rename the file"
        raise EmptyBookTitleError(message)
    return title


def _reject_title_collisions(title_by_path: dict[Path, str]) -> None:
    # Titles differing only in case also collide, so citations stay unambiguous.
    first_path_by_title: dict[str, Path] = {}
    for path, title in title_by_path.items():
        title_key = _title_key(title)
        is_title_taken = title_key in first_path_by_title
        if is_title_taken:
            first_path = first_path_by_title[title_key]
            message = (
                f"Two files give the book title {title!r}: {first_path.name} and {path.name}; "
                "rename one"
            )
            raise DuplicateBookTitleError(message)
        first_path_by_title[title_key] = path


def _title_key(title: str) -> str:
    """What two titles are compared by: titles differing only in case are the same book."""
    return title.casefold()


def fingerprint(path: Path) -> str:
    """SHA-256 of the file's content only, never holding the whole file in memory."""
    with path.open("rb") as pdf_file:
        digest = hashlib.file_digest(pdf_file, "sha256")
    return digest.hexdigest()


class BooksFolderNotFoundError(FileNotFoundError):
    """The books folder is missing; never read as an empty library, which ingestion would wipe."""


class DuplicateBookTitleError(ValueError):
    """Two files give the same book title, so one book would overwrite the other."""


class EmptyBookTitleError(ValueError):
    """A file name leaves no title, and a book without a title cannot be cited."""


class UnreadableBookError(ValueError):
    """A book's PDF could not be read, or was read only in part, which would leave pages out."""


@dataclass(frozen=True)
class BookFile:
    title: str
    path: Path
    fingerprint: str  # SHA-256 of the file's bytes, lowercase hex
