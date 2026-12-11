"""The books on disk: which PDFs are in the books folder, their titles and fingerprints."""

import hashlib
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

BOOK_SUFFIX = ".pdf"  # compared ignoring case


@dataclass(frozen=True)
class BookFile:
    title: str
    path: Path
    fingerprint: str  # SHA-256 of the file's bytes, lowercase hex


class BooksFolderNotFoundError(FileNotFoundError):
    """The books folder is missing; never read as an empty library, which ingestion would wipe."""


class DuplicateBookTitleError(ValueError):
    """Two files give the same book title, so one book would overwrite the other."""


class EmptyBookTitleError(ValueError):
    """A file name leaves no title, and a book without a title cannot be cited."""


def find_books(books_dir: Path) -> list[BookFile]:
    """One BookFile per PDF directly inside `books_dir`, in alphabetical order of title."""
    _require_books_folder(books_dir)
    title_by_path = {path: book_title(path) for path in _book_paths(books_dir)}
    _reject_title_collisions(title_by_path)  # before hashing, which is the slow part
    books = [BookFile(title, path, fingerprint(path)) for path, title in title_by_path.items()]
    return sorted(books, key=lambda book: book.title.casefold())


def book_title(path: Path) -> str:
    """The title a reader sees: the file name with `_` and `-` read as spaces."""
    # NFC, because macOS and some sync tools store the same name decomposed (NFD).
    stem = unicodedata.normalize("NFC", path.stem)
    title = " ".join(stem.replace("_", " ").replace("-", " ").split())
    if not title:
        message = f"{path.name}: the file name leaves no book title; rename the file"
        raise EmptyBookTitleError(message)
    return title


def fingerprint(path: Path) -> str:
    """SHA-256 of the file's content only, never holding the whole file in memory."""
    with path.open("rb") as pdf_file:
        return hashlib.file_digest(pdf_file, "sha256").hexdigest()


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
    # A broken symlink is kept, so hashing it fails loudly instead of the book silently
    # vanishing from the library. Pipes and devices are dropped: opening a pipe blocks.
    return (
        entry.suffix.lower() == BOOK_SUFFIX
        and not entry.name.startswith(".")
        and (entry.is_file() or _is_broken_symlink(entry))
    )


def _is_broken_symlink(entry: Path) -> bool:
    return entry.is_symlink() and not entry.exists()


def _reject_title_collisions(title_by_path: dict[Path, str]) -> None:
    # Titles differing only in case also collide, so citations stay unambiguous.
    first_path_by_title: dict[str, Path] = {}
    for path, title in title_by_path.items():
        earlier = first_path_by_title.setdefault(title.casefold(), path)
        if earlier != path:
            message = (
                f"Two files give the book title {title!r}: {earlier.name} and {path.name}; "
                "rename one"
            )
            raise DuplicateBookTitleError(message)
