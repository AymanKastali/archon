"""The `archon-ingest` command: index the books folder into the library and report every book."""

import argparse
import sys
from typing import TYPE_CHECKING, NoReturn

from archon.library.books import DuplicateBookTitleError, EmptyBookTitleError, find_books
from archon.library.chunking import BookChunker
from archon.library.embedder import TextEmbedder
from archon.library.ingestion import ingest_library
from archon.library.store import CollectionMismatchError, LibraryStore, LibraryUnreachableError
from archon.logs import Stopwatch, configure_logging, get_logger
from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from archon.library.books import BookFile
    from archon.library.ingestion import IngestedBook, IngestionReport, NotAddedBook
    from archon.settings import Settings

COMMAND_NAME = "archon-ingest"  # as named in [project.scripts], pyproject.toml
# Exit statuses: whether the run finished, and whether every book in the folder was accepted.
EVERY_BOOK_ACCEPTED = 0
RUN_NOT_FINISHED = 1  # a crash, logged as `crashed`, exits with it too
SOME_BOOKS_NOT_ADDED = 2
# One mark per outcome: in the library, left as it was, removed, not added.
STORED_MARK = "✓"
SKIPPED_MARK = "·"
REMOVED_MARK = "\N{MINUS SIGN}"
NOT_ADDED_MARK = "✗"
HELP_DESCRIPTION = (
    "Bring the library in line with the books folder: add new books, replace changed ones, "
    "remove those whose file is gone, then report what happened to every book."
)
INTERRUPTED_MESSAGE = "interrupted; run it again to finish, a book left unfinished is read again"
OCR_ADVICE = "run OCR on it, then ingest again"
PREVIOUS_VERSION_NOTE = "The previous version is still searchable."
INDENT = "  "

_log = get_logger(__name__)


def main() -> None:
    """Bring the library in line with the books folder, logging each step on standard error and
    printing the report on standard output."""
    _accept_no_arguments()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        exit_status = _ingest_and_report(settings)
    except KeyboardInterrupt:
        _stop_unfinished(INTERRUPTED_MESSAGE)
    except Exception:  # noqa: BLE001
        # The command's last line of defence: any crash is logged as an event, in the format the
        # settings chose, instead of a bare traceback.
        _log.exception("crashed")
        sys.exit(RUN_NOT_FINISHED)
    sys.exit(exit_status)


def _accept_no_arguments() -> None:
    """The command takes no arguments; `--help` describes it, and anything else stops it before
    any book is touched."""
    parser = argparse.ArgumentParser(prog=COMMAND_NAME, description=HELP_DESCRIPTION)
    _, unknown_arguments = parser.parse_known_args()
    if unknown_arguments:
        _stop_unfinished(f"unrecognized arguments: {' '.join(unknown_arguments)}")


def _stop_unfinished(message: str) -> NoReturn:
    """One plain line on standard error, in either log format, with no traceback: a stop the
    command expected is a message for the person running it, not a log event, and it already
    says what to do."""
    sys.stderr.write(f"{COMMAND_NAME}: {message}\n")
    sys.exit(RUN_NOT_FINISHED)


def _ingest_and_report(settings: Settings) -> int:
    """Run the ingestion, print its report, and return the exit status it earns."""
    books = _books_in_folder(settings.books_dir)  # before any model loads, so mistakes fail fast
    embedder, chunker = _load_models(settings)
    store = _store_with_ready_collection(settings, embedder.dimension)
    report = ingest_library(books, store, embedder, chunker.chunk_book)
    report_text = format_report(report, settings.books_dir)
    sys.stdout.write(report_text)
    some_books_not_added = report.not_added_count > 0
    if some_books_not_added:
        return SOME_BOOKS_NOT_ADDED
    return EVERY_BOOK_ACCEPTED


def _books_in_folder(books_dir: Path) -> list[BookFile]:
    try:
        return find_books(books_dir)
    except (OSError, DuplicateBookTitleError, EmptyBookTitleError) as error:
        _stop_unfinished(str(error))


def _load_models(settings: Settings) -> tuple[TextEmbedder, BookChunker]:
    """The embedder and the chunker, whose tokenizer is the embedding model's; logs how long they
    took to load."""
    stopwatch = Stopwatch()
    embedder = TextEmbedder(settings.embedding_model, settings.model_device)
    chunker = BookChunker(
        settings.embedding_model, settings.chunk_max_tokens, settings.model_device
    )
    _log.info("models_loaded", device=settings.model_device, seconds=stopwatch.elapsed_seconds())
    return embedder, chunker


def _store_with_ready_collection(settings: Settings, dimension: int) -> LibraryStore:
    """Connect to the store, and create or check its collection."""
    store = LibraryStore.connect(
        settings.qdrant_url, settings.collection_name, dimension, settings.embedding_model
    )
    try:
        store.ensure_collection()
    except (LibraryUnreachableError, CollectionMismatchError) as error:
        _stop_unfinished(str(error))
    return store


def format_report(report: IngestionReport, books_dir: Path) -> str:
    """The end-of-run report: every book under the heading of what happened to it, then the
    library's size and whether every book was accepted. A heading with no books is left out."""
    title_width = _longest_title_length([*report.added, *report.replaced])
    sections = [
        _ingested_section("Added", report.added, title_width),
        _ingested_section("Replaced, the file changed", report.replaced, title_width),
        _titles_section("Unchanged, skipped", SKIPPED_MARK, report.skipped),
        _titles_section("Removed, the file is gone from the folder", REMOVED_MARK, report.removed),
        _not_added_section("Not added: no text layer", report.without_text, _ocr_advice),
        _not_added_section("Not added: the PDF could not be read", report.unreadable, _reason),
    ]
    books_found_phrase = _count_phrase(report.books_found, "book")
    heading_line = f"Ingestion report — {books_found_phrase} found in {books_dir}"
    book_lines = [line for section in sections for line in section]
    library_size_phrase = _count_phrase(report.library_book_count, "book")
    closing_lines = [
        f"Library now holds {library_size_phrase}.",
        _outcome_line(report.not_added_count),
    ]
    report_lines = [heading_line, ""]
    if book_lines:
        report_lines += [*book_lines, ""]
    report_lines += closing_lines
    return "\n".join(report_lines) + "\n"


def _longest_title_length(books: Sequence[IngestedBook]) -> int:
    title_lengths = [len(book.title) for book in books]
    return max(title_lengths, default=0)


def _ingested_section(heading: str, books: Sequence[IngestedBook], title_width: int) -> list[str]:
    """Each stored book with its chunk count; titles padded to `title_width`, so the counts of
    every stored book line up in one column."""
    book_lines = [_stored_book_line(book, title_width) for book in books]
    return _section(heading, len(books), book_lines)


def _stored_book_line(book: IngestedBook, title_width: int) -> str:
    chunks_phrase = _count_phrase(book.chunk_count, "chunk")
    return f"{INDENT}{STORED_MARK} {book.title:<{title_width}}   {chunks_phrase}"


def _titles_section(heading: str, mark: str, titles: Sequence[str]) -> list[str]:
    title_lines = [f"{INDENT}{mark} {title}" for title in titles]
    return _section(heading, len(titles), title_lines)


def _not_added_section(
    heading: str, books: Sequence[NotAddedBook], explain: Callable[[NotAddedBook], str]
) -> list[str]:
    """Each book not added, with what `explain` says of it, and whether its old version
    remains."""
    book_lines: list[str] = []
    for book in books:
        explanation = explain(book)
        book_lines.append(f"{INDENT}{NOT_ADDED_MARK} {book.title} — {explanation}")
        if book.previous_version_kept:
            book_lines.append(f"{INDENT * 2}{PREVIOUS_VERSION_NOTE}")
    return _section(heading, len(books), book_lines)


def _ocr_advice(book: NotAddedBook) -> str:  # noqa: ARG001 - the heading already says why
    return OCR_ADVICE


def _reason(book: NotAddedBook) -> str:
    return book.reason


def _section(heading: str, book_count: int, book_lines: list[str]) -> list[str]:
    """The heading with its book count, then the book lines; nothing for a heading with no
    books."""
    if book_count == 0:
        return []
    return [f"{heading} ({book_count})", *book_lines]


def _count_phrase(count: int, noun: str) -> str:
    """`count` and the noun, singular for one: "1 book", "612 chunks"."""
    if count == 1:
        return f"1 {noun}"
    return f"{count} {noun}s"


def _outcome_line(not_added_count: int) -> str:
    if not_added_count == 0:
        return "All books accepted."
    problems_phrase = _count_phrase(not_added_count, "problem")
    books_phrase = _count_phrase(not_added_count, "book")
    verb = "was" if not_added_count == 1 else "were"
    return f"Finished with {problems_phrase}: {books_phrase} {verb} not added."
