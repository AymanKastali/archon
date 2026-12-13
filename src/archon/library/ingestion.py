"""Ingesting the library: bring the stored books in line with the books folder, and report it."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from archon.library.books.chunking import BookWithoutTextError
from archon.library.books.files import UnreadableBookError
from archon.logs import Stopwatch, get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from archon.library.books.chunks import Chunk
    from archon.library.books.files import BookFile
    from archon.library.embedder import TextEmbedder
    from archon.library.store import LibraryStore

type _StoredOutcome = Literal["added", "replaced"]
_ADDED: _StoredOutcome = "added"
_REPLACED: _StoredOutcome = "replaced"

_log = get_logger(__name__)


def ingest_library(
    books: Sequence[BookFile],
    store: LibraryStore,
    embedder: TextEmbedder,
    chunk_book: Callable[[BookFile], list[Chunk]],
) -> IngestionReport:
    """Make the library hold exactly `books`: remove stored books whose file is gone, skip
    unchanged ones, and chunk, embed and store the rest, logging each step. A book that cannot
    be read is reported, not fatal; any other error stops the run."""
    stopwatch = Stopwatch()
    _log.info("ingestion_started", books_found=len(books))
    run = _IngestionRun(books, store, embedder, chunk_book)
    run.remove_books_missing_from_folder()
    run.ingest_each_book()
    report = run.report()
    _log.info(
        "ingestion_finished",
        library_book_count=report.library_book_count,
        not_added_count=report.not_added_count,
        seconds=stopwatch.elapsed_seconds(),
    )
    return report


class _IngestionRun:
    """One run's view of the store when it started, and what it has done to each book so far."""

    def __init__(
        self,
        books: Sequence[BookFile],
        store: LibraryStore,
        embedder: TextEmbedder,
        chunk_book: Callable[[BookFile], list[Chunk]],
    ) -> None:
        self._books = books
        self._store = store
        self._embedder = embedder
        self._chunk_book = chunk_book
        # Read once, before anything changes: whether a book is added or replaced, and whether a
        # failed book keeps its old version, depend on the library as the run found it.
        self._fingerprints_by_complete_title = store.indexed_books()
        self._stored_titles = store.stored_titles()  # complete or left incomplete by a stopped run
        self._added: list[IngestedBook] = []
        self._replaced: list[IngestedBook] = []
        self._skipped: list[str] = []
        self._removed: list[str] = []
        self._without_text: list[NotAddedBook] = []
        self._unreadable: list[NotAddedBook] = []

    def remove_books_missing_from_folder(self) -> None:
        """Remove every stored book, complete or not, whose file is not in the folder."""
        titles_in_folder = {book.title for book in self._books}
        titles_gone = sorted(self._stored_titles - titles_in_folder)
        for title in titles_gone:
            _log.info("book_removing", title=title)
            self._store.remove_book(title)
            _log.info("book_removed", title=title)
            self._removed.append(title)

    def ingest_each_book(self) -> None:
        for book in self._books:
            self._ingest(book)

    def _ingest(self, book: BookFile) -> None:
        """Skip the book if it is stored unchanged; otherwise read it and store it, or record why
        it could not be read."""
        stored_fingerprint = self._fingerprints_by_complete_title.get(book.title)
        is_unchanged = stored_fingerprint == book.fingerprint
        if is_unchanged:
            _log.info("book_skipped", title=book.title)
            self._skipped.append(book.title)
            return
        self._read_and_store(book)

    def _read_and_store(self, book: BookFile) -> None:
        """Chunk, embed and store the book, or leave it out when it cannot be read; log the time
        it took from reading to stored."""
        stopwatch = Stopwatch()
        _log.info("book_reading", title=book.title)
        try:
            chunks = self._chunk_book(book)
        except BookWithoutTextError as error:
            not_added_book = self._leave_out(book, error)
            self._without_text.append(not_added_book)
            return
        except UnreadableBookError as error:
            not_added_book = self._leave_out(book, error)
            self._unreadable.append(not_added_book)
            return
        outcome = self._stored_outcome(book)
        self._store_book(book, chunks)
        ingested_book = IngestedBook(book.title, len(chunks))
        self._record_stored(ingested_book, outcome)
        _log.info(
            "book_stored",
            title=book.title,
            chunks=ingested_book.chunk_count,
            outcome=outcome,
            seconds=stopwatch.elapsed_seconds(),
        )

    def _leave_out(self, book: BookFile, error: Exception) -> NotAddedBook:
        """Leave the book out of the library: remove what a stopped run left of it, log why it
        was not added, and return that record."""
        self._remove_if_incomplete(book)
        not_added_book = self._not_added_book(book, error)
        _log.warning(
            "book_not_added",
            title=not_added_book.title,
            reason=not_added_book.reason,
            previous_version_kept=not_added_book.previous_version_kept,
        )
        return not_added_book

    def _remove_if_incomplete(self, book: BookFile) -> None:
        """A partial book is never left searchable; a complete earlier version stays."""
        was_complete = self._was_complete_before(book)
        is_stored_incomplete = self._was_stored_before(book) and not was_complete
        if is_stored_incomplete:
            self._store.remove_book(book.title)

    def _not_added_book(self, book: BookFile, error: Exception) -> NotAddedBook:
        reason = str(error)
        previous_version_kept = self._was_complete_before(book)
        return NotAddedBook(book.title, reason, previous_version_kept)

    def _was_complete_before(self, book: BookFile) -> bool:
        return book.title in self._fingerprints_by_complete_title

    def _was_stored_before(self, book: BookFile) -> bool:
        return book.title in self._stored_titles

    def _stored_outcome(self, book: BookFile) -> _StoredOutcome:
        """Whether storing the book adds it or replaces an earlier version, as the run found the
        library."""
        if self._was_stored_before(book):
            return _REPLACED
        return _ADDED

    def _store_book(self, book: BookFile, chunks: list[Chunk]) -> None:
        """Embed the chunks and store them in place of any earlier version of the book."""
        _log.info("book_embedding", title=book.title, chunks=len(chunks))
        contextualized_texts = [chunk.contextualized_text for chunk in chunks]
        vectors = self._embedder.embed_chunks(contextualized_texts)
        self._store.replace_book(book.title, book.fingerprint, chunks, vectors)

    def _record_stored(self, ingested_book: IngestedBook, outcome: _StoredOutcome) -> None:
        if outcome == _REPLACED:
            self._replaced.append(ingested_book)
        else:
            self._added.append(ingested_book)

    def report(self) -> IngestionReport:
        """What the run did, with the library's book count read back from the store."""
        books_found = len(self._books)
        library_book_count = len(self._store.indexed_books())
        return IngestionReport(
            books_found=books_found,
            added=tuple(self._added),
            replaced=tuple(self._replaced),
            skipped=tuple(self._skipped),
            removed=tuple(self._removed),
            without_text=tuple(self._without_text),
            unreadable=tuple(self._unreadable),
            library_book_count=library_book_count,
        )


@dataclass(frozen=True)
class IngestedBook:
    """A book stored by this run, with how many chunks it was cut into."""

    title: str
    chunk_count: int


@dataclass(frozen=True)
class NotAddedBook:
    """A book this run could not add, and why."""

    title: str
    reason: str
    # True when a complete earlier version of the book is still stored, and so still searchable.
    previous_version_kept: bool


@dataclass(frozen=True)
class IngestionReport:
    """What one run did to each book, and how many books the library holds after it."""

    books_found: int
    added: tuple[IngestedBook, ...]
    replaced: tuple[IngestedBook, ...]
    skipped: tuple[str, ...]
    removed: tuple[str, ...]
    without_text: tuple[NotAddedBook, ...]
    unreadable: tuple[NotAddedBook, ...]
    library_book_count: int

    @property
    def not_added_count(self) -> int:
        """How many books in the folder were not added."""
        return len(self.without_text) + len(self.unreadable)
