"""Ingesting the library: bring the stored books in line with the books folder, and report it."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from archon.library.books import UnreadableBookError
from archon.library.chunking import BookWithoutTextError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from archon.library.books import BookFile
    from archon.library.chunks import Chunk
    from archon.library.embedder import TextEmbedder
    from archon.library.store import LibraryStore


def ingest_library(
    books: Sequence[BookFile],
    store: LibraryStore,
    embedder: TextEmbedder,
    chunk_book: Callable[[BookFile], list[Chunk]],
    report_progress: Callable[[str], None],
) -> IngestionReport:
    """Make the library hold exactly `books`: remove stored books whose file is gone, skip
    unchanged ones, and chunk, embed and store the rest. A book that cannot be read is
    reported, not fatal; any other error stops the run."""
    run = _IngestionRun(books, store, embedder, chunk_book, report_progress)
    run.remove_books_missing_from_folder()
    run.ingest_each_book()
    return run.report()


class _IngestionRun:
    """One run's view of the store when it started, and what it has done to each book so far."""

    def __init__(
        self,
        books: Sequence[BookFile],
        store: LibraryStore,
        embedder: TextEmbedder,
        chunk_book: Callable[[BookFile], list[Chunk]],
        report_progress: Callable[[str], None],
    ) -> None:
        self._books = books
        self._store = store
        self._embedder = embedder
        self._chunk_book = chunk_book
        self._report_progress = report_progress
        # Read once, before anything changes: whether a book is added or replaced, and whether a
        # failed book keeps its old version, depend on the library as the run found it.
        self._fingerprints_by_complete_title = store.indexed_books()
        self._stored_titles = store.stored_titles()  # complete or left incomplete by a stopped run
        self._added: list[IngestedBook] = []
        self._replaced: list[IngestedBook] = []
        self._skipped: list[str] = []
        self._removed: list[str] = []
        self._without_text: list[RejectedBook] = []
        self._unreadable: list[RejectedBook] = []

    def remove_books_missing_from_folder(self) -> None:
        """Remove every stored book, complete or not, whose file is not in the folder."""
        titles_in_folder = {book.title for book in self._books}
        titles_gone = sorted(self._stored_titles - titles_in_folder)
        for title in titles_gone:
            self._report_progress(f"Removing {title}…")
            self._store.remove_book(title)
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
            self._skipped.append(book.title)
            return
        self._report_progress(f"Reading {book.title}…")
        try:
            chunks = self._chunk_book(book)
        except BookWithoutTextError as error:
            self._remove_if_incomplete(book)
            rejected_book = self._rejected_book(book, error)
            self._without_text.append(rejected_book)
            return
        except UnreadableBookError as error:
            self._remove_if_incomplete(book)
            rejected_book = self._rejected_book(book, error)
            self._unreadable.append(rejected_book)
            return
        self._store_book(book, chunks)

    def _remove_if_incomplete(self, book: BookFile) -> None:
        """A partial book is never left searchable; a complete earlier version stays."""
        was_complete = self._was_complete_before(book)
        is_stored_incomplete = self._was_stored_before(book) and not was_complete
        if is_stored_incomplete:
            self._store.remove_book(book.title)

    def _rejected_book(self, book: BookFile, error: Exception) -> RejectedBook:
        reason = str(error)
        previous_version_kept = self._was_complete_before(book)
        return RejectedBook(book.title, reason, previous_version_kept)

    def _was_complete_before(self, book: BookFile) -> bool:
        return book.title in self._fingerprints_by_complete_title

    def _was_stored_before(self, book: BookFile) -> bool:
        return book.title in self._stored_titles

    def _store_book(self, book: BookFile, chunks: list[Chunk]) -> None:
        """Embed the chunks and store them in place of any earlier version of the book."""
        chunk_count = len(chunks)
        self._report_progress(f"Embedding {book.title} ({chunk_count} chunks)…")
        contextualized_texts = [chunk.contextualized_text for chunk in chunks]
        vectors = self._embedder.embed_chunks(contextualized_texts)
        self._store.replace_book(book.title, book.fingerprint, chunks, vectors)
        ingested_book = IngestedBook(book.title, chunk_count)
        if self._was_stored_before(book):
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
class RejectedBook:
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
    without_text: tuple[RejectedBook, ...]
    unreadable: tuple[RejectedBook, ...]
    library_book_count: int

    @property
    def rejected_count(self) -> int:
        """How many books in the folder were not added."""
        return len(self.without_text) + len(self.unreadable)
