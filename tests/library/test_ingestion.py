from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from structlog.testing import capture_logs

from archon.library.books.chunking import BookWithoutTextError
from archon.library.books.chunks import Chunk
from archon.library.books.files import BookFile, UnreadableBookError
from archon.library.books.locations import Location
from archon.library.ingestion import (
    IngestedBook,
    IngestionReport,
    NotAddedBook,
    ingest_library,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.store import LibraryStore
    from tests.conftest import FakeEmbedder


@dataclass
class FakeStore:
    """An in-memory library: complete books by fingerprint, and titles left incomplete."""

    complete: dict[str, str] = field(default_factory=dict)
    incomplete: set[str] = field(default_factory=set)
    stored_chunk_counts: dict[str, int] = field(default_factory=dict)
    removed_titles: list[str] = field(default_factory=list)

    def indexed_books(self) -> dict[str, str]:
        return dict(self.complete)

    def stored_titles(self) -> set[str]:
        return set(self.complete) | self.incomplete

    def replace_book(
        self,
        book_title: str,
        fingerprint: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[list[float]],
    ) -> None:
        assert len(chunks) == len(vectors)
        self.remove_book(book_title)
        self.removed_titles.pop()  # replacing is not a removal the test asks about
        self.complete[book_title] = fingerprint
        self.stored_chunk_counts[book_title] = len(chunks)

    def remove_book(self, book_title: str) -> None:
        self.complete.pop(book_title, None)
        self.incomplete.discard(book_title)
        self.stored_chunk_counts.pop(book_title, None)
        self.removed_titles.append(book_title)


@dataclass
class FakeChunker:
    """Chunks each book by title: a chunk count, or the error the book raises."""

    outcomes: dict[str, int | Exception] = field(default_factory=dict)
    chunked_titles: list[str] = field(default_factory=list)

    def chunk_book(self, book: BookFile) -> list[Chunk]:
        self.chunked_titles.append(book.title)
        outcome = self.outcomes[book.title]
        if isinstance(outcome, Exception):
            raise outcome
        return [chunk(book.title, page) for page in range(1, outcome + 1)]


def chunk(book_title: str, page: int) -> Chunk:
    location = Location(book_title, page, page, str(page), str(page))
    return Chunk(text=f"text {page}", heading_path=book_title, location=location)


def book(title: str, fingerprint: str = "fp-1") -> BookFile:
    return BookFile(title=title, path=Path(f"{title}.pdf"), fingerprint=fingerprint)


@dataclass
class Run:
    store: FakeStore
    chunker: FakeChunker
    fake_embedder: FakeEmbedder
    events: list[dict] = field(default_factory=list)  # the log events of the last run

    def ingest(self, *books: BookFile) -> IngestionReport:
        with capture_logs() as events:
            report = ingest_library(
                books,
                cast(
                    "LibraryStore", self.store
                ),  # the fake has no search; ingestion never searches
                self.fake_embedder,
                self.chunker.chunk_book,
            )
        self.events = events
        return report

    def event_names(self) -> list[str]:
        return [event["event"] for event in self.events]

    def event_named(self, name: str) -> dict:
        (event,) = [event for event in self.events if event["event"] == name]
        return event


@pytest.fixture
def run(fake_embedder: FakeEmbedder) -> Run:
    return Run(FakeStore(), FakeChunker(), fake_embedder)


def test_new_book_is_added(run: Run) -> None:
    run.chunker.outcomes["DDIA"] = 2
    report = run.ingest(book("DDIA", "fp-new"))
    assert run.store.complete == {"DDIA": "fp-new"}
    assert report.added == (IngestedBook("DDIA", 2),)


def test_unchanged_book_is_skipped_without_chunking(run: Run) -> None:
    run.store.complete["DDIA"] = "fp-1"
    report = run.ingest(book("DDIA", "fp-1"))
    assert run.chunker.chunked_titles == []
    assert report.skipped == ("DDIA",)


def test_changed_book_is_replaced(run: Run) -> None:
    run.store.complete["DDIA"] = "fp-old"
    run.chunker.outcomes["DDIA"] = 3
    report = run.ingest(book("DDIA", "fp-new"))
    assert run.store.complete == {"DDIA": "fp-new"}
    assert report.replaced == (IngestedBook("DDIA", 3),)
    assert report.added == ()


def test_deleted_book_is_removed(run: Run) -> None:
    run.store.complete["Old"] = "fp-old"
    report = run.ingest()
    assert run.store.stored_titles() == set()
    assert report.removed == ("Old",)


def test_removals_happen_before_any_book_is_read(run: Run) -> None:
    run.store.complete["Old"] = "fp-old"
    run.chunker.outcomes["DDIA"] = 1
    run.ingest(book("DDIA"))
    assert run.event_names()[:4] == [
        "ingestion_started",
        "book_removing",
        "book_removed",
        "book_reading",
    ]
    assert run.event_named("book_removing")["title"] == "Old"
    assert run.event_named("book_removed")["title"] == "Old"


def test_run_logs_its_start_and_finish(run: Run) -> None:
    run.chunker.outcomes.update({"A": 1, "B": 1})
    run.ingest(book("A"), book("B"))
    started, finished = run.events[0], run.events[-1]
    assert started["event"] == "ingestion_started"
    assert started["books_found"] == 2
    assert finished["event"] == "ingestion_finished"
    assert finished["library_book_count"] == 2
    assert finished["not_added_count"] == 0
    assert isinstance(finished["seconds"], float)
    assert finished["seconds"] >= 0


def test_unchanged_book_logs_skipped(run: Run) -> None:
    run.store.complete["DDIA"] = "fp-1"
    run.ingest(book("DDIA", "fp-1"))
    assert run.event_named("book_skipped")["title"] == "DDIA"
    assert "book_reading" not in run.event_names()


def test_changed_book_logs_outcome_replaced(run: Run) -> None:
    run.store.complete["DDIA"] = "fp-old"
    run.chunker.outcomes["DDIA"] = 3
    run.ingest(book("DDIA", "fp-new"))
    assert run.event_named("book_stored")["outcome"] == "replaced"


def test_not_added_book_logs_not_added_as_a_warning(run: Run) -> None:
    run.store.complete["DDIA"] = "fp-old"
    run.chunker.outcomes["DDIA"] = UnreadableBookError("DDIA.pdf: bad xref")
    run.ingest(book("DDIA", "fp-new"))
    not_added = run.event_named("book_not_added")
    assert not_added["log_level"] == "warning"
    assert not_added["title"] == "DDIA"
    assert not_added["reason"] == "DDIA.pdf: bad xref"
    assert not_added["previous_version_kept"] is True
    assert run.event_named("ingestion_finished")["not_added_count"] == 1


def test_book_without_text_is_reported_and_not_stored(run: Run) -> None:
    run.chunker.outcomes["Scan"] = BookWithoutTextError("Scan.pdf: no text found")
    report = run.ingest(book("Scan"))
    assert report.without_text == (
        NotAddedBook("Scan", "Scan.pdf: no text found", previous_version_kept=False),
    )
    assert run.store.stored_titles() == set()


def test_unreadable_book_is_reported_and_the_run_continues(run: Run) -> None:
    run.chunker.outcomes["Broken"] = UnreadableBookError("Broken.pdf: bad xref")
    run.chunker.outcomes["DDIA"] = 2
    report = run.ingest(book("Broken"), book("DDIA"))
    assert report.unreadable == (
        NotAddedBook("Broken", "Broken.pdf: bad xref", previous_version_kept=False),
    )
    assert report.added == (IngestedBook("DDIA", 2),)


def test_failed_replacement_keeps_the_previous_version(run: Run) -> None:
    run.store.complete["DDIA"] = "fp-old"
    run.chunker.outcomes["DDIA"] = UnreadableBookError("DDIA.pdf: bad xref")
    report = run.ingest(book("DDIA", "fp-new"))
    assert run.store.complete == {"DDIA": "fp-old"}
    assert report.unreadable[0].previous_version_kept is True
    assert run.store.removed_titles == []


def test_renamed_book_is_removed_and_added(run: Run) -> None:
    run.store.complete["Old name"] = "fp-1"
    run.chunker.outcomes["New name"] = 1
    report = run.ingest(book("New name", "fp-1"))
    assert report.removed == ("Old name",)
    assert report.added == (IngestedBook("New name", 1),)


def test_empty_folder_removes_every_book(run: Run) -> None:
    run.store.complete.update({"A": "fp-a", "B": "fp-b"})
    report = run.ingest()
    assert sorted(report.removed) == ["A", "B"]
    assert report.library_book_count == 0


def test_other_errors_stop_the_run(run: Run) -> None:
    run.chunker.outcomes["DDIA"] = RuntimeError("out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        run.ingest(book("DDIA"))


def test_new_book_logs_reading_embedding_and_stored(run: Run) -> None:
    run.chunker.outcomes["DDIA"] = 2
    run.ingest(book("DDIA"))
    assert run.event_names() == [
        "ingestion_started",
        "book_reading",
        "book_embedding",
        "book_stored",
        "ingestion_finished",
    ]
    assert run.event_named("book_reading")["title"] == "DDIA"
    assert run.event_named("book_embedding")["chunks"] == 2
    stored = run.event_named("book_stored")
    assert stored["title"] == "DDIA"
    assert stored["outcome"] == "added"
    assert stored["chunks"] == 2
    assert isinstance(stored["seconds"], float)
    assert stored["log_level"] == "info"


def test_library_book_count_is_read_from_the_store_after_the_run(run: Run) -> None:
    run.store.complete["Kept"] = "fp-1"
    run.chunker.outcomes["DDIA"] = 1
    report = run.ingest(book("Kept", "fp-1"), book("DDIA"))
    assert report.library_book_count == 2


def test_incomplete_book_in_the_folder_is_ingested_again_as_replaced(run: Run) -> None:
    run.store.incomplete.add("DDIA")
    run.chunker.outcomes["DDIA"] = 2
    report = run.ingest(book("DDIA"))
    assert report.replaced == (IngestedBook("DDIA", 2),)
    assert run.store.complete == {"DDIA": "fp-1"}


def test_incomplete_book_that_now_fails_is_removed(run: Run) -> None:
    run.store.incomplete.add("DDIA")
    run.chunker.outcomes["DDIA"] = UnreadableBookError("DDIA.pdf: bad xref")
    report = run.ingest(book("DDIA"))
    assert run.store.removed_titles == ["DDIA"]
    assert report.unreadable[0].previous_version_kept is False
    assert run.store.stored_titles() == set()


def test_incomplete_book_whose_file_is_gone_is_removed(run: Run) -> None:
    run.store.incomplete.add("Old")
    report = run.ingest()
    assert report.removed == ("Old",)
    assert run.store.stored_titles() == set()


def test_not_added_count_counts_books_without_text_and_unreadable(run: Run) -> None:
    run.chunker.outcomes["Scan"] = BookWithoutTextError("no text")
    run.chunker.outcomes["Broken"] = UnreadableBookError("bad xref")
    run.chunker.outcomes["DDIA"] = 1
    report = run.ingest(book("Scan"), book("Broken"), book("DDIA"))
    assert report.not_added_count == 2
    assert report.books_found == 3
