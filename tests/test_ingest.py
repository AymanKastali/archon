import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Self

import pytest

from archon import ingest
from archon.ingest import format_report, main
from archon.library.ingestion import IngestedBook, IngestionReport, RejectedBook
from archon.library.store import CollectionMismatchError, LibraryUnreachableError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from archon.library.books import BookFile

BOOKS_DIR = Path("data/books")


EMPTY_REPORT = IngestionReport(
    books_found=0,
    added=(),
    replaced=(),
    skipped=(),
    removed=(),
    without_text=(),
    unreadable=(),
    library_book_count=0,
)


def test_format_report_lists_titles_under_each_heading() -> None:
    report = replace(
        EMPTY_REPORT,
        books_found=6,
        added=(IngestedBook("DDIA", 612), IngestedBook("Database Internals", 388)),
        replaced=(IngestedBook("Kafka", 415),),
        skipped=("Release It!",),
        removed=("Building Microservices",),
        without_text=(
            RejectedBook(
                "Scanned Notes", "Scanned Notes.pdf: no text found", previous_version_kept=False
            ),
        ),
        unreadable=(
            RejectedBook("Old Patterns", "Old Patterns.pdf: bad xref", previous_version_kept=True),
        ),
        library_book_count=5,
    )
    text = format_report(report, BOOKS_DIR)
    lines = [line.strip() for line in text.splitlines()]
    assert lines[0] == f"Ingestion report — 6 books found in {BOOKS_DIR}"
    for heading in [
        "Added (2)",
        "Replaced, the file changed (1)",
        "Unchanged, skipped (1)",
        "Removed, the file is gone from the folder (1)",
        "Not added: no text layer (1)",
        "Not added: the PDF could not be read (1)",
    ]:
        assert heading in lines
    assert any(line.startswith("✓ DDIA") and line.endswith("612 chunks") for line in lines)
    assert any(line.startswith("✓ Kafka") and line.endswith("415 chunks") for line in lines)
    chunk_columns = {line.index("chunks") for line in lines if line.endswith(" chunks")}
    assert len(chunk_columns) == 1  # lined up across Added and Replaced
    assert "· Release It!" in lines
    assert "\N{MINUS SIGN} Building Microservices" in lines
    assert "✗ Scanned Notes — run OCR on it, then ingest again" in lines
    old_patterns = lines.index("✗ Old Patterns — Old Patterns.pdf: bad xref")
    assert lines[old_patterns + 1] == "The previous version is still searchable."
    assert "Library now holds 5 books." in lines
    assert lines[-1] == "Finished with 2 problems: 2 books were not added."


def test_format_report_leaves_out_empty_headings() -> None:
    text = format_report(replace(EMPTY_REPORT, books_found=1, skipped=("DDIA",)), BOOKS_DIR)
    assert "Unchanged, skipped (1)" in text
    assert "Added" not in text
    assert "Removed" not in text
    assert "Not added" not in text


def test_format_report_says_all_accepted_when_nothing_failed() -> None:
    report = replace(
        EMPTY_REPORT, books_found=1, added=(IngestedBook("DDIA", 2),), library_book_count=1
    )
    assert format_report(report, BOOKS_DIR).splitlines()[-1] == "All books accepted."


def test_format_report_uses_the_singular_for_one_book() -> None:
    report = replace(
        EMPTY_REPORT, books_found=1, added=(IngestedBook("DDIA", 2),), library_book_count=1
    )
    lines = format_report(report, BOOKS_DIR).splitlines()
    assert lines[0] == f"Ingestion report — 1 book found in {BOOKS_DIR}"
    assert "Library now holds 1 book." in lines


def test_format_report_of_an_empty_run_has_one_blank_line_between_parts() -> None:
    text = format_report(EMPTY_REPORT, BOOKS_DIR)
    assert text == (
        f"Ingestion report — 0 books found in {BOOKS_DIR}\n"
        "\n"
        "Library now holds 0 books.\n"
        "All books accepted.\n"
    )


def test_format_report_uses_the_singular_for_one_problem() -> None:
    report = replace(
        EMPTY_REPORT,
        books_found=1,
        unreadable=(RejectedBook("DDIA", "bad xref", previous_version_kept=False),),
    )
    assert format_report(report, BOOKS_DIR).splitlines()[-1] == (
        "Finished with 1 problem: 1 book was not added."
    )


@dataclass
class Parts:
    """Stand-ins for what `main` builds, recording what happened to them."""

    report: IngestionReport = field(default=EMPTY_REPORT)
    collection_error: Exception | None = None
    embedder_built: bool = False
    interrupted: bool = False


@pytest.fixture
def parts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Parts:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    monkeypatch.setattr(sys, "argv", [ingest.COMMAND_NAME])
    monkeypatch.setenv("ARCHON_BOOKS_DIR", str(books_dir))
    recorded = Parts()

    class StubEmbedder:
        dimension = 8

        def __init__(self, model_name: str, device: str) -> None:  # noqa: ARG002
            recorded.embedder_built = True

    class StubStore:
        @classmethod
        def connect(cls, *_arguments: object) -> Self:
            return cls()

        def ensure_collection(self) -> None:
            if recorded.collection_error is not None:
                raise recorded.collection_error

    class StubChunker:
        def __init__(self, *_arguments: object) -> None:
            pass

        def chunk_book(self, book: BookFile) -> list:
            raise NotImplementedError(book.title)

    def stub_ingest_library(
        books: Sequence[BookFile],  # noqa: ARG001
        store: object,  # noqa: ARG001
        embedder: object,  # noqa: ARG001
        chunk_book: object,  # noqa: ARG001
        report_progress: Callable[[str], None],
    ) -> IngestionReport:
        report_progress("Reading DDIA…")
        if recorded.interrupted:
            raise KeyboardInterrupt
        return recorded.report

    monkeypatch.setattr(ingest, "TextEmbedder", StubEmbedder)
    monkeypatch.setattr(ingest, "LibraryStore", StubStore)
    monkeypatch.setattr(ingest, "BookChunker", StubChunker)
    monkeypatch.setattr(ingest, "ingest_library", stub_ingest_library)
    return recorded


def exit_status_of_main() -> int | str | None:
    with pytest.raises(SystemExit) as exited:
        main()
    return exited.value.code


def test_main_prints_progress_and_report(parts: Parts, capsys: pytest.CaptureFixture[str]) -> None:
    parts.report = replace(EMPTY_REPORT, books_found=1, added=(IngestedBook("DDIA", 2),))
    assert exit_status_of_main() == 0
    output = capsys.readouterr().out
    assert output.startswith("Reading DDIA…\n")
    assert "Ingestion report — 1 book found in" in output
    assert output.rstrip().endswith("All books accepted.")


def test_main_exits_2_when_a_book_was_not_added(parts: Parts) -> None:
    parts.report = replace(
        EMPTY_REPORT,
        books_found=1,
        unreadable=(RejectedBook("DDIA", "bad", previous_version_kept=False),),
    )
    assert exit_status_of_main() == 2


def assert_one_line_startup_error(capsys: pytest.CaptureFixture[str]) -> None:
    error_output = capsys.readouterr().err
    assert error_output.startswith("archon-ingest: ")
    assert error_output.count("\n") == 1
    assert "Traceback" not in error_output


def test_main_exits_1_with_one_line_when_the_folder_is_missing(
    parts: Parts,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ARCHON_BOOKS_DIR", str(tmp_path / "missing"))
    assert exit_status_of_main() == 1
    assert_one_line_startup_error(capsys)
    assert parts.embedder_built is False


def test_main_exits_1_with_one_line_when_a_book_file_cannot_be_read(
    parts: Parts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreadable_folder(books_dir: Path) -> list:
        raise PermissionError(13, "Permission denied", str(books_dir / "DDIA.pdf"))

    monkeypatch.setattr(ingest, "find_books", unreadable_folder)
    assert exit_status_of_main() == 1
    assert_one_line_startup_error(capsys)
    assert parts.embedder_built is False


def test_main_exits_1_when_qdrant_is_unreachable(
    parts: Parts, capsys: pytest.CaptureFixture[str]
) -> None:
    parts.collection_error = LibraryUnreachableError("Cannot reach Qdrant at http://localhost:1")
    assert exit_status_of_main() == 1
    assert_one_line_startup_error(capsys)


def test_main_exits_1_when_the_collection_does_not_match(
    parts: Parts, capsys: pytest.CaptureFixture[str]
) -> None:
    parts.collection_error = CollectionMismatchError("Collection 'library' records no model")
    assert exit_status_of_main() == 1
    assert_one_line_startup_error(capsys)


def test_main_exits_1_with_one_line_when_interrupted(
    parts: Parts, capsys: pytest.CaptureFixture[str]
) -> None:
    parts.interrupted = True
    assert exit_status_of_main() == 1
    error_output = capsys.readouterr().err
    assert error_output == (
        "archon-ingest: interrupted; run it again to finish, a book left unfinished is read again\n"
    )


def test_main_help_describes_the_command_without_ingesting(
    parts: Parts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["archon-ingest", "--help"])
    assert exit_status_of_main() == 0
    assert capsys.readouterr().out.startswith("usage: archon-ingest")
    assert parts.embedder_built is False


def test_main_exits_1_on_an_unknown_argument_without_ingesting(
    parts: Parts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["archon-ingest", "--books", "elsewhere"])
    assert exit_status_of_main() == 1
    assert_one_line_startup_error(capsys)
    assert parts.embedder_built is False
