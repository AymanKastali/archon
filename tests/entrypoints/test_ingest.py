import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from archon.entrypoints import ingest
from archon.entrypoints.ingest import format_report, main
from archon.library.ingestion import IngestedBook, IngestionReport, NotAddedBook
from archon.library.store import IncompatibleLibraryError, LibraryUnreachableError
from archon.logs import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.books.files import BookFile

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
            NotAddedBook(
                "Scanned Notes", "Scanned Notes.pdf: no text found", previous_version_kept=False
            ),
        ),
        unreadable=(
            NotAddedBook("Old Patterns", "Old Patterns.pdf: bad xref", previous_version_kept=True),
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
        unreadable=(NotAddedBook("DDIA", "bad xref", previous_version_kept=False),),
    )
    assert format_report(report, BOOKS_DIR).splitlines()[-1] == (
        "Finished with 1 problem: 1 book was not added."
    )


@dataclass
class Parts:
    """Stand-ins for what `main` builds, recording what happened to them."""

    report: IngestionReport = field(default=EMPTY_REPORT)
    library_error: Exception | None = None
    embedder_built: bool = False
    interrupted: bool = False
    crash: Exception | None = None


@pytest.fixture
def parts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Parts:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    monkeypatch.setattr(sys, "argv", [ingest.COMMAND_NAME])
    monkeypatch.setenv("ARCHON_BOOKS_DIR", str(books_dir))
    recorded = Parts()

    class StubEmbedder:
        dimension = 8

    def stub_build_text_embedder(_settings: object) -> StubEmbedder:
        recorded.embedder_built = True
        return StubEmbedder()

    def stub_connect_library_store(_settings: object, _embedding_dimension: int) -> object:
        if recorded.library_error is not None:
            raise recorded.library_error
        return object()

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
    ) -> IngestionReport:
        if recorded.interrupted:
            raise KeyboardInterrupt
        if recorded.crash is not None:
            raise recorded.crash
        get_logger("archon.library.ingestion").info("book_reading", title="DDIA")
        return recorded.report

    monkeypatch.setattr(ingest, "build_text_embedder", stub_build_text_embedder)
    monkeypatch.setattr(ingest, "connect_library_store_for_ingestion", stub_connect_library_store)
    monkeypatch.setattr(ingest, "BookChunker", StubChunker)
    monkeypatch.setattr(ingest, "ingest_library", stub_ingest_library)
    return recorded


def exit_status_of_main() -> int | str | None:
    with pytest.raises(SystemExit) as exited:
        main()
    return exited.value.code


def test_main_prints_the_report(parts: Parts, capsys: pytest.CaptureFixture[str]) -> None:
    parts.report = replace(EMPTY_REPORT, books_found=1, added=(IngestedBook("DDIA", 2),))
    assert exit_status_of_main() == 0
    output = capsys.readouterr().out
    assert output.startswith("Ingestion report — 1 book found in")
    assert output.rstrip().endswith("All books accepted.")


def test_main_exits_2_when_a_book_was_not_added(parts: Parts) -> None:
    parts.report = replace(
        EMPTY_REPORT,
        books_found=1,
        unreadable=(NotAddedBook("DDIA", "bad", previous_version_kept=False),),
    )
    assert exit_status_of_main() == 2


def last_line(text: str) -> str:
    return text.rstrip("\n").splitlines()[-1]


def assert_one_line_startup_error(capsys: pytest.CaptureFixture[str]) -> None:
    error_output = capsys.readouterr().err
    assert last_line(error_output).startswith("archon-ingest: ")
    assert "Traceback" not in error_output


def test_main_logs_to_stderr_and_prints_only_the_report_to_stdout(
    parts: Parts, capsys: pytest.CaptureFixture[str]
) -> None:
    parts.report = replace(EMPTY_REPORT, books_found=1, added=(IngestedBook("DDIA", 2),))
    assert exit_status_of_main() == 0
    output = capsys.readouterr()
    assert output.out.startswith("Ingestion report — ")
    assert "book_reading" not in output.out
    assert "models_loaded" in output.err
    assert "book_reading" in output.err


def test_main_logs_json_when_the_format_setting_says_so(
    parts: Parts,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ARCHON_LOG_FORMAT", "json")
    assert exit_status_of_main() == 0
    error_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    events = [json.loads(line) for line in error_lines]
    models_loaded = next(event for event in events if event["event"] == "models_loaded")
    assert models_loaded["device"] == "cpu"
    assert isinstance(models_loaded["seconds"], float)


def test_main_logs_crashed_and_exits_1_on_an_unexpected_error(
    parts: Parts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ARCHON_LOG_FORMAT", "json")
    parts.crash = RuntimeError("boom")
    assert exit_status_of_main() == 1
    crashed = json.loads(last_line(capsys.readouterr().err))
    assert crashed["event"] == "crashed"
    assert crashed["level"] == "error"
    assert isinstance(crashed["exception"], list)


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
    parts.library_error = LibraryUnreachableError("Cannot reach Qdrant at http://localhost:1")
    assert exit_status_of_main() == 1
    assert_one_line_startup_error(capsys)


def test_main_exits_1_when_the_library_is_incompatible(
    parts: Parts, capsys: pytest.CaptureFixture[str]
) -> None:
    parts.library_error = IncompatibleLibraryError("Collection 'library' records no model")
    assert exit_status_of_main() == 1
    assert_one_line_startup_error(capsys)


def test_main_exits_1_with_one_line_when_interrupted(
    parts: Parts, capsys: pytest.CaptureFixture[str]
) -> None:
    parts.interrupted = True
    assert exit_status_of_main() == 1
    error_output = capsys.readouterr().err
    assert last_line(error_output) == (
        "archon-ingest: interrupted; run it again to finish, a book left unfinished is read again"
    )
    assert "Traceback" not in error_output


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


def test_format_report_uses_the_singular_for_one_chunk() -> None:
    report = replace(
        EMPTY_REPORT, books_found=1, added=(IngestedBook("DDIA", 1),), library_book_count=1
    )
    assert "✓ DDIA   1 chunk" in format_report(report, BOOKS_DIR).splitlines()[3]
    assert "1 chunks" not in format_report(report, BOOKS_DIR)
