from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.exceptions import ConversionError
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from structlog.testing import capture_logs

from archon.library.books import chunking
from archon.library.books.chunking import (
    BookChunker,
    BookWithoutTextError,
    chunks_from_document,
)
from archon.library.books.files import BookFile, UnreadableBookError
from archon.library.books.locations import BookStructure

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from archon.library.books.chunks import Chunk
    from tests.conftest import PdfMaker

PAGE_COUNT = 3
UNSTRUCTURED = BookStructure(outline=(), printed_page_numbers=())

type DocumentItem = tuple[str, str, int | None]  # (kind, text, page); kind: h1, h2, text, picture


class WordTokenizer(BaseTokenizer):
    """Counts words, so chunking runs without downloading a real tokenizer."""

    max_tokens: int = 50

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def get_max_tokens(self) -> int:
        return self.max_tokens

    def get_tokenizer(self) -> None:
        return None


def docling_document(items: Sequence[DocumentItem]) -> DoclingDocument:
    """A three-page Docling document holding `items` in order; a page of None means no page."""
    document = DoclingDocument(name="book")
    for page in range(1, PAGE_COUNT + 1):
        document.add_page(page_no=page, size=Size(width=600, height=800))
    for kind, text, page in items:
        provenance = None
        if page is not None:
            box = BoundingBox(l=0, t=0, r=10, b=10)
            provenance = ProvenanceItem(page_no=page, bbox=box, charspan=(0, 1))
        if kind == "text":
            document.add_text(label=DocItemLabel.TEXT, text=text, prov=provenance)
        elif kind == "picture":
            document.add_picture(prov=provenance)
        else:
            document.add_heading(text, level=int(kind[1:]), prov=provenance)
    return document


def chunks_of(
    items: Sequence[DocumentItem], structure: BookStructure = UNSTRUCTURED
) -> list[Chunk]:
    chunker = HybridChunker(tokenizer=WordTokenizer(), merge_peers=True)
    return chunks_from_document(docling_document(items), "DDIA", structure, chunker)


def test_chunk_pages_come_from_provenance() -> None:
    items = [("h1", "Replication", 1), ("text", "alpha", 2), ("text", "beta", 3)]
    [chunk] = chunks_of(items)
    assert (chunk.location.page_start, chunk.location.page_end) == (2, 3)


def test_chunks_keep_reading_order() -> None:
    items = [("h1", "One", 1), ("text", "alpha", 1), ("h1", "Two", 2), ("text", "beta", 2)]
    assert [chunk.text for chunk in chunks_of(items)] == ["alpha", "beta"]


def test_docling_headings_used_without_outline() -> None:
    items = [("h1", "Replication", 1), ("h2", "Leaders", 2), ("text", "alpha", 2)]
    [chunk] = chunks_of(items)
    assert (chunk.location.chapter, chunk.location.section) == ("Replication", "Leaders")


def test_blank_chunks_are_skipped() -> None:
    assert chunks_of([("h1", "Replication", 1), ("text", "   ", 1)]) == []


def test_pictures_make_no_chunks() -> None:
    assert chunks_of([("picture", "", 1)]) == []


def test_picture_after_text_does_not_widen_the_page_range() -> None:
    [chunk] = chunks_of([("text", "alpha", 1), ("picture", "", 3)])
    assert (chunk.location.page_start, chunk.location.page_end) == (1, 1)


def test_items_without_pages_are_skipped() -> None:
    assert chunks_of([("text", "alpha", None)]) == []


@dataclass
class FakeDocling:
    """What the fake converter returns per book file name, and the options it was built with."""

    documents: dict[str, DoclingDocument] = field(default_factory=dict)
    status: ConversionStatus = ConversionStatus.SUCCESS
    errors: list[SimpleNamespace] = field(default_factory=list)
    failure: Exception | None = None
    format_options: dict | None = None


@pytest.fixture
def fake_docling(monkeypatch: pytest.MonkeyPatch) -> FakeDocling:
    """Replaces Docling's converter and the Hugging Face tokenizer, so no model is downloaded."""
    docling = FakeDocling()

    class FakeConverter:
        def __init__(self, format_options: dict) -> None:
            docling.format_options = format_options

        def convert(self, source: Path) -> SimpleNamespace:
            if docling.failure is not None:
                raise docling.failure
            document = docling.documents[source.name]
            return SimpleNamespace(status=docling.status, errors=docling.errors, document=document)

    def word_tokenizer(model_name: str, max_tokens: int) -> WordTokenizer:  # noqa: ARG001
        return WordTokenizer(max_tokens=max_tokens)

    monkeypatch.setattr(chunking, "DocumentConverter", FakeConverter)
    monkeypatch.setattr(chunking.HuggingFaceTokenizer, "from_pretrained", word_tokenizer)
    return docling


def book_file(title: str, path: Path) -> BookFile:
    return BookFile(title=title, path=path, fingerprint="0")


def test_chunk_book_locates_chunks_by_the_book_outline(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "ddia.pdf", ["a"], [(1, "5. Replication", 1)])
    fake_docling.documents["ddia.pdf"] = docling_document(
        [("h1", "Other", 1), ("text", "alpha", 1)]
    )
    [chunk] = BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("DDIA", pdf))
    assert chunk.heading_path == "DDIA › 5. Replication"


def test_chunker_is_reused_across_books(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    outlined = book_file("A", make_pdf(tmp_path / "A.pdf", ["a"], [(1, "A1", 1)]))
    unstructured = book_file("B", make_pdf(tmp_path / "B.pdf", ["a"]))
    for title in ("A", "B"):
        fake_docling.documents[f"{title}.pdf"] = docling_document([("text", title, 1)])
    chunker = BookChunker("tokenizer", 800, "cpu")
    [first] = chunker.chunk_book(outlined)
    [second] = chunker.chunk_book(unstructured)
    assert first.heading_path == "A › A1"
    assert second.heading_path == "B"


def test_book_without_text_raises(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "scanned.pdf", ["a"])
    fake_docling.documents["scanned.pdf"] = docling_document([("h1", "Cover", 1)])
    with pytest.raises(BookWithoutTextError, match=r"scanned\.pdf"):
        BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("Scanned", pdf))


def test_conversion_failure_raises_unreadable_book(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "broken.pdf", ["a"])
    fake_docling.failure = ConversionError("bad xref")
    with pytest.raises(UnreadableBookError, match=r"broken\.pdf.*bad xref") as raised:
        BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("Broken", pdf))
    assert raised.value.__cause__ is fake_docling.failure


def test_pipeline_failure_raises_unreadable_book_with_its_cause(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "tangled.pdf", ["a"])
    pipeline_error = RuntimeError("Pipeline StandardPdfPipeline failed")
    pipeline_error.__cause__ = ValueError("reading order has a cycle")  # as `raise ... from`
    fake_docling.failure = pipeline_error
    with pytest.raises(UnreadableBookError, match=r"tangled\.pdf.*reading order has a cycle"):
        BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("Tangled", pdf))


def test_conversion_failure_without_a_message_names_the_error(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "silent.pdf", ["a"])
    fake_docling.failure = ConversionError()
    with pytest.raises(UnreadableBookError, match=r"silent\.pdf.*: ConversionError$"):
        BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("Silent", pdf))


def test_partial_conversion_raises_unreadable_book(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "partial.pdf", ["a"])
    fake_docling.documents["partial.pdf"] = docling_document([("text", "alpha", 1)])
    fake_docling.status = ConversionStatus.PARTIAL_SUCCESS
    fake_docling.errors = [SimpleNamespace(error_message="page 2 failed")]
    with pytest.raises(UnreadableBookError, match=r"partial\.pdf.*page 2 failed"):
        BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("Partial", pdf))


def test_partial_conversion_without_details_still_names_the_book(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "partial.pdf", ["a"])
    fake_docling.documents["partial.pdf"] = docling_document([("text", "alpha", 1)])
    fake_docling.status = ConversionStatus.PARTIAL_SUCCESS
    with pytest.raises(UnreadableBookError, match=r"partial\.pdf"):
        BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("Partial", pdf))


def test_pdf_whose_structure_cannot_be_read_raises_unreadable_book(
    tmp_path: Path, fake_docling: FakeDocling
) -> None:
    damaged = tmp_path / "broken.pdf"
    damaged.write_bytes(b"%PDF-1.4 not really a pdf")
    fake_docling.documents["broken.pdf"] = docling_document([("text", "alpha", 1)])
    with pytest.raises(UnreadableBookError, match=r"broken\.pdf"):
        BookChunker("tokenizer", 800, "cpu").chunk_book(book_file("Broken", damaged))


def test_converter_runs_on_given_device_without_ocr(fake_docling: FakeDocling) -> None:
    BookChunker("tokenizer", 800, "cpu")
    assert fake_docling.format_options is not None
    options = fake_docling.format_options[InputFormat.PDF].pipeline_options
    assert options.do_ocr is False
    assert options.do_table_structure is True
    assert options.accelerator_options.device == "cpu"


@pytest.mark.integration
def test_chunk_book_on_generated_pdf(tmp_path: Path, make_pdf: PdfMaker) -> None:
    pages = [
        "Leader election picks one node per term to accept writes.",
        "Followers copy the leader's log and apply it in order.",
        "A quorum of nodes must agree before a write is committed.",
    ]
    outline = [(1, "Ch1", 1), (1, "Ch2", 3)]
    pdf = make_pdf(tmp_path / "book.pdf", pages, outline, page_label_styles={1: "D"})
    chunks = BookChunker("BAAI/bge-m3", 800, "cpu").chunk_book(book_file("Book", pdf))
    assert chunks
    for chunk in chunks:
        assert chunk.text.strip()
        assert chunk.location.chapter in {"Ch1", "Ch2"}
        assert chunk.location.printed_page_start == str(chunk.location.page_start)


def test_chunk_book_logs_the_conversion_time_and_the_chunk_count(
    tmp_path: Path, make_pdf: PdfMaker, fake_docling: FakeDocling
) -> None:
    pdf = make_pdf(tmp_path / "ddia.pdf", ["a"])
    fake_docling.documents["ddia.pdf"] = docling_document([("text", "alpha", 1)])
    chunker = BookChunker("tokenizer", 800, "cpu")
    with capture_logs() as events:
        chunker.chunk_book(book_file("DDIA", pdf))
    events_by_name = {event["event"]: event for event in events}
    converted = events_by_name["book_converted"]
    assert converted["log_level"] == "debug"
    assert converted["file"] == "ddia.pdf"
    assert converted["seconds"] >= 0.0
    chunked = events_by_name["book_chunked"]
    assert chunked == {
        "event": "book_chunked",
        "log_level": "debug",
        "file": "ddia.pdf",
        "chunks": 1,
    }
