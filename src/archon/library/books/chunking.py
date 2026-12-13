"""Splitting a book PDF into chunks along its own structure, with Docling."""

from typing import TYPE_CHECKING

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.exceptions import ConversionError
from docling_core.transforms.chunker.doc_chunk import DocChunk
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

from archon.library.books.chunks import build_chunk
from archon.library.books.files import UnreadableBookError
from archon.library.books.structure import read_book_structure
from archon.logs import Stopwatch, get_logger

if TYPE_CHECKING:
    from docling.datamodel.document import ConversionResult
    from docling_core.types.doc import DoclingDocument

    from archon.library.books.chunks import Chunk
    from archon.library.books.files import BookFile
    from archon.library.books.locations import BookStructure

# Docling raises ConversionError for a file it cannot open, and RuntimeError when a pipeline
# stage (layout, assembly, reading order) fails on the book. A RuntimeError from the machine,
# such as running out of GPU memory, lands here too; the report then shows that reason.
DOCLING_CONVERSION_FAILURES = (ConversionError, RuntimeError)

_log = get_logger(__name__)


class BookChunker:
    """Splits books into chunks sized for the embedder; Docling's models load once, here."""

    def __init__(self, tokenizer_model: str, max_tokens: int, device: str) -> None:
        # OCR stays off: the books are text PDFs. The device is explicit because Docling's
        # "auto" would take the GPU, which the chat model needs.
        pipeline_options = PdfPipelineOptions(
            do_ocr=False,
            do_table_structure=True,
            accelerator_options=AcceleratorOptions(device=device),
        )
        pdf_options = PdfFormatOption(pipeline_options=pipeline_options)
        self._converter = DocumentConverter(format_options={InputFormat.PDF: pdf_options})
        tokenizer = HuggingFaceTokenizer.from_pretrained(
            model_name=tokenizer_model, max_tokens=max_tokens
        )
        self._chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

    def chunk_book(self, book: BookFile) -> list[Chunk]:
        """The book's chunks in reading order, located by its outline and printed page numbers."""
        document = self._converted_document(book)
        structure = read_book_structure(book.path)
        chunks = chunks_from_document(document, book.title, structure, self._chunker)
        if not chunks:
            message = f"{book.path.name}: no text found; Archon reads text PDFs only (no OCR)"
            raise BookWithoutTextError(message)
        _log.debug("book_chunked", file=book.path.name, chunks=len(chunks))
        return chunks

    def _converted_document(self, book: BookFile) -> DoclingDocument:
        stopwatch = Stopwatch()
        try:
            result = self._converter.convert(book.path)
        except DOCLING_CONVERSION_FAILURES as error:
            message = _failed_conversion_message(book, error)
            raise UnreadableBookError(message) from error
        was_read_only_in_part = result.status == ConversionStatus.PARTIAL_SUCCESS
        if was_read_only_in_part:
            message = _partial_conversion_message(book, result)
            raise UnreadableBookError(message)
        _log.debug("book_converted", file=book.path.name, seconds=stopwatch.elapsed_seconds())
        return result.document


def _failed_conversion_message(book: BookFile, error: Exception) -> str:
    """The unreadable-book message, carrying Docling's reason: the error's message, or its type
    when it has none. For a failed pipeline stage the reason is the RuntimeError's cause, since
    the RuntimeError names only the pipeline."""
    cause = error if error.__cause__ is None else error.__cause__
    reason = str(cause)
    if not reason:
        reason = type(cause).__name__
    return f"{book.path.name}: Docling could not read this PDF: {reason}"


def _partial_conversion_message(book: BookFile, result: ConversionResult) -> str:
    message = f"{book.path.name}: Docling read only part of this PDF"
    details = "; ".join(error.error_message for error in result.errors)
    if not details:
        return message
    return f"{message}: {details}"


def chunks_from_document(
    document: DoclingDocument, book_title: str, structure: BookStructure, chunker: HybridChunker
) -> list[Chunk]:
    """The document's chunks in reading order; blank ones and ones on no page are skipped."""
    chunks: list[Chunk] = []
    for docling_chunk in chunker.chunk(document):
        passage = DocChunk.model_validate(docling_chunk)
        text = passage.text.strip()
        pages = _page_positions_of(passage)
        is_blank = not text
        is_on_no_page = not pages
        if is_blank or is_on_no_page:
            continue
        headings = passage.meta.headings or []  # Docling gives None for a passage under no heading
        chunk = build_chunk(book_title, text, headings, pages, structure)
        chunks.append(chunk)
    return chunks


def _page_positions_of(passage: DocChunk) -> list[int]:
    """The page positions of every item in the passage (Docling numbers pages from 1)."""
    page_positions: list[int] = []
    for item in passage.meta.doc_items:
        item_page_positions = [provenance.page_no for provenance in item.prov]
        page_positions.extend(item_page_positions)
    return page_positions


class BookWithoutTextError(ValueError):
    """A book gave no chunks, e.g. a scanned book: it never ingests as an empty book."""
