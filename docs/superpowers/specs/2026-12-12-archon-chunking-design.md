# Archon chunking — design (plan Task 4)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
(Stack: "PDF parsing", "Chunking"; "Ingestion" steps 3–4). Plan task:
`docs/superpowers/plans/2026-12-11-archon-rag.md`, "Task 4: Chunking with
Docling". Locations: `docs/superpowers/specs/2026-12-12-archon-locations-design.md`.
Vocabulary: `CONTEXT.md` (**Chunk**, **Heading path**, **Location**). The parent
design and plan still apply; this document narrows them and records where it
departs from them.

## Intent

Retrieval can only find what chunking keeps intact. A chunk is a passage of one
book cut along the book's own structure (chapters, sections, paragraphs,
tables, code blocks), so a source handed to the model reads as a coherent
passage and its reference points at the right chapter and pages.

Task 4 turns one book PDF into a list of `Chunk`s. Each chunk holds its text,
its heading path (`Book › Chapter › Section`), and its `Location` from Task 3.
The text that gets embedded and keyword-indexed is the heading path followed by
the chunk text (the *contextualized text*), so a passage that never names its
topic is still found by it.

Done means: given a `BookFile`, Archon returns its chunks in reading order.
Each chunk has non-blank text, a page range, and the chapter and section that
the outline (or, failing that, Docling's headings) places it in.

## Decisions

### Parsing (owner's decision on OCR)

- **OCR is off.** The owner's books are all text PDFs (publisher or ebook
  exports with selectable text). OCR would make every book several times
  slower on CPU for no gain.
- A book that yields **no chunks at all** (a scanned book, or an empty or
  image-only PDF) raises `BookWithoutTextError`, which names the file. It never
  ingests silently as an empty book. *(My call, agreed with the owner.)*
- **Table structure recognition is on.** Backend books carry comparison tables,
  and Docling keeps a table's rows and columns in the chunk text only when it is
  on. *(My call.)*
- Code, formula and picture enrichment are **off**, and so are page images.
  They cost model time and add nothing to text retrieval. Code blocks are still
  detected by the layout model and kept as text. *(My call.)*
- **Docling's models run on the configured device**, which is passed in, never
  Docling's default `"auto"`. `"auto"` would pick the GPU, and the GPU belongs
  to the chat model (8 GB budget, parent design). Ingestion passes
  `settings.model_device`, the same value the embedder uses. *(My call.)*
- A PDF that Docling cannot convert raises `UnreadableBookError`, which names
  the file and chains Docling's error. Only Docling's conversion error is
  caught, nothing broader. Ingestion (Task 8) decides whether one bad book
  stops the run. *(My call.)*
- A **partly converted** book also raises `UnreadableBookError`. The
  message names the file and repeats Docling's error messages, which give the
  failed page numbers when Docling knows them. Docling returns such a result
  (`ConversionStatus.PARTIAL_SUCCESS`: some pages failed, or it hit its
  timeout) without raising, so the wrapper checks the status itself. A book
  missing some of its pages would give wrong "not covered" answers with nothing
  to explain them. With text PDFs this case is rare, and re-exporting the PDF
  fixes it. *(My call.)*

### What gets chunked (owner's decision)

- **Every page is chunked.** That includes the table of contents, index,
  copyright page, preface and bibliography. Contents and index pages match many
  keywords, so they may crowd real passages in keyword search. Whether that
  hurts is for evaluation (Task 18) to show, and a filter is added only if it
  does.

### Chunking (plan values, kept)

- Docling `HybridChunker` with `merge_peers=True` and the embedder's tokenizer:
  `HuggingFaceTokenizer.from_pretrained(model_name=tokenizer_model,
  max_tokens=max_tokens)`. Ingestion passes `settings.embedding_model`
  (`BAAI/bge-m3`) and `settings.chunk_max_tokens` (800).
- Per Docling chunk: the text is `chunk.text`; the headings are
  `chunk.meta.headings or []`; the pages are every `prov.page_no` of every
  item in `chunk.meta.doc_items`. Docling's page numbers are 1-based positions
  in the file, the same **page positions** that Task 3 uses.
- A chunk whose text is blank after trimming, or that has no pages, is
  skipped.
- The book structure (`read_book_structure(book.path)`) is read **once per
  book** and passed to every `locate` call.

### Heading path and token budget (my calls)

- `heading_path = " › ".join([book_title, chapter, section])`, leaving out
  any part that is missing. It uses the **located** chapter and section, so
  outline titles appear whenever the book has bookmarks. With nothing known it
  is just the book title.
- `contextualized_text = f"{heading_path}\n\n{text}"`. Docling's own
  `contextualize()` is not used, because it prefixes Docling's detected headings
  rather than the outline titles.
- HybridChunker sizes chunks against Docling's own heading prefix, not the
  heading path, so a contextualized text can run a few tokens past
  `chunk_max_tokens`. This is accepted: bge-m3 takes up to 8192 tokens, and
  the range in the design (~400–800) is a target, not a hard limit.

### Where the code lives (my calls)

Two modules, following the split that Task 3 made between `locations.py` and
`book_structure.py`. Anything that only needs the `Chunk` type (the store, the
ingestion, the tests) then never loads Docling, and the model stays pure:

- **`library/chunks.py`**: the `Chunk` model and `build_chunk`, standard
  library plus `locations.py` only.
- **`library/chunking.py`**: the Docling wrapper, `BookChunker`.

`BookChunker` is a class rather than the plan's `chunk_book` function, because
building Docling's converter and loading the tokenizer is slow and should
happen once per ingestion run, not once per book. The same pattern holds for
`TextEmbedder` in Task 5.

## Interface

**`src/archon/library/chunks.py`**

```python
@dataclass(frozen=True)
class Chunk:
    text: str           # the passage as Docling serialized it, trimmed
    heading_path: str   # "Book › Chapter › Section", missing parts left out
    location: Location

    @property
    def contextualized_text(self) -> str: ...  # f"{heading_path}\n\n{text}"


def build_chunk(
    book_title: str,
    text: str,
    headings: Sequence[str],
    pages: Sequence[int],
    structure: BookStructure,
) -> Chunk: ...  # locate(...) then the heading path from the located chapter/section
```

**`src/archon/library/chunking.py`** (the only importer of `docling` and `docling_core`)

```python
class BookChunker:
    def __init__(self, tokenizer_model: str, max_tokens: int, device: str) -> None: ...
    def chunk_book(self, book: BookFile) -> list[Chunk]: ...  # reading order


class BookWithoutTextError(ValueError): ...    # no chunks; names the file
class UnreadableBookError(ValueError): ...     # failed or partial conversion; names the file, with Docling's errors
```

Converter options: `PdfPipelineOptions(do_ocr=False, do_table_structure=True,
accelerator_options=AcceleratorOptions(device=device))`, with the other
enrichments at their off defaults.

The step that turns a converted Docling document into `Chunk`s is a separate
function inside `chunking.py` (its shape is left to the builder). Unit tests
drive it with a hand-built `DoclingDocument` and a word-counting tokenizer, so
they need no model download. This was checked on the installed docling-core:
a `DoclingDocument` built with `add_heading` and `add_text` plus page
provenance chunks correctly with a `BaseTokenizer` subclass.

## Anti-goals (a failure even if it works)

- A scanned or empty book that ingests as zero chunks without an error.
- Docling picking the GPU on its own (`device="auto"`).
- A chunk whose location came from page headers or footers. Docling labels
  those as page furniture and leaves them out of chunks, and the code keeps
  that default.
- `chunks.py` importing Docling, or anything above `chunking.py` importing it.
- Unit tests that download a model or read real book text.

## Non-goals

- OCR, or detecting which books need it.
- Filtering out front or back matter (owner's decision, above). Do not add a
  filter without evaluation results that call for one.
- Tuning chunk size. The design leaves that to evaluation.
- Changing how Docling serializes tables or code into text.
- Progress reporting during a long conversion (Task 8 reports per book).
- Deduplicating repeated passages across books.

## Dependencies and architecture

- No new runtime dependency: `docling` is already declared, and it brings
  `docling-core` and `transformers`.
- `pyproject.toml` import contracts:
  - The library layers contract gains `(chunks)`, next to `(book_structure)`
    (both depend on `locations`, and neither imports the other):
    `["(ingestion)", "(store)", "(chunking) | (embedder)", "(book_structure) | (chunks)", "(locations)", "(books)"]`.
  - New protected contract: `docling` and `docling_core` may be imported only
    by `archon.library.chunking`.
- Parent design, same change: add `chunks.py` to the `library/` import chain.
  The plan's File Structure moves `Chunk` and `build_chunk` to `chunks.py` and
  lists `BookChunker` in `chunking.py`.

## Tests

`tests/library/test_chunks.py` (pure, no PDF):

| Test | Checks |
|---|---|
| `test_heading_path_uses_outline_titles` | Outline chapter/section, not Docling headings, in the path |
| `test_heading_path_uses_headings_without_outline` | `["Replication", "Leaders"]` → `DDIA › Replication › Leaders` |
| `test_heading_path_is_book_only_when_nothing_known` | `"DDIA"` |
| `test_contextualized_text_prefixes_heading_path` | `"DDIA › Replication\n\nText"` |
| `test_chunk_location_comes_from_locate` | Unordered pages → min–max range and printed page numbers |

`tests/library/test_chunking.py`, unit (in-memory `DoclingDocument`, fake
tokenizer, a `BookStructure` built in the test):

| Test | Checks |
|---|---|
| `test_chunk_pages_come_from_provenance` | Items on pages 2 and 3 → `page_start=2, page_end=3` |
| `test_chunks_keep_reading_order` | Two sections → chunks in document order |
| `test_docling_headings_used_without_outline` | Empty outline → chapter/section from `meta.headings` |
| `test_blank_chunks_are_skipped` | Whitespace-only text item → no chunk |
| `test_items_without_pages_are_skipped` | Text item with no provenance → no chunk |
| `test_book_without_text_raises` | Document with no text → `BookWithoutTextError` naming the file |
| `test_conversion_failure_raises_unreadable_book` | Converter raising Docling's `ConversionError` → `UnreadableBookError` naming the file |
| `test_partial_conversion_raises_unreadable_book` | Result with `PARTIAL_SUCCESS` → `UnreadableBookError` naming the file and carrying Docling's error message |
| `test_converter_runs_on_given_device_without_ocr` | The pipeline options handed to Docling have `do_ocr=False` and the given device |

Integration (`@pytest.mark.integration`; the first run downloads Docling's
layout models and the bge-m3 tokenizer):

| Test | Checks |
|---|---|
| `test_chunk_book_on_generated_pdf` | 3-page `make_pdf` book with an outline and page labels → every chunk has non-blank text, chapter from the outline, printed page numbers from the labels |

The fixture text is short generated sentences, never book text.

## Changes to later plan tasks (same branch)

These are edits to the plan document only.

- **Task 6 (store):** imports `Chunk` from `chunks.py`. The payload already
  stores the location fields and `heading_path`, and BM25 indexes
  `contextualized_text`.
- **Task 7 (reranker):** the cross-encoder's `max_length` must cover the
  question plus a contextualized chunk (about `chunk_max_tokens` plus the
  heading path plus the question). Otherwise the end of every source is cut off
  before scoring. Set it to 1024 rather than the 512 that many examples use.
- **Task 8 (ingestion):** builds one `BookChunker(settings.embedding_model,
  settings.chunk_max_tokens, settings.model_device)` per run, and decides how
  `BookWithoutTextError` and `UnreadableBookError` show up in the report.

## Departures from the plan's Task 4 (owner may override)

1. **`Chunk` and `build_chunk` live in `chunks.py`**, outside the Docling
   wrapper, so nothing that needs only the model loads Docling.
2. **`BookChunker` class instead of `chunk_book` function**, so Docling's
   models load once per run. It takes the device, which the plan omitted.
3. **OCR off (owner), table structure on, enrichments off**, set explicitly.
4. **Two named errors**: one for a book with no text, one for a book Docling
   cannot read in full (a failed or partial conversion).
5. **The wrapper is unit-tested** with an in-memory Docling document. The plan
   had unit tests only for `build_chunk`.

## Gate

Done on `feat/chunking` when `make check` passes, with coverage ≥ 80% and
`chunks.py` and `chunking.py` fully covered by the unit tests alone.
`lint-imports` must show the updated library layers and the new Docling
contract as KEPT. Separately,
`uv run pytest -m integration --no-cov tests/library/test_chunking.py` must
pass.
