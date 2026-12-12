# Archon Chunking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn one book PDF into its chunks in reading order. Each chunk has non-blank text, a heading path `Book › Chapter › Section`, and a `Location` from Task 3.

**Architecture:** `library/chunks.py` is pure. It holds the `Chunk` model and `build_chunk`, which locates a passage and builds its heading path. `library/chunking.py` is the Docling wrapper. `BookChunker` converts a PDF (OCR off, tables on, on the configured device), splits it with `HybridChunker`, and turns each Docling chunk into a `Chunk`. That last step is a function of its own, so unit tests drive it with an in-memory `DoclingDocument` and a word-counting tokenizer.

**Tech Stack:** Python 3.14, docling 2.158 / docling-core (already declared), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-12-archon-chunking-design.md`. It narrows the parent plan's Task 4 (`docs/superpowers/plans/2026-12-11-archon-rag.md`). Read the spec, the locations spec and `CONTEXT.md` first.

## Global Constraints

- **Only `chunking.py` imports `docling` or `docling_core`** (enforced by a protected contract). `chunks.py` imports only the standard library and `archon.library.locations`.
- **Heading path:** `" › ".join` of book title, chapter and section, leaving out any part that is missing. **Contextualized text:** `f"{heading_path}\n\n{text}"`.
- **Pages** are Docling's `prov.page_no`, which are 1-based page positions, the same as Task 3.
- **OCR off** (owner's decision). Table structure on. Docling's device is the one passed in, never `"auto"`.
- **Every page is chunked** (owner's decision). No front-matter or back-matter filter.
- **Errors:** a book with no chunks raises `BookWithoutTextError`. A failed or partial conversion raises `UnreadableBookError`. Both are `ValueError`s and name the file. Only Docling's `ConversionError` is caught.
- **Unit tests never download a model or read book text.** The Docling conversion runs only in the integration test.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md`.
- **Clean code:** load the `clean-code` skill before writing `src/`. Follow the file order of the stepdown rule.
- **Review before commit:** run the `clean-code-reviewer` agent on the uncommitted change, fix what holds up, then commit.
- **Gate:** `make check` (coverage ≥ 80%, `chunks.py` and `chunking.py` at 100% from unit tests alone) and `uv run lint-imports` with every contract KEPT.
- **Branch:** `feat/chunking`, already created from `main`. The spec is uncommitted on it; Task 4 commits it.

## Review Focus

1. **One `BookChunker` used for two books** must not leak the first book's title or structure into the second's chunks (Task 3, `test_chunker_is_reused_across_books`).
2. **A chunk whose items straddle a page break** gets both pages as its range, not only the first (Task 2, `test_chunk_pages_come_from_provenance`).
3. **A picture or caption item with provenance but no text** produces no chunk (Task 2, `test_blank_chunks_are_skipped`).
4. **A partial conversion that has no error items** still raises an error that names the file (Task 3, `test_partial_conversion_without_details_still_names_the_book`).
5. **Docling headings disagreeing with the outline:** the outline's titles win in the heading path (Task 1, `test_heading_path_uses_outline_titles`).

---

## File Structure

```
src/archon/library/chunks.py       Chunk, build_chunk                              (Task 1)
src/archon/library/chunking.py     chunks from a Docling document                  (Task 2)
                                   BookChunker, BookWithoutTextError,
                                   UnreadableBookError                             (Task 3)
tests/library/test_chunks.py       pure tests                                      (Task 1)
tests/library/test_chunking.py     in-memory Docling tests + integration test      (Tasks 2, 3)
pyproject.toml                     layers + Docling contract, integration marker   (Tasks 1, 3)
CONTEXT.md                         Contextualized text                             (Task 1)
docs/…/plans/2026-12-11-archon-rag.md, docs/…/specs/2026-12-11-archon-rag-design.md  (Task 4)
```

---

### Task 1: The Chunk model

**Files:**
- Create: `src/archon/library/chunks.py`, `tests/library/test_chunks.py`
- Modify: `pyproject.toml` (library layers), `CONTEXT.md`

**Interfaces:**
- Consumes: `BookStructure`, `OutlineEntry`, `Location`, `locate` from `locations.py`.
- Produces:
  - `@dataclass(frozen=True) class Chunk: text: str; heading_path: str; location: Location`, with property `contextualized_text -> str`.
  - `build_chunk(book_title: str, text: str, headings: Sequence[str], pages: Sequence[int], structure: BookStructure) -> Chunk`. It calls `locate(...)`, then builds the heading path from `location.chapter` and `location.section`.

- [ ] **Step 1: Write the failing tests** in `tests/library/test_chunks.py`. Build a `BookStructure` with outline `(1, "5. Replication", 1), (2, "Leaders and Followers", 2)` and labels `("i", "1", "2")`, plus an empty `BookStructure((), ())`.

```python
def test_heading_path_uses_outline_titles():
    # headings ["Docling Chapter", "Docling Section"], pages [2], outlined structure
    # -> heading_path == "DDIA › 5. Replication › Leaders and Followers"
def test_heading_path_uses_headings_without_outline():
    # headings ["Replication", "Leaders"], empty structure -> "DDIA › Replication › Leaders"
def test_heading_path_is_book_only_when_nothing_known():      # -> "DDIA"
def test_contextualized_text_prefixes_heading_path():
    # headings ["Replication"], text "Text" -> "DDIA › Replication\n\nText"
def test_chunk_location_comes_from_locate():
    # pages [3, 2], outlined structure -> page_start 2, page_end 3,
    #   printed_page_start "1", printed_page_end "2"
```

- [ ] **Step 2: Run** `uv run pytest tests/library/test_chunks.py -v --no-cov`. Expected: FAIL with `ModuleNotFoundError: No module named 'archon.library.chunks'`.

- [ ] **Step 3: Implement** `Chunk` and `build_chunk` in `src/archon/library/chunks.py`. Add a one-sentence module docstring.

- [ ] **Step 4: Run** the Step 2 command. Expected: 5 PASS.

- [ ] **Step 5: Layers contract.** In `pyproject.toml`, change the library layers contract to:

```toml
name = "library: ingestion, store, chunking | embedder, book structure | chunks, locations, books"
layers = ["(ingestion)", "(store)", "(chunking) | (embedder)", "(book_structure) | (chunks)", "(locations)", "(books)"]
```

Run `uv run lint-imports`. Expected: every contract KEPT.

- [ ] **Step 6: CONTEXT.md.** In the Library side table, after **Heading path**, add the row `| **Contextualized text** | A chunk's heading path, a blank line, then its text; what is embedded and keyword-indexed. | enriched text |`.

- [ ] **Step 7: Gate, review, commit.** Run `make check` (expected: all green). Run the `clean-code-reviewer` agent on the uncommitted change and fix what holds up.

```bash
git add src/archon/library/chunks.py tests/library/test_chunks.py pyproject.toml CONTEXT.md
git commit -m "feat(library): chunk model with heading path"
```

---

### Task 2: Chunks from a Docling document

**Files:**
- Create: `src/archon/library/chunking.py`, `tests/library/test_chunking.py`
- Modify: `pyproject.toml` (Docling contract)

**Interfaces:**
- Consumes: `Chunk`, `build_chunk` (Task 1); `BookStructure`.
- Produces: `chunks_from_document(document: DoclingDocument, book_title: str, structure: BookStructure, chunker: HybridChunker) -> list[Chunk]` in `chunking.py`. It is in reading order. It skips chunks whose text is blank after `strip()`, and chunks with no pages. Text is stripped. Headings are `meta.headings or []`. Pages are every `prov.page_no` of every item in `meta.doc_items`. `HybridChunker.chunk` is typed as yielding `BaseChunk`; narrow it with `DocChunk.model_validate(chunk)`.

- [ ] **Step 1: Write the test helpers** in `tests/library/test_chunking.py`:
  - `class WordTokenizer(BaseTokenizer)`: `max_tokens: int = 50`; `count_tokens(self, text: str)` is `len(text.split())` (Docling calls it with the keyword `text=`); `get_max_tokens` returns `max_tokens`; `get_tokenizer` returns `None`.
  - `def docling_document(items: Sequence[tuple[str, str, int | None]]) -> DoclingDocument`: three pages (`add_page(page_no=n, size=Size(width=600, height=800))`). Each item is `(kind, text, page)`. `"h1"` and `"h2"` call `add_heading(text, level=1|2, prov=…)`; `"text"` calls `add_text(label=DocItemLabel.TEXT, text=text, prov=…)`. `page=None` means no `prov`. The bbox is any `BoundingBox(l=0, t=0, r=10, b=10)` with `charspan=(0, 1)`.
  - `chunker = HybridChunker(tokenizer=WordTokenizer(), merge_peers=True)`.
  - Placeholder words only (`"alpha beta"`), never book text.

- [ ] **Step 2: Write the failing tests:**

```python
def test_chunk_pages_come_from_provenance():
    # h1 "Replication" p1, text p2, text p3 (same section, merged) -> one chunk, pages 2–3
def test_chunks_keep_reading_order():
    # h1 "One" p1, text p1, h1 "Two" p2, text p2 -> texts in that order
def test_docling_headings_used_without_outline():
    # h1 "Replication" p1, h2 "Leaders" p2, text p2, empty structure
    # -> location.chapter "Replication", location.section "Leaders"
def test_blank_chunks_are_skipped():          # h1 p1, text "   " p1 -> []
def test_items_without_pages_are_skipped():   # text "alpha" with page None -> []
```

- [ ] **Step 3: Run** `uv run pytest tests/library/test_chunking.py -v --no-cov`. Expected: FAIL with `ModuleNotFoundError: No module named 'archon.library.chunking'`.

- [ ] **Step 4: Implement** `chunks_from_document` in `src/archon/library/chunking.py`. Write the module docstring for the whole wrapper now.

- [ ] **Step 5: Run** the Step 3 command. Expected: 5 PASS.

- [ ] **Step 6: Docling contract.** Append to `pyproject.toml`:

```toml
[[tool.importlinter.contracts]]
name = "Only chunking imports Docling"
type = "protected"
protected_modules = ["docling", "docling_core"]
allowed_importers = ["archon.library.chunking"]
```

Run `uv run lint-imports`. Expected: every contract KEPT.

- [ ] **Step 7: Gate, review, commit** (as in Task 1, Step 7):

```bash
git add src/archon/library/chunking.py tests/library/test_chunking.py pyproject.toml
git commit -m "feat(library): turn a Docling document into chunks"
```

---

### Task 3: BookChunker

**Files:**
- Modify: `src/archon/library/chunking.py`, `tests/library/test_chunking.py`, `pyproject.toml` (integration marker text)

**Interfaces:**
- Consumes: `chunks_from_document` (Task 2); `read_book_structure`; `BookFile`.
- Produces (in `chunking.py`):
  - `class BookChunker` with `__init__(self, tokenizer_model: str, max_tokens: int, device: str)` and `chunk_book(self, book: BookFile) -> list[Chunk]`.
  - `class BookWithoutTextError(ValueError)` and `class UnreadableBookError(ValueError)`, each with a docstring saying when it happens.
- Constructor:
  - Builds `DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False, do_table_structure=True, accelerator_options=AcceleratorOptions(device=device)))})`.
  - Builds `HybridChunker(tokenizer=HuggingFaceTokenizer.from_pretrained(model_name=tokenizer_model, max_tokens=max_tokens), merge_peers=True)`.
- `chunk_book`:
  1. Converts the book. `ConversionError` becomes `UnreadableBookError(f"{book.path.name}: Docling could not read this PDF")`, raised `from` the error.
  2. If the status is `PARTIAL_SUCCESS`, raises `UnreadableBookError` naming the file. It appends `"; ".join(error.error_message for error in result.errors)` when there are errors.
  3. Calls `read_book_structure(book.path)` once.
  4. Calls `chunks_from_document`.
  5. Raises `BookWithoutTextError(f"{book.path.name}: no text found; Archon reads text PDFs only (no OCR)")` when the result is empty.
- Imports: `docling.document_converter` (`DocumentConverter`, `PdfFormatOption`), `docling.datamodel.base_models` (`ConversionStatus`, `InputFormat`), `docling.datamodel.pipeline_options` (`PdfPipelineOptions`), `docling.datamodel.accelerator_options` (`AcceleratorOptions`), `docling.exceptions` (`ConversionError`), `docling_core.transforms.chunker.tokenizer.huggingface` (`HuggingFaceTokenizer`).

- [ ] **Step 1: Write the test seams** in `tests/library/test_chunking.py`, in a fixture `fake_docling(monkeypatch)`:
  - Replace `archon.library.chunking.DocumentConverter` with a `FakeConverter`. It records the `format_options` it was built with. Its `convert(path)` returns `SimpleNamespace(status=…, errors=[…], document=…)` from a per-path table, or raises `ConversionError` when the test sets one.
  - Replace `HuggingFaceTokenizer.from_pretrained` (as `chunking` sees it) with a function that returns `WordTokenizer(max_tokens=max_tokens)`.
  - Books are `BookFile(title=…, path=make_pdf(…), fingerprint="0")`, so the real `read_book_structure` runs.

- [ ] **Step 2: Write the failing tests:**

```python
def test_chunk_book_locates_chunks_by_the_book_outline():
    # make_pdf outline (1, "5. Replication", 1); docling doc h1 "Other" p1, text p1
    # -> chunk heading_path "DDIA › 5. Replication"
def test_chunker_is_reused_across_books():
    # one BookChunker, books "A" and "B" -> each book's chunks carry its own title
def test_book_without_text_raises():
    # docling doc with only a heading -> BookWithoutTextError, message contains the file name
def test_conversion_failure_raises_unreadable_book():
    # convert raises ConversionError -> UnreadableBookError naming the file, __cause__ is the error
def test_partial_conversion_raises_unreadable_book():
    # status PARTIAL_SUCCESS, errors [SimpleNamespace(error_message="page 2 failed")]
    # -> UnreadableBookError whose message contains the file name and "page 2 failed"
def test_partial_conversion_without_details_still_names_the_book():   # errors []
def test_converter_runs_on_given_device_without_ocr():
    # BookChunker("tok", 800, "cpu") -> recorded PDF pipeline options:
    #   do_ocr False, do_table_structure True, accelerator_options.device == "cpu"
```

- [ ] **Step 3: Run** `uv run pytest tests/library/test_chunking.py -v --no-cov`. Expected: the 7 new tests FAIL (`ImportError` on `BookChunker`).

- [ ] **Step 4: Implement** `BookChunker` and both errors in `chunking.py`. Use the stepdown order: `BookChunker` first, then its helpers in call order, then `chunks_from_document` and its helpers, then the error classes.

- [ ] **Step 5: Run** the Step 3 command. Expected: all PASS.

- [ ] **Step 6: Integration test.** Change the `integration` marker text in `pyproject.toml` to `"integration: needs running services (Qdrant, Ollama) or downloaded models; not run by make test"`. Add:

```python
@pytest.mark.integration
def test_chunk_book_on_generated_pdf(tmp_path, make_pdf):
    # pages: three placeholder sentences (e.g. "Leader election picks one node per term.")
    # outline (1, "Ch1", 1), (1, "Ch2", 3); page_label_styles {1: "D"}
    # BookChunker("BAAI/bge-m3", 800, "cpu").chunk_book(book)
    # -> chunks non-empty; every chunk has non-blank text, chapter in {"Ch1", "Ch2"},
    #    printed_page_start == str(page_start)
```

Run `uv run pytest -m integration --no-cov tests/library/test_chunking.py -v`. Expected: PASS. The first run downloads Docling's layout models and the bge-m3 tokenizer. If Docling finds no text in a one-line page, lengthen each page to a few sentences of placeholder text; do not loosen the assertions.

- [ ] **Step 7: Gate, review, commit** (as in Task 1, Step 7). Coverage of `chunking.py` must be 100% from `make check` alone, which skips the integration test.

```bash
git add src/archon/library/chunking.py tests/library/test_chunking.py pyproject.toml
git commit -m "feat(library): BookChunker converts book PDFs with Docling"
```

---

### Task 4: Sync the parent plan and design, commit the docs

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md`, `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
- Add: the chunking spec and this plan

- [ ] **Step 1: Edit the parent plan.**
  - **Task 4:** replace its body with "Done by `docs/superpowers/plans/2026-12-12-archon-chunking.md` (spec: `docs/superpowers/specs/2026-12-12-archon-chunking-design.md`)". Then add a Produces line listing this plan's Task 1–3 Interfaces.
  - **File Structure:** add `chunks.py  Chunk, build_chunk`. `chunking.py` becomes `BookChunker, BookWithoutTextError, UnreadableBookError (Docling wrapper)`.
  - **Import contracts:** show the layers with `(book_structure) | (chunks)`.
  - **Task 6:** consumes `Chunk` from `chunks.py`.
  - **Task 7:** `CrossEncoder(model_name, device=device, max_length=1024)`, so a question plus a contextualized chunk is scored whole.
  - **Task 8:** builds one `BookChunker(settings.embedding_model, settings.chunk_max_tokens, settings.model_device)` per run. The report shows `BookWithoutTextError` and `UnreadableBookError` per book.

- [ ] **Step 2: Edit the parent design.** Change the `library/` chain to `ingestion.py` → `store.py` → `chunking.py` | `embedder.py` → `book_structure.py` | `chunks.py` → `locations.py` → `books.py`.

- [ ] **Step 3: Run** `make check`. Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers
git commit -m "docs: chunking spec and plan; sync parent plan and design"
```

Then follow the branch flow: push, open a PR, wait for CI, merge, switch to `main` and pull, delete the branch.
