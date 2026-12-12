# Archon Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `archon-ingest` brings the library in line with `data/books/` (add, replace, skip, remove, clean up incomplete books), prints progress, ends with a full per-book report, and exits 0 / 1 / 2.

**Architecture:** `library/ingestion.py` holds the run's logic. It decides per book, then chunks, embeds, stores or removes. It reports progress through a callback and returns a frozen `IngestionReport`; it never prints and never reads `Settings`. `ingest.py` is the entry point: it reads settings, builds the parts, runs ingestion, formats the report and sets the exit status. Two existing wrappers gain what ingestion needs: `book_structure.py` turns PDFium's error into its own, which `chunking.py` reports as `UnreadableBookError`; `store.py` gains `stored_titles()` and `LibraryUnreachableError`.

**Tech Stack:** Python 3.14, qdrant-client, pypdfium2, Docling, sentence-transformers (all already declared), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-12-archon-ingestion-design.md`. It narrows the parent plan's Task 8 (`docs/superpowers/plans/2026-12-11-archon-rag.md`). Read the spec and `CONTEXT.md` first.

## Global Constraints

- **Owner's decisions:** a bad book never stops the run; the report lists titles under each heading; a stored book whose file is gone is removed automatically.
- **Exit status:** 0 when every book was accepted; 1 when the run did not finish (it could not start, or it crashed: Python's own uncaught-exception exit); 2 when it finished but at least one book was not added.
- **Startup problems** print `archon-ingest: <message>` to standard error, with no traceback, and exit 1. They are the `OSError`, `DuplicateBookTitleError` and `EmptyBookTitleError` raised by `find_books` (`BooksFolderNotFoundError` is an `OSError`), and `LibraryUnreachableError` and `CollectionMismatchError` raised by `ensure_collection`. Each `try` wraps only the call that raises them.
- **Per book, only `BookWithoutTextError` and `UnreadableBookError` are caught.** Every other exception propagates.
- **`library/` prints nothing.** Progress goes through `report_progress: Callable[[str], None]`; the entry point writes it to standard output, flushed. Ruff's `T201` forbids `print` in `src/`, so the entry point uses `sys.stdout.write` / `sys.stderr.write`.
- **Only entry points call `get_settings()`.** Each outside library is imported only by its wrapper: qdrant-client only in `store.py`, pypdfium2 only in `book_structure.py`.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md`.
- **Clean code:** load the `clean-code` skill before writing `src/`. Its first rule: name every step.
- **Review before commit:** run the `clean-code-reviewer` agent on each task's uncommitted `src/` change, fix what holds up, then commit.
- **Gate:** `make check` after `git add` (coverage ≥ 80%) with every import contract KEPT.
- **Branch:** `feat/ingestion`, already created from `main`. The spec and this plan are uncommitted on it; Task 5 commits them.

## Review Focus

1. **A PDF that Docling reads but PDFium rejects** is reported unreadable, and the run continues (Task 1, `test_pdf_pdfium_cannot_open_is_unreadable`; Task 3, `test_unreadable_book_is_reported_and_the_run_continues`).
2. **A changed book that now fails** leaves its old version searchable, and the report says so (Task 3, `test_failed_replacement_keeps_the_previous_version`; Task 4, the report test).
3. **An incomplete book** (a run killed mid-book) is ingested again if its file is there, removed if its file is gone, and never left half-stored after a failure (Task 3, three `test_incomplete_book_*` tests).
4. **An empty but existing folder** removes every stored book, and each removal is listed (Task 3, `test_empty_folder_removes_every_book`).
5. **Qdrant down at start** prints one line on standard error and exits 1 (Task 2, `test_unreachable_server_raises_library_unreachable`; Task 4, `test_main_exits_1_when_qdrant_is_unreachable`).

---

## File Structure

```
src/archon/library/book_structure.py   UnreadablePdfError                            (Task 1)
src/archon/library/chunking.py         UnreadablePdfError -> UnreadableBookError      (Task 1)
src/archon/library/store.py            stored_titles(), LibraryUnreachableError       (Task 2)
src/archon/library/ingestion.py        IngestedBook, RejectedBook, IngestionReport,
                                       ingest_library()                               (Task 3)
src/archon/ingest.py                   main(), format_report()                        (Task 4)
pyproject.toml                         [project.scripts] archon-ingest                (Task 4)
Makefile                               ingest target                                  (Task 4)
tests/library/test_book_structure.py, test_chunking.py                                (Task 1)
tests/library/test_store.py                                                           (Task 2)
tests/library/test_ingestion.py        fake store, fake chunk_book                    (Task 3)
tests/test_ingest.py                                                                  (Task 4)
README.md, parent design, parent plan                                                 (Task 5)
```

---

### Task 1: A PDF that PDFium cannot open is unreadable

**Files:**
- Modify: `src/archon/library/book_structure.py`, `src/archon/library/chunking.py`
- Test: `tests/library/test_book_structure.py`, `tests/library/test_chunking.py`

**Interfaces:**
- Produces: `class UnreadablePdfError(ValueError)` in `book_structure.py`. `read_book_structure` raises it `from` `pypdfium2.PdfiumError` (a `RuntimeError`; measured message: "Failed to load document (PDFium: Data format error).") with a message naming the file. `BookChunker.chunk_book` turns it into `UnreadableBookError(f"{book.path.name}: …")` `from` the original.

- [ ] **Step 1: Write the failing tests**

```python
# tests/library/test_book_structure.py
def test_pdf_pdfium_cannot_open_is_unreadable(tmp_path: Path) -> None:
    damaged = tmp_path / "damaged.pdf"
    damaged.write_bytes(b"%PDF-1.4 not really a pdf")
    with pytest.raises(UnreadablePdfError, match=r"damaged\.pdf"):
        read_book_structure(damaged)
```

```python
# tests/library/test_chunking.py, with the existing fake_docling fixture
def test_pdf_whose_structure_cannot_be_read_raises_unreadable_book(
    fake_docling: FakeDocling, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Docling (faked) reads it; read_book_structure, monkeypatched in chunking, raises UnreadablePdfError
    with pytest.raises(UnreadableBookError, match=r"\.pdf"):
        BookChunker(...).chunk_book(book_file("Broken", tmp_path / "broken.pdf"))
```

Build the chunker and fake document the way the existing fake_docling tests do.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/library/test_book_structure.py tests/library/test_chunking.py -k "pdfium or structure_cannot" --no-cov`
Expected: FAIL. `UnreadablePdfError` cannot be imported.

- [ ] **Step 3: Implement** the error and the wrap in `read_book_structure`, and catch it in `chunk_book` around the `read_book_structure` call.

- [ ] **Step 4: Run the tests to verify they pass**, then the whole unit suite: `uv run pytest -m "not integration"`. Expected: PASS.

- [ ] **Step 5: Review, gate, commit**

`clean-code-reviewer` on the uncommitted `src/` change → fix → `git add` → `make check` → `git commit -m "fix(library): a PDF that PDFium cannot open is an unreadable book"`.

---

### Task 2: Store: stored titles and an unreachable server

**Files:**
- Modify: `src/archon/library/store.py`
- Test: `tests/library/test_store.py`

**Interfaces:**
- Produces:
  - `LibraryStore.stored_titles(self) -> set[str]`: every title with at least one stored chunk, complete or not. It reads the same exact facet as `indexed_books`, leaving out counts of 0; share the facet reading between the two methods.
  - `class LibraryUnreachableError(Exception)`. `ensure_collection` raises it `from` qdrant-client's `ResponseHandlingException` (measured: raised for "[Errno 111] Connection refused") on its first call to the server. The message names the URL, e.g. `Cannot reach Qdrant at http://localhost:6333; start it with: docker compose up -d qdrant`. The store keeps the URL it was connected with for this message; when the store is built directly from a client, the message names the collection instead.

- [ ] **Step 1: Write the failing tests**

```python
def test_stored_titles_include_a_book_missing_chunks() -> None:
    # stored_books(counted=2, book_record(book_chunk_count=3)), as the indexed_books tests do
    assert store.stored_titles() == {"DDIA"}
    assert store.indexed_books() == {}

def test_stored_titles_leave_out_a_title_counted_zero() -> None: ...

def test_unreachable_server_raises_library_unreachable() -> None:
    store = LibraryStore.connect("http://localhost:1", "library", 4, "test-model")
    with pytest.raises(LibraryUnreachableError, match="localhost:1"):
        store.ensure_collection()
```

And a `qdrant` integration test, `test_stored_titles_include_incomplete_books`: index a book of three chunks, delete one point, then the title is in `stored_titles()` but not in `indexed_books()`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/library/test_store.py -k "stored_titles or unreachable" --no-cov`
Expected: FAIL (`stored_titles` / `LibraryUnreachableError` missing).

- [ ] **Step 3: Implement** `stored_titles`, the shared facet reading and `LibraryUnreachableError`.

- [ ] **Step 4: Run** `uv run pytest -m "not integration"` and `make test-qdrant`. Expected: PASS.

- [ ] **Step 5: Review, gate, commit**: `feat(library): store lists every stored title and reports an unreachable Qdrant`.

---

### Task 3: Ingesting the library

**Files:**
- Create: `src/archon/library/ingestion.py`, `tests/library/test_ingestion.py`

**Interfaces:**
- Consumes: `BookFile` (books), `Chunk` (chunks), `BookWithoutTextError`, `UnreadableBookError` (chunking), `TextEmbedder.embed_chunks`, `LibraryStore.indexed_books / stored_titles / replace_book / remove_book` (Task 2).
- Produces (exactly the spec's "Interface"):

```python
@dataclass(frozen=True)
class IngestedBook:
    title: str
    chunk_count: int

@dataclass(frozen=True)
class RejectedBook:
    title: str
    reason: str
    previous_version_kept: bool

@dataclass(frozen=True)
class IngestionReport:
    books_found: int
    added: tuple[IngestedBook, ...]
    replaced: tuple[IngestedBook, ...]
    skipped: tuple[str, ...]
    removed: tuple[str, ...]
    without_text: tuple[RejectedBook, ...]
    unreadable: tuple[RejectedBook, ...]
    library_book_count: int

    @property
    def rejected_count(self) -> int: ...

def ingest_library(
    books: Sequence[BookFile],
    store: LibraryStore,
    embedder: TextEmbedder,
    chunk_book: Callable[[BookFile], list[Chunk]],
    report_progress: Callable[[str], None],
) -> IngestionReport: ...
```

- Rules, in order (spec, "Order of the run" and "Interruption and incomplete books"):
  1. Read `indexed_books()` and `stored_titles()`.
  2. Remove every stored title with no book in `books`, reporting progress `Removing <title>…`.
  3. For each book, in the given order:
     - complete and same fingerprint → skipped, nothing printed;
     - otherwise `Reading <title>…`, then `chunk_book`;
     - then `Embedding <title> (<n> chunks)…`, `embed_chunks` of the contextualized texts, and `replace_book`;
     - it is *replaced* if the title is in `stored_titles()`, else *added*.
     - On `BookWithoutTextError` or `UnreadableBookError` (reason `str(error)`):
       - title complete in `indexed_books()` → nothing removed, `previous_version_kept=True`;
       - title stored but incomplete → `remove_book`, `previous_version_kept=False`;
       - not stored → nothing to do, `previous_version_kept=False`.
  4. `library_book_count = len(store.indexed_books())`.
- Ellipsis is the single character `…`.

- [ ] **Step 1: Write the failing tests**

In `tests/library/test_ingestion.py`:
- `FakeStore`: an in-memory store with `indexed_books`, `stored_titles`, `replace_book` and `remove_book`. It can be seeded with complete and incomplete books, and it records `remove_book` calls.
- A fake `chunk_book` built from `{title: list[Chunk] | Exception}`, which records the titles it was called with.
- The shared `fake_embedder`.
- `progress: list[str]`, passed as `progress.append`.

Tests (assertions in brief):
- `test_new_book_is_added`: stored under its fingerprint; `report.added == (IngestedBook("DDIA", 2),)`.
- `test_unchanged_book_is_skipped_without_chunking`: `chunk_book` never called; `skipped == ("DDIA",)`.
- `test_changed_book_is_replaced`: new fingerprint stored; in `replaced`.
- `test_deleted_book_is_removed`: no longer stored; `removed == ("Old",)`.
- `test_removals_happen_before_any_book_is_read`: `progress[0] == "Removing Old…"`.
- `test_book_without_text_is_reported_and_not_stored`: in `without_text`, the reason is the error's message, `previous_version_kept is False`, nothing stored.
- `test_unreadable_book_is_reported_and_the_run_continues`: the first book raises `UnreadableBookError`; the second is in `added`.
- `test_failed_replacement_keeps_the_previous_version`: the old fingerprint is still stored, `previous_version_kept is True`, `remove_book` not called.
- `test_renamed_book_is_removed_and_added`
- `test_empty_folder_removes_every_book`: `ingest_library([], …)` removes both stored books; `library_book_count == 0`.
- `test_other_errors_stop_the_run`: a `RuntimeError` from `chunk_book` propagates.
- `test_progress_names_each_step`:
  `["Reading DDIA…", "Embedding DDIA (2 chunks)…"]` for one new book, and nothing for a skipped one.
- `test_library_book_count_is_read_from_the_store_after_the_run`
- `test_incomplete_book_in_the_folder_is_ingested_again_as_replaced`
- `test_incomplete_book_that_now_fails_is_removed`: `remove_book("DDIA")` called, `previous_version_kept is False`.
- `test_incomplete_book_whose_file_is_gone_is_removed`: in `removed`.
- `test_rejected_count_counts_books_not_added`

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/library/test_ingestion.py --no-cov`
Expected: FAIL. `archon.library.ingestion` does not exist.

- [ ] **Step 3: Implement** `ingestion.py`. One headline function reads as the steps above, with each step in a named helper under it. The report's tuples are built from lists collected during the run.

- [ ] **Step 4: Run** `uv run pytest -m "not integration"` and `uv run lint-imports`. Expected: PASS, with the library layers contract KEPT and `ingestion.py` at 100%.

- [ ] **Step 5: Review, gate, commit**: `feat(library): ingest the library from the books folder`.

---

### Task 4: The `archon-ingest` command

**Files:**
- Create: `src/archon/ingest.py`, `tests/test_ingest.py`
- Modify: `pyproject.toml` (`[project.scripts]`), `Makefile`

**Interfaces:**
- Consumes: `get_settings`, `find_books` and its errors, `TextEmbedder`, `LibraryStore` and its errors (Task 2), `BookChunker`, `ingest_library`, `IngestionReport` (Task 3).
- Produces:
  - `main() -> None`, which ends with `sys.exit(0 | 1 | 2)`.
  - `format_report(report: IngestionReport, books_dir: Path) -> str`.
  - `pyproject.toml`: `[project.scripts] archon-ingest = "archon.ingest:main"`.
  - `Makefile`: `ingest: ## Index the books in the books folder` → `uv run archon-ingest`, plus `.PHONY`.
- `main` follows the spec's "Order of the run": `find_books` → `TextEmbedder` → `LibraryStore.connect(settings.qdrant_url, settings.collection_name, embedder.dimension, settings.embedding_model)` + `ensure_collection()` → `BookChunker(settings.embedding_model, settings.chunk_max_tokens, settings.model_device)` → `ingest_library(..., chunk_book=chunker.chunk_book, report_progress=<write a line to stdout, flushed>)` → write `format_report(...)` → exit 2 if `report.rejected_count` else 0.
- Report text (the spec's "The report"). Spacing and alignment are the builder's; these strings are fixed:
  - `Ingestion report — {books_found} books found in {books_dir}`
  - Headings, each with its count, leaving out any heading with no books:
    - `Added (n)`
    - `Replaced, the file changed (n)`
    - `Unchanged, skipped (n)`
    - `Removed, the file is gone from the folder (n)`
    - `Not added: no text layer (n)`
    - `Not added: the PDF could not be read (n)`
  - Book lines:
    - `✓ <title>` with `<n> chunks` on the same line
    - `· <title>` for a skipped book
    - `− <title>` for a removed one
    - `✗ <title> — <reason>` for a book not added. A no-text line also says `run OCR on it, then ingest again`.
    - Under a rejected book whose previous version was kept: `The previous version is still searchable.`
  - Closing lines:
    - `Library now holds <n> books.`
    - Then either `All books accepted.` or `Finished with <n> problem(s): <n> book(s) were not added.` The singular is used for 1.

- [ ] **Step 1: Write the failing tests**

In `tests/test_ingest.py`:
- `format_report` tests build an `IngestionReport` by hand.
- `main` tests monkeypatch `archon.ingest.find_books`, `TextEmbedder`, `LibraryStore`, `BookChunker` and `ingest_library` with stubs. Settings come from `monkeypatch.setenv("ARCHON_BOOKS_DIR", ...)`; `tests/conftest.py` already clears the settings cache.
- They read output with `capsys` and the exit status with `pytest.raises(SystemExit)`.

The tests:
- `test_format_report_lists_titles_under_each_heading`: the spec's example. Every heading and its count, each title on its own line with its mark, the chunk counts, the reasons, the OCR advice, the "previous version" note and both closing lines.
- `test_format_report_leaves_out_empty_headings`
- `test_format_report_says_all_accepted_when_nothing_failed`
- `test_format_report_uses_the_singular_for_one_problem`
- `test_main_prints_progress_and_report`: the stub `ingest_library` calls `report_progress("Reading DDIA…")`. Standard output holds that line, then the report. Exit 0.
- `test_main_exits_2_when_a_book_was_not_added`
- `test_main_exits_1_with_one_line_when_the_folder_is_missing`: the real `find_books` on a missing folder. Standard error is one line starting `archon-ingest: `, and the embedder is never built.
- `test_main_exits_1_with_one_line_when_a_book_file_cannot_be_read`: the stub raises `PermissionError`.
- `test_main_exits_1_when_qdrant_is_unreachable`: the stub's `ensure_collection` raises `LibraryUnreachableError`. One line on standard error.
- `test_main_exits_1_when_the_collection_does_not_match`

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_ingest.py --no-cov`
Expected: FAIL. `archon.ingest` does not exist.

- [ ] **Step 3: Implement** `ingest.py`, the script entry and the Makefile target. Then run `uv sync` so the `archon-ingest` script is installed.

- [ ] **Step 4: Run** `uv run pytest -m "not integration"`, `uv run lint-imports` and `uv run archon-ingest --help || true` (there is no argument parsing, so this only shows the script resolves). Expected: tests PASS, contracts KEPT.

- [ ] **Step 5: Manual check (needs Qdrant, `docker compose up -d qdrant`):**
  1. Put one real book in `data/books/` and run `uv run archon-ingest`. Expected: `Reading…` and `Embedding…` lines, the book under *Added*, exit 0.
  2. Run it again. Expected: the book under *Unchanged, skipped*, exit 0, done in seconds.
  3. Move the file out and run again. Expected: the book under *Removed*. Then put the file back.

  This step needs the owner's books, so if no book is available, ledger it as not done and tell the owner.

- [ ] **Step 6: Review, gate, commit**: `feat: archon-ingest command with a full per-book report`.

---

### Task 5: Sync the docs, commit the spec and plan

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md`, `docs/superpowers/specs/2026-12-11-archon-rag-design.md`, `README.md`
- Add: this plan and its spec

- [ ] **Step 1:** Parent plan, Task 8.
  - Replace the body with "Done by this plan (spec: …)", as Tasks 4–7 do.
  - Record the interfaces as built: `IngestionReport`'s fields, `report_progress`, the exit statuses, `UnreadablePdfError`, `LibraryUnreachableError` and `stored_titles`.
  - Record automatic removal and incomplete-book cleanup.
  - Update the File Structure line for `ingestion.py`.
- [ ] **Step 2:** Parent design, "Ingestion".
  - After step 2, add the step "remove every stored book whose file is gone from the folder, and any book left incomplete by an interrupted run whose file is gone".
  - Add a line saying the run ends with a per-book report, and an exit status that says whether every book was accepted.
- [ ] **Step 3:** `README.md`.
  - Explain how to run ingestion (`make ingest` or `uv run archon-ingest`) and what the report's headings and exit statuses mean.
  - Add the GPU tip: `ARCHON_MODEL_DEVICE=cuda uv run archon-ingest` while Ollama is idle.
- [ ] **Step 4:** Run `git add` on the docs, the spec and this plan, then `make check`, then `git commit -m "docs: ingestion spec and plan; sync parent plan, design and README"`.

---

## Execution notes

- Tasks 1 and 2 are independent of each other. Task 3 needs Task 2's `stored_titles`, and Task 4 needs Tasks 2 and 3.
- After Task 5: whole-branch review, then the branch flow (PR, CI, merge on GitHub, pull `main`, delete the branch). Merging waits for the owner's go-ahead.
