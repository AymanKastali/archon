# Archon ingestion — design (plan Task 8)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Ingestion"; "Code architecture"; "GPU memory budget"). Plan task:
`docs/superpowers/plans/2026-12-11-archon-rag.md`, "Task 8: Ingestion
command". Parts it wires together: the books, chunking, embedder and store
specs (`docs/superpowers/specs/2026-12-1{1,2}-archon-*-design.md`).
Vocabulary: `CONTEXT.md` (**Book**, **Library**, **Ingestion**,
**Fingerprint**, **Chunk**). The parent design and plan still apply; this
document narrows them and records where it departs from them.

## Intent

The owner drops PDFs into `data/books/`, removes some, replaces others, then
runs one command. Afterwards the library matches the folder, and a report
says, book by book, what was done and what was not accepted, so the owner
knows exactly what can be cited and what needs fixing.

Done means: `uv run archon-ingest` (or `make ingest`) brings the library in
line with the folder, logs its progress while it works, ends with a full
report, and its exit status says whether every book was accepted.

## Goals

- `library/ingestion.py`: the run's logic (decide per book, chunk, embed,
  store, remove), with no printing of its own and no `Settings`.
- `ingest.py`: the entry point. It reads settings, builds the parts, runs
  ingestion and prints the report. It owns the report's wording;
  `ingestion.py` logs its own progress as log events (see the logging spec,
  `2026-12-12-archon-logging-design.md`, which replaced the earlier
  `report_progress` callback).
- A rerun on an unchanged folder skips every book without parsing it.
- One bad book never stops the run.
- Every book in the folder or in the library appears in the report exactly
  once, under one heading.

## Non-goals

- OCR for scanned PDFs (parent design: text PDFs only). They are reported.
- Parallel parsing or embedding of several books at once.
- A dry-run mode, or asking before removing a book.
- Watching the folder; the owner runs the command.
- Per-book or total timings in the report. They appear in the log events
  instead.

## Owner's decisions

- **A bad book is reported, not fatal.** The run carries on with the other
  books. The report lists each book not added, with the reason and what to
  do. Any such book makes the command exit with status 2 (see "Errors").
- **The report lists titles under each heading**, not only totals.
- **Removal is automatic.** A book indexed in the library whose file is gone
  from the folder is removed from the library on the next run and listed
  under *Removed*. The folder is the single truth for what is in the
  library. Cost accepted: a book moved out by mistake must be parsed and
  embedded again when it comes back.

## The report

Printed to standard output at the end of every run that got started. The
exact layout is the builder's; the content is fixed:

```
Ingestion report — 11 books found in data/books/

Added (2)
  ✓ Designing Data-Intensive Applications   612 chunks
  ✓ Database Internals                      388 chunks
Replaced, the file changed (1)
  ✓ Kafka: The Definitive Guide             415 chunks
Unchanged, skipped (5)
  · Release It!
  · Clean Architecture
  · …
Removed, the file is gone from the folder (1)
  − Building Microservices
Not added: no text layer (1)
  ✗ Scanned Networking Notes — run OCR on it, then ingest again
Not added: the PDF could not be read (1)
  ✗ Old Patterns — <the error's message>
    The previous version is still searchable.

Library now holds 9 books.
Finished with 2 problems: 2 books were not added.
```

- A heading with no books is left out.
- **✓** means the book is in the library and searchable; **✗** means it was
  not added; the line says why and what to do.
- When a book that was already indexed fails (its file changed and the new
  file is unreadable or has no text), nothing is replaced. Its old chunks
  stay, and the report says so under the book: "The previous version is
  still searchable."
- The book count in the last lines comes from the store after the run
  (`len(store.indexed_books())`), not from arithmetic.
- The last line is either `All books accepted.` or `Finished with N
  problem(s): N book(s) were not added.`

### Progress while it runs

One line per step that takes time, printed as it starts, so a long run
never looks stuck:

```
Removing Building Microservices…
Reading Database Internals…
Embedding Database Internals (388 chunks)…
```

Skipped books print nothing. *(My call: the plan had only the embedding
line, but Docling's parsing is the slow part for a large book.)*

## Interface

`src/archon/library/ingestion.py` (top layer of `library/`, already listed
in the library layers contract as `(ingestion)`):

```python
@dataclass(frozen=True)
class IngestedBook:
    title: str
    chunk_count: int

@dataclass(frozen=True)
class NotAddedBook:
    title: str
    reason: str                    # the error's message
    previous_version_kept: bool    # an older version is still in the library

@dataclass(frozen=True)
class IngestionReport:
    books_found: int
    added: tuple[IngestedBook, ...]
    replaced: tuple[IngestedBook, ...]
    skipped: tuple[str, ...]
    removed: tuple[str, ...]
    without_text: tuple[NotAddedBook, ...]
    unreadable: tuple[NotAddedBook, ...]
    library_book_count: int

    @property
    def not_added_count(self) -> int: ...   # len(without_text) + len(unreadable)

def ingest_library(
    books: Sequence[BookFile],
    store: LibraryStore,
    embedder: TextEmbedder,
    chunk_book: Callable[[BookFile], list[Chunk]],
) -> IngestionReport: ...  # logs its progress; see the logging spec
```

Departures from the plan's interface, all *my call*:

- The plan's `IngestionReport` held five `list[str]`. The owner wants chunk
  counts, reasons and the "previous version kept" note, so added and
  replaced books carry their chunk count and rejected books carry their
  reason. Tuples, because the report is a frozen value.
- `empty` becomes `without_text` (it names the cause, as
  `BookWithoutTextError` does) and the plan's "damaged" case is
  `unreadable` (as `UnreadableBookError`).
- Ingestion logs its progress through `archon.logs` (the logging spec
  replaced the first version's `report_progress` callback); `library/`
  still prints nothing.
- `chunk` is renamed `chunk_book`, the method it receives.

`src/archon/ingest.py` (layer 1):

```python
def main() -> None: ...                          # [project.scripts] archon-ingest
def format_report(report: IngestionReport, books_dir: Path) -> str: ...
```

`format_report` is a pure function so the wording is tested without running
anything. `pyproject.toml` gains `[project.scripts] archon-ingest =
"archon.ingest:main"`; the `Makefile` gains `ingest: ## Index the books in
the books folder` running `uv run archon-ingest`.

## Decisions

All *my call* unless marked otherwise.

### Order of the run

1. `find_books(settings.books_dir)`. It fails fast, before any model loads,
   on a missing folder, two files with the same title, or a file name that
   leaves no title.
2. `TextEmbedder(settings.embedding_model, settings.model_device)`.
3. `LibraryStore.connect(...)` and `ensure_collection()`.
4. `BookChunker(settings.embedding_model, settings.chunk_max_tokens,
   settings.model_device)`: one per run, so Docling's models load once.
5. `ingest_library(...)`, then the report.

Inside `ingest_library`:

1. `indexed = store.indexed_books()` (title → fingerprint of each complete
   book) and `stored = store.stored_titles()`.
2. **Removals first:** each stored title (complete or not) with no book in
   `books` is removed (`store.remove_book`). They are fast, and the library stops
   offering a deleted book as early as possible.
3. **Then each book, in the order given** (`find_books` order):
   - fingerprint equals `indexed[title]` → skipped; not parsed.
   - otherwise `chunk_book(book)`, `embedder.embed_chunks` on each chunk's
     `contextualized_text`, then `store.replace_book(title, fingerprint,
     chunks, vectors)` → *added* if the title was not indexed, *replaced* if
     it was.
   - `BookWithoutTextError` → `without_text`; `UnreadableBookError` →
     `unreadable`. Nothing is stored; `previous_version_kept` is true when
     the title was indexed and complete. An incomplete one is removed (see
     "Interruption and incomplete books").
4. `library_book_count = len(store.indexed_books())`.

Matching is by title, as everywhere in the store. A renamed file is therefore
a removal of the old title plus an addition under the new one.

### Errors

- **Only the two book errors are caught per book.** Anything else (a bug,
  Qdrant dying mid-run, running out of memory) stops the run with its
  traceback: catching everything would hide real faults behind a "damaged
  book" line. Books already stored by then stay stored; the next run skips
  them.
- **A Docling pipeline failure is an unreadable book.** Docling re-raises a
  stage that fails on a book (layout, assembly, reading order) as a
  `RuntimeError` naming only the pipeline; the chunker turns it, like
  `ConversionError`, into `UnreadableBookError` carrying the cause's
  message, so one such book cannot block every later one on every rerun.
  The try wraps only Docling's `convert` call, so no Archon bug is hidden;
  a machine fault inside it (the GPU running out of memory) is reported per
  book too, with its reason, and earlier versions stay searchable.
- **A PDF pdfium cannot open must count as unreadable.** Today
  `read_book_structure` lets pypdfium2's own error escape, and
  `chunk_book` calls it after Docling, so a file Docling reads but pdfium
  rejects would stop the whole run. `book_structure.py` raises
  `UnreadableBookError` for this, wrapping pypdfium2's error. The error
  moves to `books.py`, below both `book_structure` and `chunking` in the
  layers, so both raise the same error for the same idea.
  This needs a test with a PDF pdfium rejects.
- **Problems that stop the run before it starts** print one line to standard
  error, `archon-ingest: <message>`, with no traceback, and exit with status
  1:
  - `BooksFolderNotFoundError`, `DuplicateBookTitleError`,
    `EmptyBookTitleError` and any other `OSError` (from `find_books`);
  - `CollectionMismatchError` (from `ensure_collection`);
  - **new: `LibraryUnreachableError`** in `store.py`, raised by
    `ensure_collection` when the Qdrant server cannot be reached, with a
    message naming the URL and suggesting `docker compose up -d qdrant`.
    Only the store imports qdrant-client, so only it can recognize the
    client's connection error; the entry point catches the store's own
    error.
  A model that fails to download is not caught: the library's own error is
  clearer than anything Archon would add.
- **Exit status:** 0 when every book was accepted; 1 when the run did not
  finish (it could not start, or it crashed); 2 when the run finished but at
  least one book was not added. A crash exits with 1 through Python's own
  uncaught-exception handling, so a script can always tell "some books were
  rejected" (2) from "the run broke" (1). Ctrl+C also exits 1, with one line
  saying a rerun finishes the job (an unfinished book is read again).
- **Arguments:** the command takes none. `--help` describes it without
  touching the library; any other argument is one line on standard error,
  exit 1, before any book is touched.
- **A file `find_books` cannot read** (a broken symlink, no read permission)
  is a "could not start" problem: the `OSError` from `find_books` is caught
  there, printed as one line, exit 1. The try block wraps only that call, so
  an `OSError` anywhere else still shows its traceback.

### Interruption and incomplete books

`replace_book` stores a book's chunk count on every chunk, and
`indexed_books` counts only books whose chunks are all stored. A run stopped
mid-book (Ctrl+C, a crash) leaves that book *incomplete*: some of its chunks
are stored, and search can still return them. `replace_book` deletes the old
version before uploading, so a stopped replacement leaves only part of the
book until the next run finishes it. That window is accepted.

Every run cleans incomplete books up, so the folder stays the single truth:

- **New store method** `stored_titles() -> set[str]`: every title with at
  least one stored chunk, complete or not (the same facet `indexed_books`
  reads, without the completeness check).
- An incomplete title whose file is in the folder is ingested again. It is
  reported as *replaced*, since chunks of it were stored. If it now fails, its
  partial chunks are removed (`previous_version_kept` is false): a partial
  book is never left searchable.
- An incomplete title whose file is gone is removed and listed under
  *Removed*, like any other book whose file is gone.

So in `ingest_library`, step 1 reads both `indexed_books()` and
`stored_titles()`. Removals cover every stored title with no book in
`books`, and *added* versus *replaced* is decided by `stored_titles()`.
Skipping still needs a complete book with the same fingerprint.

### An empty folder

A folder that exists but holds no PDFs removes every book from the library,
as automatic removal says. The report shows each removal, so this is never
silent. A missing folder is an error (above) and removes nothing.

### Device

No new setting. Ingestion uses `model_device` like the rest. To ingest on
the GPU while Ollama is idle, the owner runs
`ARCHON_MODEL_DEVICE=cuda uv run archon-ingest`; the README says so.

## Import contracts

No new contracts. `(ingestion)` is already the top of the library layers,
and `(ingest)` is already in the entry-point layer. Both become real modules
with this task, and the contracts must still pass.

## Testing

Test-first, per `CLAUDE.md`.

**`tests/library/test_ingestion.py`**, with the shared `fake_embedder`, an
in-memory fake store (same methods as `LibraryStore`: `indexed_books`,
`stored_titles`, `replace_book`, `remove_book`; it can hold an incomplete
book; it records calls), a fake `chunk_book` that
returns chunks or raises per title, and a list that collects progress lines:

- `test_new_book_is_added`: stored with its fingerprint; reported with its
  chunk count.
- `test_unchanged_book_is_skipped_without_chunking`: `chunk_book` never
  called for it.
- `test_changed_book_is_replaced`
- `test_deleted_book_is_removed` (parent plan Review Focus 5)
- `test_removals_happen_before_any_book_is_read`
- `test_book_without_text_is_reported_and_not_stored`
- `test_unreadable_book_is_reported_and_the_run_continues`: a later book is
  still added.
- `test_failed_replacement_keeps_the_previous_version`: changed fingerprint,
  `chunk_book` raises; the old chunks are not removed and
  `previous_version_kept` is true.
- `test_renamed_book_is_removed_and_added`
- `test_empty_folder_removes_every_book`
- `test_other_errors_stop_the_run`: a `RuntimeError` from `chunk_book`
  propagates.
- `test_progress_names_each_step`: reading, embedding (with the chunk count)
  and removing lines, and none for a skipped book.
- `test_library_book_count_is_read_from_the_store_after_the_run`
- `test_incomplete_book_in_the_folder_is_ingested_again_as_replaced`
- `test_incomplete_book_that_now_fails_is_removed`
- `test_incomplete_book_whose_file_is_gone_is_removed`

**`tests/library/test_chunking.py` / `test_book_structure.py`:**
`test_pdf_pdfium_cannot_open_is_unreadable` (exact placement and how the bad
PDF is made are the builder's).

**`tests/library/test_store.py`:**
`test_unreachable_server_raises_library_unreachable` (a URL on a closed
port; no running Qdrant needed), and a `qdrant` integration test
`test_stored_titles_include_incomplete_books` (a book with one chunk
deleted is in `stored_titles()` but not in `indexed_books()`).

**`tests/test_ingest.py`**, with the parts monkeypatched:

- `test_format_report_lists_titles_under_each_heading`: the example above,
  heading by heading, including the chunk counts, the reasons and the
  "previous version" note; empty headings left out.
- `test_format_report_says_all_accepted_when_nothing_failed`
- `test_main_prints_progress_and_report` (the plan's `test_main_prints_report`)
- `test_main_exits_2_when_a_book_was_not_added`
- `test_main_exits_1_with_one_line_when_the_folder_is_missing`
- `test_main_exits_1_with_one_line_when_a_book_file_cannot_be_read`
- `test_main_exits_1_when_qdrant_is_unreachable`

**Manual check (plan):** one real book in `data/books/`, run `uv run
archon-ingest` twice; the second run reports it skipped. Then delete the
file and run again: reported removed.

## Review Focus

1. A PDF that Docling reads but pdfium rejects (or the reverse): reported
   unreadable, run continues.
2. A changed book that now fails: old version still searchable, and the
   report says so.
3. An empty but existing folder: every book removed, each one listed.
4. Qdrant down at start: one line on standard error, exit 1, no traceback.
5. A run killed mid-book: the next run redoes that book and skips the rest;
   if its file is gone by then, its partial chunks are removed.

## Left to the builder

- The report's exact spacing and alignment, and how long title lists wrap.
- The exact qdrant-client exception(s) that mean "unreachable" (check the
  installed version's docs), and the new error's name in `book_structure.py`.
- How the fake store and fake `chunk_book` are built; whether they move to
  `tests/conftest.py` (only if a later task needs them).
- Docstring wording.

## Docs to sync in the same change

- Parent plan, Task 8: point to this spec and its plan, as Tasks 4–7 do;
  record the report shape, automatic removal, the exit statuses and the
  new errors.
- Parent design, "Ingestion": add the step "remove books whose file is gone
  from the folder" and the report.
- `README.md`: how to run ingestion (`make ingest`), what the report means,
  and the GPU tip.
- `CONTEXT.md`: no new terms expected; add one only if the builder needs it.
