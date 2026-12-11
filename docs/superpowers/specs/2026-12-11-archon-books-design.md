# Archon books and fingerprints — design (plan Task 2)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Ingestion", steps 1–2). Plan task: `docs/superpowers/plans/2026-12-11-archon-rag.md`,
"Task 2: Books and fingerprints". Vocabulary: `CONTEXT.md` (**Book**,
**Library**, **Fingerprint**). The parent design and plan still apply. This
document narrows them for the first module of `library/`.

## Intent

Ingestion starts by asking which books are on disk and whether each one
changed. `library/books.py` answers that and nothing else: it finds the PDFs in
the books folder, gives each one a title, and fingerprints its content. Every
later decision depends on these answers being exactly right:

- skip a book (unchanged fingerprint);
- replace a book (changed fingerprint);
- add a book (new title);
- remove a book (indexed title no longer on disk).

A wrong title or a missed file means a book is re-ingested, duplicated, or
deleted from the library.

Done means: `find_books(books_dir)` returns one `BookFile` per PDF, sorted for
display, each with a stable title and a content fingerprint. Anything that
would make the ingestion run do something destructive by mistake makes it stop
with a readable error.

## Goals

- `BookFile`, `find_books()` and `fingerprint()` in `src/archon/library/books.py`.
- Titles a person recognises, taken from file names the owner controls.
- A fingerprint that changes when and only when the file's bytes change.
- The first import contract inside `library/` (the layers contract from the
  plan's "Import contracts", Task 2).

## Non-goals

- Reading PDF metadata or opening the PDF at all. Titles from PDF metadata are
  unreliable (empty, "Untitled", "Microsoft Word - draft3.doc"). Checking that a
  file really is a PDF is Docling's job in Task 4, and Task 8 reports failures.
- Comparing against what is already indexed. That is Task 8 (`ingest_library`).
- Watching the folder for changes. Ingestion runs on demand.

## Anti-goals (a failure even if it works)

- A missing or mistyped books folder looks like an empty library. Task 8
  removes every indexed book that is not on disk, so this would wipe the
  library.
- Two files silently share one title, so one book overwrites the other in
  the store.
- A book is re-ingested when only its modification time changed, for example
  after a copy or a `git checkout` of a fixture.
- `books.py` imports anything from Archon or any outside library. It is the
  bottom of `library/` and uses only the standard library.

## Interface

```python
@dataclass(frozen=True)
class BookFile:
    title: str
    path: Path
    fingerprint: str  # SHA-256 of the file's bytes, lowercase hex (64 chars)

def find_books(books_dir: Path) -> list[BookFile]: ...
def fingerprint(path: Path) -> str: ...
def book_title(path: Path) -> str: ...
```

`book_title` is public because Task 8's report and the tests name books by
title, and the rule must live in one place.

## Rules

**Which files are books**

- Regular files directly inside `books_dir` whose suffix is `.pdf` in any case
  (`.pdf`, `.PDF`, `.Pdf`). Symlinks to such files count.
- A broken symlink named `*.pdf` is kept, so hashing it raises
  `FileNotFoundError` instead of the book silently vanishing (Task 8 would
  remove it). Pipes, sockets and devices are skipped: opening a pipe blocks
  forever.
- Not searched recursively (my call). Fewer than 10 books live in one folder,
  and recursion would turn backup or `old/` folders into duplicate books.
- Hidden files (name starting with `.`) are skipped. These are editor lock files
  and macOS `._` resource forks, not books.
- `data/books/.gitkeep` is skipped by the suffix rule.

**Title**

- The file stem, with each `_` and `-` replaced by a space. Runs of whitespace
  are collapsed to one space, and the result is trimmed. Case is kept as
  written. The name is normalized to Unicode NFC first: macOS and some sync
  tools store the same name decomposed (NFD), which would otherwise look like a
  new title and re-ingest the book.
- Examples:
  - `designing_data-intensive.pdf` → `designing data intensive`
  - `Release It! 2nd ed.PDF` → `Release It! 2nd ed`
  - `  Site__Reliability--Engineering .pdf` → `Site Reliability Engineering`
- A stem that is empty after this (`-.pdf`, `_ _.pdf`) raises
  `EmptyBookTitleError` naming the file. A book with no title cannot be cited.
- Renaming a file renames the book. Task 8 then removes the old title and adds
  the new one, which re-ingests it. That is accepted: renames are rare and the
  owner controls them.

**Title collisions**

Two files with the same title, for example `a_b.pdf` and `a-b.pdf`, raise
`DuplicateBookTitleError`. Its message names the title and both file names. The
owner renames one. Titles that differ only in case (`DDIA.pdf`, `ddia.pdf`) also
collide, so a reader never sees two "different" books with the same name. Store
filters and citations compare titles exactly, so this rule is what keeps them
unambiguous.

**Missing folder**

- `books_dir` does not exist, or is not a directory: raise `BooksFolderNotFoundError`,
  naming the resolved absolute path and the setting `ARCHON_BOOKS_DIR`.
- An existing empty folder returns `[]`. That is a real, if unusual, state.
- This departs from the plan's `test_missing_books_dir_returns_empty_list`; see
  "Departures".

**Order**

Sorted by `title.casefold()`, so `designing data intensive` comes before
`Notes`. The plan's example expected a case-sensitive sort, which puts
upper-case titles first. A reader expects alphabetical order.

**Fingerprint**

- SHA-256 over the file's bytes. Use `hashlib.file_digest(file, "sha256")`,
  which streams the file in blocks, so a 50 MB PDF is never held in memory at
  once. Returns `.hexdigest()`.
- Content only: the name, path and modification time do not change it.
- I/O errors (permission denied, file vanished between listing and hashing)
  propagate as `OSError` with the path. Task 8 decides how to report them.
  `books.py` never swallows them.

**Errors**

All three errors live in `books.py`:

- `BooksFolderNotFoundError(FileNotFoundError)`
- `DuplicateBookTitleError(ValueError)`
- `EmptyBookTitleError(ValueError)`

Task 8 catches them by class: a vanished book file also raises
`FileNotFoundError`, so `except FileNotFoundError` would not tell the two apart.

Each has a message a person can act on without reading code.

## Tests (`tests/library/test_books.py`)

Fixture files are tiny byte strings written to `tmp_path`, never real PDFs or
book text.

| Test | Checks |
|---|---|
| `test_find_books_lists_only_pdfs_sorted_by_title` | `.txt`, `.gitkeep`, a subfolder with a PDF and a hidden `.~lock.x.pdf` are ignored. `Notes.PDF` and `designing_data-intensive.pdf` give `["designing data intensive", "Notes"]` |
| `test_book_title_cleans_the_file_name` | The three title examples above (parametrized) |
| `test_empty_title_is_rejected` | `-.pdf` raises `ValueError`, and the message names the file |
| `test_titles_that_collide_are_rejected` | `a_b.pdf` + `a-b.pdf` raise `DuplicateBookTitleError`, and the message names the title and both files |
| `test_titles_differing_only_in_case_collide` | `DDIA.pdf` + `ddia.pdf` raise `DuplicateBookTitleError` |
| `test_missing_books_folder_is_an_error` | A non-existent path raises `BooksFolderNotFoundError`, and the message contains `ARCHON_BOOKS_DIR` |
| `test_books_path_that_is_a_file_is_an_error` | Same error when `books_dir` is a file |
| `test_empty_books_folder_has_no_books` | An existing empty folder → `[]` |
| `test_fingerprint_is_sha256_of_content` | Equals `hashlib.sha256(data).hexdigest()` for known bytes |
| `test_fingerprint_changes_when_content_changes` | Rewriting one byte changes it |
| `test_fingerprint_ignores_name_and_modification_time` | A copy under another name with a different mtime has the same fingerprint |
| `test_find_books_fingerprints_each_book` | Each `BookFile.fingerprint` equals `fingerprint(path)` |

## Changes outside `books.py`

- `src/archon/library/__init__.py` (empty).
- `pyproject.toml`: append the plan's Task 2 layers contract for
  `archon.library`. All its layers are optional, so it passes with only
  `books` present.

## Departures from the plan's Task 2 (my calls; the owner may override)

1. **A missing folder is an error, not an empty list.** The plan's test
   expected `[]`. Combined with Task 8's "remove what's not on disk", an empty
   list from a mistyped `ARCHON_BOOKS_DIR` would wipe the library.
2. **Alphabetical order ignoring case**, instead of the plan's case-sensitive
   example.
3. **Title collisions and empty titles are errors.** The plan didn't cover
   them.
4. **Hidden files are skipped, and the folder isn't searched recursively.**
   The plan didn't say.
5. **`fpdf2` and `make_pdf` move to Task 3.** No Task 2 test opens a PDF;
   Task 3's `read_outline` test is the first user. This undoes the line added
   to Task 2 in the settings change.
6. **`hashlib.file_digest`** instead of a hand-written loop over 1 MiB blocks.
   It does the same streaming in one standard-library call.

If the owner accepts these, the plan's Task 2 and Task 3 text changes in the
same branch.

## Gate

Done on `feat/books` when the plan's gate passes (`make check`; coverage at
least 80%, `books.py` fully covered) and `lint-imports` shows the new library
contract KEPT.
