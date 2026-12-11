# Archon Books Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `archon.library.books`: find the book PDFs in the books folder, give each a title, and fingerprint its content, stopping with a readable error on anything that could make ingestion delete or overwrite a book by mistake.

**Architecture:** `books.py` is the bottom of `library/` and uses only the standard library. It answers "which books are on disk, and what is each one's content fingerprint"; comparing with the index is Task 8's job. A new import-linter layers contract for `archon.library` arrives with it.

**Tech Stack:** Python 3.14 standard library (`dataclasses`, `hashlib`, `pathlib`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-archon-books-design.md`. It narrows the parent design `docs/superpowers/specs/2026-12-11-archon-rag-design.md` ("Ingestion", steps 1–2) and the parent plan's Task 2 in `docs/superpowers/plans/2026-12-11-archon-rag.md`. Read the books spec and `CONTEXT.md` (**Book**, **Library**, **Fingerprint**) first.

## Global Constraints

- **Standard library only:** `books.py` imports nothing from `archon` and no third-party package.
- **No new dependencies.** `fpdf2` and `make_pdf` move to the parent plan's Task 3.
- **Python 3.14 syntax**, no `from __future__ import annotations`.
- **Fixtures:** tiny byte strings written to `tmp_path`, never real PDFs or book text.
- **Clean code:** load the `clean-code` skill before writing `src/`. Names come from `CONTEXT.md`.
- **Review before commit:** run the `clean-code-reviewer` agent on the uncommitted change, fix what it finds, then commit.
- **Gate:** `make check` (every hook, including unit tests with coverage ≥ 80%) and `uv run lint-imports` with every contract KEPT.
- **Branch:** `feat/books`, already created from `main`.

## Review Focus

1. **A broken symlink named `x.pdf`** (its target moved) must not be silently dropped, because Task 8 would then delete that book. Ruling (spec silent): an entry is a candidate when its suffix is `.pdf`, it is not hidden and it is not a directory; hashing a broken symlink then raises `FileNotFoundError` naming the path (Task 1, `test_broken_symlink_is_not_silently_skipped`).
2. **A directory named `old.pdf`** is not a book and must not crash hashing (Task 1, `test_folder_named_like_a_pdf_is_ignored`).
3. **A relative `ARCHON_BOOKS_DIR`** that is missing: the error shows the resolved absolute path, so the owner sees which working directory it was resolved against (Task 1, `test_missing_books_folder_is_an_error` asserts the absolute path).
4. **A symlink to a real PDF** counts as a book, with the target's content fingerprint (Task 1, `test_symlink_to_a_pdf_is_a_book`).
5. **A file named only `.pdf`** is hidden and skipped, not an empty-title error (Task 1, folded into `test_find_books_lists_only_pdfs_sorted_by_title`).

---

## File Structure

```
src/archon/library/__init__.py   empty package marker                          (Task 1)
src/archon/library/books.py      BookFile, find_books, book_title, fingerprint,
                                 BooksFolderNotFoundError, DuplicateBookTitleError (Task 1)
tests/library/test_books.py      the spec's 12 tests + Review Focus tests       (Task 1)
pyproject.toml                   archon.library layers contract                 (Task 1)
docs/superpowers/plans/2026-12-11-archon-rag.md   sync Task 2 and Task 3         (Task 2)
```

---

### Task 1: Books module

**Files:**
- Create: `src/archon/library/__init__.py` (empty), `src/archon/library/books.py`, `tests/library/test_books.py`
- Modify: `pyproject.toml` (append the library contract after the existing one)

**Interfaces:**
- Consumes: nothing.
- Produces (Task 8 and the tests rely on these names):
  - `@dataclass(frozen=True) class BookFile: title: str; path: Path; fingerprint: str`
  - `find_books(books_dir: Path) -> list[BookFile]`
  - `book_title(path: Path) -> str`
  - `fingerprint(path: Path) -> str` — lowercase SHA-256 hex, 64 characters
  - `class BooksFolderNotFoundError(FileNotFoundError)`
  - `class DuplicateBookTitleError(ValueError)`
  - `class EmptyBookTitleError(ValueError)`

- [ ] **Step 1: Write the failing tests** in `tests/library/test_books.py`

A small helper in the test file, `write_file(folder: Path, name: str, content: bytes = b"%PDF-1.7 tiny") -> Path`, writes one fixture. Tests and their assertions:

```python
def test_find_books_lists_only_pdfs_sorted_by_title(tmp_path):
    # ignored: notes.txt, .gitkeep, .~lock.x.pdf, .pdf, old/inside.pdf
    # books:   Notes.PDF, designing_data-intensive.pdf
    assert [book.title for book in find_books(tmp_path)] == ["designing data intensive", "Notes"]

@pytest.mark.parametrize(("file_name", "title"), [
    ("designing_data-intensive.pdf", "designing data intensive"),
    ("Release It! 2nd ed.PDF", "Release It! 2nd ed"),
    ("  Site__Reliability--Engineering .pdf", "Site Reliability Engineering"),
])
def test_book_title_cleans_the_file_name(file_name, title):
    assert book_title(Path(file_name)) == title

def test_empty_title_is_rejected():            # "-.pdf" -> ValueError, message contains "-.pdf"
def test_titles_that_collide_are_rejected():   # a_b.pdf + a-b.pdf -> DuplicateBookTitleError;
                                               # message contains "a b", "a_b.pdf", "a-b.pdf"
def test_titles_differing_only_in_case_collide():  # DDIA.pdf + ddia.pdf -> DuplicateBookTitleError
def test_missing_books_folder_is_an_error(tmp_path, monkeypatch):
    # monkeypatch.chdir(tmp_path); find_books(Path("missing")) raises BooksFolderNotFoundError;
    # message contains str(tmp_path / "missing") and "ARCHON_BOOKS_DIR"
def test_books_path_that_is_a_file_is_an_error():  # books_dir is a file -> BooksFolderNotFoundError
def test_empty_books_folder_has_no_books():        # find_books(tmp_path) == []
def test_fingerprint_is_sha256_of_content():       # == hashlib.sha256(data).hexdigest()
def test_fingerprint_changes_when_content_changes():   # rewrite one byte -> different value
def test_fingerprint_ignores_name_and_modification_time():
    # copy under another name, os.utime the copy to (0, 0) -> same fingerprint
def test_find_books_fingerprints_each_book():      # each book.fingerprint == fingerprint(book.path)
def test_folder_named_like_a_pdf_is_ignored():     # tmp_path/"old.pdf" is a dir -> find_books == []
def test_symlink_to_a_pdf_is_a_book():
    # real.pdf elsewhere, link "linked.pdf" in the books folder -> one book "linked",
    # fingerprint == fingerprint(real file)
def test_broken_symlink_is_not_silently_skipped():
    # "gone.pdf" -> missing target; find_books raises FileNotFoundError
```

- [ ] **Step 2: Run** `uv run pytest tests/library/test_books.py -v --no-cov`. Expected: collection FAILS with `ModuleNotFoundError: No module named 'archon.library'`.

- [ ] **Step 3: Load the `clean-code` skill, then implement `src/archon/library/books.py`**

- `find_books`: raise `BooksFolderNotFoundError` unless `books_dir.is_dir()`. Message: `f"Books folder not found: {books_dir.resolve()}. Set ARCHON_BOOKS_DIR to the folder that holds your PDFs."`. Candidates: entries of `books_dir.iterdir()` whose `suffix.lower() == ".pdf"`, whose name does not start with `.`, and which are not directories. Build each `BookFile`, reject collisions, return sorted by `title.casefold()`.
- `book_title`: `" ".join(path.stem.replace("_", " ").replace("-", " ").split())`. An empty result raises `ValueError(f"{path.name}: the file name leaves no book title; rename the file")`.
- Collisions: key by `title.casefold()`; the second file with a taken key raises `DuplicateBookTitleError(f"Two files give the book title {title!r}: {first.name} and {second.name}; rename one")`.
- `fingerprint`: `with path.open("rb") as file: return hashlib.file_digest(file, "sha256").hexdigest()`. No `except`.

- [ ] **Step 4: Run** the Step 2 command. Expected: all PASS.

- [ ] **Step 5: Add the library contract** to `pyproject.toml`, after the existing contract:

```toml
[[tool.importlinter.contracts]]
name = "library: ingestion, store, chunking | embedder, locations, books"
type = "layers"
containers = ["archon.library"]
layers = ["(ingestion)", "(store)", "(chunking) | (embedder)", "(locations)", "(books)"]
```

Run `uv run lint-imports`. Expected: 2 contracts, both KEPT.

- [ ] **Step 6: Run the gate:** `make check`. Expected: every hook passes; `books.py` shows 100% in the coverage report.

- [ ] **Step 7: Review before committing.** Dispatch the `clean-code-reviewer` agent on the uncommitted change (`git diff` plus the new files). Fix every finding that holds up, rerun Step 6.

- [ ] **Step 8: Commit**

```bash
git add src/archon/library tests/library pyproject.toml
git commit -m "feat(library): find books and fingerprint them"
```

---

### Task 2: Sync the parent plan and commit the docs

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md`
- Add: the books spec and this plan

- [ ] **Step 1: Edit the parent plan.** These are the spec's Departures.
  - **Task 2:** replace its body with "Done by `docs/superpowers/plans/2026-12-11-archon-books.md`." Keep its Produces line, updated: `find_books` raises `BooksFolderNotFoundError` on a missing folder and `DuplicateBookTitleError` on colliding titles, sorts by `title.casefold()`, skips hidden files and is not recursive; `book_title(path)` is public; `fingerprint` uses `hashlib.file_digest`. Remove the `fpdf2` and `make_pdf` lines.
  - **Task 3, Files:** add "Run `uv add --group test fpdf2`; add the PDF builder to `tests/conftest.py`." Add to its Interfaces the `make_pdf(path: Path, pages: list[str], outline: list[tuple[int, str, int]] = ()) -> Path` line moved from Task 2.

- [ ] **Step 2: Run** `make check`. Expected: all green (docs are excluded from ruff; the markdown hooks pass).

- [ ] **Step 3: Review before committing.** Reread the diff against the spec's Departures 1–6; each one appears in the parent plan or in `books.py`.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/plans/2026-12-11-archon-rag.md docs/superpowers/specs/2026-12-11-archon-books-design.md docs/superpowers/plans/2026-12-11-archon-books.md
git commit -m "docs: books spec and plan; move fpdf2 to Task 3"
```
