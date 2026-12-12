# Archon Chunk Locations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every chunk a `Location` whose label shows the book's printed page numbers and the chapter and most specific section its bookmarks place it in, e.g. `DDIA — 5. Replication › Leaders and Followers, pp. 151–153`.

**Architecture:** `library/locations.py` is pure, standard-library-only logic. It holds the models (`OutlineEntry`, `BookStructure`, `Location`), the bookmark normalization (`build_outline`) and the locate rule (`locate`). `library/book_structure.py` is the pypdfium2 wrapper: it reads a PDF's bookmarks and page labels into a `BookStructure`. Splitting them keeps the UI, which reaches `Location` through `Reference`, from loading the PDF library.

**Tech Stack:** Python 3.14, pypdfium2 (already installed via Docling, now a direct dependency), fpdf2 (test group) for generated PDFs, pytest.

**Spec:** `docs/superpowers/specs/2026-12-12-archon-locations-design.md`. It narrows the parent plan's Task 3 (`docs/superpowers/plans/2026-12-11-archon-rag.md`) and the parent design's "Chunk locations". Read the spec and `CONTEXT.md` first.

## Global Constraints

- **`locations.py` imports only the standard library.** Only `book_structure.py` imports pypdfium2 (enforced by a protected contract).
- **Page positions** (1-based `int`) are used for all logic. **Printed page numbers** (`str`) are used only for display. A missing printed number becomes `str(position)`.
- **Label format:** `"{book} — {chapter} › {section}, p. {n}"`, or `pp. {a}–{b}` (en dash `–`) when the printed start and end differ. Missing parts are left out. The book separator is an em dash `—`, the heading separator `›`.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md`.
- **Fixtures:** generated PDFs with short placeholder text, never book text.
- **Clean code:** load the `clean-code` skill before writing `src/`.
- **Review before commit:** run the `clean-code-reviewer` agent on the uncommitted change, fix what holds up, then commit.
- **Gate:** `make check` (coverage ≥ 80%, both new modules at 100%) and `uv run lint-imports` with every contract KEPT.
- **Branch:** `feat/locations`, already created from `main`. The spec is uncommitted on it; Task 4 commits it.

## Review Focus

1. **A chapter named "Partitioning"** (DDIA chapter 6) with sections must not be dropped as a Part. The Part test is the whole word `part` at the start (Task 2, `test_build_outline_keeps_titles_that_only_start_with_part_letters`).
2. **Two short chapters on the same page:** a chunk on that page belongs to the later one (Task 1, `test_chapters_on_the_same_page_pick_the_later_one`).
3. **A page position beyond the stored labels** (Docling reports a page the label table doesn't cover) falls back to the position, not an `IndexError` (Task 1, `test_page_outside_the_label_table_falls_back_to_position`).
4. **Bookmark titles with line breaks or padding** (`" 5.\nReplication "`) show as `5. Replication` (Task 2, `test_build_outline_collapses_whitespace_in_titles`).
5. **A bookmark that points through a "go to" action**, common in publisher PDFs, still gets its page (Task 3, `test_bookmark_through_goto_action_is_resolved`).

---

## File Structure

```
src/archon/library/locations.py        OutlineEntry, BookStructure, Location, locate   (Task 1)
                                       Bookmark, build_outline                         (Task 2)
src/archon/library/book_structure.py   read_book_structure (pypdfium2 wrapper)         (Task 3)
tests/library/test_locations.py        pure tests                                      (Tasks 1, 2)
tests/library/test_book_structure.py   generated-PDF tests                             (Task 3)
tests/conftest.py                      make_pdf                                        (Task 3)
pyproject.toml                         pypdfium2 dep, fpdf2 test dep, contracts         (Task 3)
CONTEXT.md                             Printed page number, Page position, Location    (Task 1)
docs/…/plans/2026-12-11-archon-rag.md, docs/…/specs/2026-12-11-archon-rag-design.md  (Task 4)
```

---

### Task 1: Location and the locate rule

**Files:**
- Create: `src/archon/library/locations.py`, `tests/library/test_locations.py`
- Modify: `CONTEXT.md` (Library side table)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `@dataclass(frozen=True) class OutlineEntry: level: int; title: str; page: int`. Level 1 is a chapter, 2 and deeper are sections. `page` is the 1-based position.
  - `@dataclass(frozen=True) class BookStructure: outline: tuple[OutlineEntry, ...]; printed_page_numbers: tuple[str, ...]` with `printed_page_number(self, page: int) -> str`. Index `i` holds position `i + 1`; out of range gives `str(page)`.
  - `@dataclass(frozen=True) class Location: book_title: str; page_start: int; page_end: int; printed_page_start: str; printed_page_end: str; chapter: str | None = None; section: str | None = None` with `label(self) -> str`.
  - `locate(book_title: str, pages: Sequence[int], headings: Sequence[str], structure: BookStructure) -> Location`.

- [ ] **Step 1: Write the failing tests** in `tests/library/test_locations.py`

The test file has a helper `structure(*entries: tuple[int, str, int], printed: Sequence[str] = ()) -> BookStructure`, where each entry is `(level, title, page)`. Unless stated, `printed` is empty, so printed numbers equal positions.

```python
def test_outline_wins_over_headings():
    # outline (1,"5. Replication",10),(2,"Leaders",11); pages [12]; headings ["X","Y"]
    # -> chapter "5. Replication", section "Leaders"
def test_deepest_section_is_reported():
    # (1,"Ch",10),(2,"Sec",11),(3,"Sub",12); pages [13] -> section "Sub"
def test_section_resets_at_new_chapter():
    # (1,"Ch1",1),(2,"Ch1 sec",2),(1,"Ch2",5); pages [6] -> chapter "Ch2", section None
def test_trailing_bookmark_to_an_earlier_page_is_ignored():
    # (1,"Ch1",3),(1,"Ch2",8),(1,"Cover",1); pages [9] -> chapter "Ch2"
def test_chapters_on_the_same_page_pick_the_later_one():
    # (1,"Ch1",5),(1,"Ch2",5); pages [5] -> chapter "Ch2"
def test_chunk_before_first_chapter_uses_headings():
    # (1,"Ch1",5); pages [2]; headings ["Copyright"] -> chapter "Copyright", section None
def test_headings_used_without_outline():
    # no outline; headings ["Replication","Leaders"] -> chapter "Replication", section "Leaders"
def test_pages_only_when_nothing_known():      # chapter None, section None
def test_page_range_is_min_and_max_position():
    # pages [153, 151, 152] -> page_start 151, page_end 153
def test_printed_page_numbers_are_used():
    # printed = ("i",)*159 + ("151","152","153"); pages [160, 162]
    # -> printed_page_start "151", printed_page_end "153"
def test_page_outside_the_label_table_falls_back_to_position():
    # printed ("i","ii"); pages [7] -> printed_page_start "7"
def test_locate_rejects_empty_pages():          # pytest.raises(ValueError)

@pytest.mark.parametrize(("location", "label"), [
    (Location("DDIA", 160, 162, "151", "153", "5. Replication", "Leaders and Followers"),
     "DDIA — 5. Replication › Leaders and Followers, pp. 151–153"),
    (Location("DDIA", 14, 14, "xiv", "xiv", "Preface"), "DDIA — Preface, p. xiv"),
    (Location("DDIA", 7, 7, "7", "7"), "DDIA, p. 7"),
    (Location("DDIA", 16, 17, "xvi", "1", "Preface"), "DDIA — Preface, pp. xvi–1"),
])
def test_label(location, label):
    assert location.label() == label
```

`BookStructure` never holds empty strings, because `read_book_structure` replaces missing labels with positions. The spec's "missing printed number falls back to position" case is therefore tested in Task 3 (`test_pdf_without_page_labels_uses_positions`). Here, only the out-of-range fallback is tested.

- [ ] **Step 2: Run** `uv run pytest tests/library/test_locations.py -v --no-cov`. Expected: collection FAILS with `ModuleNotFoundError: No module named 'archon.library.locations'`.

- [ ] **Step 3: Load `clean-code`, then implement** the Task 1 Interfaces in `src/archon/library/locations.py`.

The locate rule, from the spec:
- `page_start, page_end = min(pages), max(pages)`. Empty `pages` raises `ValueError`.
- *Preceding* entries have `page <= page_start`.
- **Chapter:** among the preceding level-1 entries, take the highest `page`; on a tie, the later one in the outline.
- **Section:** among the preceding entries with level ≥ 2 that sit after that chapter and before the next level-1 entry in the outline, take the highest `page`; on a tie, the later one.
- If no level-1 entry precedes the chunk, use the heading fallback: chapter = `headings[0]` if present, section = `headings[-1]` if `len(headings) > 1`.

- [ ] **Step 4: Run** the Step 2 command. Expected: all PASS.

- [ ] **Step 5: Update `CONTEXT.md`** (Library side table). Add **Printed page number**: "The number printed on a page, as the PDF's page labels give it; what references show." Avoid: page label. Add **Page position**: "A page's 1-based position in the file; used for ordering and matching, never shown." Avoid: page index. Extend **Location** to "book title, chapter, section, and the page range as positions and as printed page numbers".

- [ ] **Step 6: Gate:** `make check`. Expected: all hooks pass; `locations.py` at 100%.

- [ ] **Step 7: Review before committing.** Dispatch `clean-code-reviewer` on the uncommitted change, fix what holds up, rerun Step 6.

- [ ] **Step 8: Commit**

```bash
git add src/archon/library/locations.py tests/library/test_locations.py CONTEXT.md
git commit -m "feat(library): locate chunks by chapter, section and printed page"
```

---

### Task 2: Normalizing bookmarks into an outline

**Files:**
- Modify: `src/archon/library/locations.py`, `tests/library/test_locations.py`

**Interfaces:**
- Consumes: `OutlineEntry` (Task 1).
- Produces:
  - `@dataclass(frozen=True) class Bookmark: depth: int; title: str; page: int | None`. A raw PDF bookmark in reading order: `depth` 0 is top level, `page` is the 1-based position, and `None` means unresolvable.
  - `build_outline(bookmarks: Sequence[Bookmark]) -> tuple[OutlineEntry, ...]`.

- [ ] **Step 1: Write the failing tests.** A helper `bookmarks(*items: tuple[int, str, int | None]) -> list[Bookmark]` builds the input; results are compared as `(level, title, page)` tuples.

```python
def test_build_outline_maps_depth_to_level():
    # (0,"Ch1",1),(1,"Sec",2),(0,"Ch2",5) -> (1,"Ch1",1),(2,"Sec",2),(1,"Ch2",5)
def test_build_outline_drops_single_wrapper_root():
    # (0,"DDIA",1),(1,"Ch1",2),(2,"Sec",3) -> (1,"Ch1",2),(2,"Sec",3)
def test_build_outline_keeps_a_single_root_without_children():
    # (0,"Only",1) -> (1,"Only",1)
def test_build_outline_drops_parts():
    # (0,"Preface",1),(0,"Part II",4),(1,"5. Replication",5),(2,"Leaders",6)
    # -> (1,"Preface",1),(1,"5. Replication",5),(2,"Leaders",6)
@pytest.mark.parametrize("title", ["Part I", "PART TWO: Foundations", "part 3"])
def test_build_outline_recognizes_part_titles(title): ...   # dropped when it has children
def test_build_outline_keeps_childless_part():
    # (0,"Ch1",1),(0,"Part III",9) -> both kept at level 1
def test_build_outline_keeps_titles_that_only_start_with_part_letters():
    # (0,"Ch1",1),(0,"Partitioning",5),(1,"Sec",6) -> Partitioning kept at level 1
def test_build_outline_drops_unresolvable_and_blank_bookmarks_but_keeps_children():
    # (0,"Ch1",1),(0,"Ch2",None),(1,"Sec",6),(0,"   ",7),(1,"Sub",8)
    # -> (1,"Ch1",1),(1,"Sec",6),(1,"Sub",8)
def test_build_outline_collapses_whitespace_in_titles():
    # (0," 5.\nReplication ",1) -> title "5. Replication"
```

- [ ] **Step 2: Run** `uv run pytest tests/library/test_locations.py -v --no-cov`. Expected: the new tests FAIL with `ImportError` for `Bookmark`/`build_outline`.

- [ ] **Step 3: Implement `build_outline`.** These rules decide what each test expects:
- Titles are cleaned first with `" ".join(title.split())`.
- A bookmark *has children* when the next bookmark's depth is greater than its own.
- A bookmark is **removed** when any of these holds:
  - it is the only depth-0 bookmark and it has children (the wrapper root);
  - its cleaned title matches `re.compile(r"part\b", re.IGNORECASE)` at the start and it has children;
  - its page is `None`;
  - its cleaned title is empty.
- A kept bookmark's level is 1 plus the number of its *kept* ancestors. Walk the bookmarks with a stack of open ancestors, each `(depth, kept)`. Pop entries whose depth ≥ the current depth, then count the kept ones still on the stack.

- [ ] **Step 4: Run** the Step 2 command. Expected: all PASS.

- [ ] **Step 5: Gate, review, commit** (as Task 1, Steps 6–7):

```bash
git add src/archon/library/locations.py tests/library/test_locations.py
git commit -m "feat(library): normalize PDF bookmarks into chapters and sections"
```

---

### Task 3: Reading a book's structure from the PDF

**Files:**
- Create: `src/archon/library/book_structure.py`, `tests/library/test_book_structure.py`
- Modify: `tests/conftest.py`, `pyproject.toml` (via `uv add` and the contracts)

**Interfaces:**
- Consumes: `Bookmark`, `build_outline`, `BookStructure` (Tasks 1–2).
- Produces:
  - `read_book_structure(pdf_path: Path) -> BookStructure` in `book_structure.py`.
  - Conftest: `make_pdf(path: Path, pages: Sequence[str], outline: Sequence[tuple[int, str, int]] = (), page_label_styles: Mapping[int, str] = {}) -> Path`. Outline items are `(level, title, page_position)` with level 1 at the top (the helper subtracts 1 for fpdf2's `start_section(level=…)`). `page_label_styles` maps a page position to an fpdf2 style (`"r"`, `"D"`) starting at 1 there (`label_start=1`; fpdf2 continues the count otherwise). Use a read-only `MappingProxyType({})` default, not a mutable `{}`.

- [ ] **Step 1: Add dependencies.** Run `uv add pypdfium2` and `uv add --group test fpdf2`. Expected: `pyproject.toml` and `uv.lock` updated.

- [ ] **Step 2: Write the failing tests** in `tests/library/test_book_structure.py` (generated PDFs in `tmp_path`):

```python
def test_read_outline_from_generated_pdf():
    # pages ["a","b","c"], outline (1,"Ch1",1),(2,"Sec",2),(1,"Ch2",3)
    # -> outline == ((1,"Ch1",1),(2,"Sec",2),(1,"Ch2",3)) as OutlineEntry
def test_read_structure_without_bookmarks_has_empty_outline():
def test_read_printed_page_numbers():
    # page_label_styles {1:"r", 3:"D"} -> printed_page_numbers == ("i","ii","1")
def test_pdf_without_page_labels_uses_positions():   # -> ("1","2","3")
def test_bookmark_through_goto_action_is_resolved(monkeypatch):
    # Capture the real FPDFBookmark_GetDest. Patch it, as seen by book_structure, to return
    # a null pointer. Patch FPDFBookmark_GetAction to return a truthy sentinel per bookmark,
    # and FPDFAction_GetDest to return the real destination of that bookmark.
    # -> same outline as test_read_outline_from_generated_pdf
def test_unresolvable_bookmark_is_dropped(monkeypatch):
    # FPDFBookmark_GetDest and FPDFBookmark_GetAction both return null -> outline == ()
```

- [ ] **Step 3: Run** `uv run pytest tests/library/test_book_structure.py -v --no-cov`. Expected: FAIL with `ModuleNotFoundError: No module named 'archon.library.book_structure'`.

- [ ] **Step 4: Implement `read_book_structure`** in `src/archon/library/book_structure.py`. Open with `pypdfium2.PdfDocument(pdf_path)` and close it in a `with` block or `try/finally`.
- **Bookmarks:** iterate `document.get_toc()`, which yields in reading order, `.level` is 0-based, and it stops on circular references. Each item becomes `Bookmark(item.level, item.get_title(), page)`.
- **Page of a bookmark:** take the raw destination from `FPDFBookmark_GetDest(document, item)`. If that is null, use `FPDFBookmark_GetAction` and then `FPDFAction_GetDest`. If there is still no destination, or `FPDFDest_GetDestPageIndex` is below 0, the page is `None`. Otherwise it is index + 1.
- **Outline:** `build_outline(bookmarks)`.
- **Printed numbers:** `document.get_page_label(i) or str(i + 1)` for every page.

- [ ] **Step 5: Run** the Step 3 command. Expected: all PASS.

- [ ] **Step 6: Contracts.** In `pyproject.toml`, change the library layers contract to:

```toml
name = "library: ingestion, store, chunking | embedder, book structure, locations, books"
layers = ["(ingestion)", "(store)", "(chunking) | (embedder)", "(book_structure)", "(locations)", "(books)"]
```

and append:

```toml
[[tool.importlinter.contracts]]
name = "Only book_structure imports pypdfium2"
type = "protected"
protected_modules = ["pypdfium2", "pypdfium2_raw"]
allowed_importers = ["archon.library.book_structure"]
```

Run `uv run lint-imports`. Expected: every contract KEPT. (`pypdfium2_raw` is a separate top-level package that holds the raw pdfium calls.)

- [ ] **Step 7: Gate, review, commit** (as Task 1, Steps 6–7):

```bash
git add src/archon/library/book_structure.py tests/library/test_book_structure.py tests/conftest.py pyproject.toml uv.lock
git commit -m "feat(library): read bookmarks and printed page numbers from book PDFs"
```

---

### Task 4: Sync the parent plan and design, commit the docs

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md`, `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
- Add: the locations spec and this plan

- [ ] **Step 1: Edit the parent plan.**
  - **Task 3:** replace its body with "Done by `docs/superpowers/plans/2026-12-12-archon-locations.md` (spec: `docs/superpowers/specs/2026-12-12-archon-locations-design.md`)". Then add a Produces line listing the Task 1–3 Interfaces of this plan.
  - **File Structure:** `locations.py` reads `OutlineEntry, BookStructure, Location, Bookmark, build_outline, locate`. Add `book_structure.py  read_book_structure() (pypdfium2 wrapper)`.
  - **Import contracts, Task 2 block:** show the updated layers, and add the pypdfium2 row to the protected table (Task 3).
  - **Task 4:** Consumes `BookStructure`, `read_book_structure`, `locate`. `build_chunk(book_title, text, headings, pages, structure: BookStructure)`. `chunk_book` reads `read_book_structure(book.path)` once per book.
  - **Task 6:** the payload also stores `printed_page_start` and `printed_page_end`.
  - **Task 16:** `ExpectedPassage` page fields are page positions.
  - **Task 17:** the draft file shows each expected passage's printed page range next to its positions.

- [ ] **Step 2: Edit the parent design.** Add the row `| pypdfium2 | library/book_structure.py |` to the wrapper table. Change the `library/` chain to `ingestion.py` → `store.py` → `chunking.py` | `embedder.py` → `book_structure.py` → `locations.py` → `books.py`. Under "Chunk locations", add: "References show printed page numbers (PDF page labels), falling back to positions; see the locations spec."

- [ ] **Step 3: Run** `make check`. Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers
git commit -m "docs: locations spec and plan; sync parent plan and design"
```

Then follow the branch flow: push, open a PR, wait for CI, merge, switch to `main` and pull, delete the branch.
