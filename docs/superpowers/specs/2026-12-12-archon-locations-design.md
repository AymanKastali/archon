# Archon chunk locations — design (plan Task 3)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Chunk locations"). Plan task: `docs/superpowers/plans/2026-12-11-archon-rag.md`,
"Task 3: Locations". Vocabulary: `CONTEXT.md` (**Location**, **Reference**,
**Chunk**). The parent design and plan still apply; this document narrows them
and records where it departs from them.

## Intent

Every reference under an answer tells the owner where to look in the book, and
the owner checks it in a **PDF viewer**. A reference is only useful if typing
its page into the viewer's "go to page" box lands on the passage, and if its
chapter and section match what the viewer's bookmark panel shows.

Task 3 works out a chunk's location (book, chapter, section, pages) from the
book's own structure and formats it as the label a reader sees, for example
`DDIA — 5. Replication › Leaders and Followers, pp. 151–153`.

Done means: given a book PDF and the pages and headings Docling reports for a
chunk, Archon produces a `Location` whose label shows the **printed page
number** and the **chapter and most specific section** the bookmarks place it in.

## Decisions

### Page numbers (owner's decision)

- A reference shows the **printed page number**: the number printed on the
  page, which PDF viewers show and accept in "go to page". PDFs store it as
  *page labels* (`xiv`, `151`, `A-3`).
- Archon also keeps the page's **position in the file** (1-based). Ordering,
  ranges, comparing chunks and the golden set's expected passages use positions,
  because positions always count up and printed numbers do not (`xvi` is
  followed by `1`). *(My call.)*
- A page with no printed number falls back to its position as text (`"7"`).
  This covers PDFs with no page labels at all and unlabelled pages inside a
  labelled book. *(My call.)*
- A range keeps both ends as printed, mixed styles included: `pp. xvi–1`.
  *(My call.)*

### Chapter and section (owner delegated: my calls)

The reference shows the **chapter** and the **most specific section** the
chunk starts in. Parts and intermediate levels are left out to keep the label
short. Chapter titles are unique within a book, so nothing ambiguous is lost.

Example: bookmarks `Part II › 5. Replication › Leaders and Followers ›
Synchronous Versus Asynchronous Replication` give
`DDIA — 5. Replication › Synchronous Versus Asynchronous Replication, p. 153`.

Bookmarks are first normalized into chapter-level entries (level 1) and
section entries (level 2 and deeper):

1. **A single wrapper root is dropped.** If the outline has exactly one
   top-level bookmark and it has children, it is the book's own title. It is
   removed and its children move up one level.
2. **Parts are dropped.** A bookmark whose title starts with the word `Part`
   (any case, e.g. `Part I`, `PART TWO: Foundations`) *and* that has children
   is removed, and its descendants move up one level. A childless `Part …`
   bookmark is kept as an ordinary entry. Books are English only (parent
   design), so the English word is enough.
3. **Front and back matter stay chapters.** `Preface`, `Index` and `Glossary`
   at chapter level are chapters: `DDIA — Preface, p. xiv` is a useful
   reference.
4. **Unusable bookmarks are dropped**, but their children are kept and moved
   up one level: a bookmark whose destination page cannot be resolved, or whose
   title is blank after whitespace is collapsed. Bookmark titles are trimmed
   and inner whitespace collapsed. Many publisher PDFs point bookmarks at a
   page through a "go to" *action* rather than a direct destination, and
   pypdfium2's `PdfBookmark.get_dest()` returns `None` for those. The reader
   must resolve both forms before treating a page as unresolvable. Only "go to"
   actions within this file count: a link into another file is unresolvable,
   since its page belongs to another document.

**Locate rule with an outline** (entries in outline order, i.e. reading order):

- *Preceding entries* are those whose page ≤ the chunk's first page position.
- **Chapter** = the preceding level-1 entry with the **highest page**; on a tie,
  the later one in the outline. *(My call: "highest page", not "last in
  outline order", so a stray trailing bookmark that points back to page 1,
  such as `Cover`, does not become every chunk's chapter.)*
- **Section** = among preceding entries of level ≥ 2 that come **after that
  chapter in the outline and before the next level-1 entry**, the one with the highest page; on a tie, the later
  one, which is the deeper one because the outline lists parents first. A
  section from another chapter is never reported. If there is none, the
  section is `None`.
- A chunk is placed by where it **starts**. A chunk that runs into the next
  chapter keeps the chapter it started in; its page range still shows the full
  span.
- If no level-1 entry precedes the chunk (e.g. a copyright page before the
  first bookmark), the outline says nothing about it and the **heading
  fallback** applies. *(Departure: the plan used the outline whenever one
  existed.)*

**Heading fallback** (no outline, or the outline places nothing before the
chunk), unchanged from the plan: chapter = `headings[0]` if present, section =
`headings[-1]` if there are at least two headings, else both `None`.

## Interface

Two modules, so the models never load the PDF library (the UI imports
`Location` through `answer.py` → `Reference`):

**`src/archon/library/locations.py`**: pure models and logic, standard
library only.

```python
@dataclass(frozen=True)
class OutlineEntry:
    level: int  # 1 = chapter, 2 and deeper = sections inside it
    title: str
    page: int   # position in the file, 1-based


@dataclass(frozen=True)
class BookStructure:
    outline: tuple[OutlineEntry, ...]       # normalized as above, reading order
    printed_page_numbers: tuple[str, ...]   # index i holds position i + 1; never empty strings

    def printed_page_number(self, page: int) -> str: ...  # falls back to str(page) out of range


@dataclass(frozen=True)
class Location:
    book_title: str
    page_start: int            # positions in the file, 1-based
    page_end: int
    printed_page_start: str    # what the reader sees
    printed_page_end: str
    chapter: str | None = None
    section: str | None = None

    def label(self) -> str: ...


def locate(
    book_title: str,
    pages: Sequence[int],
    headings: Sequence[str],
    structure: BookStructure,
) -> Location: ...
```

**`src/archon/library/book_structure.py`**: the pypdfium2 wrapper.

```python
def read_book_structure(pdf_path: Path) -> BookStructure: ...
```

It reads the bookmarks and page labels once per book, normalizes the outline
per the rules above, and fills `printed_page_numbers`, replacing missing labels
with positions. The outline-normalizing logic itself is a pure function in
`locations.py`, `build_outline(...)` (shape left to the builder), so its rules
are unit-tested without a PDF.

### Label format

`"{book} — {chapter} › {section}, p. {n}"`, or `pp. {a}–{b}` (en dash) when the
printed start and end differ. Missing parts are left out:

| Location | Label |
|---|---|
| chapter + section, range | `DDIA — 5. Replication › Leaders and Followers, pp. 151–153` |
| chapter only, one page | `DDIA — Preface, p. xiv` |
| nothing known | `DDIA, p. 7` |
| mixed styles | `DDIA — Preface, pp. xvi–1` |

`locate` raises `ChunkWithoutPagesError` (a `ValueError`) on empty `pages`. Task 4 already skips chunks
without pages, so an empty list is a programming error.

## Anti-goals (a failure even if it works)

- A reference page that differs from what the viewer's "go to page" accepts
  for a book that has page labels.
- A section from the previous chapter shown under a new chapter.
- `Part II` shown as a chapter.
- `locations.py` importing pypdfium2 or anything outside the standard library.
- A crash on a book with odd bookmarks (no destination, empty title, circular
  references). Odd bookmarks are dropped; the book still ingests.

## Non-goals

- Reading printed numbers from the page text (OCR or footer parsing). Only page
  labels the PDF stores are used.
- Converting printed numbers between styles, or validating them.
- Showing the Part in the label.
- Translating `Part` for non-English books.

## Dependencies and architecture

- `uv add pypdfium2`: it is already installed through Docling, but Archon now
  imports it directly, so `pyproject.toml` names it.
- `uv add --group test fpdf2` (first use: `make_pdf`).
- `pyproject.toml` import contracts:
  - The library layers contract gains `(book_structure)` between
    `(chunking) | (embedder)` and `(locations)`:
    `["(ingestion)", "(store)", "(chunking) | (embedder)", "(book_structure)", "(locations)", "(books)"]`.
  - New protected contract: `pypdfium2` may be imported only by
    `archon.library.book_structure`.
- Parent design, same change: add `pypdfium2 → library/book_structure.py` to
  the wrapper table and `book_structure.py` to the `library/` import chain.
- `CONTEXT.md`, same change: add **Printed page number** ("the number printed
  on a page, as the PDF's page labels give it; what references show") and
  **Page position** ("a page's 1-based position in the file; used for ordering
  and matching, never shown"). Extend **Location** to say it holds both.

## Test fixture

`make_pdf(path, pages, outline=(), page_label_styles={})` in `tests/conftest.py`
using fpdf2:

- `pages`: one short text string per page.
- `outline`: `(level, title, page_position)` items written with
  `start_section` (fpdf2 levels start at 0; the helper converts).
- `page_label_styles`: maps a page position to an fpdf2 label style (`"r"`,
  `"D"`) that starts at 1 on that page. Empty means no labels. fpdf2 continues
  the count by default, so the helper passes `label_start=1`.

fpdf2 always writes bookmarks with direct destinations. The cases it cannot
produce (bookmarks that point through a "go to" action, unresolvable targets)
are covered by unit tests that fake pypdfium2's bookmark calls, per "unit
tests mock the edges". *(My call.)*

Fixtures are generated, tiny, and contain no book text.

## Tests

`tests/library/test_locations.py` (pure, no PDF):

| Test | Checks |
|---|---|
| `test_outline_wins_over_headings` | With an outline, chapter/section come from it, not headings |
| `test_deepest_section_is_reported` | Chapter › section › subsection: section = the subsection |
| `test_section_resets_at_new_chapter` | A level-2 entry of chapter 1 is not reported in chapter 2 |
| `test_trailing_bookmark_to_an_earlier_page_is_ignored` | A final `Cover → page 1` entry does not become the chapter |
| `test_chunk_before_first_chapter_uses_headings` | Outline exists but nothing precedes the chunk: heading fallback |
| `test_headings_used_without_outline` | `["Replication", "Leaders"]` → chapter + section |
| `test_pages_only_when_nothing_known` | No outline, no headings → both `None` |
| `test_page_range_is_min_and_max_position` | Unordered pages `[153, 151, 152]` → 151–153 |
| `test_printed_page_numbers_are_used` | Positions 160–162 with labels `151`–`153` → printed `151`/`153` |
| `test_missing_printed_number_falls_back_to_position` | Empty label → `"7"` |
| `test_locate_rejects_empty_pages` | `ValueError` |
| `test_build_outline_drops_single_wrapper_root` | One root with children is removed; children become chapters |
| `test_build_outline_drops_parts` | `Part II › 5. Replication` → `5. Replication` at level 1 |
| `test_build_outline_keeps_childless_part` | A `Part …` with no children stays an entry |
| `test_build_outline_drops_unresolvable_and_blank_bookmarks_but_keeps_children` | |
| `test_label_*` | Each row of the label table (parametrized) |

`tests/library/test_book_structure.py` (generated PDFs):

| Test | Checks |
|---|---|
| `test_read_outline_from_generated_pdf` | Two chapters and one section → three entries at the right positions |
| `test_read_structure_without_bookmarks_has_empty_outline` | |
| `test_read_printed_page_numbers` | Pages 1–2 styled `r`, page 3 `D` → `("i", "ii", "1")` |
| `test_pdf_without_page_labels_uses_positions` | → `("1", "2", "3")` |

## Changes to later plan tasks (same branch)

These are edits to the plan document only. Those tasks have no code yet. The
plan's Task 3 is also rewritten to match this design.

- **Task 4 (chunking):** reads `read_book_structure(book.path)` once per book
  and passes the `BookStructure` to `build_chunk` / `locate` instead of an
  outline. `heading_path` uses the located chapter and section, as before.
- **Task 6 (store):** the payload stores `printed_page_start` and
  `printed_page_end` with the other location fields.
- **Task 16 (golden set):** `ExpectedPassage` keeps page **positions**, so it
  matches regardless of labels.
- **Task 17 (drafting):** the draft file also shows the printed page range next
  to each expected passage, because the owner reviews passages in a PDF viewer.

## Departures from the plan's Task 3 (owner may override)

1. **Printed page numbers in labels** (owner's decision); positions kept for
   logic.
2. **Parts and a wrapper root are dropped; the section is the deepest one.**
   The plan read level 1 as chapter and level 2 as section, which labels
   `Part II` as the chapter.
3. **Heading fallback when the outline places nothing before a chunk.**
4. **`BookStructure` and `read_book_structure`** replace `read_outline`, so
   bookmarks and page labels are read together, once per book.
5. **The pypdfium2 wrapper is its own module** (`book_structure.py`), so the
   UI never loads the PDF library through `Location`, and the wrapper rule holds.

## Gate

Done on `feat/locations` when `make check` passes (coverage ≥ 80%, both new
modules fully covered) and `lint-imports` shows the updated library layers and
the new pypdfium2 contract KEPT.
