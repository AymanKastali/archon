# Archon answer model and assembly — design (plan Tasks 9 and 10)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Answering a question" steps 5–6; "Streaming and coverage"; "Code
architecture"). Plan tasks: `docs/superpowers/plans/2026-12-11-archon-rag.md`,
"Task 9: Answer model" and "Task 10: Answer assembly". Locations:
`docs/superpowers/specs/2026-12-12-archon-locations-design.md`. Vocabulary:
`CONTEXT.md` (**Source**, **Citation**, **Reference**, **Answer**,
**Coverage**, **General-knowledge section**). The parent design and plan still
apply; this document narrows them and records where it departs from them.

The owner asked for the calls to be made by the builder. Every decision below
is *my call* unless marked otherwise.

## Intent

The chat model writes Markdown with `[n]` citations. It cannot be trusted to
cite correctly: it may cite a source it was never given, group citations as
`[1, 3]`, cite inside the general-knowledge section, or forget the section
heading. Assembly turns that raw text, plus the numbered sources it was given,
into the finished **Answer**: text whose every citation points at a real
source, a reference list built from those sources' locations, and a coverage
verdict.

This is where two of the design's anti-goals are enforced: **invented
references** (the model never writes a reference; the app builds each one from
a chunk's location) and **unmarked general knowledge** (text with no valid
citation is labeled as general knowledge).

Done means: `assemble_answer(text, sources)` returns an `Answer` that the API
can send as JSON in the stream's `final` event and the UI can read back
unchanged.

## Goals

- Task 9: the data types the rest of answering shares — `Source`,
  `ChatTurn`, `Reference`, `Coverage`, `Answer` and the
  `GENERAL_KNOWLEDGE_HEADING` text.
- Task 10: `assemble_answer`, a pure function: no I/O, no model, no settings,
  no logging.
- One branch and one PR for both tasks: the types have no user until
  assembly exists.

## Non-goals

- **Checking that a cited claim is true to its source.** That is
  faithfulness, measured by the evaluation (Task 18), not enforced at runtime.
- **Finding uncited sentences inside an otherwise cited answer.** A paragraph
  with no citation, above the heading, in an answer that cites elsewhere, stays
  where it is. Telling a linking sentence ("Both approaches trade latency for
  safety.") from an unsourced claim needs judgement, not parsing. The prompt
  (Task 11) asks the model to put such claims under the heading; the
  evaluation shows how often it fails to.
- **Renumbering citations.** See "References".
- **Logging or tracing what assembly dropped.** The Langfuse trace (Task 13)
  keeps the model's raw output, so a dropped citation can be seen there.
- Prompt wording (Task 11) and how the UI shows the answer (Task 15).

## Interface

### `src/archon/answering/sources.py` (Task 9)

```python
@dataclass(frozen=True)
class Source:
    """A reranked chunk handed to the chat model as source `number`."""

    number: int  # what the model cites as [number]; 1, 2, ... in rank order
    chunk: Chunk
```

**Departure:** a frozen dataclass, not a Pydantic model as the plan and the
parent design's "Code architecture" say. A `Source` never crosses JSON: it
lives between the graph, the prompt and assembly, and it holds a `Chunk`,
itself a frozen dataclass. It sits beside `Candidate`, which is also a frozen
dataclass holding a chunk. Pydantic would add only
`arbitrary_types_allowed`. The module stays separate from `answer.py`, as the
plan says, so `answer.py` does not reach the store.

### `src/archon/answering/answer.py` (Task 9)

```python
GENERAL_KNOWLEDGE_HEADING = "General knowledge — not from your books"

class ChatTurn(BaseModel):          # frozen
    role: Literal["user", "assistant"]
    content: str

class Reference(BaseModel):         # frozen
    number: int                     # the source number the answer cites
    location: Location

    @computed_field
    @property
    def label(self) -> str:         # location.label(), e.g. "DDIA — 5. Replication, pp. 151–153"
        ...

class Coverage(StrEnum):
    COVERED = "covered"
    PARTIALLY_COVERED = "partially covered"
    NOT_COVERED = "not covered"

class Answer(BaseModel):            # frozen
    text: str
    references: list[Reference]
    coverage: Coverage
```

- All models are frozen (`ConfigDict(frozen=True)`), per the parent design.
- `Location` is the library's frozen dataclass, used as a field type as is.
  Pydantic validates and serializes stdlib dataclasses, so no copy of it is
  needed. `locations.py` imports only `library/text.py`, so the UI, which
  imports `answer.py`, still loads neither Docling nor Qdrant.
- **Departure:** `label` is a computed property, not a stored field as in the
  plan. Stored, it would repeat what `location` already says and could
  disagree with it. Computed, it is still in `model_dump_json()`, so the UI
  reads it from the JSON, and validating the JSON back ignores it (Pydantic
  ignores extra input by default) and computes it again.
- `GENERAL_KNOWLEDGE_HEADING` lives here because prompts (Task 11) and
  assembly both need it and sit on the same layer, so neither may import the
  other.
- `ChatTurn` is defined here, unused until the graph, API and UI arrive
  (Tasks 12–15). The plan places it here, and it is one line of data, so it
  is not speculative code in any real sense.

### `src/archon/answering/assembly.py` (Task 10)

```python
def assemble_answer(text: str, sources: Sequence[Source]) -> Answer: ...
```

The only public name. The steps below are small private functions in the same
module, each named after its step.

## Assembly

### 1. Split at the general-knowledge heading

The raw text is split into the **book part** (before the heading) and the
**general part** (after it).

A line is the heading when, after removing its markup, its text matches
`GENERAL_KNOWLEDGE_HEADING`:

- Markup removed: a leading `#` to `####` and the space after it; wrapping
  `**…**` or `__…__`; a trailing `:`.
- Text compared after lowercasing, turning `—`, `–` and `-` (with any spaces
  around them) into one ` — `, and collapsing runs of whitespace.
- A plain line with no markup counts too. The prompt dictates the exact
  words, and a whole line matching them is unambiguous. The model sometimes
  drops the markup.

Quote markers (`>`) and a list marker (`-`, `*`, `+`, `1.`, `1)`) before the heading
are removed too: left unrecognized, the general part would pass as cited book
text. Windows (`\r\n`) and old Mac (`\r`) line breaks are read as `\n` before
any step. *(Both made during the final review.)*

Only the first such line splits the text. A later line that also matches is
removed, so the answer shows one heading. Citations on a heading line do not
stop it being the heading. Lines inside fenced code blocks are
never the heading.

### 2. Rewrite citations

A citation is `[` + one or more items separated by commas + `]`, where an item
is a number `n` or a range `n-m` / `n–m`, in either order. Spaces and tabs
around items are allowed; a citation never spans two lines. A number has at
most six digits: a longer one cannot be a source, and converting thousands of
digits to an integer fails. A range is resolved against the source numbers,
never expanded, so `[1-999999]` costs nothing. *(Made during implementation.)*
Ranges are accepted because the model writes `[1-3]` as readily as `[1, 3]`;
left unmatched, `[1-3]` would stay in the text as something that looks like a
citation but has no reference.

Not citations:

- anything inside a fenced code block (```` ``` ```` or `~~~`) or an inline
  code span (`` `…` ``, closed by a run of as many backticks, on one line).
  Backend books are full of `items[0]` and `buffer[1, 2]`; turning those into
  citations would corrupt code. A fence counts after any indentation or `>`
  quote markers, so fences nested in lists and quotes are code. As in
  CommonMark, a backtick fence's line holds no other backtick, so a line that
  starts with inline code like ```` ```x``` ```` is prose; a line wrongly read
  as an opening fence would hide the rest of the answer from assembly. A block
  closes only on a fence alone on its line
  (```` ```js ```` inside a block does not close it); an unclosed fence runs
  to the end of the text, as in CommonMark. *(Made during implementation.)*
- a Markdown link's text, `[1](https://…)`.

In the **book part**, each citation is rewritten to its valid numbers, each
as its own marker, in the order written, without repeats: `[1, 3]` → `[1][3]`,
`[2-4]` → `[2][3][4]`, `[1, 1]` → `[1]`. A number is valid when some source
has it as its `number` (not when it falls in `1..len(sources)`: looking it up
by number stays right even if the graph ever numbers sources differently). A
citation with no valid number is removed, together with the spaces before it,
so `claim [9].` becomes `claim.` At the start of a line, the spaces after it go
instead, so the line keeps its indentation: `  [9] Raft` becomes `  Raft`.

In the **general part**, every citation is removed the same way, valid or not.

### 3. Decide what is general knowledge

- **Heading found, general part has text:** keep both parts.
- **Heading found, general part empty** (only whitespace after it): drop the
  heading; there is no general part.
- **No heading, and the book part has no valid citation:** the whole text
  becomes the general part (anti-goal: unmarked general knowledge). The
  book part is empty.
- **No heading, book part has valid citations:** no general part (see
  Non-goals).
- **Text empty or only whitespace:** `Answer(text="", references=[],
  coverage=NOT_COVERED)`. The graph decides what the owner sees in that case
  (Task 12); assembly does not invent a message.

A book part without valid citations but followed by a general part is kept.
It is where the model says plainly that the books do not cover the question,
as the parent design asks.

### 4. Join

The answer text is the book part, trimmed, then a blank line, then
`## General knowledge — not from your books`, a blank line, and the general
part, trimmed. Either part may be absent; with no book part, the text starts
at the heading. The heading is always written in this one form, whatever
form the model used.

### 5. References

One reference per distinct valid number cited in the book part, in ascending
order, each built from that source's `chunk.location`.

- **Numbers are not renumbered.** If the answer cites `[2]` and `[5]`, the
  references are `[2]` and `[5]`. The text, the reference list and the trace
  (which shows the sources the model saw) then use the same numbers, which
  makes a wrong citation easy to check. Gaps in the list are the price.
- **Two sources at the same location each get their own reference.** The
  model cited both numbers; merging them would leave a citation without a
  reference.

### 6. Coverage

| Book part has a valid citation | General part | Coverage |
|---|---|---|
| yes | none | covered |
| yes | present | partially covered |
| no | present | not covered |
| no | none (empty text) | not covered |

## Streaming

The UI shows the raw tokens while they stream, then replaces them with
`Answer.text` when `final` arrives (Task 15). The streamed text may briefly
show `[1, 3]` or `[9]`; the final text is the one that counts. Rewriting
citations while streaming would mean holding back tokens and is not worth it.
The plan's Task 15 gets this note.

## Import contracts

No change. The `answering/` layers contract already places `(answer) |
(sources)` at the bottom and `(assembly)` above them. `answer.py` and
`sources.py` import from `archon.library` (`Location`, `Chunk`), which the
top-level contract allows.

## Testing

Test-first, per `CLAUDE.md`. Unit tests only: nothing here touches a service.
Sources are built with a small helper in the test module from handwritten
`Chunk`s and `Location`s, never real book text.

`tests/answering/test_answer.py`:

- `test_answer_round_trips_through_json` (the plan's test): an `Answer` with
  two references and partial coverage, dumped and validated back, equals the
  original.
- `test_reference_label_comes_from_location`: the dumped JSON carries the
  label `Location.label()` gives.
- `test_answer_is_frozen`.

`tests/answering/test_assembly.py`, the plan's tests:

- `test_cited_answer_is_covered_with_references_in_order`
- `test_grouped_citations_are_split` (`[1, 3]` → `[1][3]`)
- `test_out_of_range_citations_are_dropped` (`[0]` and `[9]` with six
  sources; the space before each goes too)
- `test_citations_inside_general_section_are_stripped`
- `test_partial_coverage`
- `test_general_only_is_not_covered`
- `test_heading_variants_are_recognized`, parametrized: `## General Knowledge
  - not from your books`, `**General knowledge – not from your books**`,
  `### general knowledge — not from your books`, and from this spec a plain
  line and one ending in `:`
- `test_uncited_unlabeled_text_is_wrapped_as_general_knowledge`
- `test_reference_label_comes_from_location`

and from this spec:

- `test_citation_ranges_are_expanded` (`[2-4]` and `[2–4]`)
- `test_repeated_numbers_in_one_citation_appear_once`
- `test_brackets_in_code_are_not_citations` (a fenced block with `items[1]`
  and an inline `` `buffer[0]` `` come back unchanged and make no reference)
- `test_markdown_link_text_is_not_a_citation`
- `test_heading_with_nothing_after_it_is_dropped` (covered, no heading)
- `test_repeated_heading_appears_once`
- `test_heading_inside_code_block_does_not_split`
- `test_uncovered_statement_above_heading_is_kept` (not covered; the
  statement is kept above the heading)
- `test_two_sources_at_one_location_each_get_a_reference`
- `test_empty_text_is_not_covered`

## Left to the builder

- The regular expressions, and how code spans are skipped (masking them
  before the citation pass, or splitting the text into code and prose
  segments).
- Names of the private step functions and test helpers.
- Docstring wording.

## Docs to sync in the same change

- Parent plan, Tasks 9 and 10: point to this spec and its plan, as Tasks 4–8
  do; note `Source` as a frozen dataclass and `label` as a computed field.
- Parent plan, Task 15: the UI replaces the streamed text with
  `Answer.text` on `final`.
- Parent design, "Code architecture": `Source` moves to the frozen-dataclass
  list beside `Candidate`.
- `CONTEXT.md`: add **Book part** — the part of an answer above the
  general-knowledge section; the only part whose citations become
  references.
