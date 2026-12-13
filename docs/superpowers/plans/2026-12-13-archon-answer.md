# Archon Answer Model and Assembly Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the chat model's raw Markdown and its numbered sources into an `Answer`: text whose citations all point at real sources, references built from chunk locations, and a coverage verdict, ready to travel as JSON.

**Architecture:** `answering/sources.py` (frozen dataclass `Source`) and `answering/answer.py` (frozen Pydantic `ChatTurn`, `Reference`, `Answer`, the `Coverage` enum and `GENERAL_KNOWLEDGE_HEADING`) are the bottom layer of `answering/`. `answering/assembly.py` exposes one pure function, `assemble_answer(text, sources)`, built from small private steps: split at the heading, rewrite citations outside code, decide the general part, join, build references, derive coverage.

**Tech Stack:** Python 3.14, Pydantic 2 (already imported by `settings.py` through pydantic-settings), `re`, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-13-archon-answer-design.md`. It narrows the parent plan's Tasks 9 and 10 (`docs/superpowers/plans/2026-12-11-archon-rag.md`). Read the spec and `CONTEXT.md` first; the spec's "Assembly" section is the algorithm.

## Global Constraints

- **`Source` is a frozen dataclass** `Source(number: int, chunk: Chunk)` in `answering/sources.py`; `answer.py` never imports `sources.py`.
- **`answer.py` models are frozen Pydantic** (`ConfigDict(frozen=True)`); `Reference.label` is a `@computed_field` property returning `self.location.label()`, not a stored field.
- **`GENERAL_KNOWLEDGE_HEADING = "General knowledge — not from your books"`** (em dash); assembly always writes it as `## General knowledge — not from your books`.
- **`Coverage` values:** `"covered"`, `"partially covered"`, `"not covered"`.
- **`assemble_answer` is pure:** no I/O, no settings, no logging. It is the only public name in `assembly.py`.
- **Valid citation number** = some source's `number`, looked up by number, not by `1..len(sources)`.
- **References are never renumbered**; one per distinct valid number cited in the book part, ascending.
- **Brackets inside fenced code blocks, inline code spans and Markdown link text are never citations**, and are returned unchanged.
- **Tests use handwritten chunks**, never book text. No integration tests.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md` (**book part**, **general part**, **citation**, **reference**).
- **Clean code:** load the `clean-code` skill before writing `src/`.
- **Review before commit:** run the `clean-code-reviewer` agent on the staged change, fix what holds up, then commit.
- **Gate:** `make check` after `git add` (coverage ≥ 80%; `answer.py`, `sources.py`, `assembly.py` at 100%) with every import contract KEPT. No contract changes: `(answer) | (sources)` and `(assembly)` already exist in the `answering/` layers contract.
- **Branch:** `feat/answer-assembly`, already created from `main`. The spec and this plan are uncommitted on it; Task 4 commits them.

## Review Focus

1. **A huge or reversed range** (`[1-1000000000]`, `[4-2]`): expanding it number by number would hang. Expected: it means the valid source numbers between the two ends, either order, found by checking the sources, not by building the range (Task 3, `test_huge_and_reversed_ranges_keep_only_source_numbers`).
2. **An unclosed code fence** (the model stopped mid-block): expected, as in CommonMark, the fence runs to the end of the text, so nothing after it is rewritten (Task 3, `test_unclosed_fence_runs_to_the_end`).
3. **A dropped citation at the start of a line** (`[9] Raft elects…`): removing "the spaces before it" must take spaces and tabs only, never a line break (Task 2, `test_dropped_citation_at_line_start_keeps_the_line_break`).
4. **A citation on the heading line** (`## General knowledge — not from your books [2]`): expected, it is still the heading, and the citation goes with the rest of the line's markup (Task 3, `test_citation_on_the_heading_line_is_still_the_heading`).
5. **An inline code span with double backticks** (``` ``a[1]`b`` ```): the span ends at a matching run of backticks, as in CommonMark (Task 3, `test_double_backtick_code_span_is_not_a_citation`).

---

## File Structure

```
src/archon/answering/sources.py       Source                                        (Task 1)
src/archon/answering/answer.py        heading text, ChatTurn, Reference, Coverage,  (Task 1)
                                      Answer
src/archon/answering/assembly.py      assemble_answer and its private steps        (Tasks 2–3)
tests/answering/test_answer.py        model tests                                   (Task 1)
tests/answering/test_assembly.py      assembly tests                                (Tasks 2–3)
docs/…/plans/2026-12-11-archon-rag.md, docs/…/specs/2026-12-11-archon-rag-design.md,
CONTEXT.md                            doc sync                                      (Task 4)
```

---

### Task 1: Answer model

**Files:**
- Create: `src/archon/answering/sources.py`, `src/archon/answering/answer.py`, `tests/answering/test_answer.py`

**Interfaces:**
- Consumes: `Location` (`archon.library.locations`, frozen dataclass with `label() -> str`), `Chunk` (`archon.library.chunks`).
- Produces:
  - `sources.py`: `@dataclass(frozen=True) class Source: number: int; chunk: Chunk`.
  - `answer.py`: `GENERAL_KNOWLEDGE_HEADING: str`; `ChatTurn(role: Literal["user", "assistant"], content: str)`; `Reference(number: int, location: Location)` with computed `label: str`; `Coverage(StrEnum)` `COVERED`, `PARTIALLY_COVERED`, `NOT_COVERED`; `Answer(text: str, references: list[Reference], coverage: Coverage)`.

- [ ] **Step 1: Write the failing tests** in `tests/answering/test_answer.py`. A helper `make_location(chapter: str | None = "5. Replication") -> Location` (book `"DDIA"`, positions 170–172, printed `"151"`–`"153"`).

```python
def test_answer_round_trips_through_json():
    # Answer(text="Leaders replicate [1][2].\n\n## General knowledge — not from your books\n\nAlso…",
    #        references=[Reference(number=1, location=make_location()),
    #                    Reference(number=2, location=make_location(chapter=None))],
    #        coverage=Coverage.PARTIALLY_COVERED)
    # Answer.model_validate_json(answer.model_dump_json()) == answer

def test_reference_label_comes_from_location():
    # json.loads(Reference(number=1, location=make_location()).model_dump_json())["label"]
    #   == "DDIA — 5. Replication, pp. 151–153"

def test_answer_is_frozen():
    # assigning answer.text raises pydantic.ValidationError

def test_coverage_values_are_the_words_the_ui_shows():
    # [c.value for c in Coverage] == ["covered", "partially covered", "not covered"]

def test_source_holds_its_number_and_chunk():
    # Source(number=1, chunk=chunk) keeps both; assigning .number raises dataclasses.FrozenInstanceError
```

- [ ] **Step 2: Run** `uv run pytest tests/answering/test_answer.py -v --no-cov`. Expected: FAIL, `ModuleNotFoundError: No module named 'archon.answering.answer'`.

- [ ] **Step 3: Implement** `sources.py` and `answer.py` per the Interfaces block. Load the `clean-code` skill first. Module and class docstrings use `CONTEXT.md` terms; the heading constant's comment says prompts and assembly share it. `Location` is used as a Pydantic field type directly.

- [ ] **Step 4: Run** `uv run pytest tests/answering/test_answer.py -v --no-cov`. Expected: 5 passed.

- [ ] **Step 5: Gate:** `git add src/archon/answering/sources.py src/archon/answering/answer.py tests/answering/test_answer.py && make check`. Expected: all hooks pass, every contract KEPT.

- [ ] **Step 6: Review, then commit.** Run `clean-code-reviewer` on the staged change and fix what holds up.

```bash
git commit -m "feat(answering): answer model"
```

---

### Task 2: Assembly — citations, references, coverage

**Files:**
- Create: `src/archon/answering/assembly.py`, `tests/answering/test_assembly.py`

**Interfaces:**
- Consumes: Task 1's `Source`, `Reference`, `Coverage`, `Answer`, `GENERAL_KNOWLEDGE_HEADING`.
- Produces: `assemble_answer(text: str, sources: Sequence[Source]) -> Answer`.

This task builds the spec's "Assembly" steps 1–6 for prose: heading detection with every markup variant, citation rewriting with comma groups, the general-part rules, joining, references and coverage. Ranges, code, links and the remaining heading edge cases are Task 3.

- [ ] **Step 1: Write the failing tests** in `tests/answering/test_assembly.py`. Helpers: `make_sources(count: int) -> list[Source]`, source `n` with book `"DDIA"`, chapter `f"{n}. Chapter {n}"`, positions and printed pages `10n`–`10n+2`; and `HEADING = "## General knowledge — not from your books"`.

```python
def test_cited_answer_is_covered_with_references_in_order():
    # text "Raft elects a leader [3]. Logs replicate [1]." with 3 sources
    # -> text unchanged, [r.number for r in references] == [1, 3], coverage COVERED

def test_grouped_citations_are_split():
    # "Quorums [1, 3]." -> "Quorums [1][3]."

def test_out_of_range_citations_are_dropped():
    # 6 sources: "Leases [0] expire [9]. Clocks drift [2]." -> "Leases expire. Clocks drift [2]."
    # references [2]

def test_dropped_citation_at_line_start_keeps_the_line_break():
    # "Intro [1].\n[9] Raft elects." -> "Intro [1].\nRaft elects."

def test_citations_inside_general_section_are_stripped():
    # f"Raft [1].\n\n{HEADING}\n\nPaxos [2] is older [7]." -> general part "Paxos is older."
    # references [1] only

def test_partial_coverage():
    # cited book part + general part -> PARTIALLY_COVERED

def test_general_only_is_not_covered():
    # f"{HEADING}\n\nPaxos is older." -> text == that, references [], NOT_COVERED

@pytest.mark.parametrize("heading_line", [
    "## General Knowledge - not from your books",
    "**General knowledge – not from your books**",
    "### general knowledge — not from your books",
    "General knowledge — not from your books",
    "## General knowledge — not from your books:",
])
def test_heading_variants_are_recognized(heading_line):
    # f"Raft [1].\n\n{heading_line}\n\nPaxos." -> f"Raft [1].\n\n{HEADING}\n\nPaxos.", PARTIALLY_COVERED

def test_uncited_unlabeled_text_is_wrapped_as_general_knowledge():
    # "Paxos is older [9]." with 2 sources -> f"{HEADING}\n\nPaxos is older.", NOT_COVERED

def test_reference_label_comes_from_location():
    # references[0].label == sources[0].chunk.location.label()

def test_heading_with_nothing_after_it_is_dropped():
    # f"Raft [1].\n\n{HEADING}\n\n  " -> "Raft [1].", COVERED

def test_uncovered_statement_above_heading_is_kept():
    # f"The books do not cover Paxos.\n\n{HEADING}\n\nPaxos is older."
    # -> text unchanged, NOT_COVERED

def test_two_sources_at_one_location_each_get_a_reference():
    # sources 1 and 2 share one Location; "Raft [1][2]." -> references [1, 2]

def test_references_follow_source_numbers_not_positions():
    # sources numbered 1 and 3 only (list of two); "A [2]. B [3]." -> "A. B [3].", references [3]

def test_empty_text_is_not_covered():
    # "  \n" -> Answer(text="", references=[], coverage=NOT_COVERED)
```

- [ ] **Step 2: Run** `uv run pytest tests/answering/test_assembly.py -v --no-cov`. Expected: FAIL, `ModuleNotFoundError: No module named 'archon.answering.assembly'`.

- [ ] **Step 3: Implement `assemble_answer`** in `src/archon/answering/assembly.py`, following the spec's steps in order, one small private function per step. Load the `clean-code` skill first.
  - Heading match: a line, after removing `#`–`####` + space, wrapping `**`/`__`, and a trailing `:`, lowercased, with `\s*[—–-]\s*` → ` — ` and whitespace collapsed, equals `GENERAL_KNOWLEDGE_HEADING.lower()`.
  - Citation pattern for this task: `\[\s*\d+(?:\s*,\s*\d+)*\s*\]`; leading horizontal whitespace `[ \t]*` is consumed only when the whole citation is removed.
  - Valid numbers: `{source.number for source in sources}`; references map number → `source.chunk.location`.
  - Join: parts trimmed, separated by a blank line, heading written as `## ` + `GENERAL_KNOWLEDGE_HEADING`.

- [ ] **Step 4: Run** `uv run pytest tests/answering/test_assembly.py -v --no-cov`. Expected: 19 passed (14 tests, one of them 5 parametrized cases).

- [ ] **Step 5: Gate:** `git add src/archon/answering/assembly.py tests/answering/test_assembly.py && make check`. Expected: all hooks pass, `assembly.py` at 100%.

- [ ] **Step 6: Review, then commit.** Run `clean-code-reviewer` on the staged change and fix what holds up.

```bash
git commit -m "feat(answering): assemble answers with citations, references and coverage"
```

---

### Task 3: Assembly — ranges, code, links and heading edge cases

**Files:**
- Modify: `src/archon/answering/assembly.py`, `tests/answering/test_assembly.py`

**Interfaces:**
- Consumes and produces: `assemble_answer` from Task 2, signature unchanged.

- [ ] **Step 1: Write the failing tests**, appended to `tests/answering/test_assembly.py`.

```python
@pytest.mark.parametrize("citation", ["[2-4]", "[2–4]", "[2 - 4]"])
def test_citation_ranges_are_expanded(citation):
    # 5 sources: f"Quorums {citation}." -> "Quorums [2][3][4].", references [2, 3, 4]

def test_huge_and_reversed_ranges_keep_only_source_numbers():
    # 3 sources: "A [1-1000000000]. B [3-2]." -> "A [1][2][3]. B [2][3]." (returns at once)

def test_repeated_numbers_in_one_citation_appear_once():
    # "Raft [1, 1, 2-3, 2]." -> "Raft [1][2][3]."

def test_brackets_in_code_are_not_citations():
    # "Index [1].\n\n```python\nitems[1] = buffer[0, 2]\n```\n\nUse `buffer[9]` [2]."
    # -> unchanged; references [1, 2]; with 2 sources

def test_double_backtick_code_span_is_not_a_citation():
    # "Use ``a[1]`b`` here [2]." with 2 sources -> unchanged, references [2]

def test_unclosed_fence_runs_to_the_end():
    # "Raft [1].\n\n```\ncode[9]\nmore [2]" -> unchanged, references [1]

def test_markdown_link_text_is_not_a_citation():
    # "See [1](https://raft.github.io) and Raft [2]." -> unchanged, references [2]

def test_repeated_heading_appears_once():
    # f"Raft [1].\n\n{HEADING}\n\nPaxos.\n\n{HEADING}\n\nZab." -> f"Raft [1].\n\n{HEADING}\n\nPaxos.\n\nZab."

def test_heading_inside_code_block_does_not_split():
    # f"Raft [1].\n\n```\n{HEADING}\n```" -> unchanged, COVERED

def test_citation_on_the_heading_line_is_still_the_heading():
    # f"Raft [1].\n\n{HEADING} [2]\n\nPaxos." -> f"Raft [1].\n\n{HEADING}\n\nPaxos.", references [1]
```

- [ ] **Step 2: Run** `uv run pytest tests/answering/test_assembly.py -v --no-cov`. Expected: the new tests FAIL (ranges unmatched, code rewritten), Task 2's still pass.

- [ ] **Step 3: Implement** in `assembly.py`, keeping one private function per concern. Load the `clean-code` skill first.
  - Citation item: `\d+(?:\s*[-–]\s*\d+)?`. A range keeps the valid source numbers `n` with `min(a, b) <= n <= max(a, b)`, iterating over the sources, never over the range. Numbers keep written order, without repeats.
  - Code: split the text into code and prose segments (fenced blocks opened by ```` ``` ```` or `~~~` at line start and closed by the same marker, an unclosed fence running to the end; inline spans opened by a backtick run and closed by a run of the same length). Citation rewriting and heading search apply to prose segments only; code segments are returned unchanged.
  - Links: a bracket group directly followed by `(` is not a citation (negative lookahead `(?!\()`).
  - Heading line: citations on it are removed before it is compared; later matching lines are removed.

- [ ] **Step 4: Run** `uv run pytest tests/answering/test_assembly.py -v --no-cov`. Expected: 31 passed.

- [ ] **Step 5: Gate:** `git add src/archon/answering/assembly.py tests/answering/test_assembly.py && make check`. Expected: all hooks pass, `assembly.py` at 100%.

- [ ] **Step 6: Review, then commit.** Run `clean-code-reviewer` on the staged change and fix what holds up.

```bash
git commit -m "feat(answering): leave code and links alone, expand citation ranges"
```

---

### Task 4: Docs sync

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md` (Tasks 9, 10, 15), `docs/superpowers/specs/2026-12-11-archon-rag-design.md` ("Code architecture", models line), `CONTEXT.md` (Question side table)
- Add: this plan and the spec

- [ ] **Step 1: Parent plan.** Tasks 9 and 10 each become "Done by `docs/superpowers/plans/2026-12-13-archon-answer.md` (spec: `docs/superpowers/specs/2026-12-13-archon-answer-design.md`)", as Tasks 4–8 read, keeping their Interfaces updated: `Source` a frozen dataclass; `Reference.label` computed from `location`; references never renumbered; code, links and ranges handled. Task 15: on `final`, the UI replaces the streamed text with `Answer.text`.

- [ ] **Step 2: Parent design.** "Code architecture" models line: `Location`, `Chunk`, `Candidate`, `Source` (frozen dataclasses); `Reference`, `Answer`, `ChatTurn` and the stream events (frozen Pydantic models).

- [ ] **Step 3: `CONTEXT.md`.** Add after **General-knowledge section**: `| **Book part** | The part of an answer above the general-knowledge section; the only part whose citations become references. | cited part |`.

- [ ] **Step 4: Gate:** `git add CONTEXT.md docs && make check`. Expected: all hooks pass.

- [ ] **Step 5: Review, then commit.**

```bash
git commit -m "docs: answer model and assembly spec and plan; sync parent plan, design and vocabulary"
```

- [ ] **Final:** run superpowers:verification-before-completion, then the branch flow from `~/.claude/CLAUDE.md`: push, open the PR (`pr` skill), wait for CI, merge, switch to `main`, pull, delete the branch locally and on the remote.
