"""Assembling the answer: keeping only the citations that point at real sources, building their
references from the sources' locations, and labeling what the books do not cover."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from archon.answering.answer import GENERAL_KNOWLEDGE_HEADING, Answer, Coverage, Reference

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from archon.answering.sources import Source

# A source number in a citation. Capped at six digits: a longer number cannot be a source, and
# converting thousands of digits to an integer would fail.
CITATION_NUMBER_REGEX = r"\d{1,6}"
RANGE_DASHES = "-–"
# One item of a citation: a source number, or a range of them such as 2-4 or 2–4.
CITATION_ITEM_REGEX = (
    rf"{CITATION_NUMBER_REGEX}(?:[ \t]*[{RANGE_DASHES}][ \t]*{CITATION_NUMBER_REGEX})?"
)
# A citation such as [2], [1, 3] or [2-4] on one line, not a Markdown link's text. The spaces
# before it are captured so that a removed citation takes them along; at the start of a line, the
# spaces after it are captured instead, so a removed citation keeps the line's indentation and
# leaves no space at its start.
CITATION_PATTERN = re.compile(
    r"(?P<line_start>^)?(?P<spaces_before>[ \t]*)"
    rf"\[[ \t]*(?P<items>{CITATION_ITEM_REGEX}(?:[ \t]*,[ \t]*{CITATION_ITEM_REGEX})*)[ \t]*\]"
    r"(?!\()"
    r"(?(line_start)(?P<spaces_after>[ \t]*))",
    re.MULTILINE,
)
CITATION_ITEM_SEPARATOR = ","
RANGE_SEPARATOR_PATTERN = re.compile(f"[{RANGE_DASHES}]")
NO_VALID_NUMBERS: frozenset[int] = frozenset()
# The markup a general-knowledge heading line may carry before its words.
QUOTE_MARKERS_REGEX = r"(?:>\s*)*"
LIST_MARKER_REGEX = r"(?:(?:[-*+]|\d+[.)])\s+)?"
HEADING_MARKER_REGEX = r"(?:#{1,4}\s+)?"
# A line that may be the general-knowledge heading: that markup, optional bold markers around the
# words, and an optional trailing colon.
HEADING_LINE_PATTERN = re.compile(
    rf"^\s*{QUOTE_MARKERS_REGEX}{LIST_MARKER_REGEX}{HEADING_MARKER_REGEX}"
    r"(?P<bold>\*\*|__)?(?P<words>.+?):?(?(bold)(?P=bold)):?\s*$"
)
# A line opening a fenced code block: three or more backticks or tildes, after any indentation or
# blockquote markers, so fences nested in lists and quotes count. As in CommonMark, a backtick
# fence's line holds no other backtick, so a line starting with inline code like ```x``` is prose.
OPENING_FENCE_PATTERN = re.compile(r"^[ \t>]*(?P<fence>`{3,}(?=[^`]*$)|~{3,})")
# A line closing a fenced code block: a fence and nothing else, as in CommonMark.
CLOSING_FENCE_PATTERN = re.compile(r"^[ \t>]*(?P<fence>`{3,}|~{3,})[ \t]*$")
# An inline code span on one line: a run of backticks, closed by a run of the same length.
INLINE_CODE_PATTERN = re.compile(r"(?<!`)(?P<ticks>`+)(?!`).+?(?<!`)(?P=ticks)(?!`)")
DASH_PATTERN = re.compile(r"\s*[—–-]\s*")
WHITESPACE_PATTERN = re.compile(r"\s+")
LINE_BREAK = "\n"
WINDOWS_LINE_BREAK = "\r\n"
OLD_MAC_LINE_BREAK = "\r"
PARAGRAPH_BREAK = "\n\n"
GENERAL_KNOWLEDGE_HEADING_LINE = f"## {GENERAL_KNOWLEDGE_HEADING}"


def assemble_answer(text: str, sources: Sequence[Source]) -> Answer:
    """The answer the owner sees, from the chat model's raw `text` and the sources it was given."""
    plain_text = _with_plain_line_breaks(text)
    book_part, general_part = _split_at_general_knowledge_heading(plain_text)
    source_numbers = frozenset(source.number for source in sources)
    cited_book_part = _rewrite_citations(book_part, source_numbers)
    general_text = _remove_citations(general_part).strip()
    has_citations = bool(cited_book_part.cited_numbers)
    book_text, general_text = _separate_general_knowledge(
        cited_book_part.text.strip(), general_text, has_citations=has_citations
    )
    return Answer(
        text=_join_parts(book_text, general_text),
        references=_references_for(cited_book_part.cited_numbers, sources),
        coverage=_coverage_of(has_citations=has_citations, has_general_part=bool(general_text)),
    )


def _with_plain_line_breaks(text: str) -> str:
    """The text with Windows and old Mac line breaks as `\\n`, the only break the steps expect."""
    without_windows_line_breaks = text.replace(WINDOWS_LINE_BREAK, LINE_BREAK)
    return without_windows_line_breaks.replace(OLD_MAC_LINE_BREAK, LINE_BREAK)


def _split_at_general_knowledge_heading(text: str) -> tuple[str, str]:
    """The text before the first general-knowledge heading line and the text after it, without
    any repeat of the heading; all of the text and nothing when there is no such line. Lines in
    fenced code blocks are never the heading."""
    sections = _sections_between_headings(text)
    book_part = sections[0]
    general_sections = [section.strip(LINE_BREAK) for section in sections[1:]]
    general_part = PARAGRAPH_BREAK.join(section for section in general_sections if section.strip())
    return book_part, general_part


def _sections_between_headings(text: str) -> list[str]:
    """The text cut at every general-knowledge heading line outside code, headings left out."""
    sections: list[list[str]] = [[]]
    for line in _markdown_lines(text):
        is_heading = not line.is_in_code_block and _is_general_knowledge_heading(line.text)
        if is_heading:
            sections.append([])
            continue
        sections[-1].append(line.text)
    return ["".join(section_lines) for section_lines in sections]


def _markdown_lines(text: str) -> list[_MarkdownLine]:
    """The text's lines, each with where it starts and whether it belongs to a fenced code block,
    fences included. An unclosed fence runs to the end, as in CommonMark."""
    markdown_lines: list[_MarkdownLine] = []
    open_fence: str | None = None
    line_start = 0
    for line in text.splitlines(keepends=True):
        opening_fence = OPENING_FENCE_PATTERN.match(line)
        is_in_code_block = open_fence is not None or opening_fence is not None
        markdown_lines.append(_MarkdownLine(line, line_start, is_in_code_block=is_in_code_block))
        line_start += len(line)
        if open_fence is None:
            open_fence = opening_fence["fence"] if opening_fence else None
            continue
        if _closes(open_fence, line):
            open_fence = None
    return markdown_lines


def _closes(open_fence: str, line: str) -> bool:
    """Whether the line closes `open_fence`: a fence alone on its line, of the same character, at
    least as long."""
    closing_fence = CLOSING_FENCE_PATTERN.match(line)
    if closing_fence is None:
        return False
    fence = closing_fence["fence"]
    is_same_character = fence[0] == open_fence[0]
    is_long_enough = len(fence) >= len(open_fence)
    return is_same_character and is_long_enough


def _is_general_knowledge_heading(line: str) -> bool:
    """Whether the line says the heading's words, in any heading or bold markup and dash style,
    ignoring citations on the line."""
    line_without_citations = CITATION_PATTERN.sub("", line)
    heading_line = HEADING_LINE_PATTERN.match(line_without_citations)
    if heading_line is None:
        return False
    return _normalized(heading_line["words"]) == NORMALIZED_GENERAL_KNOWLEDGE_HEADING


def _normalized(words: str) -> str:
    """The words lowercased, with every dash as ` — ` and whitespace collapsed."""
    lowercase_words = words.lower()
    with_one_dash_style = DASH_PATTERN.sub(" — ", lowercase_words)
    return WHITESPACE_PATTERN.sub(" ", with_one_dash_style).strip()


# Defined here, not with the other constants, because it needs `_normalized` above.
NORMALIZED_GENERAL_KNOWLEDGE_HEADING = _normalized(GENERAL_KNOWLEDGE_HEADING)


def _rewrite_citations(part: str, valid_numbers: frozenset[int]) -> _CitedText:
    """The part with each citation narrowed to its valid numbers, one `[n]` marker each, and a
    citation left with none removed. Brackets in code are left as they are."""
    cited_numbers: set[int] = set()
    code_ranges = _code_ranges(part)

    def rewrite_one_citation(citation: re.Match[str]) -> str:
        opening_bracket_position = citation.end("spaces_before")
        is_in_code = any(opening_bracket_position in code_range for code_range in code_ranges)
        if is_in_code:
            return citation.group()
        kept_numbers = _valid_numbers_in(citation["items"], valid_numbers)
        cited_numbers.update(kept_numbers)
        spaces_after = citation["spaces_after"] or ""
        if kept_numbers:
            return citation["spaces_before"] + _markers_for(kept_numbers) + spaces_after
        is_at_line_start = citation["line_start"] is not None
        if is_at_line_start:
            return citation["spaces_before"]  # the line's indentation
        return ""

    rewritten = CITATION_PATTERN.sub(rewrite_one_citation, part)
    return _CitedText(text=rewritten, cited_numbers=frozenset(cited_numbers))


def _code_ranges(part: str) -> list[range]:
    """The positions in the part taken by fenced code blocks and inline code spans."""
    code_ranges: list[range] = []
    for line in _markdown_lines(part):
        if line.is_in_code_block:
            code_ranges.append(line.positions)
            continue
        code_ranges += _inline_code_ranges(line)
    return code_ranges


def _inline_code_ranges(line: _MarkdownLine) -> list[range]:
    """The positions in the whole text taken by the line's inline code spans."""
    inline_code_spans = INLINE_CODE_PATTERN.finditer(line.text)
    return [range(line.start + span.start(), line.start + span.end()) for span in inline_code_spans]


def _valid_numbers_in(items: str, valid_numbers: frozenset[int]) -> list[int]:
    """The valid numbers of one citation, in the order written, each once."""
    kept_numbers: list[int] = []
    for item in items.split(CITATION_ITEM_SEPARATOR):
        kept_numbers += _valid_numbers_in_item(item, valid_numbers)
    return list(dict.fromkeys(kept_numbers))


def _valid_numbers_in_item(item: str, valid_numbers: frozenset[int]) -> list[int]:
    """The valid numbers a number or a range names; a range in either order, found among the
    valid numbers so a huge range costs nothing."""
    bounds = [int(bound) for bound in RANGE_SEPARATOR_PATTERN.split(item)]
    lowest = min(bounds)
    highest = max(bounds)
    return [number for number in sorted(valid_numbers) if lowest <= number <= highest]


def _markers_for(numbers: Iterable[int]) -> str:
    """One `[n]` marker per number, side by side."""
    return "".join(f"[{number}]" for number in numbers)


def _remove_citations(part: str) -> str:
    """The part with every citation removed, valid or not."""
    return _rewrite_citations(part, NO_VALID_NUMBERS).text


def _separate_general_knowledge(
    book_text: str, general_text: str, *, has_citations: bool
) -> tuple[str, str]:
    """The book and general texts, with uncited text that the model did not label moved under
    the general-knowledge heading, so general knowledge is never presented as from the books."""
    is_unlabeled_general_knowledge = not has_citations and not general_text
    if not is_unlabeled_general_knowledge:
        return book_text, general_text
    general_text = book_text
    book_text = ""
    return book_text, general_text


def _join_parts(book_text: str, general_text: str) -> str:
    """The book part, then the general part under the one standard heading; either may be empty."""
    parts = [book_text] if book_text else []
    if general_text:
        parts += [GENERAL_KNOWLEDGE_HEADING_LINE, general_text]
    return PARAGRAPH_BREAK.join(parts)


def _references_for(cited_numbers: Iterable[int], sources: Sequence[Source]) -> list[Reference]:
    """One reference per cited source, in ascending source number."""
    locations_by_number = {source.number: source.chunk.location for source in sources}
    return [
        Reference(number=number, location=locations_by_number[number])
        for number in sorted(cited_numbers)
    ]


def _coverage_of(*, has_citations: bool, has_general_part: bool) -> Coverage:
    """Covered when only cited, partially covered when both, not covered without citations."""
    if not has_citations:
        return Coverage.NOT_COVERED
    if has_general_part:
        return Coverage.PARTIALLY_COVERED
    return Coverage.COVERED


@dataclass(frozen=True)
class _MarkdownLine:
    text: str  # the line, with its line break
    start: int  # the line's position in the whole text
    is_in_code_block: bool

    @property
    def positions(self) -> range:
        """The positions in the whole text the line takes."""
        return range(self.start, self.start + len(self.text))


@dataclass(frozen=True)
class _CitedText:
    text: str
    cited_numbers: frozenset[int]  # the valid numbers the text still cites
