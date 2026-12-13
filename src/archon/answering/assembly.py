"""Assembling the answer: keeping only the citations that point at real sources, building their
references from the sources' locations, and labeling what the books do not cover."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from archon.answering.answer import GENERAL_KNOWLEDGE_HEADING, Answer, Coverage, Reference

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from archon.answering.sources import Source

# A citation such as [2] or [1, 3] on one line. The spaces before it are captured so that a removed
# citation takes them along; at the start of a line, the spaces after it are captured instead, so a
# removed citation keeps the line's indentation and leaves no space at its start.
CITATION_PATTERN = re.compile(
    r"(?P<line_start>^)?(?P<spaces_before>[ \t]*)"
    r"\[[ \t]*(?P<numbers>\d+(?:[ \t]*,[ \t]*\d+)*)[ \t]*\]"
    r"(?(line_start)(?P<spaces_after>[ \t]*))",
    re.MULTILINE,
)
CITATION_NUMBER_SEPARATOR = ","
NO_VALID_NUMBERS: frozenset[int] = frozenset()
# A line that may be the general-knowledge heading: optional `#`–`####`, optional bold markers,
# the words, and an optional trailing colon.
HEADING_LINE_PATTERN = re.compile(
    r"^\s*(?:#{1,4}\s+)?(?P<bold>\*\*|__)?(?P<words>.+?):?(?(bold)(?P=bold)):?\s*$"
)
DASH_PATTERN = re.compile(r"\s*[—–-]\s*")
WHITESPACE_PATTERN = re.compile(r"\s+")
PARAGRAPH_BREAK = "\n\n"
GENERAL_KNOWLEDGE_HEADING_LINE = f"## {GENERAL_KNOWLEDGE_HEADING}"


def assemble_answer(text: str, sources: Sequence[Source]) -> Answer:
    """The answer the owner sees, from the chat model's raw `text` and the sources it was given."""
    book_part, general_part = _split_at_general_knowledge_heading(text)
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


def _split_at_general_knowledge_heading(text: str) -> tuple[str, str]:
    """The text before the first general-knowledge heading line and the text after it; all of
    the text and nothing when there is no such line."""
    lines = text.splitlines(keepends=True)
    for line_index, line in enumerate(lines):
        if _is_general_knowledge_heading(line):
            book_part = "".join(lines[:line_index])
            general_part = "".join(lines[line_index + 1 :])
            return book_part, general_part
    return text, ""


def _is_general_knowledge_heading(line: str) -> bool:
    """Whether the line says the heading's words, in any heading or bold markup and dash style."""
    heading_line = HEADING_LINE_PATTERN.match(line)
    if heading_line is None:
        return False
    return _normalized(heading_line["words"]) == NORMALIZED_GENERAL_KNOWLEDGE_HEADING


def _normalized(words: str) -> str:
    """The words lowercased, with every dash as ` — ` and whitespace collapsed."""
    lowercase_words = words.lower()
    with_one_dash_style = DASH_PATTERN.sub(" — ", lowercase_words)
    return WHITESPACE_PATTERN.sub(" ", with_one_dash_style).strip()


NORMALIZED_GENERAL_KNOWLEDGE_HEADING = _normalized(GENERAL_KNOWLEDGE_HEADING)


def _rewrite_citations(part: str, valid_numbers: frozenset[int]) -> _CitedText:
    """The part with each citation narrowed to its valid numbers, one `[n]` marker each, and a
    citation left with none removed."""
    cited_numbers: set[int] = set()

    def rewrite_one_citation(citation: re.Match[str]) -> str:
        kept_numbers = _valid_numbers_in(citation["numbers"], valid_numbers)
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


def _valid_numbers_in(numbers: str, valid_numbers: frozenset[int]) -> list[int]:
    """The valid numbers of one citation, in the order written, each once."""
    written_numbers = [int(number) for number in numbers.split(CITATION_NUMBER_SEPARATOR)]
    kept_numbers = [number for number in written_numbers if number in valid_numbers]
    return list(dict.fromkeys(kept_numbers))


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
class _CitedText:
    text: str
    cited_numbers: frozenset[int]  # the valid numbers the text still cites
