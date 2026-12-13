import pytest

from archon.answering.answer import Answer, Coverage
from archon.answering.assembly import assemble_answer
from archon.answering.sources import Source
from archon.library.chunks import Chunk
from archon.library.locations import Location

HEADING = "## General knowledge — not from your books"


def make_location(number: int) -> Location:
    first_page = 10 * number
    last_page = first_page + 2
    return Location(
        book_title="DDIA",
        page_start=first_page,
        page_end=last_page,
        printed_page_start=str(first_page),
        printed_page_end=str(last_page),
        chapter=f"{number}. Chapter {number}",
    )


def make_source(number: int, location: Location | None = None) -> Source:
    source_location = location or make_location(number)
    chunk = Chunk(
        text=f"Passage {number}.",
        heading_path=source_location.heading_path(),
        location=source_location,
    )
    return Source(number=number, chunk=chunk)


def make_sources(count: int) -> list[Source]:
    return [make_source(number) for number in range(1, count + 1)]


def cited_numbers(answer: Answer) -> list[int]:
    return [reference.number for reference in answer.references]


def test_cited_answer_is_covered_with_references_in_order() -> None:
    text = "Raft elects a leader [3]. Logs replicate [1]."

    answer = assemble_answer(text, make_sources(3))

    assert answer.text == text
    assert cited_numbers(answer) == [1, 3]
    assert answer.coverage == Coverage.COVERED


def test_grouped_citations_are_split() -> None:
    answer = assemble_answer("Quorums [1, 3].", make_sources(3))

    assert answer.text == "Quorums [1][3]."


def test_out_of_range_citations_are_dropped() -> None:
    answer = assemble_answer("Leases [0] expire [9]. Clocks drift [2].", make_sources(6))

    assert answer.text == "Leases expire. Clocks drift [2]."
    assert cited_numbers(answer) == [2]


def test_dropped_citation_at_line_start_keeps_the_line_break() -> None:
    answer = assemble_answer("Intro [1].\n[9] Raft elects.", make_sources(2))

    assert answer.text == "Intro [1].\nRaft elects."


def test_citations_inside_general_section_are_stripped() -> None:
    text = f"Raft [1].\n\n{HEADING}\n\nPaxos [2] is older [7]."

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == f"Raft [1].\n\n{HEADING}\n\nPaxos is older."
    assert cited_numbers(answer) == [1]


def test_partial_coverage() -> None:
    answer = assemble_answer(f"Raft [1].\n\n{HEADING}\n\nPaxos is older.", make_sources(1))

    assert answer.coverage == Coverage.PARTIALLY_COVERED


def test_general_only_is_not_covered() -> None:
    text = f"{HEADING}\n\nPaxos is older."

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == text
    assert answer.references == []
    assert answer.coverage == Coverage.NOT_COVERED


@pytest.mark.parametrize(
    "heading_line",
    [
        "## General Knowledge - not from your books",
        "**General knowledge – not from your books**",
        "### general knowledge — not from your books",
        "General knowledge — not from your books",
        "## General knowledge — not from your books:",
    ],
)
def test_heading_variants_are_recognized(heading_line: str) -> None:
    answer = assemble_answer(f"Raft [1].\n\n{heading_line}\n\nPaxos.", make_sources(1))

    assert answer.text == f"Raft [1].\n\n{HEADING}\n\nPaxos."
    assert answer.coverage == Coverage.PARTIALLY_COVERED


def test_uncited_unlabeled_text_is_wrapped_as_general_knowledge() -> None:
    answer = assemble_answer("Paxos is older [9].", make_sources(2))

    assert answer.text == f"{HEADING}\n\nPaxos is older."
    assert answer.coverage == Coverage.NOT_COVERED


def test_reference_label_comes_from_location() -> None:
    sources = make_sources(1)

    answer = assemble_answer("Raft [1].", sources)

    assert answer.references[0].label == sources[0].chunk.location.label()


def test_heading_with_nothing_after_it_is_dropped() -> None:
    answer = assemble_answer(f"Raft [1].\n\n{HEADING}\n\n  ", make_sources(1))

    assert answer.text == "Raft [1]."
    assert answer.coverage == Coverage.COVERED


def test_uncovered_statement_above_heading_is_kept() -> None:
    text = f"The books do not cover Paxos.\n\n{HEADING}\n\nPaxos is older."

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == text
    assert answer.coverage == Coverage.NOT_COVERED


def test_two_sources_at_one_location_each_get_a_reference() -> None:
    shared_location = make_location(1)
    sources = [make_source(1, shared_location), make_source(2, shared_location)]

    answer = assemble_answer("Raft [1][2].", sources)

    assert cited_numbers(answer) == [1, 2]


def test_references_follow_source_numbers_not_positions() -> None:
    sources = [make_source(1), make_source(3)]

    answer = assemble_answer("A [2]. B [3].", sources)

    assert answer.text == "A. B [3]."
    assert cited_numbers(answer) == [3]


def test_empty_text_is_not_covered() -> None:
    answer = assemble_answer("  \n", make_sources(2))

    assert answer == Answer(text="", references=[], coverage=Coverage.NOT_COVERED)


def test_dropped_citation_at_line_start_keeps_the_indentation() -> None:
    answer = assemble_answer("- Raft [1].\n  [9] Logs replicate.", make_sources(1))

    assert answer.text == "- Raft [1].\n  Logs replicate."


def test_brackets_spanning_two_lines_are_not_a_citation() -> None:
    text = "Raft [1]. Matrix [1,\n2] here."

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == text


def test_uncited_text_above_empty_heading_becomes_general_knowledge() -> None:
    answer = assemble_answer(f"Paxos is older.\n\n{HEADING}\n\n", make_sources(1))

    assert answer.text == f"{HEADING}\n\nPaxos is older."
    assert answer.coverage == Coverage.NOT_COVERED
