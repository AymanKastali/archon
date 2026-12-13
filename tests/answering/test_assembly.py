import pytest

from archon.answering.answer import Answer, Coverage
from archon.answering.assembly import assemble_answer
from archon.answering.sources import Source
from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location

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


@pytest.mark.parametrize("citation", ["[2-4]", "[2–4]", "[2 - 4]"])
def test_citation_ranges_are_expanded(citation: str) -> None:
    answer = assemble_answer(f"Quorums {citation}.", make_sources(5))

    assert answer.text == "Quorums [2][3][4]."
    assert cited_numbers(answer) == [2, 3, 4]


def test_huge_and_reversed_ranges_keep_only_source_numbers() -> None:
    answer = assemble_answer("A [1-999999]. B [3-2].", make_sources(3))

    assert answer.text == "A [1][2][3]. B [2][3]."


def test_repeated_numbers_in_one_citation_appear_once() -> None:
    answer = assemble_answer("Raft [1, 1, 2-3, 2].", make_sources(3))

    assert answer.text == "Raft [1][2][3]."


def test_brackets_in_code_are_not_citations() -> None:
    text = "Index [1].\n\n```python\nitems[1] = buffer[0, 2]\n```\n\nUse `buffer[9]` [2]."

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == text
    assert cited_numbers(answer) == [1, 2]


def test_double_backtick_code_span_is_not_a_citation() -> None:
    text = "Use ``a[1]`b`` here [2]."

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == text
    assert cited_numbers(answer) == [2]


def test_unclosed_fence_runs_to_the_end() -> None:
    text = "Raft [1].\n\n```\ncode[9]\nmore [2]"

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == text
    assert cited_numbers(answer) == [1]


def test_markdown_link_text_is_not_a_citation() -> None:
    text = "See [1](https://raft.github.io) and Raft [2]."

    answer = assemble_answer(text, make_sources(2))

    assert answer.text == text
    assert cited_numbers(answer) == [2]


def test_repeated_heading_appears_once() -> None:
    text = f"Raft [1].\n\n{HEADING}\n\nPaxos.\n\n{HEADING}\n\nZab."

    answer = assemble_answer(text, make_sources(1))

    assert answer.text == f"Raft [1].\n\n{HEADING}\n\nPaxos.\n\nZab."


def test_heading_inside_code_block_does_not_split() -> None:
    text = f"Raft [1].\n\n```\n{HEADING}\n```"

    answer = assemble_answer(text, make_sources(1))

    assert answer.text == text
    assert answer.coverage == Coverage.COVERED


def test_citation_on_the_heading_line_is_still_the_heading() -> None:
    answer = assemble_answer(f"Raft [1].\n\n{HEADING} [2]\n\nPaxos.", make_sources(2))

    assert answer.text == f"Raft [1].\n\n{HEADING}\n\nPaxos."
    assert cited_numbers(answer) == [1]


@pytest.mark.parametrize(
    "text",
    [
        "Steps [1]:\n\n- step\n\n    ```python\n    x = items[0]\n    ```",
        "Quote [1]:\n\n> ```\n> items[9]\n> ```",
    ],
    ids=["list-indented", "blockquoted"],
)
def test_nested_fence_is_code(text: str) -> None:
    answer = assemble_answer(text, make_sources(1))

    assert answer.text == text


def test_fence_line_with_info_string_does_not_close_the_block() -> None:
    text = "Raft [1].\n\n```\ncode\n```js\nitems[9]\n```"

    answer = assemble_answer(text, make_sources(1))

    assert answer.text == text


def test_overlong_number_is_not_a_citation() -> None:
    text = "Raft [1]. Hash [" + "9" * 5000 + "]."

    answer = assemble_answer(text, make_sources(1))

    assert answer.text == text


def test_text_after_repeated_heading_keeps_its_indentation() -> None:
    text = f"Raft [1].\n\n{HEADING}\n\nPaxos.\n\n{HEADING}\n    indented line"

    answer = assemble_answer(text, make_sources(1))

    assert answer.text == f"Raft [1].\n\n{HEADING}\n\nPaxos.\n\n    indented line"


def test_windows_line_endings_are_read_as_line_breaks() -> None:
    text = (
        "Intro [1].\r\n```py\r\nx = a[1]\r\n```\r\nAfter [2, 9].\r\n\r\n"
        "## General knowledge — not from your books\r\nGK [3].\r\n"
    )

    answer = assemble_answer(text, make_sources(3))

    assert answer.text == f"Intro [1].\n```py\nx = a[1]\n```\nAfter [2].\n\n{HEADING}\n\nGK."
    assert cited_numbers(answer) == [1, 2]
    assert answer.coverage == Coverage.PARTIALLY_COVERED


def test_line_starting_with_inline_triple_backticks_is_not_a_fence() -> None:
    text = f"```x``` is a call [9].\nMore [1].\n{HEADING}\nGK [2]."

    answer = assemble_answer(text, make_sources(1))

    assert answer.text == f"```x``` is a call.\nMore [1].\n\n{HEADING}\n\nGK."
    assert cited_numbers(answer) == [1]


@pytest.mark.parametrize(
    "heading_line",
    [
        "> ## General knowledge — not from your books",
        "- **General knowledge — not from your books**",
        "1. General knowledge — not from your books",
    ],
    ids=["quoted", "bulleted", "numbered"],
)
def test_heading_inside_a_quote_or_list_item_is_recognized(heading_line: str) -> None:
    answer = assemble_answer(f"Raft [1].\n\n{heading_line}\n\nPaxos [1].", make_sources(1))

    assert answer.text == f"Raft [1].\n\n{HEADING}\n\nPaxos."
    assert answer.coverage == Coverage.PARTIALLY_COVERED
