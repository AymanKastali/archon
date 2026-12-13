import dataclasses
import json

import pytest
from pydantic import ValidationError

from archon.answering.answer import (
    GENERAL_KNOWLEDGE_HEADING_LINE,
    Answer,
    AskedQuestion,
    Coverage,
    Reference,
    join_answer_parts,
)
from archon.answering.sources import Source
from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location


def make_location(chapter: str | None = "5. Replication") -> Location:
    return Location(
        book_title="DDIA",
        page_start=170,
        page_end=172,
        printed_page_start="151",
        printed_page_end="153",
        chapter=chapter,
    )


def make_answer() -> Answer:
    return Answer(
        text="Leaders replicate [1][2].\n\n## General knowledge — not from your books\n\nAlso…",
        references=[
            Reference(number=1, location=make_location()),
            Reference(number=2, location=make_location(chapter=None)),
        ],
        coverage=Coverage.PARTIALLY_COVERED,
    )


def test_answer_round_trips_through_json() -> None:
    answer = make_answer()

    round_tripped = Answer.model_validate_json(answer.model_dump_json())

    assert round_tripped == answer


def test_reference_label_comes_from_location() -> None:
    reference = Reference(number=1, location=make_location())

    dumped = json.loads(reference.model_dump_json())

    assert dumped["label"] == "DDIA — 5. Replication, pp. 151–153"


def test_answer_is_frozen() -> None:
    answer = make_answer()

    with pytest.raises(ValidationError):
        answer.text = "changed"  # ty: ignore[invalid-assignment]


def test_coverage_values_are_the_words_the_ui_shows() -> None:
    assert [coverage.value for coverage in Coverage] == [
        "covered",
        "partially covered",
        "not covered",
    ]


def test_source_holds_its_number_and_chunk() -> None:
    location = make_location()
    chunk = Chunk(
        text="Leaders replicate.", heading_path=location.heading_path(), location=location
    )

    source = Source(number=1, chunk=chunk)

    assert (source.number, source.chunk) == (1, chunk)
    with pytest.raises(dataclasses.FrozenInstanceError):
        source.number = 2  # ty: ignore[invalid-assignment]


def test_asked_question_rejects_empty_question() -> None:
    with pytest.raises(ValidationError):
        AskedQuestion(question="")


def test_asked_question_defaults_to_no_history_and_every_book() -> None:
    asked_question = AskedQuestion(question="What is Raft?")

    assert asked_question.history == ()
    assert asked_question.books is None


def answer_with_text(text: str) -> Answer:
    return Answer(text=text, references=[], coverage=Coverage.NOT_COVERED)


def test_answer_without_general_knowledge_is_all_book_part() -> None:
    answer = answer_with_text("Leaders replicate [1].")

    assert answer.book_part == "Leaders replicate [1]."
    assert answer.general_knowledge_part is None


def test_answer_splits_at_general_knowledge_heading() -> None:
    answer = answer_with_text(f"Book [1].\n\n{GENERAL_KNOWLEDGE_HEADING_LINE}\n\nGeneral.")

    assert answer.book_part == "Book [1]."
    assert answer.general_knowledge_part == "General."


def test_answer_with_only_general_knowledge_has_empty_book_part() -> None:
    answer = answer_with_text(f"{GENERAL_KNOWLEDGE_HEADING_LINE}\n\nGeneral.")

    assert answer.book_part == ""
    assert answer.general_knowledge_part == "General."


def test_joined_parts_read_back() -> None:
    answer = answer_with_text(join_answer_parts("Book [1].", "General."))

    assert (answer.book_part, answer.general_knowledge_part) == ("Book [1].", "General.")
