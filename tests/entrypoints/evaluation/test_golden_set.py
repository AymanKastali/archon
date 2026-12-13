from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from archon.entrypoints.evaluation.golden_set import (
    DraftGoldenQuestion,
    ExpectedPassage,
    GoldenQuestion,
    GoldenSetError,
    finalize_draft,
    load_draft,
    load_golden_set,
    save_draft,
    save_golden_set,
)
from archon.library.books.locations import Location

if TYPE_CHECKING:
    from pathlib import Path


def location(book_title: str, page_start: int, page_end: int) -> Location:
    return Location(
        book_title=book_title,
        page_start=page_start,
        page_end=page_end,
        printed_page_start=str(page_start),
        printed_page_end=str(page_end),
    )


def covered_question(question: str = "What is a leader?") -> GoldenQuestion:
    return GoldenQuestion(
        question=question,
        expected_answer="The replica that takes writes.",
        expected_passages=(ExpectedPassage(book_title="DDIA", page_start=10, page_end=12),),
        covered=True,
    )


def uncovered_question() -> GoldenQuestion:
    return GoldenQuestion(
        question="How do I center a div?", expected_answer="", expected_passages=(), covered=False
    )


def draft_of(question: GoldenQuestion, *, reviewed: bool) -> DraftGoldenQuestion:
    return DraftGoldenQuestion(
        **question.model_dump(),
        heading_path="DDIA › Replication",
        printed_pages="pp. 10–12",
        passage_text="secret book text",
        reviewed=reviewed,
    )


def test_passage_matches_overlapping_pages_same_book_only() -> None:
    passage = ExpectedPassage(book_title="DDIA", page_start=10, page_end=12)

    assert passage.matches(location("DDIA", 12, 13))
    assert not passage.matches(location("DDIA", 13, 14))
    assert not passage.matches(location("Other", 10, 12))


def test_golden_set_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.json"
    questions = [covered_question(), uncovered_question()]

    save_golden_set(path, questions)

    assert load_golden_set(path) == questions
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_load_refuses_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.json"

    with pytest.raises(GoldenSetError, match=r"golden_set\.json.*eval/README\.md"):
        load_golden_set(path)


def test_load_refuses_draft_entries(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.json"
    save_draft(path, [draft_of(covered_question(), reviewed=True)])

    with pytest.raises(GoldenSetError, match=r"eval/README\.md"):
        load_golden_set(path)


def test_load_refuses_set_without_covered_questions(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.json"
    save_golden_set(path, [uncovered_question()])

    with pytest.raises(GoldenSetError, match=r"eval/README\.md"):
        load_golden_set(path)


def test_finalize_keeps_only_reviewed_and_drops_review_aids() -> None:
    kept = covered_question("Kept?")
    dropped = covered_question("Dropped?")

    final = finalize_draft([draft_of(kept, reviewed=True), draft_of(dropped, reviewed=False)])

    assert final == [kept]
    assert "passage_text" not in final[0].model_dump_json()


def test_covered_question_without_expected_passages_is_refused() -> None:
    with pytest.raises(ValidationError, match="covered if and only if"):
        GoldenQuestion(question="q", expected_answer="a", expected_passages=(), covered=True)


def test_uncovered_question_with_expected_passages_is_refused() -> None:
    passage = ExpectedPassage(book_title="DDIA", page_start=1, page_end=2)

    with pytest.raises(ValidationError, match="covered if and only if"):
        GoldenQuestion(
            question="q", expected_answer="", expected_passages=(passage,), covered=False
        )


def test_load_refuses_an_inconsistent_entry_naming_the_path(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.json"
    path.write_text(
        '[{"question": "q", "expected_answer": "a", "expected_passages": [], "covered": true}]',
        encoding="utf-8",
    )

    with pytest.raises(GoldenSetError, match=r"golden_set\.json.*eval/README\.md"):
        load_golden_set(path)


def test_load_draft_refuses_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(GoldenSetError, match=r"draft\.json.*does not exist.*eval/README\.md"):
        load_draft(tmp_path / "draft.json")


@pytest.mark.parametrize("content", ["[{not json", '[{"question": "q"}]'])
def test_load_draft_refuses_a_hand_edit_that_broke_it(tmp_path: Path, content: str) -> None:
    path = tmp_path / "draft.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(GoldenSetError, match=r"draft\.json.*eval/README\.md"):
        load_draft(path)
