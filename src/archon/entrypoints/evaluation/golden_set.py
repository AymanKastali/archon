"""The golden set: hand-reviewed questions with expected passages, and the draft awaiting review."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ValidationError, model_validator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.books.locations import Location

GOLDEN_SET_PATH = Path("eval/golden_set.json")
DRAFT_PATH = Path("eval/golden_set.draft.json")
REVIEW_GUIDE = "eval/README.md"


class GoldenSetError(Exception):
    """The golden set file cannot be scored; the message names the file, why and where to look."""

    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(f"{path} {problem}; see {REVIEW_GUIDE}")


class ExpectedPassage(BaseModel, frozen=True):
    book_title: str
    page_start: int  # page positions, like a Location's
    page_end: int

    def matches(self, location: Location) -> bool:
        """True for the same book with overlapping page positions."""
        is_same_book = location.book_title == self.book_title
        pages_overlap = (
            location.page_start <= self.page_end and self.page_start <= location.page_end
        )
        return is_same_book and pages_overlap


class GoldenQuestion(BaseModel, frozen=True, extra="forbid"):
    question: str
    expected_answer: str
    expected_passages: tuple[ExpectedPassage, ...]
    covered: bool

    @model_validator(mode="after")
    def _covered_if_and_only_if_it_has_expected_passages(self) -> Self:
        has_expected_passages = len(self.expected_passages) > 0
        if self.covered != has_expected_passages:
            msg = "a question is covered if and only if it has expected passages"
            raise ValueError(msg)
        return self


class DraftGoldenQuestion(GoldenQuestion, extra="forbid"):
    """A drafted question with the aids the owner reviews it by; never scored."""

    heading_path: str
    printed_pages: str
    passage_text: str
    reviewed: bool = False

    def to_golden(self) -> GoldenQuestion:
        return GoldenQuestion(
            question=self.question,
            expected_answer=self.expected_answer,
            expected_passages=self.expected_passages,
            covered=self.covered,
        )


def load_golden_set(path: Path) -> list[GoldenQuestion]:
    """Read the golden set, refusing a missing file, a draft or a set with no covered question."""
    questions = _read_questions(
        path, GoldenQuestion, "is not a reviewed golden set (a draft, or malformed)"
    )
    if not any(question.covered for question in questions):
        raise GoldenSetError(path, "has no covered question to score")
    return questions


def save_golden_set(path: Path, questions: Sequence[GoldenQuestion]) -> None:
    _write_questions(path, questions)


def load_draft(path: Path) -> list[DraftGoldenQuestion]:
    """Read the draft, refusing a missing file or entries that are not drafted questions."""
    return _read_questions(path, DraftGoldenQuestion, "is not a valid draft (malformed)")


def save_draft(path: Path, drafts: Sequence[DraftGoldenQuestion]) -> None:
    _write_questions(path, drafts)


def finalize_draft(drafts: Sequence[DraftGoldenQuestion]) -> list[GoldenQuestion]:
    """The reviewed drafts as golden questions, without their review aids."""
    return [draft.to_golden() for draft in drafts if draft.reviewed]


def _read_questions[Question: GoldenQuestion](
    path: Path, question_type: type[Question], malformed_problem: str
) -> list[Question]:
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        return [question_type.model_validate(entry) for entry in entries]
    except FileNotFoundError:
        raise GoldenSetError(path, "does not exist") from None
    except json.JSONDecodeError, ValidationError:
        raise GoldenSetError(path, malformed_problem) from None


def _write_questions(path: Path, questions: Sequence[GoldenQuestion]) -> None:
    entries = [question.model_dump(mode="json") for question in questions]
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
