from deepeval.dataset.golden import Golden

from archon.entrypoints.evaluation.drafting import (
    UNCOVERED_QUESTIONS,
    draft_from_chunk,
    drafts_from_goldens,
    uncovered_drafts,
)
from archon.entrypoints.evaluation.golden_set import ExpectedPassage
from tests.entrypoints.evaluation.conftest import make_chunk


def test_draft_from_chunk_points_at_chunk_location() -> None:
    chunk = make_chunk("DDIA", 7)

    drafted = draft_from_chunk(chunk, "What is replication?", "Copies on several machines.")

    assert drafted.question == "What is replication?"
    assert drafted.expected_answer == "Copies on several machines."
    assert drafted.expected_passages == (
        ExpectedPassage(book_title="DDIA", page_start=7, page_end=9),
    )
    assert drafted.printed_pages == "107–109"
    assert drafted.heading_path == chunk.heading_path
    assert drafted.passage_text == chunk.text
    assert drafted.covered
    assert not drafted.reviewed


def test_uncovered_drafts_are_reviewed_and_uncovered() -> None:
    drafts = uncovered_drafts()

    assert [entry.question for entry in drafts] == list(UNCOVERED_QUESTIONS)
    assert len(drafts) == 6
    for entry in drafts:
        assert not entry.covered
        assert entry.reviewed
        assert entry.expected_passages == ()
        assert entry.expected_answer == ""
        assert entry.heading_path == entry.printed_pages == entry.passage_text == ""


def test_goldens_map_back_to_their_chunks_and_left_out_chunks_are_dropped() -> None:
    kept_chunk = make_chunk("DDIA", 1)
    left_out_chunk = make_chunk("DDIA", 20)
    golden = Golden(
        input="What is replication?",
        expected_output="Copies on several machines.",
        context=[kept_chunk.contextualized_text],
    )

    drafts = drafts_from_goldens([kept_chunk, left_out_chunk], [golden])

    assert drafts == [
        draft_from_chunk(kept_chunk, "What is replication?", "Copies on several machines.")
    ]
