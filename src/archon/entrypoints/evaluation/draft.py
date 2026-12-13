"""The `archon-draft-golden-set` command: draft golden questions from sampled content chunks for
the owner to review, or, with `--finalize`, turn the reviewed draft into the golden set."""

import argparse
import sys
from collections import Counter
from typing import TYPE_CHECKING, NoReturn

from archon.answering.chat_model import chat_model_failure_message
from archon.entrypoints.evaluation.chunk_sample import MIN_CONTENT_CHARACTERS, sample_chunks
from archon.entrypoints.evaluation.deepeval_judge import build_judge
from archon.entrypoints.evaluation.drafting import covered_drafts, uncovered_drafts
from archon.entrypoints.evaluation.golden_set import (
    DRAFT_PATH,
    GOLDEN_SET_PATH,
    REVIEW_GUIDE,
    GoldenSetError,
    finalize_draft,
    load_draft,
    save_draft,
    save_golden_set,
)
from archon.library.services import build_text_embedder, connect_library_store
from archon.library.store import LibraryUnreachableError
from archon.logs import configure_logging, get_logger
from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.entrypoints.evaluation.golden_set import DraftGoldenQuestion, GoldenQuestion
    from archon.library.books.chunks import Chunk
    from archon.library.store import LibraryStore
    from archon.settings import Settings

COMMAND_NAME = "archon-draft-golden-set"  # as named in [project.scripts], pyproject.toml
RUN_NOT_FINISHED = 1  # a crash, logged as `crashed`, exits with it too
HELP_DESCRIPTION = (
    f"Draft golden questions from the indexed books into {DRAFT_PATH} for review "
    f"({REVIEW_GUIDE} explains how), or turn the reviewed draft into {GOLDEN_SET_PATH}."
)
FINALIZE_HELP = f"write the reviewed entries of {DRAFT_PATH} to {GOLDEN_SET_PATH}"
INTERRUPTED_MESSAGE = "interrupted; nothing was written, run it again"
EMPTY_LIBRARY_MESSAGE = "the library holds no books; ingest the books first: make ingest"
UNCOVERED_LABEL = "not covered by the books"
INDENT = "  "

# One more than the 3 per book the golden set keeps, so the owner can drop a weak one per book.
DRAFTS_PER_BOOK = 4
SAMPLING_SEED = 0
NO_CONTENT_MESSAGE = (
    "no content chunks found: every chunk is shorter than "
    f"{MIN_CONTENT_CHARACTERS} characters or in front or back matter"
)
_log = get_logger(__name__)


def main() -> None:
    """Draft the golden set, or finalize the reviewed draft with `--finalize`; logs on standard
    error and prints the counts written on standard output."""
    finalize_requested = _parse_finalize_flag()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        if finalize_requested:
            _finalize_golden_set()
        else:
            _draft_golden_set(settings)
    except KeyboardInterrupt:
        _stop_unfinished(INTERRUPTED_MESSAGE)
    except Exception:  # noqa: BLE001
        # The command's last line of defence: any crash is logged as an event, in the format the
        # settings chose, instead of a bare traceback.
        _log.exception("crashed")
        sys.exit(RUN_NOT_FINISHED)


def _parse_finalize_flag() -> bool:
    parser = argparse.ArgumentParser(prog=COMMAND_NAME, description=HELP_DESCRIPTION)
    parser.add_argument("--finalize", action="store_true", help=FINALIZE_HELP)
    arguments = parser.parse_args()
    return arguments.finalize


def _stop_unfinished(message: str) -> NoReturn:
    """One plain line on standard error, with no traceback: an expected stop is a message for the
    person running the command, and it already says what to do."""
    sys.stderr.write(f"{COMMAND_NAME}: {message}\n")
    sys.exit(RUN_NOT_FINISHED)


def _finalize_golden_set() -> None:
    drafts = _saved_draft()
    golden_set = finalize_draft(drafts)
    save_golden_set(GOLDEN_SET_PATH, golden_set)
    heading = f"Wrote {len(golden_set)} golden questions to {GOLDEN_SET_PATH}:"
    sys.stdout.write(_counts_report(heading, golden_set))


def _saved_draft() -> list[DraftGoldenQuestion]:
    try:
        return load_draft(DRAFT_PATH)
    except GoldenSetError as error:
        _stop_unfinished(str(error))


def _draft_golden_set(settings: Settings) -> None:
    store = _library_store(settings)
    chunks = _content_sample(store)
    drafts = [*_covered_drafts(chunks, settings), *uncovered_drafts()]
    DRAFT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_draft(DRAFT_PATH, drafts)
    heading = (
        f"Wrote {len(drafts)} draft questions to {DRAFT_PATH}; review them per {REVIEW_GUIDE}:"
    )
    sys.stdout.write(_counts_report(heading, drafts))


def _library_store(settings: Settings) -> LibraryStore:
    """The store is built for the embedding model's vector size, so that model is loaded
    (seconds), although drafting only reads chunks."""
    embedder = build_text_embedder(settings)
    return connect_library_store(settings, embedder.dimension)


def _content_sample(store: LibraryStore) -> list[Chunk]:
    try:
        book_titles = store.indexed_books()
        if not book_titles:
            _stop_unfinished(EMPTY_LIBRARY_MESSAGE)
        sample = sample_chunks(store, book_titles, DRAFTS_PER_BOOK, SAMPLING_SEED)
    except LibraryUnreachableError as error:
        _stop_unfinished(str(error))
    if not sample:
        _stop_unfinished(NO_CONTENT_MESSAGE)
    return sample


def _covered_drafts(chunks: Sequence[Chunk], settings: Settings) -> list[DraftGoldenQuestion]:
    judge = build_judge(
        settings.judge_model, settings.ollama_base_url, settings.context_window_tokens
    )
    try:
        return covered_drafts(chunks, judge)
    except Exception as error:
        failure_message = chat_model_failure_message(
            error, settings.judge_model, settings.ollama_base_url
        )
        if failure_message is None:
            raise
        _stop_unfinished(failure_message)


def _counts_report(heading: str, questions: Sequence[GoldenQuestion]) -> str:
    """The heading, then how many questions each book has, then how many no book covers."""
    count_by_book = Counter(_book_title_of(question) for question in questions if question.covered)
    uncovered_count = sum(1 for question in questions if not question.covered)
    book_lines = [f"{INDENT}{title}: {count}" for title, count in sorted(count_by_book.items())]
    uncovered_line = f"{INDENT}{UNCOVERED_LABEL}: {uncovered_count}"
    report_lines = [heading, *book_lines, uncovered_line]
    return "\n".join(report_lines) + "\n"


def _book_title_of(covered_question: GoldenQuestion) -> str:
    first_passage = covered_question.expected_passages[0]
    return first_passage.book_title
