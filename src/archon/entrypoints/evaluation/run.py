"""The `archon-eval` command: score retrieval through each pipeline variant and, unless
`--retrieval-only`, the full pipeline's answers, against the golden set; then write the results
file and the per-question details."""

import argparse
import asyncio
import hashlib
import subprocess  # nosec B404 - runs only git, with a fixed argument list
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from archon.answering.chat_model import chat_model_failure_message
from archon.answering.services import build_answering_services
from archon.entrypoints.evaluation.answer_evaluation import (
    NothingAnsweredError,
    answer_questions,
    score_answers,
)
from archon.entrypoints.evaluation.command_line import (
    EMPTY_LIBRARY_MESSAGE,
    RUN_NOT_FINISHED,
    stop_unfinished,
)
from archon.entrypoints.evaluation.deepeval_judge import answer_metrics, build_judge
from archon.entrypoints.evaluation.golden_set import (
    GOLDEN_SET_PATH,
    GoldenSetError,
    load_golden_set,
)
from archon.entrypoints.evaluation.results import (
    AnswerDetails,
    QuestionDetails,
    RunDescription,
    render_results,
    write_details,
    write_results,
)
from archon.entrypoints.evaluation.variants import (
    FULL_PIPELINE,
    VARIANTS,
    score_retrieval_by_variant,
)
from archon.library.store import LibraryUnreachableError
from archon.logs import configure_logging, get_logger
from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from archon.answering.services import AnsweringServices
    from archon.entrypoints.evaluation.answer_evaluation import AnswerEvaluation, QuestionResult
    from archon.entrypoints.evaluation.golden_set import GoldenQuestion
    from archon.entrypoints.evaluation.scoring import QuestionRetrieval
    from archon.entrypoints.evaluation.variants import VariantRetrieval
    from archon.settings import Settings

COMMAND_NAME = "archon-eval"  # as named in [project.scripts], pyproject.toml
RESULTS_PATH = Path("eval/results.md")
RUNS_DIR = Path("eval/runs")  # git-ignored: the details quote answers written from the books
HELP_DESCRIPTION = (
    f"Score Archon against {GOLDEN_SET_PATH}: retrieval through {len(VARIANTS)} pipeline "
    f"variants, then the full pipeline's answers. Writes {RESULTS_PATH} and the per-question "
    f"details in {RUNS_DIR}."
)
RETRIEVAL_ONLY_HELP = "score retrieval only: minutes instead of about an hour, no answer table"
INTERRUPTED_MESSAGE = f"interrupted; {RESULTS_PATH} was not written, run it again"
RUN_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
GIT_SHORT_COMMIT_COMMAND = ("git", "rev-parse", "--short", "HEAD")
UNKNOWN_COMMIT = "unknown"

_log = get_logger(__name__)


def main() -> None:
    """Score the pipeline and write the results; logs on standard error and prints the paths
    written on standard output."""
    retrieval_only = _parse_retrieval_only_flag()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        if retrieval_only:
            _evaluate_retrieval(settings)
        else:
            _evaluate_retrieval_and_answers(settings)
    except (GoldenSetError, LibraryUnreachableError, NothingAnsweredError) as error:
        stop_unfinished(COMMAND_NAME, str(error))  # each is worded for the person running it
    except KeyboardInterrupt:
        stop_unfinished(COMMAND_NAME, INTERRUPTED_MESSAGE)
    except Exception:  # noqa: BLE001
        # The command's last line of defence: any crash is logged as an event, in the format the
        # settings chose, instead of a bare traceback.
        _log.exception("crashed")
        sys.exit(RUN_NOT_FINISHED)


def _parse_retrieval_only_flag() -> bool:
    parser = argparse.ArgumentParser(prog=COMMAND_NAME, description=HELP_DESCRIPTION)
    parser.add_argument("--retrieval-only", action="store_true", help=RETRIEVAL_ONLY_HELP)
    arguments = parser.parse_args()
    return arguments.retrieval_only


def _evaluate_retrieval(settings: Settings) -> None:
    scored_retrieval = _score_retrieval(settings)
    _write_outputs(settings, scored_retrieval, answer_evaluation=None)


def _evaluate_retrieval_and_answers(settings: Settings) -> None:
    scored_retrieval = _score_retrieval(settings)
    full_pipeline = scored_retrieval.retrieval_by_variant[FULL_PIPELINE.name]
    answer_evaluation = _evaluate_answers(
        settings, scored_retrieval.services, full_pipeline.retrievals
    )
    _write_outputs(settings, scored_retrieval, answer_evaluation)


def _score_retrieval(settings: Settings) -> _ScoredRetrieval:
    started_at = datetime.now(UTC)
    questions = load_golden_set(GOLDEN_SET_PATH)
    services = build_answering_services(settings)
    has_books = bool(services.store.indexed_books())
    if not has_books:
        stop_unfinished(COMMAND_NAME, EMPTY_LIBRARY_MESSAGE)
    retrieval_by_variant = score_retrieval_by_variant(services, questions)
    return _ScoredRetrieval(started_at, questions, services, retrieval_by_variant)


def _evaluate_answers(
    settings: Settings, services: AnsweringServices, retrievals: Sequence[QuestionRetrieval]
) -> AnswerEvaluation:
    """Answer every question, then have the judge score the answers."""
    outcomes = asyncio.run(answer_questions(services, retrievals))
    judge = build_judge(
        settings.judge_model, settings.ollama_base_url, settings.context_window_tokens
    )
    try:
        return asyncio.run(score_answers(outcomes, answer_metrics(judge)))
    except Exception as error:
        failure_message = chat_model_failure_message(
            error, settings.judge_model, settings.ollama_base_url
        )
        if failure_message is None:
            raise
        stop_unfinished(COMMAND_NAME, failure_message)


def _write_outputs(
    settings: Settings,
    scored_retrieval: _ScoredRetrieval,
    answer_evaluation: AnswerEvaluation | None,
) -> None:
    run_description = _describe_run(
        settings, scored_retrieval.questions, scored_retrieval.started_at
    )
    retrieval_scores = {
        variant_name: variant_retrieval.scores
        for variant_name, variant_retrieval in scored_retrieval.retrieval_by_variant.items()
    }
    answer_scores = None
    if answer_evaluation is not None:
        answer_scores = answer_evaluation.scores
    write_results(RESULTS_PATH, render_results(run_description, retrieval_scores, answer_scores))
    run_timestamp = scored_retrieval.started_at.strftime(RUN_TIMESTAMP_FORMAT)
    details_path = RUNS_DIR / f"{run_timestamp}.json"
    write_details(details_path, _details(scored_retrieval, answer_evaluation))
    sys.stdout.write(f"Wrote {RESULTS_PATH}, and the per-question details to {details_path}\n")


def _describe_run(
    settings: Settings, questions: Sequence[GoldenQuestion], started_at: datetime
) -> RunDescription:
    # The file's own bytes, so any hand edit to the golden set shows as a new hash.
    golden_set_sha256 = hashlib.sha256(GOLDEN_SET_PATH.read_bytes()).hexdigest()
    covered_question_count = sum(1 for question in questions if question.covered)
    return RunDescription(
        run_date=started_at.date(),
        git_commit=current_commit_hash(),
        golden_set_size=len(questions),
        covered_question_count=covered_question_count,
        golden_set_sha256=golden_set_sha256,
        chat_model=settings.chat_model,
        judge_model=settings.judge_model,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        candidate_count=settings.candidate_count,
        source_count=settings.source_count,
        chunk_max_tokens=settings.chunk_max_tokens,
    )


def current_commit_hash() -> str:
    """The checked-out commit's short hash, or `UNKNOWN_COMMIT` outside a git checkout. Public
    so a test can run it outside one."""
    try:
        completed = subprocess.run(  # noqa: S603 # nosec B603 - fixed arguments, no shell
            GIT_SHORT_COMMIT_COMMAND, capture_output=True, text=True, check=True
        )
    except OSError, subprocess.CalledProcessError:
        return UNKNOWN_COMMIT
    return completed.stdout.strip()


def _details(
    scored_retrieval: _ScoredRetrieval, answer_evaluation: AnswerEvaluation | None
) -> list[QuestionDetails]:
    """Each question's sources per variant and, when answers were scored, its answer details.
    Every variant's retrievals, and the answer results, are in question order."""
    questions = scored_retrieval.questions
    answer_details = _answer_details_by_question(answer_evaluation, len(questions))
    return [
        QuestionDetails(
            question=question.question,
            covered=question.covered,
            sources_by_variant=_source_labels_by_variant(
                scored_retrieval.retrieval_by_variant, position
            ),
            answer=question_answer_details,
        )
        for position, (question, question_answer_details) in enumerate(
            zip(questions, answer_details, strict=True)
        )
    ]


def _answer_details_by_question(
    answer_evaluation: AnswerEvaluation | None, question_count: int
) -> list[AnswerDetails | None]:
    if answer_evaluation is None:
        return [None] * question_count
    return [_answer_details(result) for result in answer_evaluation.results]


def _answer_details(result: QuestionResult) -> AnswerDetails:
    outcome = result.outcome
    answer = outcome.answer
    if answer is None:
        return AnswerDetails(
            text=None,
            coverage=None,
            error=outcome.error,
            seconds=outcome.seconds,
            verdicts=result.verdicts,
        )
    return AnswerDetails(
        text=answer.text,
        coverage=answer.coverage,
        error=None,
        seconds=outcome.seconds,
        verdicts=result.verdicts,
    )


def _source_labels_by_variant(
    retrieval_by_variant: Mapping[str, VariantRetrieval], position: int
) -> dict[str, list[str]]:
    return {
        variant_name: [
            source.chunk.location.label()
            for source in variant_retrieval.retrievals[position].sources
        ]
        for variant_name, variant_retrieval in retrieval_by_variant.items()
    }


@dataclass(frozen=True)
class _ScoredRetrieval:
    """The golden set, the services built for it, and each variant's retrieval scores."""

    started_at: datetime
    questions: list[GoldenQuestion]
    services: AnsweringServices
    retrieval_by_variant: dict[str, VariantRetrieval]
